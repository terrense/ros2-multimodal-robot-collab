"""Sensor-only two-view plane sweep and parallel-jaw contact proposals.

The work surface defines z=0. We look for horizontal surface support across
two RGB cameras and require a distinct correlation peak. An invisible,
untextured or ambiguous second view leaves the monocular estimate intact.
Registered depth can supply additional measured top-down contacts.
"""

import math

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from . import rig
from .vision import project


def _wrist(s):
    # Hand camera, in the same already rotated image convention as rgb.wrist_view.
    eef = Rotation.from_quat(s["quat"]).as_matrix()
    mount = rig.wrist_mount()
    if mount is not None:
        translation, rotation = mount
        return np.asarray(s["pos"]) + eef @ translation, eef @ rotation
    eye = np.asarray(s["pos"]) + eef @ np.array([0.05, 0, -0.097])
    rotation = eef @ Rotation.from_quat([0.707, 0.707, 0, 0]).as_matrix()
    return eye, rotation


def _surface(front, wrist, camera, r):
    """Sweep plane-induced correspondences across a patch of the visible top.

    Reject weak parallax, missing overlap, low contrast and repeated patterns.
    Return integer top height, count of agreeing samples and a quality index.
    """
    eye, rotation = camera
    origin = np.asarray(rig.CAM)
    u, v = r["u"], r["v"]
    center = np.asarray(rig.ray(u, v))
    center /= np.linalg.norm(center)
    anchor = np.asarray(rig.locate(u, v, r["z_hint_mm"]))
    line = anchor - eye
    if np.linalg.norm(np.cross(center, line)) < 0.13 * np.linalg.norm(line):
        return 0, 0, 0
    # The front-end measures box extents on an upsampled 768 grid.
    w, h = np.array([r["width_px"], r["height_px"]]) / 3
    if min(w, h) < 6:
        return 0, 0, 0
    x = u * 256 / 999 - 0.5
    y = v * 256 / 999 - 0.5
    cap = min(h, max(5.0, w * abs(center[2])))
    y -= 0.5 * (h - cap)
    uu, vv = np.meshgrid(
        np.linspace(x - 0.45 * w, x + 0.45 * w, 13), np.linspace(y - 0.46 * cap, y + 0.46 * cap, 9)
    )
    keep = (uu >= 1) & (vv >= 1) & (uu < 254) & (vv < 254)
    if keep.sum() < 50:
        return 0, 0, 0
    points = np.stack([uu[keep], vv[keep]], axis=1).astype(np.float32)
    patch = cv2.remap(front, points[None], None, cv2.INTER_LINEAR)[0].astype(float)
    if patch.std(axis=0).mean() < 9:
        return 0, 0, 0
    local = (0.5 - (points + 0.5) / 256) * rig.SPAN
    rays = np.column_stack([local, -np.ones(len(points))]) @ np.asarray(rig.ROT).T
    if np.max(rays[:, 2]) >= -0.01:
        return 0, 0, 0
    # Search independent of the old center height. All points in a hypothesis
    # must project to the same horizontal plane, with no use of a depth map.
    heights = np.arange(8, 261, 4)
    lengths = (heights[:, None] / 1000 - origin[2]) / rays[:, 2]
    delta = (origin - eye + lengths[:, :, None] * rays) @ rotation
    z = delta[:, :, 2]
    scale = 128 / math.tan(math.radians(37.5))
    pixels = 127.5 + delta[:, :, :2] * (scale / np.minimum(z, -0.01))[:, :, None]
    visible = (z < -0.02) & np.all((pixels > 1) & (pixels < 254), axis=2)
    # Disjoint visible subpatches can produce high but incomparable scores.
    # Missing samples count against the plane rather than against their colour.
    target = cv2.remap(wrist, pixels.astype(np.float32), None, cv2.INTER_LINEAR).astype(float)
    mask = visible[:, :, None]
    n = visible.sum(axis=1)
    denom = np.maximum(n, 1)[:, None, None]
    a = (patch - (mask * patch).sum(axis=1, keepdims=True) / denom) * mask
    b = (target - (mask * target).sum(axis=1, keepdims=True) / denom) * mask
    norm = np.sqrt(np.sum(a * a, axis=(1, 2)) * np.sum(b * b, axis=(1, 2)))
    corr = (a * b).sum(axis=(1, 2)) / np.maximum(norm, 1.0)
    agree = (np.abs(a - b).mean(axis=2) < 25) & visible
    colour = (np.abs(patch - target).mean(axis=2) < 48) & visible
    votes = (agree & colour).sum(axis=1)
    score = corr * np.sqrt(n / len(points))
    score[(n < 0.62 * len(points)) | (votes < 0.55 * n)] = -1.0
    peak = int(np.argmax(score))
    height = int(heights[peak])
    margin = score[peak] - max(0.0, score[np.abs(heights - height) >= 16].max())
    if score[peak] < 0.64 or margin < 0.075 or peak in (0, len(heights) - 1):
        return 0, 0, 0
    quality = round(100 * float(score[peak]) * min(1.0, margin / 0.22))
    return height, int(votes[peak]), int(np.clip(quality, 1, 100))


def _narrow_axis(front, r, height):
    """In-plane yaw about z. A zero-yaw gripper closes along workcell y."""
    # Tall vertical silhouettes do not give reliable footprint directions.
    if r["kind"] == "round_top" or r["height_px"] > 1.8 * r["width_px"]:
        return None
    gray = cv2.cvtColor(front, cv2.COLOR_RGB2GRAY)
    x, y = np.rint(np.array([r["u"], r["v"]]) * 256 / 999).astype(int)
    w, h = np.ceil(np.array([r["width_px"], r["height_px"]]) * 0.2).astype(int)
    x0, y0 = max(x - w, 0), max(y - h, 0)
    patch = gray[y0 : y + h + 1, x0 : x + w + 1]
    if min(patch.shape) < 6:
        return None
    edges = cv2.morphologyEx(cv2.Canny(patch, 50, 130), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(c) < 0.19 * patch.size:
            break
        if cv2.pointPolygonTest(c, (float(x - x0), float(y - y0)), False) < 0:
            continue
        # Back-project a contour before fitting. A pixel-space angle alone is
        # sensitive to foreshortening on an oblique workspace camera.
        xy = [
            rig.locate(
                (x0 + float(i) + 0.5) * 999 / 256, (y0 + float(j) + 0.5) * 999 / 256, height
            )[:2]
            for i, j in c[:, 0, :]
        ]
        _, (sx, sy), angle = cv2.minAreaRect(np.array(xy, np.float32))
        if min(sx, sy) < 0.009 or min(sx, sy) > 0.070 or max(sx, sy) < 1.75 * min(sx, sy):
            continue
        # Align the gripper's local x with the longest principal axis.
        return (round(angle + (90 if sy > sx else 0)) + 90) % 180 - 90
    return None


def _contacts(front, r, top, quality):
    u, v = r["u"], r["v"]
    height = max(21, r["z_hint_mm"])
    wide = r.get("center_span_exceeds_jaw", False) or r["width_mm"] >= 89
    if wide:
        # Opposing local rim pinches. Do not treat the whole width as a span.
        z = max(30, height)
        delta = round(0.4 * r["width_px"] * 999 / 768)
        contacts = [dict(u=u + sign * delta, v=v, height=z, yaw=0) for sign in (-1, 1)]
        # A third pinch closes along x at the near edge in the work plane.
        center = np.array(rig.locate(u, v, z))
        center[0] += 0.0004 * r["width_mm"]
        px, py = project(center, 999)
        contacts.append(dict(u=px, v=py, height=z, yaw=90))
        return "edge", contacts
    if quality >= 45 and abs(top / 2 - height) <= 24:
        # Constrain parallax correction when the top is not a horizontal cap.
        height += int(np.clip(round(0.65 * (top / 2 - height)), -10, 10))
        height = max(21, height)
    axis = _narrow_axis(front, r, height)
    mode = "slender" if axis is not None else "center"
    axis = axis or 0
    result = []
    for offset in (0, 24, -24):
        yaw = (axis + offset + 90) % 180 - 90
        result.append(dict(u=u, v=v, height=height, yaw=yaw))
    return mode, result


def augment(s, regions):
    """Add geometry to RGB proposals in place. Return the same list.

    Caller normalizes the EEF position once using rig.normalize. The original
    region center, width and ID remain unchanged for appearance tracking.
    No viable point in the controller envelope gives an empty candidate list.
    """
    front, wrist = s["images"]
    if any(img.shape != (256, 256, 3) or img.dtype != np.uint8 for img in (front, wrist)):
        raise ValueError("expected native 256-square uint8 RGB views")
    camera = _wrist(s)
    for r in regions:
        if r.get("raised_geometry") or r.get("contact_rejected"):
            # The registered part has a distinct visual anchor and closing point.
            # It must never inherit a generic centre, rim or stereo grasp.
            top = count = quality = 0
            mode, candidates = "part", []
        elif r.get("depth_only"):
            top = count = quality = 0
            mode, candidates = "center", [r["depth_contact"]]
        else:
            top, count, quality = _surface(front, wrist, camera, r)
            mode, candidates = _contacts(front, r, top, quality)
            if quality < 45 and mode != "edge" and "depth_contact" in r:
                candidates.insert(0, r["depth_contact"])
        valid = []
        if r.get("finger_obstacle"):
            # Reject pinches through a measured obstruction. An independent
            # orientation must be measured again before descending.
            candidates = []
        for p in candidates:
            if not (0 <= p["u"] <= 999 and 0 <= p["v"] <= 999 and 0 <= p["height"] <= 260):
                continue
            xyz = rig.locate_mm(p["u"], p["v"], p["height"])
            if (
                all(lo <= n <= hi for n, (lo, hi) in zip(xyz, rig.LIMITS, strict=True))
                and p not in valid
            ):
                valid.append(p)
                if len(valid) == 3:
                    break
        r.update(
            stereo_confidence=quality,
            stereo_matches=count,
            stereo_top_mm=top,
            grasp_mode=mode,
            grasp_hypotheses=valid,
            grasp_xyz_mm=rig.locate_mm(valid[0]["u"], valid[0]["v"], valid[0]["height"])
            if valid
            else [],
        )
    return regions
