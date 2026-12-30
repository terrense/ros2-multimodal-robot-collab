"""Public RGB re-localization of surfaces under partial occlusion.

The first ray comes from the pre-motion image. The second must be observed
at hover. No depth, object state, task string, motion program or model ID.
"""

import math

import cv2
import numpy as np

from . import rig
from .geometry3d import _surface, _wrist
from .vision import locate, project


def intersect(origin, direction, eye, axis):
    """Closest positive rays. Reject weak baselines and inconsistent fits."""
    a = direction / np.linalg.norm(direction)
    b = axis / np.linalg.norm(axis)
    if np.linalg.norm(np.cross(a, b)) < 0.23:
        return None
    t, u = np.linalg.lstsq(np.column_stack((a, -b)), eye - origin, rcond=None)[0]
    if min(t, u) <= 0:
        return None
    front, hand = origin + t * a, eye + u * b
    miss = float(np.linalg.norm(front - hand))
    if miss > 0.014:
        return None
    return (front + hand) * 0.5, miss


def match_cap(front_uv, diameter_px, prior, eye, rotation, circles):
    """Use two measured diameters as an independent check of triangulation."""
    main = np.asarray(rig.CAM)
    front = np.array(rig.ray(*front_uv))
    focal = 128 / math.tan(math.radians(37.5))
    options = []
    for u, v, radius in circles:
        if radius <= 0 or not (0 <= u <= 255 and 0 <= v <= 255):
            continue
        ray = rotation @ np.array([(127.5 - u) / focal, (127.5 - v) / focal, -1.0])
        fit = intersect(main, front, eye, ray)
        if fit is None:
            continue
        point, miss = fit
        if not 0.03 <= point[2] <= 0.24:
            continue
        depth = np.dot(main - point, np.asarray(rig.ROT)[:, 2])
        span = depth * rig.SPAN * diameter_px / 768
        seen = 2 * radius * np.dot(eye - point, rotation[:, 2]) / focal
        if not 0.018 <= seen <= 0.085 or abs(seen - span) > 0.23 * span:
            continue
        shift = np.linalg.norm(point[:2] - prior[:2])
        if shift > min(0.09, 1.45 * span) or abs(point[2] / 2 - prior[2]) > 0.03:
            continue
        score = miss + abs(seen - span) + 0.06 * shift
        options.append((score, point))
    if not options:
        return None
    options.sort(key=lambda row: row[0])
    score, best = options[0]
    for cost, candidate in options[1:]:
        if cost - score < 0.005 and np.linalg.norm(candidate[:2] - best[:2]) > 0.012:
            return None
    return np.r_[best[:2], min(prior[2], max(0.021, best[2] / 2))]


def refine_cap(source, hover, xyz):
    from . import rgb

    front = rgb._grid(source["images"][0])
    selected = []
    for box in rgb.boxes(front):
        r = rgb.geometry(front, box)
        if r["kind"] != "round_top" or not 18 <= r["width_mm"] <= 84:
            continue
        if np.linalg.norm(np.array(r["xyz_mm"])[:2] / 1000 - xyz[:2]) > 0.018:
            continue
        selected.append((box, r))
    if len(selected) != 1:
        return None
    (x, y, w, h, _), r = selected[0]
    # Offset from the front silhouette's first row to the centre of its top.
    ray = np.asarray(rig.ray(r["u"], r["v"]))
    pad = min(h * 0.41, w * 0.5 * abs(ray[2]) / np.linalg.norm(ray))
    uv = ((x + w / 2) * 999 / 768, (y + pad) * 999 / 768)
    gray = cv2.cvtColor(hover["images"][1], cv2.COLOR_RGB2GRAY)
    rings = cv2.HoughCircles(
        cv2.GaussianBlur(gray, (5, 5), 1),
        cv2.HOUGH_GRADIENT,
        1,
        15,
        param1=75,
        param2=16,
        minRadius=8,
        maxRadius=40,
    )
    if rings is None:
        return None
    eye, rotation = _wrist(hover)
    return match_cap(uv, w, np.asarray(xyz), eye, rotation, rings[0])


def _wrist_support(hover, camera, top, center, prior, width):
    """Check the proposed correction against an independently segmented footprint.

    Coordinates here are metres and native 256px pixel centers. Both the old
    and new position must be inside one complete wrist component. A second
    silhouette in either finger's path makes the correction ineligible.
    """
    from scipy.spatial.transform import Rotation

    from .rgb import nonfloor

    eye, rotation = camera
    axes = Rotation.from_quat(hover["quat"]).as_matrix()
    if axes[2, 2] > -0.996 or eye[2] - top < 0.075:
        return False
    focal = 128 / math.tan(math.radians(37.5))
    points = np.array([[*center[:2], top], [*prior[:2], top]])
    local = (points - eye) @ rotation
    if np.any(local[:, 2] >= -0.01):
        return False
    uv = np.rint(127.5 + focal * local[:, :2] / local[:, 2:]).astype(int)
    if np.any((uv < 2) | (uv > 253)):
        return False
    mask = nonfloor(hover["images"][1]).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    key, old = labels[uv[:, 1], uv[:, 0]]
    if not key or key != old:
        return False
    x, y, w, h, area = stats[key]
    if min(x, y, 256 - x - w, 256 - y - h) < 3 or min(w, h) < 8 or area < 0.52 * w * h:
        return False
    v, u = np.nonzero(mask)
    rays = (
        np.column_stack(((127.5 - u) / focal, (127.5 - v) / focal, -np.ones(len(v)))) @ rotation.T
    )
    if np.any(rays[:, 2] >= -0.01):
        return False
    xy = eye[:2] + (top - eye[2]) * rays[:, :2] / rays[:, 2:]
    same = labels[v, u] == key
    extent = np.ptp(xy[same] @ np.asarray(rig.ROT)[:2, 0])
    if not 0.68 * width <= extent <= 1.32 * width:
        return False
    if np.linalg.norm(xy[same].mean(axis=0) - center[:2]) > min(0.012, 0.23 * width):
        return False
    # Include a margin on both sides of the observed part, and check the
    # open fingers and their sweep. This is a veto, never proof of clearance.
    local_xy = np.abs((xy - center[:2]) @ axes[:2, :2])
    half_gap = min(0.040, hover["opening"] / 2)
    if np.max(local_xy[same, 1]) > half_gap - 0.005:
        return False
    return not np.any(np.all(local_xy[~same] < (0.017, 0.058), axis=1))


def refine_center(source, hover, xyz):
    """Re-evaluate the selected center ray after moving the wrist into view.

    The wrist provides an independent surface height, not a new object
    proposal. Abstain on offsets or ambiguity and never command a deeper
    pinch on the basis of texture. Round caps retain their diameter check.
    """
    from . import rgb

    prior = np.asarray(xyz)
    if (
        hover.get("opening", 0) < 0.070
        or hover.get("depth_m") is not None
        or source.get("depth_m") is not None
    ):
        return None
    front = source["images"][0]
    grid = rgb._grid(front)
    px, py = project(prior, 768)
    boxes = [
        b
        for b in rgb.boxes(grid)
        if b[0] - 3 <= px <= b[0] + b[2] + 3 and b[1] - 3 <= py <= b[1] + b[3] + 3
    ]
    if len(boxes) != 1 or boxes[0][-1]:
        return None
    region = rgb.geometry(grid, boxes[0])
    if project(prior, 999) != (region["u"], region["v"]):
        return None
    if region["kind"] == "round_top":
        return refine_cap(source, hover, xyz)
    width = region["width_mm"] / 1000
    if (
        region["kind"] not in {"compact", "elongated"}
        or not 0.025 <= width <= 0.078
        or abs(prior[2] - max(0.021, region["z_hint_mm"] / 1000)) > 0.010
    ):
        return None
    camera = _wrist(hover)
    # The apparent width can exceed the visible top's depth. Smaller patches
    # stop the side face dominating the estimate. Reject conflicting peaks.
    heights = []
    for scale in (1.0, 0.70, 0.55):
        patch = dict(region, width_px=round(scale * region["width_px"]))
        height, votes, quality = _surface(front, hover["images"][1], camera, patch)
        if quality >= 55 and votes >= 50:
            heights.append(height)
    if len(heights) < 2 or max(heights) - min(heights) > 4:
        return None
    top_mm = float(np.median(heights))
    top = top_mm / 1000
    if top < prior[2] + 0.008 or abs(top / 2 - prior[2]) > 0.018:
        return None
    center = locate(region["u"], region["v"], top_mm / 2)
    shift = np.linalg.norm(center[:2] - prior[:2])
    if not 0.005 <= shift <= min(0.024, 0.45 * width):
        return None
    if any(
        not lo + 58 <= p * 1000 <= hi - 58
        for p, (lo, hi) in zip(center[:2], rig.LIMITS[:2], strict=True)
    ):
        return None
    if not _wrist_support(hover, camera, top, center, prior, width):
        return None
    center[2] = np.clip(center[2], prior[2], prior[2] + 0.010)
    return center
