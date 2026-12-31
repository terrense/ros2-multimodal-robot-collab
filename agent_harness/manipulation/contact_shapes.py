"""Shape cues and bounded geometric proposals from registered public depth.

A face is a visible geometric feature, never an object ID. Support-relative
height is used to segment it; all action coordinates stay in the original rig.
Press and pinch poses still need intent, budget, role and motion validation.
"""

import math
from collections import Counter

import cv2
import numpy as np

from . import depth, feedback, raised_contacts, rig, scene_geometry, support_surfaces
from .vision import project


def _faces(points, planes):
    """Split local shelves and plateaux even when walls join them below the top."""
    z = np.ascontiguousarray(points[:, :, 2])
    kernel = np.ones((3, 3), np.uint8)
    flat = (z >= -400) & (z <= 260) & (cv2.dilate(z, kernel) - cv2.erode(z, kernel) <= 5)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(flat.astype(np.uint8))
    for label in np.argsort(-stats[1:, 4])[:48] + 1:
        x, y, w, h, n = map(int, stats[label])
        if n < 12 or min(w, h) < 3 or min(x, y, 256 - x - w, 256 - y - h) < 4:
            continue
        roi = np.s_[y - 3:y + h + 3, x - 3:x + w + 3]
        core = labels[roi] == label
        if np.ptp(z[roi][core]) > 6:
            continue
        top = round(float(np.median(z[roi][core])))
        face = cv2.dilate(core.astype(np.uint8), kernel).astype(bool) & (abs(z[roi] - top) <= 3)
        rows, cols = np.nonzero(face)
        xy = np.ascontiguousarray(points[roi][face, :2])
        center, (a, b), angle = cv2.minAreaRect(xy)
        width, length = sorted((a, b))
        if not 12 <= width <= 130 or length > 220:
            continue
        plane = support_surfaces.below(planes, [*center, top])
        if plane is None or top - plane.z0_mm < 6:
            continue
        rise = top - plane.z0_mm
        hull = cv2.convexHull(xy)
        area = cv2.contourArea(hull)
        fill = area / (width * length)
        roundness = 4 * math.pi * area / max(1, cv2.arcLength(hull, True) ** 2)
        if width / length >= 0.82 and 0.67 <= fill <= 0.875 and roundness >= 0.86:
            kind = "button" if rise <= 0.9 * width else "cylinder"
            yaw = 0
        elif fill >= 0.86 and rise <= 0.65 * width:
            kind = "thin_plate"
            yaw = (round(angle) + (90 if b > a else 0) + 90) % 180 - 90
        else:
            continue
        pivot = int(np.argmin(np.linalg.norm(xy - center, axis=1)))
        pixel = [x - 3 + int(cols[pivot]), y - 3 + int(rows[pivot])]
        part = dict(
            shape=kind, skill="press" if kind == "button" else "pinch",
            bbox=[x - 1, y - 1, w + 2, h + 2], measurement_pixel=pixel,
            depth_top_mm=top, support_z_mm=plane.z0_mm, depth_width_mm=round(width),
            length_mm=round(length),
        )
        yield part, plane, center, xy, yaw


def _loops(points, planes):
    """Find a visible through-hole in a near-vertical wall, not a missing return."""
    z = points[:, :, 2]
    for level in sorted({p.z0_mm for p in planes}):
        lower = np.ascontiguousarray(z < level + 6, dtype=np.uint8)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(lower, connectivity=4)
        for label in np.argsort(-stats[1:, 4])[:24] + 1:
            x, y, w, h, n = map(int, stats[label])
            if not 16 <= n <= 3600 or min(w, h) < 4 or max(w, h) > 80:
                continue
            if min(x, y, 256 - x - w, 256 - y - h) < 5 or n < 0.4 * w * h:
                continue
            roi = np.s_[y - 4:y + h + 4, x - 4:x + w + 4]
            hole = labels[roi] == label
            if np.any(z[roi][hole] == -1000):
                continue
            ring = cv2.dilate(hole.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~hole
            cloud = points[roi][ring]
            if np.any(cloud[:, 2] < level + 6) or np.ptp(cloud[:, 2]) < 16:
                continue
            center = cloud.mean(axis=0)
            _, _, axes = np.linalg.svd(cloud - center, full_matrices=False)
            normal = axes[-1]
            # Require a continuous, nearly upright rim. A flat washer cannot
            # establish a side opening, nor can a dark stripe with no depth gap.
            if abs(normal[2]) > 0.4 or np.max(abs((cloud - center) @ normal)) > 5:
                continue
            back = (points[roi][hole] - center) @ normal
            if not (np.all(back > 15) or np.all(back < -15)):
                continue
            if not all(lo <= v <= hi for (lo, hi), v in zip(rig.LIMITS, center, strict=True)):
                continue
            span = np.ptp((cloud - center) @ axes[:2].T, axis=0)
            if min(span) < 12 or max(span) > 170:
                continue
            # Pick material on the rim, never the negative space inside.
            row, col = (v[np.argmax(cloud[:, 2])] for v in np.nonzero(ring))
            yield dict(
                shape="side_loop", skill="observe", bbox=[x - 2, y - 2, w + 4, h + 4],
                measurement_pixel=[x - 4 + int(col), y - 4 + int(row)],
                depth_width_mm=round(float(min(span))), length_mm=round(float(max(span))),
                support_z_mm=level, depth_top_mm=round(float(cloud[:, 2].max())),
                hole_center_mm=np.rint(center).astype(int).tolist(),
            )


def _wall(local, center, width, length, yaw, height, round_face):
    """Reject a flat top with no visible material near the closing height."""
    band = local[abs(local[:, 2] - height) <= 6]
    if len(band) < 6:
        return False
    along, across = ((band[:, :2] - center) @ raised_contacts._frame(yaw)).T
    if round_face:
        radius = np.hypot(along, across)
        rim = abs(radius - (length + width) / 4) <= 4
        # The visible wall must wrap around part of the centre. A single
        # detached post touching a bounding rectangle is insufficient.
        angles = np.arctan2(across[rim], along[rim])
        bins = np.histogram(angles, bins=12, range=(-math.pi, math.pi))[0]
        return int(rim.sum()) >= 6 and np.count_nonzero(bins) >= 3
    for side in (-1, 1):
        wall = (abs(side * across - width / 2) <= 4) & (abs(along) <= 14)
        if wall.sum() >= 6 and np.min(along[wall]) <= -5 and np.max(along[wall]) >= 5:
            return True
    return False


def _tracked_support(points, plane, hand, near):
    """Use only current, directly observed near-hand points on the same patch.

    Fitting a level excludes returns within 55 mm of the hand, which can
    include both finger lanes above a thin plate. For an existing track only,
    require raw depth at that fitted level and four-connected to this plane.
    Occlusions and missing pixels remain unknown.
    """
    allowed = plane.mask.copy()
    raw = points[near]
    observed = (
        (np.linalg.norm(raw - hand, axis=1) < 55)
        & (abs(raw[:, 2] - plane.z0_mm) <= min(3, plane.error_mm + 1))
    )
    if not observed.any():
        return allowed[near]
    allowed[near] |= observed
    _, labels = cv2.connectedComponents(allowed.astype(np.uint8), connectivity=4)
    connected = np.unique(labels[plane.mask])
    if len(connected) != 1 or not connected[0]:
        return plane.mask[near]
    return labels[near] == connected[0]


def _check(part, plane, center, xy, yaw, points, hand, tracking):
    width, length = part["depth_width_mm"], part["length_mm"]
    top, level = part["depth_top_mm"], part["support_z_mm"]
    press = part["skill"] == "press"
    height = top if press else max(level + 21, top - 14)
    if press and not 26 <= top <= 190:
        return None, ["press_height"]
    if not press and (height < 21 or height > top - 6):
        return None, ["insufficient_side_clearance"]
    if not 14 <= width <= 66:
        return None, ["jaw_span"]
    if press and top - level > 0.65 * width:
        return None, ["ambiguous_profile"]
    if math.dist([*center, top], hand) < 55 and (not tracking or top > hand[2] + 19):
        return None, ["near_hand"]
    m = scene_geometry._measurement(points, *part["measurement_pixel"], hand, allow_near_hand=tracking)
    if m.get("status") == "measured":
        part["material_offset_mm"] = round(math.dist(center, m["xyz_mm"][:2]), 2)
    if not m.get("in_workspace") or math.dist(center, m["xyz_mm"][:2]) > 4:
        return None, ["missing_material"]
    # At least one observed return in each cell of the intended contact patch.
    local_top = (xy - center) @ raised_contacts._frame(yaw)
    radius = min(8, width * 0.32)
    cover = np.histogram2d(*local_top.T, bins=(3, 3), range=((-radius, radius), (-radius, radius)))[0]
    if cover.min() == 0:
        return None, ["incomplete_face"]
    u, v = project([center[0] / 1000, center[1] / 1000, height / 1000], 999)
    if not 0 <= u <= 999 or not 0 <= v <= 999:
        return None, ["camera_bounds"]
    target = rig.locate_mm(u, v, height)
    if math.dist(center, target[:2]) > 3 or math.dist(m["xyz_mm"][:2], target[:2]) > 5:
        return None, ["registration"]
    near = np.all(abs(points[:, :, :2] - target[:2]) <= 60, axis=2)
    local = points[near]
    support = _tracked_support(points, plane, hand, near) if tracking else plane.mask[near]
    pads = local[:, :2] - target[:2]
    if np.any(local[:, 2] > top + 5):
        return None, ["overhang"]
    if not press and not _wall(local, center, width, length, yaw, height, part["shape"] == "cylinder"):
        return None, ["side_wall_unseen"]
    errors = set()
    angles = (yaw,) if part["shape"] == "thin_plate" else (0, 30, -30, 60, -60, -90)
    for turn in angles:
        args = dict(u=u, v=v, height=height, yaw=turn)
        action = dict(skill="press" if press else "grasp", args=args)
        if feedback.outside({"xyz_mm": hand.tolist()}, action) or feedback.finger_margin(args) < 0:
            errors.add("finger_limits")
            continue
        if depth._finger_obstacle(local[:, None, :], target[:2], turn, height, top):
            errors.add("finger_obstacle")
            continue
        forward, lateral = (pads @ raised_contacts._frame(turn)).T
        strips = (abs(forward) <= 10) & (abs(lateral) >= 40) & (abs(lateral) <= 53)
        if not np.all(support[strips]):
            errors.add("inconsistent_support")
            continue
        if not scene_geometry.corridors_observed(local[:, None, :], target[:2], turn, height):
            errors.add("corridor_blind")
            continue
        if why := raised_contacts._closing_sweep(forward, lateral, local[:, 2], level, width):
            errors.add(why)
            continue
        checked = dict(part, xyz_mm=target, finger_obstacle=False)
        if press:
            checked["press_pose"] = args
        else:
            checked.update(raised_part=True, depth_contact=args)
        return checked, []
    return None, sorted(errors)


def discover(s, *, points=None, planes=None, tracking=False, counts=None, rejected=None):
    """Return unbound geometric proposals. Optional rejected rows contain no poses."""
    if s.get("depth_m") is None:
        return []
    if points is None:
        points = depth._points(s["depth_m"])
    hand = np.asarray(s["pos"], float) * 1000
    if planes is None:
        planes = support_surfaces.find(points, hand)
    if counts is None:
        counts = Counter()
    out = []
    seen = set()

    def record(part, reasons):
        kind = part["shape"]
        counts[kind + "_seen"] += 1
        if reasons:
            counts[kind + "_read_only"] += 1
            if rejected is not None:
                rejected.append(dict(part, read_only=True, reasons=reasons))
        else:
            counts[kind + "_ready"] += 1
            out.append(part)

    for part, plane, center, xy, yaw in _faces(points, planes):
        pose, reasons = _check(part, plane, center, xy, yaw, points, hand, tracking)
        record(pose or part, reasons)
    for loop in _loops(points, planes):
        key = tuple(loop["measurement_pixel"])
        if key not in seen:
            record(loop, ["lateral_approach_unavailable"])
            seen.add(key)
    return sorted(out, key=lambda p: tuple(p["measurement_pixel"]))


def recheck(s, previous, *, points=None, planes=None):
    """Require one fresh geometrically consistent match before a checked motion."""
    if not isinstance(previous, dict) or previous.get("skill") not in ("press", "pinch"):
        return None
    key = "press_pose" if previous["skill"] == "press" else "depth_contact"
    fields = ("length_mm", "depth_top_mm", "support_z_mm", "depth_width_mm")
    initial = previous.get("initial_geometry", previous)
    for prior in (previous, initial):
        if (
            not isinstance(prior, dict) or prior.get("read_only")
            or prior.get("finger_obstacle") is not False
            or prior.get("shape") not in ("cylinder", "button", "thin_plate")
            or prior["shape"] != previous["shape"] or prior.get("skill") != previous["skill"]
            or (prior["shape"] == "button") != (key == "press_pose")
            or not all(type(prior.get(k)) is int for k in fields)
        ):
            return None
        args = prior.get(key)
        if (
            not isinstance(args, dict) or set(args) != {"u", "v", "height", "yaw"}
            or any(type(v) is not int for v in args.values())
            or not (0 <= args["u"] <= 999 and 0 <= args["v"] <= 999 and -90 <= args["yaw"] <= 90)
            or not 21 <= args["height"] <= 260
        ):
            return None
        try:
            if rig.locate_mm(args["u"], args["v"], args["height"]) != prior.get("xyz_mm"):
                return None
        except ValueError:
            return None
    if key == "press_pose" and previous[key]["height"] != previous["depth_top_mm"]:
        return None

    def consistent(part, prior):
        return (
            abs(part["depth_top_mm"] - prior["depth_top_mm"]) <= 3
            and abs(part["support_z_mm"] - prior["support_z_mm"]) <= 3
            and abs(part["depth_width_mm"] - prior["depth_width_mm"]) <= 5
            and abs(part["length_mm"] - prior["length_mm"]) <= 5
            and abs((part[key]["yaw"] - prior[key]["yaw"] + 90) % 180 - 90) <= 8
        )

    matches = [
        part for part in discover(s, points=points, planes=planes, tracking=True)
        if part["shape"] == previous["shape"] and part["skill"] == previous["skill"]
        and math.dist(part["xyz_mm"], previous["xyz_mm"]) <= 6
        and consistent(part, previous) and consistent(part, initial)
    ]
    if len(matches) != 1:
        return None
    # Freeze the first dimensions and pose separately from mutable per-frame
    # dictionaries. Do not grow the history chain with each control tick.
    anchor = {k: initial[k] for k in (*fields, "shape", "skill", "finger_obstacle")}
    anchor[key] = dict(initial[key])
    anchor["xyz_mm"] = list(initial["xyz_mm"])
    return dict(matches[0], initial_geometry=anchor)
