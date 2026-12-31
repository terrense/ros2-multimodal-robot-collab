"""Unlabelled geometric hypotheses for parallel-jaw contact on a raised part.

A broad, supported horizontal surface can carry a much thinner raised part.
The coordinates used for the visible reference and the closing pose are
distinct. Generating a hypothesis is not permission to touch the part.
"""

import math
from collections import Counter

import cv2
import numpy as np

from . import depth, feedback, rig, scene_geometry, support_surfaces
from .vision import project


def _components(points, plane):
    """Connected relief above this measured surface, without truncating high obstacles."""
    level = plane.z0_mm
    z = points[:, :, 2]
    raised = np.ascontiguousarray(z >= level + 8, dtype=np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(raised)
    for label in np.argsort(-stats[1:, 4])[:32] + 1:
        x, y, w, h, count = map(int, stats[label])
        if count < 36 or min(x, y, 256 - x - w, 256 - y - h) < 4:
            continue
        if max(w, h) > 128 or min(w, h) < 3:
            continue
        yy, xx = np.nonzero(labels[y:y+h, x:x+w] == label)
        row, col = yy + y, xx + x
        yield points[row, col], np.column_stack((col, row)), (x, y, w, h)


def _frame(yaw):
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return np.array([[c, -s], [s, c]])


def _closing_sweep(forward, lateral, z, level, width):
    """Check both pads from open to the measured outline, not just at descent.

    Four millimetres cover projection rounding and small wrist adjustments at
    the contact. Within the remaining sweep require direct returns on the same
    support level. The hand exclusion in support fitting can remove the inner
    strip on descent, so check these raw returns without filling blind areas.
    """
    inner = width / 2 + 4
    lanes = 2 if 40 - inner >= 12 else 1
    for sign in (-1, 1):
        distance = sign * lateral
        inside = (abs(forward) <= 10) & (distance >= inner) & (distance < 40)
        if np.any(abs(z[inside] - level) > 3):
            return "sweep_obstacle"
        coverage = np.histogram2d(
            forward[inside], distance[inside],
            bins=(2, lanes), range=((-10, 10), (inner, 40)),
        )[0]
        if coverage.min() == 0:
            return "sweep_blind"
    return None


def _part(plane, points, hand, xyz, pixels, box, tracking, counts, rejected, observations, observe_only):
    level = plane.z0_mm
    top = round(float(xyz[:, 2].max()))
    if not 26 <= top - level <= 90 or top > 260:
        return
    counts["rise"] += 1

    xy = np.ascontiguousarray(xyz[:, :2])
    center, (a, b), angle = cv2.minAreaRect(xy)
    width, length = sorted((a, b))
    if not (12 <= width <= 66 and 1.3 * width <= length <= 155):
        return
    if cv2.contourArea(cv2.convexHull(xy)) < 0.65 * width * length:
        return
    if support_surfaces.below([plane], [*center, top]) is None:
        return
    counts["footprint"] += 1
    yaw = (round(angle) + (90 if b > a else 0) + 90) % 180 - 90
    if np.linalg.norm(np.r_[center, top] - hand) < 55 and (not tracking or top > hand[2] + 15):
        return
    # A missing or blocked closing path is not evidence of disappearance.
    # Keep a visible material reference separate from every action candidate.
    if observations is not None:
        on_top = np.flatnonzero(xyz[:, 2] >= top - 10)
        pivot = on_top[np.argmin(np.linalg.norm(xy[on_top] - center, axis=1))]
        pixel = pixels[pivot].tolist()
        m = scene_geometry._measurement(points, *pixel, hand)
        if m.get("status") == "measured" and math.dist(center, m["xyz_mm"][:2]) <= 8:
            observations.append(dict(
                kind="elongated", width_mm=round(width), measurement=m, read_only=True,
                raised_geometry=dict(
                    depth_top_mm=top, length_mm=round(length), depth_width_mm=round(width),
                    support_z_mm=level, bbox=list(box), measurement_pixel=pixel, read_only=True,
                ),
            ))
    if observe_only:
        return
    # A ridge can be long, but the pad must close on a solid local span.
    along, across = ((xy - center) @ _frame(yaw)).T
    core = (abs(along) <= 14) & (xyz[:, 2] >= top - 10)
    if core.sum() < 6 or np.ptp(across[core]) < max(6, 0.5 * width):
        return
    bands = np.histogram2d(along[core], across[core], bins=(2, 3),
                           range=((-14, 14), (-width / 2, width / 2)))[0]
    if bands.min() == 0:
        return
    counts["solid_core"] += 1

    # Allow an elongated shape over an elevated support, not a silhouette
    # floating above a void. Measure the actual support at both finger sites.
    height = max(level + 21, top - 10)
    if height < 21 or height > 260:
        return
    u, v = project([center[0] / 1000, center[1] / 1000, height / 1000], 999)
    if not (0 <= u <= 999 and 0 <= v <= 999):
        return
    target = rig.locate_mm(u, v, height)
    if not all(lo <= n <= hi for n, (lo, hi) in zip(target, rig.LIMITS, strict=True)):
        return
    if math.dist(target[:2], center) > 3:
        return
    counts["reach"] += 1
    # Read the visible surface independently of the lower closing pose.
    pivot = min(np.flatnonzero(core), key=lambda i: math.dist(target[:2], xy[i]))
    if math.dist(target[:2], xy[pivot]) > min(4, width * 0.25):
        return
    pixel = pixels[pivot].tolist()
    m = scene_geometry._measurement(points, *pixel, hand, allow_near_hand=tracking)
    if not m.get("in_workspace"):
        return
    counts["registered"] += 1
    part = dict(
        depth_width_mm=round(width), depth_top_mm=top, support_z_mm=level,
        length_mm=round(length), bbox=list(box), measurement_pixel=pixel, raised_part=True,
    )
    # Minimize angular change subject to bilateral coverage; never rotate a
    # proposed grasp through an unseen finger corridor.
    near = np.all(np.abs(points[:, :, :2] - np.asarray(target[:2])) <= 60, axis=2)
    local = points[near]
    supported = plane.mask[near]
    pads = local[:, :2] - np.asarray(target[:2])
    failures = set()
    reached_sweep = False
    for delta in (0, -1, 1, -2, 2, -3, 3):
        turn = (yaw + delta + 90) % 180 - 90
        args = dict(u=u, v=v, height=height, yaw=turn)
        if feedback.finger_margin(args) < 0:
            failures.add("finger_limits")
            continue
        forward, lateral = (pads @ _frame(turn)).T
        # Require all strip returns to belong to the same measured plane.
        strips = (abs(forward) <= 10) & (abs(lateral) >= 40) & (abs(lateral) <= 53)
        if depth._finger_obstacle(local[:, None, :], target[:2], turn, height, top):
            failures.add("finger_obstacle")
            continue
        if not np.all(supported[strips]):
            failures.add("inconsistent_support")
            continue
        if not scene_geometry.corridors_observed(local[:, None, :], target[:2], turn, height):
            failures.add("corridor_blind")
            continue
        if not reached_sweep:
            counts["outer_clear"] += 1
            reached_sweep = True
        if reason := _closing_sweep(forward, lateral, local[:, 2], level, width):
            failures.add(reason)
            continue
        counts["clear"] += 1
        return dict(part, depth_contact=args, xyz_mm=target, finger_obstacle=False)
    for reason in sorted(failures):
        counts["reject_" + reason] += 1
    if rejected is not None:
        rejected.append(dict(part, reasons=sorted(failures), read_only=True))
    return None


def discover(s, *, points=None, planes=None, tracking=False, counts=None, rejected=None,
             observations=None, observe_only=False):
    """Find unlabelled contact poses in registered public depth, ordered by image location."""
    if s.get("depth_m") is None:
        return []
    if counts is None:
        counts = Counter()
    if points is None:
        points = depth._points(s["depth_m"])
    hand = 1000 * np.asarray(s["pos"])
    if planes is None:
        planes = support_surfaces.find(points, hand)
    out = []
    for plane in planes:
        if plane.z0_mm + 90 < 26:
            continue
        counts["planes"] += 1
        for xyz, pixels, box in _components(points, plane):
            counts["component"] += 1
            if part := _part(plane, points, hand, xyz, pixels, box, tracking, counts, rejected,
                             observations, observe_only):
                out.append(part)
    return sorted(out, key=lambda r: tuple(r["measurement_pixel"]))


def _matches(part, previous):
    args = previous["depth_contact"]
    return (
        abs(part["length_mm"] - previous["length_mm"]) <= 5
        and abs(part["depth_width_mm"] - previous["depth_width_mm"]) <= 5
        and abs(part["support_z_mm"] - previous["support_z_mm"]) <= 3
        and abs(part["depth_top_mm"] - previous["depth_top_mm"]) <= 4
        and abs(part["depth_contact"]["height"] - args["height"]) <= 3
        and abs((part["depth_contact"]["yaw"] - args["yaw"] + 90) % 180 - 90) <= 8
    )


def recheck(s, previous, *, points=None, planes=None):
    """Match a single control tick, never extrapolate through lost depth or ambiguity."""
    if not previous or not previous.get("raised_part") or not previous.get("depth_contact"):
        return None
    # Compare with both the last measurement and the immutable starting
    # shape. Otherwise a sequence of small changes could switch objects.
    original = previous.get("initial_geometry", previous)
    fresh = discover(s, points=points, planes=planes, tracking=True)
    matches = [
        part for part in fresh
        if math.dist(part["xyz_mm"][:2], previous["xyz_mm"][:2]) <= 6
        and _matches(part, previous) and _matches(part, original)
    ]
    if len(matches) != 1:
        return None
    candidate = matches[0]
    fields = ("depth_width_mm", "length_mm", "depth_top_mm", "support_z_mm")
    candidate["initial_geometry"] = {
        **{k: original[k] for k in fields}, "depth_contact": dict(original["depth_contact"]),
    }
    return candidate
