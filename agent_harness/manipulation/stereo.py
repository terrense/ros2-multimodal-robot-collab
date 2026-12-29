"""Public RGB re-localization of round surfaces under partial occlusion.

The first ray comes from the pre-motion image. The second must be observed
at hover. No depth, object state, task string, motion program or model ID.
"""

import math

import cv2
import numpy as np

from . import rig
from .geometry3d import _wrist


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
