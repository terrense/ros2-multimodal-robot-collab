"""Select a free manipulator before planning using public kinematic bounds."""

import re

import numpy as np

from . import rig


def instruction_arm(text):
    """Only explicit, unambiguous robot effector names constrain the side."""
    words = text.casefold()
    if re.search(r"\b(?:no|not|without|avoid|never|neither|both|don't)\b", words):
        return None
    names = set(re.findall(r"\b(left|right)[ -]+(?:robot(?:ic)?[ -]+)?(?:arm|hand|gripper)\b", words))
    if len(names) != 1 or re.search(r"\b(?:left|right)[ -]+hand[ -]+side\b", words):
        return None
    return names.pop()


def _point(value):
    p = np.asarray(value, dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError("invalid Cartesian point")
    return p


def _targets(data):
    """Ground the chain in this image only. Never transfer ambiguous IDs."""
    matches = data.get("matches", {})
    regions = {r["id"]: r for r in data["regions"]}
    points = []
    for role in ("subject", "destination"):
        match = matches.get(role, {})
        r = regions.get(match.get("best_id"))
        if match.get("status") != "candidate" or r is None:
            break
        if points and match["best_id"] == matches["subject"]["best_id"]:
            break
        goal = _point(r["xyz_mm"]) / 1000
        if not all(a <= x * 1000 <= b for x, (a, b) in zip(goal[:2], rig.LIMITS[:2], strict=True)):
            break
        if not 0 <= goal[2] <= rig.LIMITS[2][1] / 1000:
            break
        points.append(goal)
    return points


def _reserve(option, targets):
    """Upper bound on remaining link extension over downward approaches."""
    base = _point(option["base_m"])
    start = _point(option["sensors"]["pos"])
    reach = float(option["reach_m"])
    offset = float(option["tcp_offset_m"])
    if not 0 <= offset < reach < 10:
        raise ValueError("invalid public link bounds")
    heights = [max(0.216, start[2], p[2] + 0.09) for p in targets]
    waypoints = [np.array([*start[:2], heights[0]])]
    for p, z in zip(targets, heights, strict=True):
        waypoints.extend((p, np.array([*p[:2], z])))
    links = np.stack(waypoints) + np.array([0, 0, offset])
    return float(reach - np.max(np.linalg.norm(links - base, axis=1)))


def choose(s, data):
    """Return a one-shot recommendation. Bounds cannot certify full IK."""
    initial = s["active_arm"]
    choices = s["arm_options"]
    if len(choices) != 2 or initial not in choices:
        raise ValueError("expected two arm samples and an active side")
    evidence = {"initial": initial, "selected": initial}
    for option in choices.values():
        sample = option["sensors"]
        if sample.get("opening") is None or not 0.070 <= sample["opening"] <= 0.096:
            return dict(evidence, reason="possible_load")
    if data.get("carried"):
        return dict(evidence, reason="possible_load")
    side = instruction_arm(data.get("instruction", ""))
    if side in choices:
        return dict(evidence, selected=side, reason="explicit_arm")
    targets = _targets(data)
    if not targets:
        return dict(evidence, reason="unresolved_subject")
    margins = {k: _reserve(v, targets) for k, v in choices.items()}
    best = max(margins, key=margins.get)
    evidence.update(
        chain_mm=[np.rint(p * 1000).astype(int).tolist() for p in targets],
        margin_mm={k: round(1000 * v) for k, v in margins.items()},
    )
    # The extension bound is optimistic. Avoid switching for small differences
    # or if even the best approach lacks a clearance reserve.
    if margins[best] < 0.025:
        return dict(evidence, reason="low_margin")
    if margins[best] <= margins[initial] + 0.040:
        return dict(evidence, reason="retain")
    return dict(evidence, selected=best, reason="more_reach")
