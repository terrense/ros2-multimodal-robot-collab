"""A frame-local, parameterized alternative to the image menu.

The model can ask for a point on the measured extent, including points that
were never proposed by a detector. Only the normal controller sends commands.
"""

import json
import math

from . import compact, feedback, protocol, rig


def opportunity(request):
    d = request["view"]["data"]
    if "memory" not in request or d.get("depth_available") or d["opening_mm"] < 70:
        return None
    if compact.hold_state(d) in {"uncertain", "supported"} or d.get("carried"):
        return None
    matches = d.get("matches", {})
    pick = matches.get("subject", {})
    dest = matches.get("destination", {})
    if pick.get("status") != "candidate" or pick.get("best_id") == dest.get("best_id"):
        return None
    region = next((r for r in d["regions"] if r["id"] == pick.get("best_id")), None)
    if not region or region.get("finger_obstacle") or region.get("depth_contact"):
        return None
    if region.get("grasp_mode") not in {"center", "slender", "edge"}:
        return None
    if not 12 <= region["width_mm"] <= 220:
        return None
    last = d.get("execution") or {}
    if region.get("grasp_hypotheses") and not (
        last.get("skill") == "grasp"
        and last.get("status") in {"blocked", "empty_closure", "timeout"}
        and last.get("stage") in {"close", "lift", "descend"}
    ):
        return None
    return region


def describe(request, region):
    edge = region["grasp_mode"] == "edge"
    z = max(30 if edge else 21, region["z_hint_mm"])
    center = rig.locate_mm(region["u"], region["v"], z)
    d = request["view"]["data"]
    previous = d.get("execution") or {}
    history = request.get("history", [])
    failed = history[-1]["action"] if history else {}
    context = dict(
        goal=d["instruction"],
        region=region["id"],
        mode=region["grasp_mode"],
        center_mm=center,
        width_mm=region["width_mm"],
        tip_mm=d["xyz_mm"],
        workspace_mm=rig.LIMITS,
        previous=previous.get("stage"),
        residual_mm=previous.get("error_mm"),
    )
    if failed.get("skill") == "grasp":
        a = failed["args"]
        context["prior_pick_mm"] = rig.locate_mm(a["u"], a["v"], a["height"])
    bounds = {
        "bearing": (-180, 180),
        "radius_percent": (34, 47) if edge else (0, 20),
        "yaw_delta": (-15, 15) if edge else (-90, 90),
    }
    schema = dict(
        type="object",
        additionalProperties=False,
        required=list(bounds),
        properties={
            k: dict(type="integer", minimum=lo, maximum=hi) for k, (lo, hi) in bounds.items()
        },
    )
    system = (
        "Propose one new physical pinch, in the current work plane. "
        "bearing is degrees from +x toward +y. radius_percent is percent of observed width. "
        "Choose a different accessible point away from the failed contact. "
        "Keep the open fingers within the limits. "
        + (
            "Yaw follows the rim tangent, yaw_delta is the angular correction."
            if edge
            else "yaw_delta is the jaw yaw in degrees from +x."
        )
        + " Use integers within these inclusive ranges: "
        + json.dumps(bounds)
    )
    return system, context, schema


def resolve(request, raw, choices):
    region = opportunity(request)
    if region is None:
        raise ValueError("no fresh contact region")
    obj = protocol.parse(raw)
    _, context, schema = describe(request, region)
    if not isinstance(obj, dict) or set(obj) != set(schema["required"]):
        raise ValueError("contact fields")
    for k, v in obj.items():
        b = schema["properties"][k]
        if type(v) is not int or not b["minimum"] <= v <= b["maximum"]:
            raise ValueError("contact range")
    from .vision import project

    x, y, z = context["center_mm"]
    angle = math.radians(obj["bearing"])
    radius = region["width_mm"] * obj["radius_percent"] / 100
    x += radius * math.cos(angle)
    y += radius * math.sin(angle)
    u, v = project((x / 1000, y / 1000, z / 1000), 999)
    yaw = obj["yaw_delta"]
    if region["grasp_mode"] == "edge":
        yaw = (obj["bearing"] + yaw) % 180 - 90
    args = dict(u=u, v=v, height=z, yaw=yaw)
    action = protocol.interpret(json.dumps(dict(skill="grasp", args=args)))
    d = request["view"]["data"]
    if action in choices.values() or any(
        args in r.get("grasp_hypotheses", []) for r in d["regions"]
    ):
        raise ValueError("duplicate pinch")
    if feedback.outside(d, action) or feedback.finger_margin(args) < 0:
        raise ValueError("finger clearance")
    if feedback.lower_bound(d, action) > d["remaining"]:
        raise ValueError("budget")
    if compact.suppress(action, d, request["memory"]["failures"]):
        raise ValueError("previous failure")
    # A diameter alone is insufficient when a region is foreshortened or merged.
    from .recovery import _region

    nearest, _ = _region(d, args)
    if nearest is not region:
        raise ValueError("contact outside matched image region")
    old = context.get("prior_pick_mm")
    if old and math.dist((x, y), old[:2]) <= rig.XY_TOL_MM:
        raise ValueError("same site")
    return action
