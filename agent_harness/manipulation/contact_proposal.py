"""A frame-local, parameterized alternative to the image menu.

The model can ask for a point on the measured extent, including points that
were never proposed by a detector. Only the normal controller sends commands.
"""

import json
import math

from . import action_review, compact, feedback, protocol, rig


def opportunity(request):
    from .target_guard import contact_veto

    d = request["view"]["data"]
    if "memory" not in request or d.get("depth_available") or contact_veto(d):
        return None
    if feedback.displaced_subject(request) or feedback.inspect_shortfall(request):
        return None
    if compact.hold_state(d) in {"uncertain", "supported"} or d.get("carried"):
        return None
    last = d.get("execution") or {}
    if last.get("contact_only"):
        return None
    # A partial aperture alone is never permission to reopen. An actual
    # empty pick with a matching fresh reading can retry through Arm's
    # normal raise, open and measured open-before-descent checks.
    if d["opening_mm"] < 70 and not (
        last.get("skill") == "grasp"
        and last.get("status") == "empty_closure"
        and last.get("stage") in {"close", "lift"}
        and 0 <= d["opening_mm"] <= 5
        and last.get("opening_mm") == d["opening_mm"]
        and (d.get("identity") or {}).get("status") != "supported"
    ):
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
    if region.get("grasp_hypotheses") and not (
        last.get("skill") == "grasp"
        and last.get("status") in {"blocked", "empty_closure", "timeout"}
        and last.get("stage") in {"close", "lift", "descend"}
    ):
        return None
    return region


def rim(region):
    # The width at which a round centre pinch stops fitting can be
    # smaller than the detector's threshold for calling a surface wide.
    return region["grasp_mode"] == "edge" or (
        region["kind"] == "round_top" and region["width_mm"] > 77
    )


def describe(request, region):
    edge = rim(region)
    z = max(30 if edge else 21, region["z_hint_mm"])
    if not edge and region.get("grasp_hypotheses"):
        z = region["grasp_hypotheses"][0]["height"]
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
        if previous.get("skill") == "grasp" and previous.get("stage") in {"descend", "close", "lift"}:
            # Use the corrected site, even if the wrist refined it after
            # dispatch. The lift's height is not the contact height.
            site = previous.get("target_mm")
            if site:
                context["prior_pick_mm"][:2] = site[:2]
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


class RetryContact(ValueError):
    """A valid geometric request that can be revised without another observation."""

    def __init__(self, reason, params):
        super().__init__(reason)
        self.params = params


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
    if rim(region):
        yaw = (obj["bearing"] + yaw) % 180 - 90
    args = dict(u=u, v=v, height=z, yaw=yaw)
    action = protocol.interpret(json.dumps(dict(skill="grasp", args=args)))
    d = request["view"]["data"]
    if action in choices.values() or any(
        args in r.get("grasp_hypotheses", []) for r in d["regions"]
    ):
        raise RetryContact("duplicate pinch", obj)
    if feedback.outside(d, action) or feedback.finger_margin(args) < 0:
        raise RetryContact("finger clearance", obj)
    if feedback.lower_bound(d, action) > d["remaining"]:
        raise ValueError("budget")
    if feedback.repeats_descent(request, action):
        raise ValueError("repeated vertical stop")
    if compact.suppress(action, d, request["memory"]["failures"]):
        raise ValueError("previous failure")
    # A diameter alone is insufficient when a region is foreshortened or merged.
    from .recovery import _region

    nearest, overlaps = _region(d, args)
    if nearest is not region or overlaps != 1:
        raise RetryContact("contact outside unique image region", obj)
    old = context.get("prior_pick_mm")
    if old and math.dist(rig.locate_mm(u, v, z)[:2], old[:2]) <= rig.XY_TOL_MM:
        raise RetryContact("same site", obj)
    if feedback.repeats_stall(request, action) or action_review.exhausted(request, action):
        raise ValueError("failed approach needs new evidence or a different path")
    return action
