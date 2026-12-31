"""Public action evidence and frame-bound proposals. Never reads evaluator outcomes."""

import json
import math
from dataclasses import dataclass

from . import rig

WINDOW = 6


def signature(view, options, ids):
    """Catch in-place changes as well as a different object reused for review."""
    return json.dumps([view, options, ids], sort_keys=True, separators=(",", ":"), allow_nan=False)


def site(action):
    if action.get("skill") != "grasp":
        return None
    a = action["args"]
    return rig.locate_mm(a["u"], a["v"], a["height"])


def near(xyz, yaw, other, other_yaw):
    """Compare physical sites. Reversing parallel fingers or toggling lift is not a new site."""
    return (
        math.dist(xyz[:2], other[:2]) <= 12
        and abs(xyz[2] - other[2]) <= 10
        and abs((yaw - other_yaw + 90) % 180 - 90) < 15
    )


def scene_changed(receipt):
    return (
        receipt.get("track_start_tick") is not None or receipt.get("transport_gap_lost")
        or receipt.get("contact_only") or receipt.get("grip_changed") and receipt.get("status") == "reached"
    )


def failed_site(action, receipt, seq):
    """Keep planned pose apart from the actual stage endpoint and never store a region ID."""
    if (
        not receipt or action.get("skill") != "grasp" or receipt.get("skill") != "grasp"
        or receipt.get("status") not in ("blocked", "timeout", "empty_closure")
        or scene_changed(receipt)
    ):
        return None
    return dict(
        seq=seq, xyz_mm=site(action), yaw=action["args"]["yaw"],
        stage=receipt.get("stage"), status=receipt["status"],
        stopped_mm=receipt.get("actual_mm"),
        check=(receipt.get("motion_evidence") or {}).get("next_check"),
    )


def recent_sites(history, frame):
    out = []
    after = frame
    for h in reversed(history[-WINDOW:]):
        before = h["frame"]
        data = after["data"]
        r = data.get("execution") or {}
        a = h["action"]
        if (
            r.get("skill") != a.get("skill") or not r or scene_changed(r)
            or a.get("skill") in {"release", "press"}
            or (a.get("skill") == "grasp" and r.get("status") == "reached")
        ):
            break
        if before.get("seq") is None or after.get("seq") != before["seq"] + 1:
            break
        if sample := failed_site(a, r, before["seq"]):
            out.append(sample)
        after = before
    return out


def repeats(sites, action):
    p = site(action)
    if p is None:
        return []
    return [v for v in sites if near(p, action["args"]["yaw"], v["xyz_mm"], v["yaw"])]


def verified_sites(request):
    """Use only an unbroken suffix anchored in the same two public transitions."""
    memory = request.get("memory") or {}
    sites = memory.get("failed_sites", [])
    if not sites:
        return []
    frame = request["view"]
    history = request.get("history", [])[-2:]
    evidence = memory.get("evidence", [])
    if not history or len(evidence) < len(history):
        return []
    motion = frame["data"].get("execution") or {}
    if scene_changed(motion) or motion.get("opening_mm") != frame["data"].get("opening_mm"):
        return []
    for age, transition in enumerate(reversed(history), 1):
        entry = evidence[-age]
        if entry.get("seq") != frame["seq"] - age or entry.get("action") != transition["action"]:
            return []
    return [s for s in sites if 0 < frame["seq"] - s["seq"] <= WINDOW]


def exhausted(request, action):
    """Two failed approaches at one fixed pose with no independent new evidence."""
    sites = verified_sites(request)
    if not sites or action.get("skill") != "grasp":
        return False
    if len({s["seq"] for s in repeats(sites, action)}) < 2:
        return False
    data = request["view"]["data"]
    args = {k: v for k, v in action["args"].items() if k != "lift"}
    # A current moving or independently recovered observation is not a
    # stationary retry. Never infer identity from a region number alone.
    for region in data["regions"]:
        measurement = region.get("measurement") or {}
        if args not in (region.get("depth_contact"), measurement.get("alternative")):
            continue
        track = measurement.get("track") or {}
        if track.get("velocity_um_per_tick") and any(track["velocity_um_per_tick"]):
            return False
    return True


def priority(item):
    """A repeated stalled approach warrants a new observation even at a different grip mode."""
    if item.get("visibility_retreat"):
        return "recover_view"
    if item.get("transport_gap_lost") or item.get("contact_lost"):
        return "verify_load"
    if item.get("status") == "empty_closure":
        return "verify_load" if item.get("stage") == "lift" else "relocalize_contact"
    if item.get("status") in ("blocked", "timeout"):
        return {"transit": "change_route", "descend": "check_surface", "raise": "check_clearance"}.get(
            item.get("stage"), "inspect_pose"
        )
    return "verify_effect"


def evidence(data):
    """Build a capability report for the current observation, not for the simulator family."""
    from .part_skill import report

    regions = data["regions"]
    return dict(
        support_z_mm=[p["z0_mm"] for p in data.get("support_planes", [])],
        parts=[report(data, r) for r in regions if r.get("raised_geometry")],
        visible_parts_without_pose=[
            {"track": r.get("track"), "xyz_mm": r["measurement"]["xyz_mm"]}
            for r in data.get("observed_parts", [])[:4]
        ],
        object_tracks=data.get("object_tracks"),
        target=data.get("target_continuity"),
        load=data.get("load_evidence"),
        blocked_parts=data.get("part_rejections", []),
        depth_input=bool(data.get("depth_available")),
        measured_regions=[r["id"] for r in regions if (r.get("measurement") or {}).get("status") == "measured"],
        outside_workspace=[r["id"] for r in regions if (r.get("measurement") or {}).get("in_workspace") is False],
        # A sparse patch may be a background object, another arm, or a distractor.
        # Expose it for re-observation. It is never a binding for a physical tool.
        unassigned_motion=data.get("surface_motion", [])[:3],
        depth_contacts=[r["id"] for r in regions if r.get("depth_contact")],
        obstruction=[r["id"] for r in regions if r.get("finger_obstacle")
                     or (r.get("measurement") or {}).get("finger_obstacle")],
        opening_source=data.get("opening_source", "unspecified"),
        control_tick=data.get("control_tick"),
        can_press=bool(data.get("sim_press")),
        active_arm=(data.get("arm_layout") or {}).get("active"),
    )


@dataclass(frozen=True)
class Effect:
    kind: str
    check: str


def effect(action):
    skill = action["skill"]
    if skill == "grasp":
        if action["args"].get("lift") == 0:
            return Effect("establish_contact", "contact_then_constrained_motion")
        return Effect("carry", "gap_and_object_comotion")
    return {
        "press": Effect("press", "visible_state_change"),
        "release": Effect("place", "object_at_receiver_after_release"),
        "move": Effect("move", "pose_and_scene_change"),
        "turn": Effect("turn", "orientation_and_visibility"),
        "wait": Effect("inspect", "fresh_observation"),
    }.get(skill, Effect(skill, "actual_opening"))
