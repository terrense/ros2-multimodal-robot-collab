"""Constrained choice interface for small local vision-language models.

IDs name one measurable target in THIS frame, not classes or workflow steps.
No simulator, key, task-name branch or language-specific object heuristic.
"""

import json
import math

from . import feedback, protocol, recovery, rig


def catalog(data):
    actions = {}
    for region in data["regions"]:
        if (
            region.get("raised_geometry") or region.get("contact_rejected")
            or region.get("height_source") == "registered_contact"
        ):
            continue
        i = str(region["id"])
        x = dict(u=region["u"], v=region["v"], height=max(21, region["z_hint_mm"]))
        for k, p in enumerate(region.get("edge_hypotheses", [])):
            actions["edge" + str(k + 1) + "_" + i] = dict(skill="grasp", args=p)
        if not region.get("center_span_exceeds_jaw"):
            actions["grasp_" + i] = dict(skill="grasp", args=dict(**x, yaw=0))
        dest = region.get("surface") or dict(**x, clearance=95)
        actions["release_" + i] = dict(skill="release", args=dest)
    for i, k in enumerate("xyz"):
        for sign in (-1, 1):
            v = [0] * 3
            v[i] = sign * 60
            actions["move_" + k + ("+" if sign > 0 else "-")] = dict(
                skill="move", args=dict(zip("xyz", v, strict=True))
            )
    for k in ("open", "close"):
        actions[k] = dict(skill=k, args={})
    actions["wait"] = dict(skill="wait", args=dict(steps=5))
    unique = {}
    for name, command in actions.items():
        protocol.interpret(json.dumps(command))
        if command not in unique.values():
            unique[name] = command
    return unique


def hold_state(data):
    """Distinguish positive visual evidence from a one-frame load conflict.

    A mid-gap after a completed pick and lift is reason to inspect before
    reopening, never positive evidence for the recovery memory.
    """
    evidence = (data.get("load_evidence") or {}).get("status")
    if evidence == "conflict":
        return "uncertain"
    if evidence == "supported" or recovery._held(data):
        return "supported"
    if feedback.narrow_stop(data):
        return "uncertain"
    motion = data.get("execution") or {}
    gap = data["opening_mm"]
    # Mid-gap and a failed release are conflicting evidence. Neither a blank
    # image nor a sent command warrants reopening during the next approach.
    if 5 < gap < 70 and (
        data.get("identity") is not None
        or (
            motion.get("skill") in {"release", "open"}
            and motion.get("status") not in {None, "reached"}
            and gap == motion.get("opening_mm")
        )
    ):
        return "uncertain"
    stroke = data.get("stroke") or {}
    if (
        motion.get("skill") == "grasp"
        and motion.get("status") == "reached"
        and motion.get("stage") == "lift"
        and stroke.get("lift_mm", 0) >= 40
        and 5 < data["opening_mm"] < 70
        and data["opening_mm"] == motion.get("opening_mm")
    ):
        return "uncertain"
    return "unconfirmed"


def redundant_jaw(request, action):
    """A static jaw command does not move the hand to a contact site."""
    data = request["view"]["data"]
    history = request.get("history", [])
    if action["skill"] == "open" and data["opening_mm"] >= 70:
        # A high silhouette conflict may need a single active open check
        # at reset. A later wait cannot renew this permission.
        if (
            data.get("carried") and data.get("identity") is None
            and feedback.bounded_entry(data) is not None
            and request["view"].get("seq") == len(history)
            and all(h["action"]["skill"] == "wait" for h in history)
        ):
            return None
        return "already_open"
    if action["skill"] == "close":
        if data["opening_mm"] <= 5:
            return "already_closed"
        if data["xyz_mm"][2] > rig.LIMITS[2][1]:
            return "above_workspace"
        if (
            len(history) >= 2 and data["opening_mm"] >= 70
            and [h["action"]["skill"] for h in history[-2:]] == ["close", "open"]
            and history[-1].get("before", {}).get("opening_mm", 70) <= 5
            and all(
                h.get("before", {}).get("xyz_mm")
                and math.dist(h["before"]["xyz_mm"], data["xyz_mm"]) <= 5
                for h in history[-2:]
            )
        ):
            return "empty_jaw_cycle"
    return None


def stationary_move(request):
    """A missed translation with no measured progress, valid for this view only."""
    d = request["view"]["data"]
    receipt = d.get("execution") or {}
    history = request.get("history")
    if (
        not history or receipt.get("skill") != "move" or receipt.get("stage") != "move"
        or receipt.get("status") not in {"blocked", "timeout"}
        or history[-1]["action"]["skill"] != "move"
        or receipt.get("guarded_move") or receipt.get("grip_changed")
        or 5 < d["opening_mm"] < 70
    ):
        return None
    start = history[-1].get("before", {}).get("xyz_mm")
    delta = [history[-1]["action"]["args"][axis] for axis in "xyz"]
    if start and math.dist(start, d["xyz_mm"]) <= 5 and math.hypot(*delta) >= 10:
        return delta
    return None


def repeats_direction(request, action):
    """Catch a rescaled failed translation, including a metric tool alias."""
    if action["skill"] != "move":
        return False
    new = [action["args"][axis] for axis in "xyz"]
    blocked = list((request.get("memory") or {}).get("lost_camera_directions_mm", []))
    if old := stationary_move(request):
        blocked.append(old)
    return any(
        sum(x * y for x, y in zip(old, new, strict=True)) > 0.94 * math.hypot(*old) * math.hypot(*new)
        for old in blocked
    )


def suppress(action, data, failures):
    """A progressing transit may be offered once more, never auto-executed."""
    recent = failures[-2:]
    matches = [f for f in recent if f["action"] == action]
    if not matches:
        return False
    rec = data.get("execution") or {}
    last = matches[-1]
    err = rec.get("error_mm") or []
    if (
        len(matches) == 1
        and last == recent[-1]
        and last["suspect"] == rec.get("status") == "blocked"
        and action["skill"] == rec.get("skill") == "grasp"
        and rec.get("stage") == "transit"
        and data["opening_mm"] >= 70
        and len(err) == 3
        and last.get("moved_mm", 0) > max(10, 2 * sum(x*x for x in err) ** 0.5)
    ):
        return False
    veto = {"blocked", "timeout", "out_of_bounds", "empty_closure", "lift_gap_lost", "no_motion",
            "transport_gap_unverified", "insufficient_budget"}
    return any(f["suspect"] in veto for f in matches)


def available(request):
    """Before proposing, avoid a known blockage or reopening a loaded jaw.

    Applies only to a recovery-aware caller. The model still has independent
    motion, open, close and wait choices. No positive action is prescribed.
    """
    from .target_guard import action_veto

    data = request["view"]["data"]
    choices = {k: a for k, a in catalog(data).items() if not action_veto(data, a["skill"])}
    if "memory" not in request:
        return choices
    previous = request["memory"]["failures"][-2:]
    held = hold_state(data) in {"supported", "uncertain"}

    def allowed(action):
        if redundant_jaw(request, action) or repeats_direction(request, action):
            return False
        if held and action["skill"] == "grasp":
            return False
        if action["skill"] == "release" and not 5 < data["opening_mm"] < 70:
            return False
        return not suppress(action, data, previous)

    return {k: v for k, v in choices.items() if allowed(v)}


def compact(stage, request):
    data = request["view"]["data"]
    choices = available(request)
    context = dict(
        goal=data["instruction"],
        xyz=data["xyz_mm"],
        gap=data["opening_mm"],
        possibly_carrying=hold_state(data) != "unconfirmed",
        hold_evidence=hold_state(data),
        budget=data["remaining"],
        previous=request["history"],
        execution=data.get("execution"),
    )
    context["visual_hints"] = [
        dict(
            id=r["id"],
            xy=[r["u"], r["v"]],
            shape=r["kind"],
            width=r["width_mm"],
            possible_surface=bool(r.get("surface")),
        )
        for r in data["regions"]
    ]
    common = (
        "You operate a robot. Select one action based on visible evidence. "
        "Images are the workspace, wrist and enlarged crops. Numbers identify regions in the current image only. "
        "grasp_N picks up region N. edge1_N and edge2_N pinch opposite edges of wide items. "
        "release_N transports and drops at region N. open and close change the jaw in place. "
        "move changes one axis by 60 mm. +x is down the image, +y left, +z upwards. "
        "Gap ~78 means open, ~0 means empty closure. A completed motion need not accomplish the goal. "
        "An uncertain hold means the aperture suggests a load but the image does not confirm it. "
        "Use the new images to check the effect. Return only a JSON object."
    )
    if "memory" in request:
        bank = request["memory"]
        context["evidence"] = dict(
            last=bank["evidence"][-1:],
            streak=bank.get("consecutive", 0),
            recalled=bank["recalled"],
            failures=[f["suspect"] for f in bank["failures"]],
        )
    if stage == "selection":
        branches = request["comparison"]["branches"]
        names = [next(k for k, v in choices.items() if v == t["action"]) for t in branches]
        context["alternatives"] = [
            dict(
                name=n,
                score=t["score"],
                effect=t["outcome"],
                cost=t["duration_steps"],
                delta=t["delta_mm"],
            )
            for n, t in zip(names, branches, strict=True)
        ]
        # Never turn an approximate score into a forced final choice.
        context["eligible"] = names
        common += " Compare alternatives. Scores estimate geometry, not semantics. Choose the action with strongest evidence."
    else:
        names = list(choices)
        context["available"] = names
    keys = ["first", "second"] if stage == "proposal" else ["first"]
    if stage == "proposal":
        common += (
            " Propose two DISTINCT alternatives for the same instant. Do not describe a sequence."
        )
    common += " Use fields " + ", ".join(keys) + " with exact action names."
    schema = dict(
        type="object",
        additionalProperties=False,
        required=keys,
        properties={key: dict(type="string", enum=names) for key in keys},
    )
    if stage == "proposal":
        # Mask the first answer from the second field. Both are still generated
        # by the model. The broker never contributes a fallback proposal.
        schema = {
            "oneOf": [
                dict(
                    type="object",
                    additionalProperties=False,
                    required=keys,
                    properties=dict(
                        first=dict(type="string", enum=[first]),
                        second=dict(
                            type="string", enum=[k for k in names if choices[k] != choices[first]]
                        ),
                    ),
                )
                for first in names
            ]
        }
    return common, context, schema


def expand(stage, request, reply):
    obj = protocol.parse(reply)
    actions = available(request)
    keys = ["first", "second"] if stage == "proposal" else ["first"]
    if not isinstance(obj, dict) or set(obj) != set(keys):
        raise ValueError("invalid choice structure")
    if not all(isinstance(obj[k], str) and obj[k] in actions for k in keys):
        raise ValueError("unknown choice")
    if len(set(obj.values())) != len(keys):
        raise ValueError("duplicate choice")
    chosen = [actions[obj[k]] for k in keys]
    if stage == "proposal":
        if chosen[0] == chosen[1]:
            raise ValueError("indistinguishable commands")
        answer = dict(options=chosen)
    elif stage == "selection":
        if chosen[0] not in request["proposed"]:
            raise ValueError("ineligible option")
        answer = dict(selected=request["proposed"].index(chosen[0]), reason=obj["first"])
    elif stage == "direct":
        answer = chosen[0]
    else:
        raise ValueError("unrecognized stage")
    return json.dumps(answer, ensure_ascii=False)
