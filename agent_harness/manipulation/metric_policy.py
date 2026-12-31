"""Observation-bound tool proposals for the live language model.

The model may describe a new contact or camera displacement in millimetres.
The normal motion interface, load checks and counterfactual replay stay in charge.
"""

import json
import math
from dataclasses import dataclass

from . import (
    action_review,
    compact,
    contact_proposal,
    feedback,
    grounding,
    protocol,
    rig,
    structured_tools,
)


def _xyz(args):
    return rig.locate_mm(args["u"], args["v"], args["height"])


def _site(action):
    return _xyz(action["args"]) if action["skill"] in {"grasp", "release", "press"} else None


def _match(data, role):
    match = data.get("matches", {}).get(role, {})
    return match.get("best_id") if match.get("status") == "candidate" else None


def _id(key):
    suffix = key.rsplit("_", 1)[-1]
    return int(suffix) if suffix.isdigit() else None


def _retry_distance(data, action):
    m = data.get("execution") or {}
    target = m.get("target_mm")
    if (
        action["skill"] == "grasp"
        and m.get("stage") in {"descend", "close", "lift"}
        and m.get("skill") == "grasp"
        and m["status"] != "reached"
        and target
    ):
        return round(math.dist(target[:2], _site(action)[:2]))
    return None


def _cross_reach(data, action):
    """Compare horizontal reach from the two mounts without claiming full IK."""
    layout = data.get("arm_layout")
    if not layout or action["skill"] not in {"grasp", "release", "press"}:
        return 0
    bases = layout["bases_mm"]
    pos = _site(action)[:2]
    active = math.dist(bases[layout["active"]][:2], pos)
    nearest = min(math.dist(b[:2], pos) for b in bases.values())
    return round(active - nearest)


def _rank(data, key, action):
    skill = action["skill"]
    if key in {"enter_workspace", "observe"}:
        return 150
    region = next((r for r in data["regions"] if r["id"] == _id(key)), None)
    held = compact.hold_state(data) != "unconfirmed"
    if skill == "release":
        return (90 if held else -20) + 40 * (_id(key) == _match(data, "destination"))
    if skill == "grasp":
        if not region:
            return 20
        score = 40
        if region["id"] == _match(data, "subject"):
            score += 35
        if region.get("depth_contact") == action["args"]:
            score += 44
        score -= 24 * (region["id"] == _match(data, "destination"))
        distance = _retry_distance(data, action)
        score -= 32 * (distance is not None and distance <= 10)
        score -= 25 * (feedback.finger_margin(action["args"]) < 0)
        # Without a resolved subject the old order systematically chose one
        # image edge. Break that tie using the actual active arm's workspace.
        # Keep every legal contact available, especially a grounded target.
        score -= min(28, _cross_reach(data, action) // 8)
        return score
    return {"move": 6, "wait": 3, "open": 1}.get(skill, 0)


def _description(action, region):
    point = _site(action)
    info = {"skill": action["skill"]}
    if point is None:
        info.update(action["args"])
    else:
        info.update(region=region, xyz_mm=point)
        if action["skill"] == "grasp":
            info["auto_lift"] = action["args"].get("lift") != 0
        for field in ("yaw", "clearance"):
            if field in action["args"]:
                info[field] = action["args"][field]
    return info


@dataclass
class Plan:
    view: dict
    options: list
    ids: list
    origin: str
    seal: str | None = None
    explicit_inspect: bool = False


def _schema(names):
    fields = {
        "tool": {"type": "string", "enum": names},
        "dx": {"type": "integer", "minimum": -100, "maximum": 100},
        "dy": {"type": "integer", "minimum": -100, "maximum": 100},
        "dz": {"type": "integer", "minimum": -60, "maximum": 60},
        "dyaw": {"type": "integer", "minimum": -90, "maximum": 90},
    }
    return {
        "type": "object",
        "required": list(fields),
        "properties": fields,
        "additionalProperties": False,
    }


def _press(request, rid, base):
    """Offer the top of a unique observed patch, never a lateral push or a rim."""
    from .recovery import _region

    d = request["view"]["data"]
    if (
        d.get("sim_press") is not True or d.get("language", {}).get("intent") != "press"
        or d["opening_mm"] < 70 or d.get("carried")
        or (d.get("execution") or {}).get("contact_only")
        or compact.hold_state(d) != "unconfirmed"
        or (d.get("identity") or {}).get("status") == "supported"
        or _match(d, "subject") not in (None, rid)
    ):
        return None
    r, count = _region(d, base["args"])
    if (
        count != 1 or not r or r["id"] != rid or r.get("label_conflict")
        or r.get("finger_obstacle") or r["width_mm"] < 14
        or r.get("split") or r.get("kind") == "elongated"
    ):
        return None
    # A broad silhouette can have only edge pinches. A vertical press uses
    # the center of the observed surface, not one of the opposing rim sites.
    args = dict(u=r["u"], v=r["v"], height=max(26, r["z_hint_mm"]), yaw=base["args"]["yaw"])
    if d.get("depth_available"):
        if base["args"] != r.get("depth_contact") or not 26 <= r.get("depth_top_mm", 0) <= 190:
            return None
        from .vision import project

        x, y, _ = _xyz(base["args"])
        z = r["depth_top_mm"]
        u, v = project((x / 1000, y / 1000, z / 1000), 999)
        if not 0 <= u <= 999 or not 0 <= v <= 999:
            return None
        args.update(u=u, v=v, height=z)
    elif _match(d, "subject") != rid:
        return None
    elif r.get("stereo_confidence", 0) >= 45:
        args["height"] = r["stereo_top_mm"]
    if not 26 <= args["height"] <= 190:
        return None
    nearest, overlap = _region(d, args)
    if nearest is not r or overlap != 1:
        return None
    press = dict(skill="press", args=args)
    if (
        feedback.outside(d, press) or feedback.lower_bound(d, press) > d["remaining"]
        or compact.suppress(press, d, request["memory"]["failures"])
    ):
        return None
    return press


def _revise_approach(request, anchors):
    """Propose a new wrist angle through the same checks as a model offset."""
    stops = request["memory"].get("approach_stops")
    if not stops or request["view"]["data"].get("depth_available"):
        return
    for name, (_, base) in list(anchors.items()):
        if not feedback.stale_approach(stops, base):
            continue
        for yaw in (30, -30, 60, -60):
            reply = json.dumps(dict(tool=name, dx=0, dy=0, dz=0, dyaw=yaw))
            try:
                region, action = compile_tool(request, anchors, reply)
            except ValueError:
                continue
            if not feedback.stale_approach(stops, action):
                anchors[name] = (region, action)
                break


def _anchors(request):
    d = request["view"]["data"]
    allowed = grounding.actions(request)
    ordered = sorted(allowed.items(), key=lambda pair: -_rank(d, *pair))
    sites = action_review.verified_sites(request)
    if sites:
        ordered.sort(key=lambda pair: bool(action_review.repeats(sites, pair[1])))
    # Change the representative of a silhouette only when the current frame
    # offers a checked alternative. Preserve ranking between distinct objects.
    if misses := feedback.recent_misses(request):
        slots = {}
        for i, (key, action) in enumerate(ordered):
            if (
                action["skill"] == "grasp" and _id(key) is not None
                and feedback.finger_margin(action["args"]) >= 0
            ):
                slots.setdefault(_id(key), []).append(i)
        for indices in slots.values():
            ranked = sorted(
                (ordered[i] for i in indices),
                key=lambda pair: feedback.similar_contact(misses, pair[1]),
            )
            for i, pair in zip(indices, ranked, strict=True):
                ordered[i] = pair
    anchors = {}
    for key, action in ordered:
        region = _id(key)
        if key.startswith("part_"):
            # A measured protrusion may be constrained. Never silently lift it.
            anchors[f"pinch_{region}"] = region, action
            continue
        if action["skill"] == "grasp":
            name = f"pick_{region}" if region is not None else "pick_previous"
        elif action["skill"] == "release":
            name = f"place_{region}"
        else:
            name = key
        anchors.setdefault(name, (region, action))
        if region is not None and action["skill"] == "grasp":
            pinch = {"skill": "grasp", "args": dict(action["args"], lift=0)}
            anchors.setdefault(f"pinch_{region}", (region, pinch))
            if press := _press(request, region, action):
                anchors.setdefault(f"press_{region}", (region, press))
    if (
        any(a["skill"] == "move" for a in allowed.values())
        and "enter_workspace" not in anchors and not feedback.displaced_subject(request)
        and not feedback.inspect_shortfall(request)
    ):
        anchors["translate"] = (None, {"skill": "move", "args": dict(x=0, y=0, z=0)})
        turn = {"skill": "turn", "args": {"dyaw": 0}}
        if (
            d.get("wrist_yaw") is not None
            and not feedback.outside(d, turn)
            and d["remaining"] >= 6
            and not 5 < d["opening_mm"] <= 12
            and (compact.hold_state(d) != "uncertain" or (d.get("execution") or {}).get("contact_only"))
        ):
            anchors["turn"] = (None, turn)
    _revise_approach(request, anchors)
    return anchors, ordered


def context(request, anchors):
    d = request["view"]["data"]
    old = d.get("execution") or {}
    info = {
        "instruction": d["instruction"],
        "frame": request["view"]["seq"],
        "hand_mm": d["xyz_mm"],
        "gap_mm": d["opening_mm"],
        "wrist_yaw": d.get("wrist_yaw"),
        "workspace_limits_mm": rig.LIMITS,
        "depth": bool(d.get("depth_available")),
        "load": compact.hold_state(d),
        "failed_sites": action_review.verified_sites(request),
        "remaining": d["remaining"],
        "subject_hint": _match(d, "subject"),
        "receiver_hint": _match(d, "destination"),
        "ranking": {
            k: [[e["id"], e["score_milli"]] for e in m["ranking"][:4]]
            for k, m in d.get("matches", {}).items()
            if m.get("ranking")
        },
        "regions_id_xyz_width_kind": [
            [r["id"], r["xyz_mm"], r["width_mm"], r["kind"]] for r in d["regions"]
        ],
        "anchors": {
            k: _description(a, region)
            for k, (region, a) in anchors.items()
            if a["skill"] in {"grasp", "release", "press"} or k == "enter_workspace"
        },
        "tools": list(anchors),
    }
    if d.get("spatial_evidence"):
        info["spatial"] = d["spatial_evidence"]
    if d.get("load_evidence"):
        info["load_evidence"] = d["load_evidence"]
    if d.get("target_continuity"):
        info["target_continuity"] = d["target_continuity"]
    if d.get("arm_layout"):
        info["arm_layout"] = d["arm_layout"]
        for name, entry in info["anchors"].items():
            entry["extra_reach_mm"] = _cross_reach(d, anchors[name][1])
    if intent := d.get("language", {}).get("intent"):
        info["contact_intent"] = intent
    if d.get("attempted_subjects"):
        info["transfers_attempted_unverified"] = d["attempted_subjects"]
        info["current_visual_query"] = d["language"]
    if hidden := feedback.lost_grasp_view(request):
        info["grasp_view_lost"] = hidden
    elif (missed := feedback.stalled_transit(request)) is not None:
        info["stalled_hover_xy_mm"] = missed
    if stops := request["memory"].get("vertical_stops"):
        info["vertical_stops"] = stops
    if stops := request["memory"].get("approach_stops"):
        info["recent_approaches"] = stops
    if blind := request["memory"].get("lost_camera_directions_mm"):
        info["avoid_directions_that_hid_fingers_mm"] = blind
    if misses := feedback.recent_misses(request):
        info["recent_contacts_without_load"] = misses
        for name, entry in info["anchors"].items():
            if feedback.similar_contact(misses, anchors[name][1]):
                entry["repeats_contact"] = True
    if hint := grounding.recovery_hint(request):
        info["recovery"] = hint
    if old:
        info["execution"] = {
            k: old[k]
            for k in (
                "skill",
                "stage",
                "status",
                "target_mm",
                "error_mm",
                "label_conflict",
                "finger_obstacle",
                "contact_only",
                "contact_lost",
            )
            if k in old
        }
        info["failure_memory"] = [f["suspect"] for f in request["memory"]["failures"][-3:]]
        info["next_check"] = action_review.priority(old)
        if trace := old.get("motion_evidence"):
            info["execution"]["evidence"] = {
                k: trace[k] for k in ("fault", "next_check", "position_trend", "rotation_trend",
                                      "load", "co_motion", "xy_error_mm", "z_error_mm") if k in trace
            }
            info["next_check"] = trace.get("next_check", info["next_check"])
    return info


def compile_tool(request, anchors, reply, *, fixed=False):
    from .target_guard import action_veto

    fields = _schema(list(anchors))["properties"]
    obj = protocol.parse(reply)
    if not isinstance(obj, dict) or set(obj) != set(fields) or not isinstance(obj["tool"], str):
        raise ValueError("invalid tool arguments")
    for name in ("dx", "dy", "dz", "dyaw"):
        value = obj[name]
        if (
            type(value) is not int
            or not fields[name]["minimum"] <= value <= fields[name]["maximum"]
        ):
            raise ValueError("offset out of range")
    name = obj["tool"]
    if name not in anchors:
        raise ValueError("unknown anchor")
    region, base = anchors[name]
    if action_veto(request["view"]["data"], base["skill"]):
        raise ValueError("fresh target or load evidence required")
    dx, dy, dz, turn = (obj[k] for k in ("dx", "dy", "dz", "dyaw"))
    if fixed and (name in {"translate", "turn"} or any((dx, dy, dz, turn))):
        raise ValueError("revision requires an unmodified anchor")
    if not any((dx, dy, dz, turn)) and name not in {"translate", "turn"}:
        if action_review.exhausted(request, base):
            raise ValueError("repeated failed contact without new evidence")
        if compact.redundant_jaw(request, base):
            raise ValueError("redundant jaw command")
        if feedback.repeats_stall(request, base):
            raise ValueError("same stalled approach")
        if feedback.repeats_descent(request, base):
            raise ValueError("repeated vertical stop")
        if compact.repeats_direction(request, base):
            raise ValueError("same stalled direction")
        return region, base
    d = request["view"]["data"]
    if name == "turn":
        if dx or dy or dz or not 5 <= abs(turn) <= 30:
            raise ValueError("turn needs zero translation and 5 to 30 degrees in either direction")
        action = {"skill": "turn", "args": {"dyaw": turn}}
    elif name == "translate":
        limit = 60 if (d.get("execution") or {}).get("contact_only") else 110
        if turn or not 4 <= math.hypot(dx, dy, dz) <= limit:
            raise ValueError(f"translation needs 4 to {limit} mm and zero yaw")
        if dz < 0 and d["xyz_mm"][2] + dz < 35:
            raise ValueError("insufficient clearance for free translation")
        action = {"skill": "move", "args": dict(x=dx, y=dy, z=dz)}
        if any(
            math.dist(
                [v + w for v, w in zip(d["xyz_mm"], (dx, dy, dz), strict=True)],
                h["before"]["xyz_mm"],
            )
            < 8
            for h in request["history"][-2:]
        ):
            raise ValueError("visited endpoint")
    elif base["skill"] == "grasp" and region is not None and not d.get("depth_available"):
        from .recovery import _region
        from .vision import project

        r = next(r for r in d["regions"] if r["id"] == region)
        if (
            r.get("label_conflict")
            or r.get("finger_obstacle")
            or r.get("depth_contact")
            or region == _match(d, "destination")
            or compact.hold_state(d) != "unconfirmed"
            or d.get("carried")
            or math.hypot(dx, dy) > min(65, r["width_mm"] / 2)
            or not -12 <= dz <= 18
        ):
            raise ValueError("unsafe offset or unmatched role")
        x, y, z = _site(base)
        z += dz
        if not 21 <= z <= 260:
            raise ValueError("pinch height")
        u, v = project(((x + dx) / 1000, (y + dy) / 1000, z / 1000), 999)
        args = dict(u=u, v=v, height=z, yaw=(base["args"]["yaw"] + turn + 90) % 180 - 90)
        if base["args"].get("lift") == 0:
            args["lift"] = 0
        action = {"skill": "grasp", "args": args}
        nearest, count = _region(d, args)
        if nearest is not r or count != 1 or feedback.finger_margin(args) < 0:
            raise ValueError("ambiguous contact or finger clearance")
        distance = _retry_distance(d, action)
        if distance is not None and distance <= rig.XY_TOL_MM:
            raise ValueError("same blocked contact")
        if r.get("grasp_mode") and contact_proposal.rim(r):
            center = rig.locate_mm(r["u"], r["v"], z)
            radius = math.dist(center[:2], _site(action)[:2])
            if not 0.28 <= radius / r["width_mm"] <= 0.55:
                raise ValueError("outside observed rim")
    else:
        raise ValueError("this tool requires zero offsets")
    action = protocol.interpret(json.dumps(action))
    if action_review.exhausted(request, action):
        raise ValueError("repeated failed contact without new evidence")
    if feedback.outside(d, action) or feedback.lower_bound(d, action) > d["remaining"]:
        raise ValueError("workspace or command budget")
    if feedback.repeats_stall(request, action):
        raise ValueError("same stalled approach")
    if feedback.repeats_descent(request, action):
        raise ValueError("repeated vertical stop")
    if compact.repeats_direction(request, action):
        raise ValueError("same stalled direction")
    if compact.suppress(action, d, request["memory"]["failures"]):
        raise ValueError("recently failed")
    return region, action


def _separate_motion(request, anchors, reply):
    """Offer the named component of an accidentally combined motion for review.

    The full request has already failed. Neither component can be dispatched
    here, and the comparison must see the actual geometry of the new option.
    """
    if not isinstance(reply, dict) or reply.get("tool") not in ("turn", "translate"):
        return None
    fields = _schema(list(anchors))["properties"]
    if set(reply) != set(fields):
        return None
    for key in ("dx", "dy", "dz", "dyaw"):
        value = reply[key]
        if type(value) is not int or not fields[key]["minimum"] <= value <= fields[key]["maximum"]:
            return None
    if not reply["dyaw"] or not any(reply[k] for k in ("dx", "dy", "dz")):
        return None
    clean = (
        dict(reply, dyaw=0)
        if reply["tool"] == "translate"
        else dict(reply, dx=0, dy=0, dz=0)
    )
    try:
        return compile_tool(request, anchors, json.dumps(clean))
    except ValueError:
        return None


def _shallower(request, rid, first):
    stop = request["memory"].get("approach_shortfall")
    d = request["view"]["data"]
    if (
        not stop or first["skill"] != "grasp" or rid is None or rid != _match(d, "subject")
        or d.get("depth_available") or d.get("carried") or d["opening_mm"] < 70
        or math.dist(_site(first)[:2], stop["target_mm"][:2]) > 12
    ):
        return None
    dz = stop["stop_z_mm"] - first["args"]["height"]
    if not 6 <= dz <= 18:
        return None
    reply = json.dumps(dict(tool="retry", dx=0, dy=0, dz=dz, dyaw=0))
    try:
        _, higher = compile_tool(request, {"retry": (rid, first)}, reply)
    except ValueError:
        return None
    return higher


def propose(model, request):
    snapshot = action_review.signature(request["view"], [], [])
    anchors, ordered = _anchors(request)
    structured = getattr(model, "structured_tools", False)
    prompt = (
        "Use the current robot tools. Choose an anchor and integer offsets in work-frame mm, "
        "dyaw in degrees. Default offsets are zero. translate needs a nonzero vector "
        "of 4-110 mm with zero yaw. Positive z is up. "
        "For an RGB pick or pinch, alter the grasp point if needed. Other tools need zeros. "
        "Use pick to lift a loose object, then place at the receiver. "
        "Use pinch to close on an attached part without lifting, then pull or rotate it. "
        "Do not retry a blocked pose. A visual hint can be wrong."
    )
    info = context(request, anchors)
    if shortfall := request["memory"].get("approach_shortfall"):
        info["two_similar_descent_stops"] = shortfall
        prompt += " Two descents stopped short. Consider less depth or a different approach."
    presses = [pair for pair in anchors.values() if pair[1]["skill"] == "press"]
    if presses:
        prompt += (
            " To press down on a top surface, use press with zero offsets. "
            "The empty hand closes at clearance, descends and withdraws. "
            "A pinch would squeeze the sides instead."
        )
    if "avoid_directions_that_hid_fingers_mm" in info:
        prompt += " Fingers went out of view. Choose a different direction or inspect from here."
    if "grasp_view_lost" in info:
        prompt += " The camera lost a finger before contact. Try another checked angle or inspect first."
    if "arm_layout" in info:
        prompt += " Only the active arm can move. With ambiguous objects prefer smaller extra_reach_mm."
    contact_only = (request["view"]["data"].get("execution") or {}).get("contact_only")
    if contact_only:
        prompt = (
            "In-place contact. Choose a short translate of 4-60 mm with zero dyaw, "
            "wait to inspect, or open to let go when done. Positive z is up. "
            "Use integer dx,dy,dz in work-frame mm. Default offsets are zero."
        )
    if "recent_approaches" in info:
        prompt += (
            " Recent approaches give XY, yaw and measured error (actual minus target) in mm."
            " On lost_view change wrist angle. On repeated missed_hover change the approach path."
        )
    if "stalled_hover_xy_mm" in info:
        prompt += (
            " The arm stalled before descent. Change approach position, for example by a "
            "short lateral translation. Rotating the grasp alone repeats the blocked path."
        )
    if "turn" in anchors:
        prompt += " turn rotates in place by signed dyaw of 5 to 30 degrees. Set dx,dy,dz to zero."
    if request["view"]["data"].get("depth_available"):
        prompt += " Depth-tracked picks require zero offsets."
    if "recent_contacts_without_load" in info:
        prompt += (
            " Avoid repeats_contact. Change the grasp site or jaw angle on the intended object,"
            " or inspect again. Switching between pick and pinch alone repeats contact."
        )
    schema = _schema(list(anchors))
    separate = None
    for attempt in range(2):
        raw = ""
        try:
            if structured:
                raw = structured_tools.propose(model, request, anchors, info, retry=bool(attempt))
            else:
                raw = model.call("proposal", prompt, info, schema)
            rid, first = compile_tool(request, anchors, raw, fixed=bool(attempt))
            break
        except ValueError as exc:
            model.log("tool_rejected", reason=str(exc)[:70])
            if attempt:
                return None
            schema = retry_schema(anchors)
            names = schema["properties"]["tool"]["enum"]
            info = dict(
                info, revise=str(exc)[:70], tools=names,
                moves_mm={
                    k: anchors[k][1]["args"] for k in names if anchors[k][1]["skill"] == "move"
                },
            )
            try:
                rejected = protocol.parse(raw)
            except ValueError:
                rejected = None
            if isinstance(rejected, dict) and rejected.get("tool") in list(anchors):
                info["rejected_tool"] = rejected["tool"]
                separate = _separate_motion(request, anchors, rejected)
            prompt = (
                "The proposed arguments were rejected. Choose one current tool as listed."
                " All four offsets must be zero, including for a listed move."
                " Avoid repeating a failed contact. Inspect when uncertain."
            )
    options, ids = [first], [rid]
    if (
        not presses and not contact_only and any(first == base for _, base in anchors.values())
        and (higher := _shallower(request, rid, first))
    ):
        options.append(higher)
        ids.append(rid)
    if presses and first["skill"] != "press":
        press_id, alternative = presses[0]
        options.append(alternative)
        ids.append(press_id)
    if presses and first["skill"] != "wait":
        # Compare contact with a fresh observation, not just two slightly
        # different gripper angles on a surface wider than the open hand.
        if dwell := next((a for _, a in ordered if a["skill"] == "wait"), None):
            options.append(dwell)
            ids.append(None)
    origin = "anchor" if any(a == first for _, a in ordered) else "metric"
    d = request["view"]["data"]
    # Keep the autonomous contact mechanism available even with no pick slot.
    region = None if contact_only or feedback.inspect_shortfall(request) else contact_proposal.opportunity(request)
    if (region and origin == "anchor" and model.refine_enabled and len(options) < 3
            and not (structured and first["skill"] == "wait")):
        raw = model.call("contact", *contact_proposal.describe(request, region))
        try:
            extra = contact_proposal.resolve(request, raw, dict(ordered))
            if action_review.exhausted(request, extra):
                raise ValueError("repeated failed contact without new evidence")
        except ValueError as exc:
            model.log("contact_proposal", accepted=False, reason=str(exc)[:70])
        else:
            options.append(extra)
            ids.append(region["id"])
            model.log("contact_proposal", accepted=True, region=region["id"])
    # Several wrist angles on one silhouette can fill the shortlist. Keep
    # both model proposals and expose an independent, already checked probe.
    if "recovery" in info and first["skill"] != "move" and len(options) < 3:
        choices = dict(ordered)
        if probe := grounding.recovery_option(request, choices):
            options.append(choices[probe])
            ids.append(None)
    # A continuous proposal can shift a revised anchor back into a recent
    # miss. Keep the checked revision in the comparison if a slot remains.
    misses = info.get("recent_contacts_without_load")
    if rid is not None and len(options) < 3 and feedback.similar_contact(misses, first):
        mode = "pinch" if first["args"].get("lift") == 0 else "pick"
        alternative = anchors[f"{mode}_{rid}"][1]
        if (
            alternative not in options and not feedback.similar_contact(misses, alternative)
            and feedback.finger_margin(alternative["args"]) >= 0
        ):
            options.append(alternative)
            ids.append(rid)
    # An independent language judgment may disagree with the metric proposal.
    # Compare the two end states at the same checked site, without replacing
    # a model-proposed offset or changing a depth measurement.
    if info.get("contact_intent") in {"pull", "push", "rotate"} and len(options) < 3:
        for key, candidate in ordered:
            if candidate["skill"] != "grasp" or _id(key) is None:
                continue
            pinch = anchors[f"pinch_{_id(key)}"][1]
            if not any(a["args"].get("lift") == 0 for a in options):
                options.append(pinch)
                ids.append(_id(key))
            break
    if separate is not None and len(options) < 3:
        separate_id, motion = separate
        if motion not in options:
            options.append(motion)
            ids.append(separate_id)
            model.log("motion_component", skill=motion["skill"], index=len(options) - 1)
    for key, action in ordered:
        if len(options) >= 3:
            break
        if action in options:
            continue
        if len(options) == 2 and action["skill"] == first["skill"] and _id(key) == rid:
            continue
        options.append(action)
        ids.append(_id(key))
    if structured:
        options, ids = structured_tools.diversify(request, options, ids, ordered, _id)
    if action_review.signature(request["view"], [], []) != snapshot:
        raise ValueError("sensor frame changed while proposing")
    # Rank only at comparison time, without disclosing the proposal source.
    model.log(
        "tool_proposal",
        origin=origin,
        option_count=len(options),
        subject=_match(d, "subject"),
        anchor=rid,
    )
    return Plan(request["view"], options, ids, origin,
                action_review.signature(request["view"], options, ids),
                structured and first["skill"] == "wait")


def retry_schema(anchors, raw=None, data=None):
    """Retry within the checked menu. A zero-vector translate is never valid."""
    names = [key for key in anchors if key not in {"translate", "turn"}]
    schema = _schema(names)
    for key in ("dx", "dy", "dz", "dyaw"):
        schema["properties"][key] = {"type": "integer", "enum": [0]}
    return schema


def choice_index(answer, indices):
    """Decode against the actual presentation order, never the insertion order."""
    if (
        len(indices) not in (2, 3)
        or sorted(indices) != list(range(len(indices)))
        or not isinstance(answer, dict) or set(answer) != {"choice"}
        or answer["choice"] not in list("ABC"[:len(indices)])
    ):
        raise ValueError("invalid physical comparison")
    return indices["ABC".index(answer["choice"])]


def select(model, request, plan):
    if plan.view is not request["view"] or plan.options != request["proposed"]:
        raise ValueError("stale or substituted physical choice")
    if plan.seal and plan.seal != action_review.signature(plan.view, plan.options, plan.ids):
        raise ValueError("stale sensor frame or mutated proposal")
    structured = getattr(model, "structured_tools", False)
    d = request["view"]["data"]
    branches = (request.get("comparison") or {}).get("branches")
    misses = feedback.recent_misses(request)
    items = []
    for i, (a, rid) in enumerate(zip(plan.options, plan.ids, strict=True)):
        item = _description(a, rid)
        if structured:
            item["verify"] = action_review.effect(a).check
        if d.get("arm_layout") and a["skill"] in {"grasp", "release", "press"}:
            item["extra_reach_mm"] = _cross_reach(d, a)
        if branches:
            b = branches[i]
            if b["action"] != a:
                raise ValueError("counterfactual mismatch")
            item.update(fit=b["score"], steps=b["duration_steps"])
        if a["skill"] == "grasp":
            item["matches_subject"] = rid is not None and rid == _match(d, "subject")
            item["previous_failure_distance_mm"] = _retry_distance(d, a)
            if misses:
                item["repeats_contact"] = feedback.similar_contact(misses, a)
            if matched := action_review.repeats(action_review.verified_sites(request), a):
                item["repeats_contact"] = True
                item["failed_similar"] = len(matched)
            pose = {k: v for k, v in a["args"].items() if k != "lift"}
            item["depth_measured"] = any(pose == r.get("depth_contact") for r in d["regions"])
            if any(pose == r.get("raised_geometry", {}).get("depth_contact") for r in d["regions"]):
                item.update(depth_measured=True, constrained_part=True)
            if any(pose == (r.get("measurement") or {}).get("alternative") for r in d["regions"]):
                item["measured_alternative"] = True
        if a["skill"] == "press":
            item["matches_subject"] = rid is not None and rid == _match(d, "subject")
            item["contact_axis"] = "down_then_retract"
        if a["skill"] == "release":
            item["matches_receiver"] = rid is not None and rid == _match(d, "destination")
        items.append(item)

    def order(i):
        item = items[i]
        distance = item.get("previous_failure_distance_mm")
        repeated = item.get("repeats_contact", distance is not None and distance <= 10)
        negative = item.get("fit", 0) < 0
        return (
            (negative, repeated) if misses else (repeated, negative),
            d.get("language", {}).get("intent") == "press" and item["skill"] != "press",
            not item.get("depth_measured"),
            not item.get("matches_receiver"),
            not item.get("matches_subject"),
            item.get("extra_reach_mm", 0) // 40,
            item.get("auto_lift") is True
            and d.get("language", {}).get("intent") in {"pull", "push", "rotate"},
            -item.get("fit", 0),
        )

    indices = sorted(range(len(items)), key=order)
    labels = "ABC"[: len(items)]
    payload = dict(
        goal=d["instruction"],
        contact_intent=d.get("language", {}).get("intent", "unknown"),
        contact_only=bool((d.get("execution") or {}).get("contact_only")),
        load=compact.hold_state(d),
        gap_mm=d["opening_mm"],
        previous=feedback.explain(request),
        choices={k: items[i] for k, i in zip(labels, indices, strict=True)},
    )
    if d.get("spatial_evidence"):
        payload["spatial"] = d["spatial_evidence"]
    if hint := grounding.recovery_hint(request):
        payload["recovery"] = hint
    if d.get("attempted_subjects"):
        payload["transfers_attempted_unverified"] = d["attempted_subjects"]
        payload["current_visual_query"] = d["language"]
    schema = dict(
        type="object",
        additionalProperties=False,
        required=["choice"],
        properties={"choice": {"type": "string", "enum": list(labels)}},
    )
    question = (
        "Independently choose the most plausible useful motion. Negative fit warns "
        "of infeasibility. Avoid repeating a failed site. Inspect when identity is unclear. "
        "For attached parts choose auto_lift=false and manipulate in place. "
        "Transport a loose load to the receiver. Output the letter only in JSON."
    )
    if any(a["skill"] == "press" for a in items):
        effects = {
            "press": "push downward on the visible center and retract",
            "grasp": "squeeze from opposite sides",
            "wait": "inspect without touching",
        }
        for item in items:
            item["effect"] = effects.get(item["skill"], "reposition")
        question = (
            "Choose the effect needed by the instruction. A press pushes down on the surface. "
            "Grasp closes from the sides and cannot push the center down. "
            "If no safe contact matches the goal, inspect or reposition. "
            "Prefer a matching subject and nonnegative fit. Output the letter only in JSON."
        )
    inspect = next((i for i, a in enumerate(plan.options) if a["skill"] == "wait"), None)
    if structured and inspect is not None:
        payload["decline_all"] = "inspect"
        schema["properties"]["choice"]["enum"].append("inspect")
        question += " If none is justified, choose inspect for a fresh observation without contact."
    if plan.explicit_inspect and inspect is not None:
        # Honor a request for fresh evidence. There is no need for a second
        # language call to confirm a non-contact, budgeted observation.
        answer = {"choice": "inspect"}
    else:
        answer = protocol.parse(model.call("selection", question, payload, schema))
    if structured and inspect is not None and answer == {"choice": "inspect"}:
        answer = {"choice": labels[indices.index(inspect)]}
        model.log("observation_requested", frame=request["view"]["seq"])
    if plan.seal and plan.seal != action_review.signature(plan.view, plan.options, plan.ids):
        raise ValueError("proposal changed during comparison")
    index = choice_index(answer, indices)
    model.log(
        "tool_selection",
        selected=index,
        presentation=indices,
        comparisons=items,
        novel=plan.options[index] not in grounding.actions(request).values(),
    )
    return index
