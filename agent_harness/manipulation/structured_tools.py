"""Bounded high-level tool requests for small text models.

Inspecting a region is read-only. It never captures a future frame or consumes an
environment command. A deliberate observation step is represented by a normal
checked wait. Every physical proposal still goes through metric_policy.compile_tool.
"""

import json
import math

from . import action_review, compact, protocol, skill_backend


def _schema(fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


def _capability(data, name, binding):
    rid, action = binding
    if name in ("translate", "turn"):
        return name
    if (
        action["skill"] != "grasp" or rid is None or data.get("depth_available")
        or data.get("carried") or compact.hold_state(data) != "unconfirmed"
    ):
        return None
    r = next((v for v in data["regions"] if v["id"] == rid), None)
    if not r or r.get("label_conflict") or r.get("finger_obstacle") or r.get("depth_contact"):
        return None
    destination = data.get("matches", {}).get("destination", {})
    if destination.get("status") == "candidate" and destination.get("best_id") == rid:
        return None
    return "adjust_" + name


def parameters(data, name, binding):
    """Generate only the fields used by this action, with their actual scale."""
    def number(low, high):
        return {"type": "integer", "minimum": low, "maximum": high}

    if name == "turn":
        return {"dyaw": {"type": "integer", "enum": [*range(-30, -4), *range(5, 31)]}}
    if name == "translate":
        limit = 60 if (data.get("execution") or {}).get("contact_only") else 110
        return {n: number(-min(bound, limit), min(bound, limit))
                for n, bound in (("dx", 100), ("dy", 100), ("dz", 60))}
    rid, a = binding
    region = next(r for r in data["regions"] if r["id"] == rid)
    limit = min(65, math.floor(region["width_mm"] / 2))
    z = a["args"]["height"]
    return dict(dx=number(-limit, limit), dy=number(-limit, limit),
                dz=number(max(-12, 21 - z), min(18, 260 - z)), dyaw=number(-90, 90))


def inspect(data, rid):
    region = next(r for r in data["regions"] if r["id"] == rid)
    measured = region.get("measurement") or {}
    track = measured.get("track") or {}
    return {
        "region": rid,
        "object_track": region.get("track"),
        "source_tick": data.get("control_tick"),
        "estimated_xyz_mm": region["xyz_mm"],
        "contact_hypotheses_mm": [
            action_review.site(dict(skill="grasp", args=a))
            for a in region.get("grasp_hypotheses", [])[:3]
        ],
        "surface": {k: measured[k] for k in (
            "status", "reason", "xyz_mm", "shape", "spread_mm", "samples", "in_workspace",
            "finger_obstacle", "corridors_observed", "support"
        ) if k in measured},
        "track": {k: track[k] for k in ("samples", "tick", "velocity_um_per_tick") if k in track},
        "measured_contact": bool(region.get("depth_contact")),
        "label_conflict": bool(region.get("label_conflict")),
    }


def propose(model, request, anchors, info, *, retry):
    d = request["view"]["data"]
    names = [key for key in anchors if key not in ("turn", "translate")]
    configurable = {}
    measurements = {}
    if not retry:
        for key, binding in anchors.items():
            if option := _capability(d, key, binding):
                configurable[option] = key
        measurements = {"measure_" + str(r["id"]): r["id"] for r in d["regions"]}
        reader = getattr(model, "point_reader", None)
        if reader is not None and reader.current(request["view"]):
            measurements["measure_point"] = None
    allowed = [*names, *configurable]
    content = dict(info, tools=allowed, capabilities=action_review.evidence(d))
    if not retry and skill_backend.offered(model, request, anchors):
        spec = model.skill_backend.spec
        allowed.append("consult_skill")
        content["consult_skill"] = dict(name=spec.name, subgoals=spec.accepts_subgoal,
                                        skills=spec.skills, proposal_only=True)
    if measurements:
        content["read_only"] = list(measurements)
        if "measure_point" in measurements:
            content["unlabeled_uv_rgb_xyz"] = [[*p["uv"], *p["rgb"], *p["xyz_mm"]] for p in d.get("landmarks", [])]
    prompt = (
        "Choose one tool by name. A fixed tool requires no parameters. pick lifts, pinch keeps "
        "contact in place, place releases, press pushes down. measure reads this frame only. "
        "Choose adjust_* to propose your own local contact, translate or turn to change viewpoint. "
        "When evidence is insufficient, inspect with wait rather than repeating a failed path. "
        "Consider the intended effect and remaining budget. Use only tools listed now."
    )
    if content["capabilities"]["parts"]:
        prompt += (
            " Use a listed pinch at its checked closing pose below the measured top. "
            "A listed press pushes down on the top. Never lift a constrained part. "
            "Relative height above support is not a robot z coordinate."
        )
    if d.get("target_continuity", {}).get("block_new_contact"):
        prompt += " Reacquire the original subject from another view. A new image index does not identify it."
    if d.get("load_evidence", {}).get("status") == "conflict":
        prompt += " The aperture and visual cues conflict. Inspect the load without releasing or squeezing."
    if "measure_point" in measurements:
        prompt += " measure_point checks any front-view UV from 0 to 999, even outside the listed regions."
    if content["capabilities"]["outside_workspace"] or content["capabilities"]["unassigned_motion"]:
        prompt += (
            " Outside-workspace patches and unassigned motion are not object identities. "
            "Recheck the region or change viewpoint if estimates disagree."
        )
    if retry:
        prompt = "The last request was rejected before execution. Pick one fixed listed tool by name."
    for read in range(2):
        permitted = allowed if read else allowed + list(measurements)
        raw = model.call("proposal", prompt, content, _schema({"tool": dict(type="string", enum=permitted)}))
        obj = protocol.parse(raw)
        if not isinstance(obj, dict):
            raise ValueError("invalid tool request")
        if set(obj) != {"tool"}:
            # Existing transports may still encode explicit offsets. The same
            # strict compiler handles them, including the fixed-retry rule.
            if set(obj) == {"tool", "dx", "dy", "dz", "dyaw"}:
                return raw
            raise ValueError("unexpected tool arguments")
        key = obj["tool"]
        if not isinstance(key, str) or key not in permitted:
            raise ValueError("tool not offered")
        if key == "consult_skill":
            return json.dumps(skill_backend.consult(model, request, anchors))
        if key not in measurements:
            break
        if key == "measure_point":
            fields = {k: dict(type="integer", minimum=0, maximum=999) for k in ("u", "v")}
            query = protocol.parse(model.call(
                "parameters", "Choose one front image pixel, u right, v down, each from 0 to 999.",
                dict(instruction=d["instruction"], points=content["unlabeled_uv_rgb_xyz"]), _schema(fields)
            ))
            if not isinstance(query, dict) or set(query) != set(fields):
                raise ValueError("expected a single point query")
            content["measurement"] = reader.read(request["view"], **query)
        else:
            content["measurement"] = inspect(d, measurements[key])
        content.pop("read_only", None)
        model.log("region_measurement", frame=request["view"]["seq"], measurement=content["measurement"])
        prompt = "Review the measurement. It is not grasp clearance. Select one listed tool now."
    name = configurable.get(key, key)
    offsets = dict(dx=0, dy=0, dz=0, dyaw=0)
    if key in configurable:
        fields = parameters(d, name, anchors[name])
        detail = dict(tool=key, instruction=d["instruction"], hand_mm=d["xyz_mm"],
                      frame=request["view"]["seq"], remaining=d["remaining"],
                      anchor=info.get("anchors", {}).get(name), last=info.get("execution"),
                      avoid=info.get("failed_sites", []))
        if "measurement" in content:
            detail.update(measurement=content["measurement"])
        parameter_prompt = (
            "Use integer work-frame offsets in mm and wrist yaw in degrees. Positive z is up. "
            "Adjust the listed contact only within its footprint. A translation must move at least "
            "4 mm and respect the given vector limit."
        )
        if name == "translate":
            detail["max_translation_mm"] = 60 if (d.get("execution") or {}).get("contact_only") else 110
        raw = model.call("parameters", parameter_prompt, detail, _schema(fields))
        args = protocol.parse(raw)
        if not isinstance(args, dict) or set(args) != set(fields):
            raise ValueError("wrong fields for tool")
        for k, v in args.items():
            f = fields[k]
            if type(v) is not int or not (
                v in f["enum"] if "enum" in f else f["minimum"] <= v <= f["maximum"]
            ):
                raise ValueError("parameter outside bounds")
        offsets.update(args)
    return json.dumps(dict(tool=name, **offsets))


def diversify(request, options, ids, ordered, region_of):
    """Reserve an inspection slot; prefer different effects or a new physical site."""
    first = options[0]
    rows = list(zip(options, ids, strict=True))
    for name, candidate in ordered:
        if not any(candidate == a for a, _ in rows):
            rows.append((candidate, region_of(name)))
    pool = [(a, r) for a, r in rows[1:] if not action_review.exhausted(request, a)]
    wait = next(((a, r) for a, r in pool if a["skill"] == "wait"), None)
    result = [(first, ids[0])]
    if first["skill"] != "wait" and wait:
        physical = [pair for pair in pool if pair[0]["skill"] != "wait"]
        pool = physical or [pair for pair in pool if pair != wait]
    else:
        wait = None
    sites = action_review.verified_sites(request)
    contact_intent = request["view"]["data"].get("language", {}).get("intent")

    def rank(pair):
        a, _ = pair
        same = first["skill"] == a["skill"] == "grasp"
        duplicate_site = same and (
            action_review.site(first) == action_review.site(a)
            and first["args"].get("lift", 1) == a["args"].get("lift", 1)
        )
        return (
            contact_intent == "press" and first["skill"] != "press" and a["skill"] != "press",
            bool(action_review.repeats(sites, a)),
            duplicate_site,
        )

    result.extend(sorted(pool, key=rank)[:2 - int(wait is not None)])
    if wait:
        result.append(wait)
    if len(result) < 2:
        raise ValueError("no independent safe alternative")
    return [a for a, _ in result], [r for _, r in result]
