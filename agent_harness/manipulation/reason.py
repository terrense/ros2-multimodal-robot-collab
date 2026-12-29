"""Pure guest/broker agreement on the sensor-only decision protocol."""

import json

from . import protocol, recovery


def encode(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def public(history, frame, rua, *, variant="rua"):
    past = []
    for h in history[-2:]:
        d = h["frame"]["data"]
        past.append(
            dict(action=h["action"], before={k: d[k] for k in ("xyz_mm", "opening_mm", "carried")})
        )
    result = dict(view=frame, history=past)
    if rua:
        result["memory"] = recovery.prepare(history, frame, variant)
        # Retain only public evidence for the particular region addressed.
        # A new number at the same image location cannot inherit this rank.
        if history and history[-1]["action"]["skill"] == "grasp":
            prev = history[-1]["frame"]["data"]
            match = prev.get("matches", {}).get("subject", {})
            if match.get("status") == "candidate":
                for region in prev["regions"]:
                    if (
                        region.get("id") == match.get("best_id")
                        and history[-1]["action"]["args"] in region.get("grasp_hypotheses", [])
                    ):
                        past[-1]["prior_match"] = dict(
                            region=region["id"], margin_milli=match["margin_milli"]
                        )
                        break
        if history:
            previous = history[-1]["action"]["skill"]
            streak = 0
            for row in reversed(history):
                if row["action"]["skill"] != previous:
                    break
                streak += 1
            result["memory"]["last_skill"] = previous
            result["memory"]["consecutive"] = streak
    return result


def candidates(raw):
    d = protocol.parse(raw)
    if type(d) is not dict or set(d) != {"options"}:
        raise ValueError("options required")
    choices = d["options"]
    if not isinstance(choices, list) or not 2 <= len(choices) <= 3:
        raise ValueError("need 2 or 3 options")
    result = [protocol.interpret(encode(x)) for x in choices]
    if len(set(map(encode, result))) != len(result):
        raise ValueError("duplicate option")
    return result


def review(history, frame, choices):
    return recovery.compare(history, frame, choices)


def choose(raw, choices):
    d = protocol.parse(raw)
    if (
        type(d) is not dict
        or set(d) != {"selected", "reason"}
        or type(d["selected"]) is not int
        or type(d["reason"]) is not str
        or not 0 <= d["selected"] < len(choices)
    ):
        raise ValueError("invalid selection")
    return d["selected"]


def deliberate(payload, history, frame, transact, *, variant="rua"):
    proposal = transact("proposal", payload)
    options = candidates(proposal)
    if variant not in recovery.VARIANTS:
        raise ValueError("unknown variant")
    # No simulated trials or simulated credit in nocf. The same proposals
    # are presented for a fresh model selection in all three RUA runs.
    analysis = None if variant == "nocf" else recovery.compare(history, frame, options, variant)
    reply = transact(
        "selection",
        dict(**payload, proposed=protocol.parse(proposal)["options"], comparison=analysis),
    )
    return options[choose(reply, options)], options
