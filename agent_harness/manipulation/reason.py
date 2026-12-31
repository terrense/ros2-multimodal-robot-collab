"""Pure guest/broker agreement on the sensor-only decision protocol."""

import json
from math import dist

from . import feedback, protocol, recovery


def encode(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _observed_open_start(history, frame):
    """Certify two open samples at a stationary high start, before any interaction.

    The last-two-command summary alone cannot exclude an earlier pickup. Keep
    the raw silhouette signal and require an actual jaw receipt, then a dwell.
    """
    d = frame["data"]
    if (
        len(history) < 2 or not d.get("carried") or d.get("identity") is not None
        or d["opening_mm"] < 70 or feedback.bounded_entry(d) is None
        or history[-1]["action"]["skill"] != "wait"
    ):
        return False
    for h in history:
        prior = h["frame"]["data"]
        if (
            h["action"]["skill"] not in {"wait", "open"}
            or prior.get("identity") is not None
            or dist(prior["xyz_mm"], d["xyz_mm"]) > 5
        ):
            return False
    for index in reversed(range(len(history))):
        skill = history[index]["action"]["skill"]
        sample = d if index == len(history) - 1 else history[index + 1]["frame"]["data"]
        receipt = sample.get("execution") or {}
        if (
            receipt.get("skill") != skill or receipt.get("stage") != skill
            or receipt.get("status") != "reached" or receipt.get("steps", 0) <= 0
            or receipt.get("opening_mm") != sample["opening_mm"] or sample["opening_mm"] < 70
        ):
            return False
        if skill == "open":
            return True
    return False


def public(history, frame, rua, *, variant="rua"):
    past = []
    for h in history[-2:]:
        d = h["frame"]["data"]
        past.append(
            dict(action=h["action"], before={k: d[k] for k in ("xyz_mm", "opening_mm", "carried")})
        )
    result = dict(view=frame, history=past)
    if rua:
        from .action_review import recent_sites

        result["memory"] = recovery.prepare(history, frame, variant)
        if sites := recent_sites(history, frame):
            result["memory"]["failed_sites"] = sites
        if blind := feedback.occluded_directions(history, frame):
            result["memory"]["lost_camera_directions_mm"] = blind
        if missed := feedback.approach_stops(history, frame):
            result["memory"]["approach_stops"] = missed
        if shortfall := feedback.consistent_shortfall(history, frame):
            result["memory"]["approach_shortfall"] = shortfall
        if stops := feedback.repeated_descents(history, frame):
            result["memory"]["vertical_stops"] = stops
        if _observed_open_start(history, frame):
            result["memory"]["observed_open_start"] = True
        # Retain only public evidence for the particular region addressed.
        # A new number at the same image location cannot inherit this rank.
        if history and history[-1]["action"]["skill"] == "grasp":
            prev = history[-1]["frame"]["data"]
            match = prev.get("matches", {}).get("subject", {})
            if match.get("status") == "candidate":
                pose = {k: v for k, v in history[-1]["action"]["args"].items() if k != "lift"}
                for region in prev["regions"]:
                    if (
                        region.get("id") == match.get("best_id")
                        and pose in region.get("grasp_hypotheses", [])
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
