"""Resolve similar visible instances from copied spatial descriptions."""

import math
import re


def relation(instruction, subject):
    """Only bind a qualifier immediately following the copied pick phrase."""
    if not subject:
        return None
    head, found, tail = instruction.casefold().partition(subject.casefold())
    if not found or (head and head[-1].isalnum()):
        return None
    if re.match(
        r"\s+(?:from|at|in) (?:the )?(?:(?:work(?:space|top)|table|surface) )?"
        r"(?:cent(?:er|re)|middle)(?=\s+(?:and|then|onto|into|to|of the (?:workspace|table|surface)\b)|[.,]|$)",
        tail,
    ):
        return "central", []
    qualifier = re.match(r"\s+(between|beside|next to|near|closest to|on top of|on|inside)\s+(.+)", tail)
    if not qualifier:
        return None
    op, text = qualifier.groups()
    text = re.split(
        r"[,.;]|\s+(?:and\s+)?(?:place|put|move|set|drop|bring|transfer|onto|into)\b", text
    )[0]
    args = [re.sub(r"^(the|an?)\s+", "", term.strip()) for term in text.split(" and ")]
    if len(args) != (2 if op == "between" else 1) or not all(0 < len(x) <= 64 for x in args):
        return None
    return op, args


def _scores(result):
    return {row["id"]: row["score_milli"] for row in result["ranking"]}


def _candidate(result, key):
    return dict(result, best_id=key, status="candidate", spatial=True)


def _segments(regions):
    # Exclude merged outlines containing the centres of two other objects.
    # Collapse duplicate detections only inside this comparison.
    singles = []
    for r in sorted(regions, key=lambda x: x["width_px"] * x["height_px"]):
        w, h = r["width_px"], r["height_px"]
        inside = [o for o in singles if abs(o["u"] - r["u"]) < w * 0.64
                  and abs(o["v"] - r["v"]) < h * 0.64]
        if len(inside) >= 2 or any(math.dist(o["xyz_mm"][:2], r["xyz_mm"][:2]) < 18 for o in inside):
            continue
        singles.append(r)
    return singles


def resolve(engine, sensors, data):
    """Advisory comparison for repeated appearances and a distinct receiver."""
    words = data.get("language", {})
    relation_info = relation(data.get("instruction", ""), words.get("subject"))
    destination = words.get("destination")
    if not words.get("subject") or not destination or destination == words["subject"]:
        return
    matches = data["matches"]
    if not {"subject", "destination"} <= matches.keys() or not hasattr(engine, "lookalikes"):
        return
    regions = data["regions"]
    source = _scores(matches["subject"])
    goal = _scores(matches["destination"])
    if not source or max(source.values()) < 190:
        return
    exemplar = max(source, key=source.get)
    similar = engine.lookalikes(regions, exemplar)
    singles = _segments(regions)
    picks = [r for r in singles if r["id"] in similar and r.get("grasp_hypotheses")]
    others = [r for r in singles if r["id"] not in similar]
    central = relation_info and relation_info[0] == "central"
    if central:
        # A central qualifier refers to the work frame, independently of
        # destination visibility. Compare plausible current subjects even
        # if a different viewpoint weakened the appearance match.
        plausible = [
            (math.hypot(*r["xyz_mm"][:2]) + 2 * (source[exemplar] - source[r["id"]]), r)
            for r in singles
            if r.get("grasp_hypotheses")
            and source.get(r["id"], 0) >= max(190, source[exemplar] - 18)
            and r["id"] != matches["destination"].get("best_id")
            and source[r["id"]] >= goal.get(r["id"], 0)
        ]
        plausible.sort(key=lambda pair: pair[0])
        if len(plausible) >= 2 and plausible[1][0] - plausible[0][0] >= 20:
            winner = plausible[0][1]
            if math.hypot(*winner["xyz_mm"][:2]) <= winner["width_mm"]:
                matches["subject"] = _candidate(matches["subject"], winner["id"])
                data["relation"] = "central"
                others = [r for r in others if r is not winner]
    surfaces = [r for r in others if r.get("surface") and goal.get(r["id"], 0) >= 190]
    if not surfaces:
        return

    def contrast(r):
        i = r["id"]
        return goal[i] - source[i]

    surfaces.sort(key=contrast, reverse=True)
    receiver = surfaces[0]
    if contrast(receiver) < 6:
        return
    # A receiving surface may be unambiguous even when the language
    # contains no spatial qualifier or the pick itself cannot be resolved.
    if (
        matches["destination"]["status"] == "uncertain"
        and (len(surfaces) == 1 or contrast(receiver) - contrast(surfaces[1]) >= 6)
    ):
        matches["destination"] = _candidate(matches["destination"], receiver["id"])
    if not relation_info or central or len(picks) < 2:
        return
    op, anchors = relation_info
    if op == "between" and destination not in anchors:
        return
    if op in {"on", "inside", "on top of"} and destination in anchors:
        return
    reference = next((term for term in anchors if term != destination), None)
    if reference:
        cue = _scores(engine.rank(sensors, regions, reference))
        refs = [r for r in others if r is not receiver and cue.get(r["id"], 0) >= 190]
        if not refs:
            return
    else:
        cue, refs = goal, [receiver]
    # Require spatial support from a plausible landmark. A nearly tied
    # alternative with different visual evidence is a reason to abstain.
    scores = []
    for item in picks:
        x, y = item["xyz_mm"][:2]
        costs = []
        for ref in refs:
            a, b = ref["xyz_mm"][:2]
            if op in {"on", "inside", "on top of"}:
                distance = math.hypot(x - a, y - b)
                if distance > 0.5 * ref["width_mm"]:
                    continue
            elif op == "between":
                dx, dy = receiver["xyz_mm"][0] - a, receiver["xyz_mm"][1] - b
                length = math.hypot(dx, dy)
                if length < 40:
                    continue
                frac = ((x - a) * dx + (y - b) * dy) / length**2
                perpendicular = abs((x - a) * dy - (y - b) * dx) / length
                if not 0.12 < frac < 0.88 or perpendicular > 0.3 * length:
                    continue
                distance = perpendicular + abs(frac - 0.5) * length
            else:
                distance = math.hypot(x - a, y - b)
            # Score the *pair*. A different weak landmark beside each
            # instance would otherwise turn this into a pure proximity test.
            mismatch = max(cue.values()) - cue[ref["id"]] + source[exemplar] - source[item["id"]]
            costs.append(distance + 2 * mismatch)
        if costs:
            scores.append((min(costs), item["id"]))
    scores.sort()
    if not scores or (len(scores) > 1 and scores[1][0] - scores[0][0] < 20):
        return
    matches["subject"] = _candidate(matches["subject"], scores[0][1])
    matches["destination"] = _candidate(matches["destination"], receiver["id"])
    data["relation"] = op


def current_surface(data, previous):
    """Match only current observations, anchored to the original geometry."""
    match = data["matches"].get("destination", {})
    if not match:
        return None
    scores = _scores(match)
    nearby = [
        r for r in data["regions"] if r.get("surface")
        and scores.get(r["id"], 0) >= 190
        and abs(r["surface"]["height"] - previous["surface"]["height"]) <= 20
        and math.dist(r["xyz_mm"][:2], previous["xyz_mm"][:2]) <= 22
        and abs(r["width_mm"] - previous["width_mm"]) <= 15
    ]
    if not nearby:
        return None
    r = min(nearby, key=lambda v: math.dist(previous["xyz_mm"][:2], v["xyz_mm"][:2]))
    if any(math.dist(r["xyz_mm"][:2], other["xyz_mm"][:2]) > 15 for other in nearby):
        return None
    return r


def reassociate(data, previous, offset):
    """Recheck a stationary surface and offset a rim-held payload in the same yaw."""
    from . import rig
    from .vision import project

    r = current_surface(data, previous)
    if not r or not offset or math.hypot(*offset) > 75:
        return
    match = data["matches"]["destination"]
    goal = r["surface"]
    point = list(rig.locate(goal["u"], goal["v"], goal["height"]))
    for i in range(2):
        point[i] += offset[i] / 1000
    u, v = project(point, 999)
    if 0 <= u <= 999 and 0 <= v <= 999:
        r["centered_release"] = dict(goal, u=u, v=v)
        data["matches"]["destination"] = _candidate(match, r["id"])
        data["aligned_destination"] = r["id"]
