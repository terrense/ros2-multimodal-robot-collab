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
    qualifier = re.match(r"\s+(between|beside|next to|near|closest to|on top of|on|inside|in)\s+(.+)", tail)
    if not qualifier:
        return None
    op, text = qualifier.groups()
    # A placement verb can take its destination directly after the object.
    # Do not turn that goal into a condition on the object's starting pose.
    # An explicit second goal or action still permits a source qualifier.
    if (
        op in {"in", "inside", "on", "on top of", "beside", "near", "next to", "between"}
        and re.search(
            r"\b(?:put|place|drop|set|insert|deposit|position)\s+"
            r"(?:(?:each|all|both|one)(?:\s+of)?\s+)?(?:(?:the|an?)\s+)?"
            r"(?:(?:\d+|two|three|four|five|six|seven|eight|nine|ten)\s+)?$", head
        )
        and not re.search(
            r"\b(?:then|onto|into|to|from|and\s+(?:place|put|move|set|drop|bring|transfer))\b", text
        )
    ):
        return None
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


def _receiver(matches, singles, source, goal, similar):
    """A visible support can be localized independently from a grasp."""
    possible = [
        r for r in singles if r.get("surface") and r["id"] not in similar
        and goal.get(r["id"], 0) >= 190
    ]

    def contrast(r):
        i = r["id"]
        return goal[i] - source.get(i, 0)

    possible.sort(key=contrast, reverse=True)
    if not possible or contrast(possible[0]) < 6:
        return None
    if len(possible) > 1 and contrast(possible[0]) - contrast(possible[1]) < 6:
        return None
    receiver = possible[0]
    if matches["destination"]["status"] == "uncertain":
        matches["destination"] = _candidate(matches["destination"], receiver["id"])
    return receiver


def _distance(op, item, landmarks):
    """Metric residual for a single current-frame object/landmark hypothesis."""
    x, y = item["xyz_mm"][:2]
    if op == "central":
        return math.hypot(x, y)
    ref = landmarks[0]
    a, b = ref["xyz_mm"][:2]
    if op == "between":
        dx, dy = landmarks[1]["xyz_mm"][0] - a, landmarks[1]["xyz_mm"][1] - b
        length = math.hypot(dx, dy)
        if length < 40:
            return None
        frac = ((x - a) * dx + (y - b) * dy) / length**2
        perpendicular = abs((x - a) * dy - (y - b) * dx) / length
        if not 0.12 < frac < 0.88 or perpendicular > 0.3 * length:
            return None
        return perpendicular + abs(frac - 0.5) * length
    distance = math.hypot(x - a, y - b)
    if op in {"on", "inside", "in", "on top of"}:
        # Overlap alone is ambiguous. Reject a measured vertical contradiction.
        if distance > 0.5 * ref["width_mm"]:
            return None
        if (op in {"on", "on top of"} and item.get("stereo_confidence", 0) >= 45
                and ref.get("stereo_confidence", 0) >= 45
                and item["stereo_top_mm"] + 8 < ref["stereo_top_mm"]):
            return None
    return distance


def _landmarks(engine, sensors, regions, singles, terms, destination, receiver, goal, similar):
    """Bind either endpoint independently. Two anchors need not include the receiver."""
    from itertools import product

    groups = []
    for term in terms:
        if term == destination and receiver is not None:
            groups.append([(receiver, 0)])
            continue
        cue = goal if term == destination and goal else _scores(engine.rank(sensors, regions, term))
        peak = max(cue.values(), default=0)
        candidates = [
            (r, peak - cue[r["id"]]) for r in singles
            if r is not receiver and r["id"] not in similar
            and cue.get(r["id"], 0) >= max(190, peak - 24)
        ]
        if not candidates:
            return []
        groups.append(candidates)
    return [
        ([r for r, _ in group], sum(gap for _, gap in group))
        for group in product(*groups)
        if len({r["id"] for r, _ in group}) == len(group)
    ]


def _compare(op, picks, source, groups, evidence):
    scores = []
    for item in picks:
        gap = max(source.values()) - source[item["id"]]
        attempts = []
        for refs, anchor_gap in groups:
            if any(item is ref for ref in refs):
                continue
            distance = _distance(op, item, refs)
            if distance is None:
                continue
            attempts.append((distance + 2 * (gap + anchor_gap), distance, refs))
        if not attempts:
            continue
        attempts.sort(key=lambda t: t[0])
        cost, distance, refs = attempts[0]
        # A pair of tied landmarks can still agree on the same object, but
        # neither landmark should be reported as a measured association.
        anchors = [] if len(attempts) > 1 and attempts[1][0] - cost < 6 else [r["id"] for r in refs]
        scores.append((cost, item, anchors, dict(
            id=item["id"], distance_mm=round(distance), appearance_gap=gap, cost=round(cost)
        )))
    scores.sort(key=lambda t: t[0])
    evidence["options"] = [s[3] for s in scores[:4]]
    if not scores:
        evidence["reason"] = "no_geometric_support"
        return None
    if len(scores) > 1 and scores[1][0] - scores[0][0] < 20:
        evidence["reason"] = "ambiguous_instances"
        return None
    _, winner, anchors, row = scores[0]
    if op == "central" and row["distance_mm"] > winner["width_mm"]:
        evidence["reason"] = "outside_center"
        return None
    evidence.update(status="candidate", reason="spatial_support", anchors=anchors)
    return winner


def resolve(engine, sensors, data):
    """Compare current public observations. Preserve the original appearance ranking."""
    words = data.get("language", {})
    subject, destination = words.get("subject"), words.get("destination")
    matches = data["matches"]
    if not subject or "subject" not in matches or not hasattr(engine, "lookalikes"):
        return
    info = relation(data.get("instruction", ""), subject)
    regions = data["regions"]
    source = _scores(matches["subject"])
    goal = _scores(matches["destination"]) if destination and subject != destination and "destination" in matches else {}
    if not source or max(source.values()) < 190:
        return
    singles = _segments(regions)
    exemplar = max(source, key=source.get)
    similar = engine.lookalikes(regions, exemplar)
    if info and hasattr(engine, "instance_family"):
        # A high-scoring isolated distractor need not resemble repeated
        # instances. Compare distinct silhouettes before choosing a seed.
        similar = engine.instance_family(regions, singles, source) or similar
    receiver = _receiver(matches, singles, source, goal, similar) if goal else None
    if not info:
        return
    op, terms = info
    evidence = dict(relation=op, status="uncertain", reason="insufficient_instances",
                    anchors=[], options=[])
    data["spatial_evidence"] = evidence
    if op in {"on", "inside", "in", "on top of"} and destination in terms:
        evidence["reason"] = "ambiguous_role"
        return
    # A noun-only match cannot settle a required spatial qualifier. Keep
    # the original ranking available for inspection, but never present its
    # first row as a confirmed instance after an ambiguous comparison.
    matches["subject"] = dict(
        matches["subject"], status="uncertain", best_id=None, spatial=False
    )
    picks = [
        r for r in singles if r is not receiver and r.get("grasp_hypotheses")
        and r["id"] in similar and source.get(r["id"], 0) >= 190
    ]
    if op == "central" and len(picks) < 2:
        picks = [
            r for r in singles if r is not receiver and r.get("grasp_hypotheses")
            and source.get(r["id"], 0) >= max(190, source[exemplar] - 18)
            and source[r["id"]] >= goal.get(r["id"], 0)
        ]
    weak_family = len(picks) < 2
    if weak_family:
        if op not in {"near", "beside", "next to", "closest to"}:
            return
        # A partially hidden twin need not yield a second complete silhouette.
        # Compare the visible alternatives only against a distinct, independently
        # supported landmark. No generic proximity fallback for support or depth.
        picks = [
            r for r in singles if r is not receiver and r.get("grasp_hypotheses")
            and source.get(r["id"], 0) >= max(190, source[exemplar] - 24)
        ]
        if len(picks) < 2:
            return
    groups = _landmarks(engine, sensors, regions, singles, terms, destination, receiver, goal, similar)
    if not groups:
        evidence["reason"] = "missing_anchor"
        return
    if weak_family:
        groups.sort(key=lambda group: group[1])
        if groups[0][1] > 6 or (len(groups) > 1 and groups[1][1] - groups[0][1] < 10):
            evidence["reason"] = "ambiguous_anchor"
            return
        groups = groups[:1]
        anchor = groups[0][0][0]
        picks = [r for r in picks if r is not anchor]
        if len(picks) < 2:
            return
    winner = _compare(op, picks, source, groups, evidence)
    if winner is None:
        return
    if weak_family and evidence["options"][0]["distance_mm"] > winner["width_mm"] + anchor["width_mm"]:
        evidence.update(status="uncertain", reason="distant_anchor", anchors=[])
        return
    matches["subject"] = _candidate(matches["subject"], winner["id"])
    if receiver is not None:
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
