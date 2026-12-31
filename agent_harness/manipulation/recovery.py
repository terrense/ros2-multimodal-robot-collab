"""One-step, prefix-only recovery hypotheses for the public RGB workcell.

World is a deterministic geometric approximation. A matched clone certifies
a common input, not correct dynamics. No access to the robot, evaluator,
model, prior episodes or simulator. All exported values are JSON integers,
booleans, strings, arrays, objects or null.
"""

from copy import deepcopy
from math import cos, dist, radians, sin, sqrt

from training import counterfactual as clone_verifier

from . import bank, feedback, rig
from .protocol import BOUNDS, argument_bounds


def _target(args):
    return rig.locate_mm(args["u"], args["v"], args["height"])


def _check(valid):
    if not valid:
        raise ValueError("invalid recovery prefix or candidates")


def _vec(v):
    _check(type(v) is list and len(v) == 3 and all(type(n) is int for n in v))
    return list(v)


def _frame(frame, seq):
    _check(type(frame["seq"]) is int and frame["seq"] == seq)
    src = frame["data"]
    d = {k: src[k] for k in ("instruction", "opening_mm", "remaining", "hand_pixels", "carried")}
    _check(
        type(d["instruction"]) is str
        and type(d["carried"]) is bool
        and all(type(d[k]) is int for k in ("opening_mm", "remaining", "hand_pixels"))
        and 0 <= d["hand_pixels"] <= 1000
        and min(d["opening_mm"], d["remaining"]) >= 0
    )
    d.update(xyz_mm=_vec(src["xyz_mm"]), seq=seq, regions=[])
    if "identity" in src:
        status = src["identity"]["status"]
        _check(status in {"supported", "uncertain", "mismatch"})
        d["identity"] = status
    receipt = src.get("execution")
    if receipt is not None:
        _check(
            isinstance(receipt, dict)
            and receipt.get("status")
            in {
                "reached",
                "blocked",
                "timeout",
                "empty_closure",
                "close_unconfirmed",
                "open_unconfirmed",
                "insufficient_budget",
                "out_of_bounds",
            }
        )
        d["motion_status"] = receipt["status"]
        # A failed transport can end with exactly the same aperture as an
        # empty close. Preserve the actuator status, but distinguish the two
        # in the failure memory and in counterfactual repeat penalties.
        if (
            receipt.get("skill") == "grasp"
            and receipt.get("stage") == "lift"
            and receipt.get("transport_gap_lost") is True
            and receipt["status"] in {"empty_closure", "close_unconfirmed"}
        ):
            d["motion_status"] = "lift_gap_lost"
        elif feedback.narrow_stop(src):
            d["motion_status"] = "transport_gap_unverified"
        if "correction_mm" in receipt:
            d["correction_mm"] = _vec(receipt["correction_mm"])
        d["preflight_only"] = receipt.get("stage") == "guard"
    stroke = src.get("stroke")
    if stroke is not None:
        _check(type(stroke) is dict and type(stroke["lift_mm"]) is int)
        d["stroke"] = dict(low_xyz_mm=_vec(stroke["low_xyz_mm"]), lift_mm=stroke["lift_mm"])
    for r in src["regions"]:
        box = {k: r[k] for k in ("u", "v", "width_mm", "z_hint_mm")}
        for k in ("width_px", "height_px"):
            if k in r:
                box[k] = r[k]
        _check(all(type(x) is int for x in box.values()) and type(r["kind"]) is str)
        box.update(xyz_mm=_vec(r["xyz_mm"]), kind=r["kind"])
        d["regions"].append(box)
    return d


def _options(actions):
    _check(type(actions) is list and 1 <= len(actions) <= 3)
    for i, a in enumerate(actions):
        _check(
            type(a) is dict
            and set(a) == {"skill", "args"}
            and type(a["skill"]) is str
            and a["skill"] in BOUNDS
            and type(a["args"]) is dict
            and a not in actions[:i]
        )
        bounds = argument_bounds(a["skill"], a["args"])
        _check(a["args"].keys() == bounds.keys())
        for k, (lo, hi) in bounds.items():
            _check(type(a["args"][k]) is int and lo <= a["args"][k] <= hi)
        if a["skill"] == "turn":
            _check(abs(a["args"]["dyaw"]) >= 5)
    return deepcopy(actions)


def _held(d):
    return 5 < d["opening_mm"] < 70 and d["carried"] and d["hand_pixels"] > 240


def _evidence(before, action, after):
    """An operational proxy. Even a positive result does not identify the object."""
    skill, args = action["skill"], action["args"]
    p = after["xyz_mm"]
    shift = round(dist(before["xyz_mm"], p))
    gap = after["opening_mm"]
    suspect = None
    supported = False
    stroke = after.get("stroke")
    if skill == "grasp":
        goal = _target(args)
        correction = after.get("correction_mm", [0, 0, 0])
        goal = [a + b for a, b in zip(goal, correction, strict=True)]
        goal[2] = max(21, goal[2])
        if stroke is not None:
            # Post-action telemetry, never visible in the pre-action forecast.
            # A re-grasp can return to the same hover point, so net motion alone
            # would reject a clear down-and-up stroke. Check both measurements.
            low = stroke["low_xyz_mm"]
            lift = stroke["lift_mm"]
            motion = (
                lift >= 40
                and abs((p[2] - low[2]) - lift) <= 1
                and dist(goal[:2], low[:2]) <= 32
                and abs(goal[2] - low[2]) <= 30
            )
        else:
            motion = shift >= 8 and dist(goal[:2], p[:2]) <= 32 and p[2] - goal[2] >= 40
        if gap >= 70:
            suspect = "open_after_attempt"
        elif gap <= 5:
            suspect = "empty_closure"
        elif args.get("lift") == 0:
            # A mid-gap is only a hypothesis of contact. No upward stroke
            # was requested, so do not award or train on a supported pickup.
            suspect = None if dist(goal, p) <= 16 else "inconclusive_motion"
        elif not _held(after):
            suspect = "inconclusive_hold"
        elif not motion or _held(before):
            suspect = "inconclusive_motion"
        else:
            supported = True
    elif skill in ("release", "open") and gap < 70:
        suspect = "opening_unconfirmed"
    elif skill in ("move", "wait", "turn") and _held(before) and not _held(after):
        suspect = "hold_signal_lost"
    elif skill == "move" and max(map(abs, args.values())) >= 15 and shift < 4:
        suspect = "no_motion"
    # Failed approach, interruption and unverified closure cannot certify a lift.
    if skill == "grasp" and after.get("identity") == "mismatch":
        suspect, supported = "appearance_mismatch", False
    elif supported and after.get("identity") == "uncertain":
        suspect, supported = "inconclusive_identity", False
    status = after.get("motion_status")
    if status and status != "reached":
        suspect, supported = status, False
    return dict(
        seq=before["seq"],
        action=action,
        opening_mm=gap,
        moved_mm=shift,
        carried=after["carried"],
        hand_pixels=after["hand_pixels"],
        stroke=stroke,
        suspect=suspect,
        hold_supported=supported,
    )


def _region(d, args):
    """Return the nearest compatible silhouette and a local overlap count."""
    choices = []
    for r in d["regions"]:
        du, dv = abs(args["u"] - r["u"]), abs(args["v"] - r["v"])
        # 768 px render vs normalized 0..999. Use a loose fallback if no bbox.
        half_w = max(12, r.get("width_px", 46) * 500 // 768)
        half_h = max(12, r.get("height_px", 46) * 500 // 768)
        if du <= half_w + 10 and dv <= half_h + 10:
            choices.append((du * du + dv * dv, r))
    if not choices:
        return None, 0
    nearest = min(choices, key=lambda item: item[0])[1]
    w, h = nearest.get("width_px", 0), nearest.get("height_px", 0)
    if min(w, h, nearest["width_mm"]) > 0:
        # A pixel overlap can join two objects at different depths. Use a
        # whole apparent diagonal as a generous consistency check, not a
        # metric depth claim. Abstain on contradiction. Do not promote a
        # runner-up or turn an ambiguous overlap into a unique association.
        diagonal = nearest["width_mm"] * sqrt(w * w + h * h) / w
        if dist(_target(args)[:2], nearest["xyz_mm"][:2]) > diagonal:
            return None, len(choices)
    return nearest, len(choices)


def _context(d, failure):
    """Separate a portable symptom/effect from a rig-specific support region."""
    if not failure:
        return None
    prior = failure["action"]
    target = d["xyz_mm"]
    box, yaw = None, None
    if prior["skill"] == "grasp":
        args = prior["args"]
        target = _target(args)
        box, _ = _region(d, args)
        # A hand that stayed open gives no evidence against the approach angle.
        if failure["suspect"] != "open_after_attempt":
            yaw = args["yaw"]
    invariant = dict(
        symptom=failure["suspect"],
        prior_skill=prior["skill"],
        expected_effect="visually_supported_hold",
    )
    embodiment = dict(
        profile="panda-parallel-77mm-rgb-v1",
        anchor_mm=target,
        yaw_deg=yaw,
        region_kind=box["kind"] if box else None,
        region_width_mm=box["width_mm"] if box else None,
        region_height_mm=box["z_hint_mm"] if box else None,
    )
    return dict(
        schema="public-hold-v2",
        invariant=invariant,
        embodiment=embodiment,
        observed={"held": _held(d)},
    )


def _compatible(saved, current):
    """Nearby public geometry on the same calibrated rig, within this prefix."""
    if not current or any(saved[k] != current[k] for k in ("schema", "invariant", "observed")):
        return False
    a, b = saved["embodiment"], current["embodiment"]
    if a["profile"] != b["profile"] or a["region_kind"] != b["region_kind"]:
        return False
    if dist(a["anchor_mm"][:2], b["anchor_mm"][:2]) > 35:
        return False
    if abs(a["anchor_mm"][2] - b["anchor_mm"][2]) > 20:
        return False
    if a["yaw_deg"] is not None:
        diff = abs(a["yaw_deg"] - b["yaw_deg"])
        if min(diff, 180 - diff) > 20:
            return False
    if a["region_kind"] is not None:
        if abs(a["region_width_mm"] - b["region_width_mm"]) > 14:
            return False
        if abs(a["region_height_mm"] - b["region_height_mm"]) > 20:
            return False
    return True


def _recall(records, current):
    # Retain the original lookup's tool filter and two-entry budget. A hit
    # describes a previous attempt, not permission to replay an old pixel.
    matches = []
    for record in records:
        if _compatible(record["context"], current):
            matches.extend(bank.lookup([record], record["context"], ("grasp",)))
    return matches[-2:]


def _repeat_empty(args, failures):
    count = 0
    for item in failures:
        if item["suspect"] != "empty_closure" or item["action"]["skill"] != "grasp":
            continue
        old = item["action"]["args"]
        angle = abs(args["yaw"] - old["yaw"])
        if (
            min(angle, 180 - angle) <= 10
            and abs(args["height"] - old["height"]) <= 10
            and dist([args["u"], args["v"]], [old["u"], old["v"]]) <= 18
        ):
            count += 1
    return count


def _duration(d, action, target):
    # Nominal travel time, not a guarantee of convergence or of contact.
    skill, args = action["skill"], action["args"]
    if skill == "wait":
        return args["steps"]
    if skill == "turn":
        return 4 + round(abs(args["dyaw"]) / 4)
    if skill in ("open", "close"):
        return 12
    if skill == "move":
        return min(36, 4 + round(dist(d["xyz_mm"], target) / 10))
    if skill == "press":
        return feedback.lower_bound(d, action)
    # A release clearance is already included in target[2].
    travel = max(216, args["height"] + 90, target[2], d["xyz_mm"][2])
    path = dist(d["xyz_mm"][:2], target[:2]) + travel - d["xyz_mm"][2]
    path += abs(travel - target[2])
    if skill == "grasp" and args.get("lift", 1):
        path += max(225, target[2] + 130) - target[2]
    return 24 + round(path / 12)


def nominal_cost(data, action):
    args = action["args"]
    target = list(data["xyz_mm"])
    if action["skill"] in ("grasp", "release", "press"):
        target = _target(args)
        target[2] = (
            max(21, target[2]) if action["skill"] != "release" else target[2] + args["clearance"]
        )
    elif action["skill"] == "move":
        target = [x + args[k] for x, k in zip(target, "xyz", strict=True)]
    return _duration(data, action, target)


def _fit(d, args, target, failures):
    if _held(d):
        return -3, "已有持物迹象，再次张开可能丢失物体", {}
    box, count = _region(d, args)
    if box is None and count:
        return 0, "像素重叠但空间位置不一致，当前夹持几何未知", {"overlaps": count}
    if not box or box["width_mm"] < 1:
        return 0, "目标点缺少有效轮廓，是否能夹持未知", {}
    width = box["width_mm"]
    ratio = box.get("height_px", 1) / max(1, box.get("width_px", 1))
    # Elliptical projected footprint. A foreshortened or merged box is uncertain.
    if box["kind"] == "round_top":
        ratio = 1
    ratio = max(0.45, min(2.2, ratio))
    angle = radians(args["yaw"])
    span = round(width * sqrt(cos(angle) ** 2 + (ratio * sin(angle)) ** 2))
    center = box["xyz_mm"]
    dx, dy = target[0] - center[0], target[1] - center[1]
    miss = round(sqrt(dx * dx + dy * dy))
    lateral = round(abs(dy * cos(angle) - dx * sin(angle)))
    dz = abs(args["height"] - box["z_hint_mm"])
    repeats = _repeat_empty(args, failures)
    fields = dict(
        span_mm=span, offset_mm=miss, height_error_mm=dz, empty_repeats=repeats, overlaps=count
    )
    if repeats:
        return -min(4, 1 + repeats), "近似位置、高度和角度曾空闭，重复结果不确定", fields
    if count > 1:
        return 0, "候选轮廓重叠，接触对象不确定", fields
    if span > 77 and span * 0.30 <= lateral <= span * 0.52 and dz <= 20:
        return 0, "靠近宽轮廓的边缘，壁厚和接触不可见", fields
    if span > 77 or span + 2 * lateral > 82:
        return -2, "估计夹持跨度或横向偏差超过开度余量", fields
    if miss > max(14, width // 2) or dz > max(20, width // 2):
        return -1, "与观测轮廓的中心或估高偏差较大", fields
    if not 6 <= span <= 69 or span + 2 * lateral > 77:
        return 0, "开度余量小，持物证据可能不足", fields
    return (2 if miss <= 10 and dz <= 12 else 1), "几何上可尝试夹持，接触及物体身份待核验", fields


class _World:
    """Matched inputs for one nominal rollout and its equal-time passive twin."""

    def __init__(self, data, failures):
        self.step_index = data["seq"]
        self.data = data
        self.failures = failures
        self.held = _held(data)
        self.elapsed = 0

    def _observation(self):
        return dict(data=self.data, failures=self.failures, held=self.held, elapsed=self.elapsed)

    def advance(self, duration):
        # No evidence of external motion: assume the pose/hold stays unchanged.
        self.elapsed += duration

    def apply(self, action):
        d = self.data
        skill, args = action["skill"], action["args"]
        target = list(d["xyz_mm"])
        if skill in ("grasp", "release", "press"):
            target = _target(args)
            if skill == "release":
                target[2] += args["clearance"]
            else:
                target[2] = max(21, target[2])
        elif skill == "move":
            target = [x + args[k] for x, k in zip(target, "xyz", strict=True)]
        duration = _duration(d, action, target)
        self.advance(min(duration, d["remaining"]))
        details = dict(
            duration_steps=duration,
            target_mm=target,
            delta_mm=[x - y for x, y in zip(target, d["xyz_mm"], strict=True)],
        )
        if any(
            f["action"] == action
            and f["suspect"]
            in {"blocked", "timeout", "out_of_bounds", "no_motion", "insufficient_budget"}
            for f in self.failures[-2:]
        ):
            return -4, "最近同一指令已受阻，请重新观测或换方向", details
        if duration > d["remaining"]:
            return -3, "估计执行时间超过剩余步数，末态未知", details
        if skill == "turn":
            if feedback.outside(d, action):
                return -3, "指尖旋转范围越界", details
            return 0, "原地旋转手腕，接触效果未知", details
        if skill == "press":
            if self.held or d["opening_mm"] < 70 or d["carried"] or feedback.outside(d, action):
                return -3, "按压前须确认空手、开夹及退回空间", details
            region, count = _region(d, args)
            if count != 1 or region is None:
                return -1, "接触区域不明确", details
            return 1, "垂直按压后退回，接触效果待复核", details
        if skill in ("move", "grasp", "release") and not all(
            lo <= n <= hi for n, (lo, hi) in zip(target, rig.LIMITS, strict=True)
        ):
            return -3, "超出可达范围，控制器将拒绝执行", details
        if skill == "grasp":
            score, note, fit = _fit(d, args, target, self.failures)
            details.update(fit)
            if args.get("lift") == 0:
                details["contact_only"] = True
                return score, "原位闭夹后停住，未抬升，接触状态待复核", details
            if score > 0:
                self.held = True  # Hypothesis only. Must pass _evidence after execution.
            return score, note, details
        if skill in ("release", "open"):
            if skill == "release" and d["opening_mm"] >= 70:
                return -3, "夹爪接近全开，缺少运输物体的依据", details
            if skill == "release" and d["opening_mm"] <= 5 and not self.held:
                return -3, "夹爪接近空闭，运输前需要核实持物", details
            was_held = self.held
            self.held = False
            return 0, ("预计解除夹持，落点待核验" if was_held else "未见可靠持物信号"), details
        if skill == "move":
            return 0, "在控制包络内，碰撞及物体运动未知", details
        if skill == "close":
            return 0, "可请求闭合，无法预知指间接触", details
        return 0, "等时保持，不推断物体变化", details


def _trials(data, failures, options):
    original = _World(data, failures)
    fingerprint = clone_verifier.state_hash(original)
    trials = []
    for action in options:
        active, idle = deepcopy(original), deepcopy(original)
        # Neither model represents the original L1 simulator. Use only the
        # upstream state-hash witness, without claiming an L1 physics restore.
        clone_verifier.verify_clone(original, active)
        clone_verifier.verify_clone(original, idle)
        score, note, details = active.apply(action)
        idle.advance(active.elapsed)
        if idle.elapsed != active.elapsed or clone_verifier.state_hash(original) != fingerprint:
            raise clone_verifier.UnmatchedClone("changed input or unequal horizon")
        after = dict(held=active.held)
        delta = ["held"] if active.held != idle.held else []
        gain = score > 0 and active.held and not idle.held
        trials.append(
            dict(
                action=action,
                score=score,
                outcome=note,
                **details,
                compared_steps=active.elapsed,
                verified_clone=True,
                gain=gain,
                delta=delta,
                after=after,
            )
        )
    return fingerprint, trials


def _local_retry(before, current, previous, retry):
    """Require local continuity. A positive signal still certifies only a hold."""
    failed = previous["action"]
    if failed["skill"] != "grasp" or retry["skill"] != "grasp":
        return False
    old, new = failed["args"], retry["args"]
    if dist(_target(old)[:2], _target(new)[:2]) > 35:
        return False
    a, na = _region(before, old)
    b, nb = _region(current, new)
    if not a or not b or na != 1 or nb != 1 or a["kind"] != b["kind"]:
        return False
    return abs(a["width_mm"] - b["width_mm"]) <= 14 and dist(a["xyz_mm"][:2], b["xyz_mm"][:2]) <= 35


VARIANTS = ("rua", "nomem", "nocf")


def _replay(history, frame, variant="rua", audit=None):
    """Rebuild the bank sequentially. Future frames never enter a forecast."""
    _check(variant in VARIANTS)
    records, evidence, failures, accepted = [], [], [], []
    observations = [_frame(h["frame"], i) for i, h in enumerate(history)]
    observations.append(_frame(frame, len(history)))
    for i, row in enumerate(history):
        old, new = observations[i : i + 2]
        options = _options(row["options"])
        action = _options([row["action"]])[0]
        _check(action in options)
        recent = (
            evidence[-1]
            if evidence and evidence[-1]["suspect"] and not old.get("preflight_only")
            else None
        )
        # Only a recovery after a measured anomaly can become a positive record.
        event = None
        local = bool(recent and _local_retry(observations[i - 1], old, recent, action))
        if local and variant == "rua":
            key = _context(old, recent)
            _, trials = _trials(old, failures, options)
            event = dict(context=key, options=options, trials=trials)
        item = _evidence(old, action, new)
        evidence.append(item)
        if item["suspect"] and not new.get("preflight_only"):
            failures.append(item)
        written = False
        if event and item["hold_supported"]:
            written = bool(bank.learn(records, event, action, {"held": True}))
            if written:
                accepted.append(i)
        if audit is not None:
            # Keep a replayable chain from a command to a NEW observation.
            # A sent command is never treated as evidence of a physical transition.
            trial = event["trials"][options.index(action)] if event else None
            audit.append(
                dict(
                    basis=old["seq"],
                    observed=new["seq"],
                    execution=new.get("motion_status"),
                    guard=bool(new.get("preflight_only")),
                    moved_mm=item["moved_mm"],
                    suspect=item["suspect"],
                    measured_hold=item["hold_supported"],
                    previous_failure=recent["suspect"] if recent else None,
                    local_retry=local,
                    verified_gain=trial["gain"] if trial else None,
                    written=written,
                )
            )
    current = observations[-1]
    suspect = bool(evidence and evidence[-1]["suspect"] and not current.get("preflight_only"))
    key = _context(current, evidence[-1] if suspect else None)
    recalled = _recall(records, key) if variant != "nomem" else []
    report = dict(
        suspect=suspect,
        evidence=evidence[-2:],
        failures=failures[-4:],
        recalled=recalled,
        bank_size=len(records),
        accepted=accepted,
    )
    return current, failures, report, records


def export_bank(history, frame):
    """Rebuild the episode's positive entries for post-run review, never as input."""
    return deepcopy(_replay(history, frame)[3])


def prepare(history, frame, variant="rua"):
    """Return measured evidence, distinct failure observations and confirmed recall."""
    return _replay(history, frame, variant)[2]


def trace(history, frame, variant="rua"):
    """Audit the last transition only. Never send audit diagnostics to the model."""
    visits = []
    _, _, report, _ = _replay(history, frame, variant, visits)
    return dict(
        last=visits[-1] if visits else None,
        query_after_anomaly=variant != "nomem" and report["suspect"],
        read_enabled=variant != "nomem",
        verified_writes_enabled=variant == "rua",
        bank_size=report["bank_size"],
        recalled_count=len(report["recalled"]),
    )


def compare(history, frame, options, variant="rua"):
    """Score candidate feasibility relative to a zero-credit equal-time hold.

    Scores are small ordinal hints, not success labels or action selections.
    """
    _check(variant in ("rua", "nomem"))
    current, failures, report, _ = _replay(history, frame, variant)
    state_hash, trials = _trials(current, failures, _options(options))
    branches = [{k: v for k, v in t.items() if k not in ("gain", "delta", "after")} for t in trials]
    return dict(
        branches=branches,
        recalled=len(report["recalled"]),
        state_hash=state_hash,
        baseline="等时保持，得分基准为零。仅校验观测模型副本，不代表真实执行。",
    )
