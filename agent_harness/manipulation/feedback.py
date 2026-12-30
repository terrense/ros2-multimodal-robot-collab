"""Pure, sensor-only feedback. Also runs inside the isolated policy process."""

from math import ceil, cos, dist, radians, sin

from . import rig


def occluded_directions(history, frame):
    """Remember only short, local open-hand view losses after verified retraces."""
    directions = []
    current = frame["data"]
    for i in range(len(history) - 1, max(-1, len(history) - 4), -1):
        action = history[i]["action"]
        after = (frame if i + 1 == len(history) else history[i + 1]["frame"])["data"]
        motion = after.get("execution") or {}
        if (
            action["skill"] != "move" or motion.get("skill") != "move"
            or motion.get("status") != "blocked" or not motion.get("visibility_retreat")
            or motion.get("grip_changed") is not False or after.get("opening_mm", 0) < 70
            or after.get("xyz_mm") != motion.get("actual_mm") or not after.get("xyz_mm")
            or dist(after["xyz_mm"], current["xyz_mm"]) > 40
        ):
            break
        directions.append([action["args"][axis] for axis in "xyz"])
    return directions


def approach_stops(history, frame):
    """Keep local evidence across inspection moves, without inheriting object IDs."""
    stops = []
    for i in range(len(history) - 1, max(-1, len(history) - 7), -1):
        action = history[i]["action"]
        after = (frame if i + 1 == len(history) else history[i + 1]["frame"])["data"]
        m = after.get("execution") or {}
        if (
            m.get("skill") != action["skill"] or action["skill"] not in {"move", "turn", "wait", "grasp"}
            or m.get("grip_changed") is not False or m.get("track_start_tick") is not None
            or m.get("opening_mm") != after.get("opening_mm") or after.get("opening_mm", 0) < 70
            or m.get("actual_mm") != after.get("xyz_mm") or not m.get("actual_mm")
            or m.get("contact_only") or (after.get("identity") or {}).get("status") == "supported"
        ):
            break
        if action["skill"] != "grasp":
            continue
        if m.get("stage") != "transit" or m.get("status") != "blocked" or not m.get("target_mm"):
            break
        if dist(m["actual_mm"][:2], frame["data"]["xyz_mm"][:2]) > 130:
            continue
        stops.append(dict(
            xy=m["target_mm"][:2], yaw=action["args"]["yaw"],
            error_mm=[v - t for v, t in zip(m["actual_mm"], m["target_mm"], strict=True)],
            cause="lost_view" if m.get("visibility_retreat") else "missed_hover",
        ))
    return stops


def stale_approach(stops, action):
    if not stops or action["skill"] != "grasp":
        return False
    args = action["args"]
    xy = rig.locate_mm(args["u"], args["v"], args["height"])[:2]
    same = [
        stop for stop in stops if dist(xy, stop["xy"]) <= 12
        and abs((args["yaw"] - stop["yaw"] + 90) % 180 - 90) < 15
    ]
    return len(same) >= 2 or any(stop["cause"] == "lost_view" for stop in same)


def consistent_shortfall(history, frame):
    """Two nearby stops with similar residuals suggest a shallower RGB proposal.

    This is evidence for comparison only. It does not qualify as a verified
    support surface or change any motion tolerance.
    """
    current = frame["data"]
    if current.get("depth_available"):
        return None
    stops = []
    for i in range(len(history) - 1, max(-1, len(history) - 7), -1):
        a = history[i]["action"]
        after = (frame if i + 1 == len(history) else history[i + 1]["frame"])["data"]
        m = after.get("execution") or {}
        if (
            m.get("skill") != a["skill"] or m.get("grip_changed") is not False
            or m.get("track_start_tick") is not None or m.get("contact_only")
            or m.get("opening_mm") != after.get("opening_mm") or after.get("opening_mm", 0) < 70
            or (after.get("identity") or {}).get("status") == "supported"
            or after.get("depth_available") or m.get("finger_obstacle")
            or not m.get("actual_mm") or m["actual_mm"] != after.get("xyz_mm")
        ):
            break
        if a["skill"] == "wait" and m.get("status") == "reached":
            continue
        if a["skill"] == "move" and m.get("status") == "reached":
            args = a["args"]
            if args["z"] > 0 and not args["x"] and not args["y"]:
                continue
        end, goal = m["actual_mm"], m.get("target_mm")
        if (
            a["skill"] != "grasp" or m.get("stage") != "descend"
            or m.get("status") != "blocked" or not goal
            or m.get("orientation_error_mrad") is None or not 0 <= m["orientation_error_mrad"] <= 60
            or dist(end[:2], goal[:2]) > 12 or not 10 <= end[2] - goal[2] <= 18
        ):
            break
        stops.append((goal, end, [x - y for x, y in zip(end, goal, strict=True)]))
        if len(stops) == 2:
            target, actual, residual = stops[0]
            if (
                dist(target[:2], goal[:2]) <= 12 and dist(actual[:2], end[:2]) <= 12
                and abs(actual[2] - end[2]) <= 3 and dist(residual, stops[1][2]) <= 4
            ):
                return dict(target_mm=target, stop_z_mm=max(actual[2], end[2]), residual_mm=residual)
            break
    return None


def inspect_shortfall(request):
    """An open hand overlapping a silhouette after two stalls needs another view."""
    d = request["view"]["data"]
    return bool(
        (request.get("memory") or {}).get("approach_shortfall")
        and d.get("carried") and d.get("opening_mm", 0) >= 70
        and not d.get("depth_available")
    )


def repeated_descents(history, frame):
    """Find independent, aligned vertical stops in the current open-jaw run."""
    attempts = []
    for i in range(len(history) - 1, max(-1, len(history) - 7), -1):
        action = history[i]["action"]
        after = (frame if i + 1 == len(history) else history[i + 1]["frame"])["data"]
        motion = after.get("execution") or {}
        # A successful interaction, a new load or a moving target invalidates
        # this local observation. No geometric claim survives an unknown reply.
        if (
            action["skill"] != motion.get("skill")
            or action["skill"] not in {"grasp", "move", "wait", "turn"}
            or motion.get("track_start_tick") is not None
            or motion.get("grip_changed") is not False
            or after["opening_mm"] < 70
            or after["opening_mm"] != motion.get("opening_mm")
            or motion.get("stage") in {"close", "lift"}
        ):
            break
        if motion.get("stage") != "descend" or motion.get("status") != "blocked":
            continue
        target, end = motion.get("target_mm"), motion.get("actual_mm")
        if (
            action["skill"] != "grasp" or not target or not end
            or dist(end, after["xyz_mm"]) > 3
            or dist(end[:2], target[:2]) > 8 or end[2] - target[2] < 15
            or motion.get("orientation_error_mrad") is None
            or not 0 <= motion["orientation_error_mrad"] <= 80
        ):
            continue
        attempts.append(dict(stop_mm=end, yaw=action["args"]["yaw"]))
    return [
        a for a in attempts if any(
            b is not a and dist(a["stop_mm"][:2], b["stop_mm"][:2]) <= 12
            and abs(a["stop_mm"][2] - b["stop_mm"][2]) <= 6
            for b in attempts
        )
    ]


def repeats_empty_site(request, action):
    """A depth stream alone does not validate a monocular fallback pinch.

    Only remember a measured empty stop near the requested site. The recent
    failure list can span an intervening reach and inspection, unlike the
    last-action receipt. Neither a frame-local ID nor the lift flag identifies
    the physical contact.
    """
    if action["skill"] != "grasp" or "memory" not in request:
        return False
    frame, memory = request["view"], request["memory"]
    data = frame["data"]
    last = data.get("execution") or {}
    if (
        not data.get("depth_available") or not memory.get("failures")
        or last.get("track_start_tick") is not None or last.get("transport_gap_lost")
        or last.get("contact_only") or 5 < data["opening_mm"] < 70
        or (data.get("identity") or {}).get("status") == "supported"
    ):
        return False
    pose = {k: v for k, v in action["args"].items() if k != "lift"}
    subject = data.get("matches", {}).get("subject", {})
    for r in data["regions"]:
        if r.get("finger_obstacle") or r.get("label_conflict"):
            continue
        if r.get("depth_contact") == pose:
            return False
        if pose in r.get("grasp_hypotheses", []) and (
            r.get("stereo_confidence", 0) >= 45
            or (subject.get("status") == "candidate" and subject.get("best_id") == r["id"])
        ):
            return False
    xyz = rig.locate_mm(pose["u"], pose["v"], pose["height"])
    reset = max(memory.get("accepted", []), default=-1)
    for item in memory.get("evidence", [])[-2:]:
        if (
            item.get("hold_supported") or 5 < item.get("opening_mm", 0) < 70
            or item.get("action", {}).get("skill") == "release"
        ):
            reset = max(reset, item["seq"])
    for item in reversed(memory["failures"][-4:]):
        seq = item.get("seq")
        stroke = item.get("stroke") or {}
        low = stroke.get("low_xyz_mm")
        if (
            seq is None or not reset < seq < frame["seq"] or frame["seq"] - seq > 4
            or item.get("suspect") != "empty_closure" or item["action"]["skill"] != "grasp"
            or not 0 <= item.get("opening_mm", -1) <= 5 or item.get("hold_supported")
            or not low or abs(stroke.get("lift_mm", 100)) > 6
        ):
            continue
        old = item["action"]["args"]
        aimed = rig.locate_mm(old["u"], old["v"], old["height"])
        if (
            dist(low[:2], aimed[:2]) <= 8 and abs(low[2] - aimed[2]) <= 7
            and dist(xyz[:2], low[:2]) <= 15 and abs(xyz[2] - low[2]) <= 10
            and abs((pose["yaw"] - old["yaw"] + 90) % 180 - 90) < 15
        ):
            return True
    return False


def descent_refusal(request, action):
    if repeats_empty_site(request, action):
        return "unverified_empty_site"
    stops = request.get("memory", {}).get("vertical_stops")
    if not stops or action["skill"] != "grasp":
        return None
    args = action["args"]
    xyz = rig.locate_mm(args["u"], args["v"], args["height"])
    if any(
        dist(xyz[:2], stop["stop_mm"][:2]) <= 12
        and stop["stop_mm"][2] - xyz[2] >= 15
        and abs((args["yaw"] - stop["yaw"] + 90) % 180 - 90) < 15
        for stop in stops
    ):
        return "repeated_descent"
    return None


def repeats_descent(request, action):
    return descent_refusal(request, action) is not None


def recent_misses(request):
    """Short-lived RGB contact evidence for ranking, never an obstacle map.

    A retreat or another unsuccessful grasp can separate two nearly identical
    attempts. Join the last two public receipts to their measured endpoints,
    without carrying over an image region ID or inferring what was touched.
    """
    frame = request["view"]
    d = frame["data"]
    last = d.get("execution") or {}
    history = request.get("history", [])[-2:]
    if (
        not history or d.get("depth_available") or d.get("carried")
        or (d.get("identity") or {}).get("status") in {"supported", "mismatch"}
        or last.get("track_start_tick") is not None or last.get("transport_gap_lost")
        or last.get("contact_only") or last.get("opening_mm") != d["opening_mm"]
        or last.get("skill") != history[-1]["action"]["skill"]
        or not last.get("actual_mm") or dist(last["actual_mm"], d["xyz_mm"]) > 3
    ):
        return []
    evidence = request.get("memory", {}).get("evidence", [])
    misses = []
    for age, item in enumerate(reversed(evidence[-len(history):]), 1):
        action = history[-age]["action"]
        after = d if age == 1 else history[-1]["before"]
        gap = after["opening_mm"]
        if (
            item.get("seq") != frame["seq"] - age or item.get("action") != action
            or item.get("opening_mm") != gap or after.get("carried") or 5 < gap < 70
        ):
            break
        if action["skill"] != "grasp":
            if (
                age == 1 and action["skill"] in {"move", "wait"}
                and last.get("status") == "reached" and last.get("grip_changed") is False
            ):
                continue
            break
        status = item.get("suspect")
        if not ((status == "blocked" and gap >= 70) or (status == "empty_closure" and gap <= 5)):
            break
        args = action["args"]
        site = rig.locate_mm(args["u"], args["v"], args["height"])
        end = after["xyz_mm"]
        if age == 1:
            stage = "descend" if status == "blocked" else "close"
            if last.get("status") != status or last.get("stage") != stage:
                break
            site = last.get("target_mm")
        # Older evidence has no stage. Only compare a stop near the requested
        # contact, never a missed high hover or a lost load after a lift.
        if site and dist(end[:2], site[:2]) <= 14 and abs(end[2] - site[2]) <= 20:
            misses.append(dict(status=status, target_mm=site, end_mm=end, yaw=args["yaw"]))
    return misses


def similar_contact(misses, action):
    """Parallel jaws repeat modulo 180 degrees. Lift happens after contact."""
    if not misses or action["skill"] != "grasp":
        return False
    args = action["args"]
    xyz = rig.locate_mm(args["u"], args["v"], args["height"])
    return any(
        dist(xyz[:2], m["target_mm"][:2]) <= 12
        and abs(xyz[2] - m["target_mm"][2]) <= 10
        and abs((args["yaw"] - m["yaw"] + 90) % 180 - 90) < 15
        for m in misses
    )


def stalled_transit(request):
    """Return a stationary, missed hover target for the next decision only."""
    data = request["view"]["data"]
    last = data.get("execution") or {}
    history = request.get("history")
    if (
        not history or last.get("skill") != "grasp"
        or last.get("stage") != "transit" or last.get("status") != "blocked"
        or last.get("grip_changed") or last.get("track_start_tick") is not None
        # A hand silhouette may overlap the fingers even at full aperture.
        # It cannot cancel this veto on a repeated reach. Keep the separate
        # load guards in charge of any change to the gripper setpoint.
        or data["opening_mm"] < 70
    ):
        return None
    start = history[-1].get("before", {}).get("xyz_mm")
    goal = last.get("target_mm")
    here = data["xyz_mm"]
    if not start or not goal or dist(start, here) > 5 or dist(here[:2], goal[:2]) < 20:
        return None
    return goal[:2]


def lost_grasp_view(request):
    """A confirmed retrace after a view loss is a camera constraint, not a collision."""
    data = request["view"]["data"]
    last = data.get("execution") or {}
    history = request.get("history") or []
    if (
        not history or last.get("visibility_retreat") is not True
        or last.get("skill") != "grasp" or last.get("stage") != "transit"
        or last.get("status") != "blocked" or last.get("grip_changed") is not False
        or history[-1]["action"]["skill"] != "grasp"
        or last.get("opening_mm") != data["opening_mm"] or data["opening_mm"] < 70
        or last.get("track_start_tick") is not None or not last.get("target_mm")
        or last.get("actual_mm") != data["xyz_mm"]
    ):
        return None
    return dict(xy=last["target_mm"][:2], yaw=history[-1]["action"]["args"]["yaw"])


def displaced_subject(request):
    """One fresh view after an ambiguous, failed descent with no jaw change.

    A low hand may cover the subject. When both language roles switch to the
    same distant RGB patch, first uncover the current site. Do not infer that
    the object is static, or carry the current image ID to another frame.
    """
    d = request["view"]["data"]
    receipt = d.get("execution") or {}
    history = request.get("history", [])
    if (
        not history or history[-1]["action"]["skill"] != "grasp"
        or receipt.get("skill") != "grasp" or receipt.get("stage") != "descend"
        or receipt.get("status") != "blocked" or receipt.get("grip_changed") is not False
        or receipt.get("track_start_tick") is not None or d.get("carried")
        or d.get("opening_mm", 0) < 70 or receipt.get("opening_mm") != d["opening_mm"]
        or (d.get("identity") or {}).get("status") != "uncertain"
        or (receipt.get("actual_mm") != d.get("xyz_mm")) or not receipt.get("target_mm")
    ):
        return False
    hand, target = d["xyz_mm"], receipt["target_mm"]
    if hand[2] >= 180:
        return False
    if (
        hand[2] < 90 and not d.get("depth_available")
        and not any(r.get("grasp_hypotheses") for r in d["regions"])
    ):
        # A low, open hand has just stalled and obscures the work area. Even
        # if a collision deflected it sideways, do not sweep the surface.
        return True
    if dist(hand[:2], target[:2]) > 10 or hand[2] - target[2] < 10:
        return False
    roles = d.get("matches", {})
    subject, receiver = (roles.get(k, {}) for k in ("subject", "destination"))
    if (
        subject.get("status") != "candidate" or receiver.get("status") != "candidate"
        or subject.get("best_id") != receiver.get("best_id")
    ):
        return False
    return any(
        r["id"] == subject["best_id"] and not r.get("depth_contact")
        and r.get("stereo_confidence", 0) < 45
        and dist(r["xyz_mm"][:2], target[:2]) > max(100, r["width_mm"])
        for r in d["regions"]
    )


def repeats_stall(request, action):
    """A wrist-angle change alone does not change the horizontal approach."""
    if action["skill"] != "grasp":
        return False
    if hidden := lost_grasp_view(request):
        a = action["args"]
        site = rig.locate_mm(a["u"], a["v"], a["height"])
        # Repeating the same viewpoint also fails after switching lift on/off.
        # Unlike a physical obstruction a new camera angle can resolve this.
        return dist(site[:2], hidden["xy"]) <= 12 and abs(a["yaw"] - hidden["yaw"]) < 15
    goal = stalled_transit(request)
    if goal is None:
        return False
    a = action["args"]
    point = rig.locate_mm(a["u"], a["v"], a["height"])
    return dist(point[:2], goal) <= 12


def finger_margin(args):
    """Minimum projected clearance from either open finger to an XY limit."""
    xyz = rig.locate_mm(args["u"], args["v"], args["height"])
    angle = radians(args["yaw"])
    # Same finger strips as the depth obstruction check. This is a choice
    # between rim alternatives, not a collision certificate or a new TCP limit.
    c, s = abs(cos(angle)), abs(sin(angle))
    extent = (53 * s + 10 * c, 53 * c + 10 * s)
    return min(
        min(x - lo, hi - x) - radius
        for x, (lo, hi), radius in zip(xyz[:2], rig.LIMITS[:2], extent, strict=True)
    )


def narrow_stop(data):
    """A previously loaded transport hit the lower jaw gate with a residual gap.

    An interrupted move establishes a threshold crossing, not a release.
    Do not extend this inference to initial closure or lift launch.
    """
    m = data.get("execution") or {}
    return (
        m.get("transport_gap_lost") is True
        and m.get("status") == "empty_closure"
        and 0 < data["opening_mm"] <= 5
        and m.get("opening_mm") == data["opening_mm"]
        and (
            (m.get("skill") == "move" and m.get("guarded_move") is True)
            or (m.get("skill") == "release" and m.get("stage") in {"raise", "transit", "descend"})
        )
    )


def outside(data, act):
    """Keep a grasp's XY acceptance disk inside the workspace before proposing it."""
    skill, a = act["skill"], act["args"]
    if skill == "turn":
        x, y, z = data["xyz_mm"]
        return not (
            max(75, rig.LIMITS[2][0]) <= z <= rig.LIMITS[2][1]
            and all(lo + 56 <= p <= hi - 56 for p, (lo, hi) in zip((x, y), rig.LIMITS[:2], strict=True))
        )
    if skill == "move":
        goal = [p + a[k] for k, p in zip("xyz", data["xyz_mm"], strict=True)]
    elif skill in ("grasp", "release", "press"):
        # These skills require a horizontal hover no lower than the
        # measured start. Do not offer a transit the arm has to reject.
        if "xyz_mm" in data and data["xyz_mm"][2] > rig.LIMITS[2][1]:
            return True
        goal = rig.locate_mm(a["u"], a["v"], a["height"])
        if skill == "press":
            return not 26 <= a["height"] <= 190 or any(
                not lo + 58 <= p <= hi - 58
                for p, (lo, hi) in zip(goal[:2], rig.LIMITS[:2], strict=True)
            ) or any(
                not lo <= p <= hi
                for p, (lo, hi) in zip(data["xyz_mm"], rig.LIMITS, strict=True)
            )
        goal[2] = max(21, goal[2]) if skill == "grasp" else goal[2] + a["clearance"]
        if skill == "grasp" and any(
            p - rig.XY_TOL_MM < lo or p + rig.XY_TOL_MM > hi
            for p, (lo, hi) in zip(goal[:2], rig.LIMITS[:2], strict=True)
        ):
            return True
    else:
        return False
    return any(p < lo or p > hi for p, (lo, hi) in zip(goal, rig.LIMITS, strict=True))


def high_entry(data):
    """Offer a vertical move from a high start, never through a load signal."""
    if data["opening_mm"] < 70 or data.get("carried") or data.get("identity"):
        return None
    return bounded_entry(data)


def bounded_entry(data):
    """Check only the geometry of vertical re-entry. Caller must verify the jaw."""
    x, y, z = data["xyz_mm"]
    maximum = rig.LIMITS[2][1]
    if z <= maximum or any(
        not lo + rig.XY_TOL_MM <= p <= hi - rig.XY_TOL_MM
        for p, (lo, hi) in zip((x, y), rig.LIMITS[:2], strict=True)
    ):
        return None
    dz = maximum - 2 * rig.XY_TOL_MM - z
    if dz < -300:
        return None
    return dict(skill="move", args=dict(x=0, y=0, z=dz))


def lower_bound(data, act):
    """Round down the controller's preflight requirement under mm uncertainty.

    Never use the approximate counterfactual duration here. The true cost can
    be higher because of inertia, a correction, rotation or settling.
    """
    skill, args = act["skill"], act["args"]
    if skill == "wait":
        return args["steps"]
    if skill == "turn":
        return 3 + ceil(abs(args["dyaw"]) / 10)
    if skill in ("open", "close"):
        return 12
    if skill == "move":
        return 2 + ceil(max(map(abs, args.values())) / 20)
    x, y, z = rig.locate_mm(args["u"], args["v"], args["height"])
    start = data["xyz_mm"]
    if skill == "press":
        travel = max(216, start[2], z + 90)
        rise = travel - start[2]
        reach = max(abs(x - start[0]), abs(y - start[1]))
        dz = travel - z
        approach = (2 + ceil(rise / 20) if rise > 6 else 0) + 2 + ceil(reach / 20)
        descent = 6 + ceil((dz - 40) / 10) + 14
        retreat = 12 + ceil(dz / 5)
        return approach + 13 + descent + retreat + 14
    dz = max(21, z) if skill == "grasp" else z + args["clearance"]
    travel = max(216, z + 90, dz, start[2])

    def leg(mm):
        return 2 + ceil(max(0, mm - 2) / 20)

    cost = leg(max(abs(x - start[0]), abs(y - start[1]))) + leg(travel - dz)
    if travel - start[2] > 21:
        cost += leg(travel - start[2])
    if skill == "grasp":
        return cost + 13 + (leg(max(225, z + 130) - dz) if args.get("lift", 1) else 0)
    return cost + 14


def explain(request):
    """Describe only what a new sensor frame or the previous command establishes."""
    d = request["view"]["data"]
    if not request["history"] or not d.get("execution"):
        return {}
    prev = request["history"][-1]
    before = prev["before"]
    m = d["execution"]
    report = dict(
        phase=m["stage"],
        steps=m.get("steps", 0),
        moved_mm=round(dist(before["xyz_mm"], d["xyz_mm"])),
        jaw_delta_mm=d["opening_mm"] - before["opening_mm"],
        jaw_phase_observed=m["stage"] in ("close", "open", "lift"),
        residual_mm=m.get("error_mm"),
    )
    if any(m.get("correction_mm", [])):
        report["hover_adjustment_mm"] = m["correction_mm"]
    if m.get("lift_brake_steps"):
        report["lift_brake_steps"] = m["lift_brake_steps"]
        report["lift_brake_at_mm"] = m["lift_brake_at_mm"]
    if m.get("transport_gap_lost"):
        report["load_signal_lost"] = True
        if narrow_stop(d):
            report["retention"] = "uncertain"
        if m.get("stage") == "lift" and m.get("lift_z_gap_mm"):
            z, aperture = m["lift_z_gap_mm"][0]
            report["initial_lift_gap_mm"] = aperture
            report["rise_before_gap_loss_mm"] = d["xyz_mm"][2] - z
    return report


def footprint(request):
    """Reproject the last *measured* close point. No hidden fault or target ID.

    Only usable in the very next frame. A retained geometric hypothesis
    says nothing about the continued presence of an object.
    """
    d = request["view"]["data"]
    m = d.get("execution") or {}
    if not request["history"] or m.get("stage") != "close" or m.get("skill") != "grasp":
        return None
    if m.get("status") != "close_unconfirmed" or d["opening_mm"] < 70:
        return None
    prev = request["history"][-1]["action"]
    if prev["skill"] != "grasp" or "target_mm" not in m or dist(m["target_mm"], d["xyz_mm"]) > 12:
        return None
    xyz = d["xyz_mm"]
    delta = [v / 1000 - o for v, o in zip(xyz, rig.CAM, strict=True)]
    a, b, c = [
        sum(x * y for x, y in zip(delta, col, strict=True)) for col in zip(*rig.ROT, strict=True)
    ]
    if c >= -0.01 or not 21 <= xyz[2] <= 260:
        return None
    u, v = [round(999 * (0.5 + t / c / rig.SPAN)) for t in (a, b)]
    if not (0 <= u <= 999 and 0 <= v <= 999):
        return None
    return dict(skill="grasp", args=dict(u=u, v=v, height=xyz[2], yaw=prev["args"]["yaw"]))


def link(previous, current):
    """Conservative mutual-nearest association, frame-local IDs remain untouched."""

    def closest(src, dst):
        feasible = []
        for obj in dst:
            gap = dist(src["xyz_mm"][:2], obj["xyz_mm"][:2])
            span = abs(src["width_mm"] - obj["width_mm"])
            if gap <= 32 and span <= 16 and src["kind"] == obj["kind"]:
                feasible.append((gap + span, obj["id"]))
        feasible.sort()
        if not feasible or (len(feasible) > 1 and feasible[1][0] - feasible[0][0] < 10):
            return None
        return feasible[0][1]

    forward = {a["id"]: closest(a, current) for a in previous}
    for b in current:
        prior = closest(b, previous)
        if prior is not None and forward[prior] == b["id"]:
            b["prior_region"] = prior
        elif any(a["id"] == b["id"] for a in previous):
            b["unmatched_number"] = True
