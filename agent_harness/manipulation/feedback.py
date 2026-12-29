"""Pure, sensor-only feedback. Also runs inside the isolated policy process."""

from math import ceil, dist

from . import rig


def outside(data, act):
    """Reject definite endpoint violations. The controller rechecks unrounded poses."""
    skill, a = act["skill"], act["args"]
    if skill == "move":
        goal = [p + a[k] for k, p in zip("xyz", data["xyz_mm"], strict=True)]
    elif skill in ("grasp", "release"):
        goal = rig.locate_mm(a["u"], a["v"], a["height"])
        goal[2] = max(21, goal[2]) if skill == "grasp" else goal[2] + a["clearance"]
    else:
        return False
    return any(p < lo or p > hi for p, (lo, hi) in zip(goal, rig.LIMITS, strict=True))


def lower_bound(data, act):
    """Round down the controller's preflight requirement under mm uncertainty.

    Never use the approximate counterfactual duration here. The true cost can
    be higher because of inertia, a correction, rotation or settling.
    """
    skill, args = act["skill"], act["args"]
    if skill == "wait":
        return args["steps"]
    if skill in ("open", "close"):
        return 12
    if skill == "move":
        return 2 + ceil(max(map(abs, args.values())) / 20)
    x, y, z = rig.locate_mm(args["u"], args["v"], args["height"])
    start = data["xyz_mm"]
    dz = max(21, z) if skill == "grasp" else z + args["clearance"]
    travel = max(216, z + 90, dz, start[2])

    def leg(mm):
        return 2 + ceil(max(0, mm - 2) / 20)

    cost = leg(max(abs(x - start[0]), abs(y - start[1]))) + leg(travel - dz)
    if travel - start[2] > 21:
        cost += leg(travel - start[2])
    return cost + (13 + leg(max(225, z + 130) - dz) if skill == "grasp" else 14)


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
    if m.get("transport_gap_lost"):
        report["load_signal_lost"] = True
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
