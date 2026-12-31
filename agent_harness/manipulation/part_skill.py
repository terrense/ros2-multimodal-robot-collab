"""Link registered depth parts to frame-local, explicitly chosen pinches.

The geometry pass has no language input. A local support is evidence about
height, never a change to the camera, TCP origin or workspace envelope.
"""

import math
from collections import Counter

from . import compact, feedback, rig


def scan(s, data, *, counts=None):
    """Extend the scene before semantic association. Never add an action here."""
    import numpy as np

    from . import depth, raised_contacts, scene_geometry, support_surfaces

    if s.get("depth_m") is None:
        return []
    counts = counts if counts is not None else Counter()
    points = depth._points(s["depth_m"])
    hand = np.asarray(s["pos"]) * 1000
    planes = support_surfaces.find(points, hand)
    data["support_planes"] = [p.public() for p in planes[:8]]
    for r in data["regions"]:
        m = r.get("measurement") or {}
        if m.get("status") == "measured":
            m["support"] = support_surfaces.relative(planes, m["xyz_mm"])
    rejected = []
    parts = raised_contacts.discover(
        s, points=points, planes=planes, counts=counts, rejected=rejected
    )
    # Keep occluded alternatives visible as *diagnostics*. Never give them an
    # action binding, even if there is only one visible object.
    if rejected:
        data["part_rejections"] = [
            {k: p[k] for k in ("measurement_pixel", "support_z_mm", "depth_top_mm", "reasons")}
            for p in rejected[:4]
        ]
    regions = data["regions"]
    start = 1 + max((r["id"] for r in regions), default=0)
    for part in parts[:6]:
        xyz = part["xyz_mm"]
        if any(other is not part and math.dist(other["xyz_mm"], xyz) <= 12 for other in parts):
            counts["ambiguous_part"] += 1
            continue
        # Visible material is measured at its own pixel. The lower pose is for the TCP only.
        px = part["measurement_pixel"]
        m = scene_geometry._measurement(points, *px, hand)
        if not m.get("in_workspace"):
            continue
        m["support"] = support_surfaces.relative(planes, m["xyz_mm"])
        if not m["support"] or m["support"]["z0_mm"] != part["support_z_mm"]:
            counts["ambiguous_support"] += 1
            continue
        m.update(finger_obstacle=False, corridors_observed=True)
        u, v = (round((i + 0.5) * 999 / 256) for i in px)
        _, _, w, h = part["bbox"]
        regions.append(
            dict(
                id=start,
                u=u,
                v=v,
                width_px=3 * w,
                height_px=3 * h,
                width_mm=part["depth_width_mm"],
                kind="elongated",
                split=False,
                z_hint_mm=m["xyz_mm"][2],
                xyz_mm=m["xyz_mm"],
                grasp_hypotheses=[],
                measurement=m,
                raised_geometry=part,
                part_tick=data["control_tick"],
            )
        )
        counts["part_regions"] += 1
        start += 1
    return planes


def refusal(data, r):
    """A precise point has no implied identity or permission to lift."""
    part = r["raised_geometry"]
    m = r.get("measurement") or {}
    if (
        not data.get("depth_available")
        or type(data.get("control_tick")) is not int
        or data["control_tick"] != r.get("part_tick")
        or m.get("status") != "measured"
        or m.get("in_workspace") is not True
        or m.get("pixel") != part.get("measurement_pixel")
        or (m.get("support") or {}).get("z0_mm") != part["support_z_mm"]
        or m.get("corridors_observed") is not True
        or m.get("finger_obstacle") is not False
        or part.get("finger_obstacle") is not False
        or r.get("finger_obstacle")
        or not part.get("raised_part")
        or part.get("read_only")
    ):
        return "reacquire_geometry"
    args = part["depth_contact"]
    if (
        rig.locate_mm(args["u"], args["v"], args["height"]) != part["xyz_mm"]
        or feedback.finger_margin(args) < 0
        or math.dist(part["xyz_mm"][:2], m["xyz_mm"][:2]) > 5
        or not part["support_z_mm"] + 21 <= args["height"] < part["depth_top_mm"]
    ):
        return "check_contact_frame"
    match = data.get("matches", {})
    who = match.get("subject", {})
    if who.get("status") != "candidate" or who.get("best_id") != r["id"]:
        return "confirm_subject"
    if (
        r.get("label_conflict")
        or match.get("destination", {}).get("best_id") == r["id"]
        or (data.get("identity") or {}).get("status") in ("mismatch", "supported")
    ):
        return "conflicting_role"
    if (data.get("language") or {}).get("intent") == "press":
        return "press_is_not_pinch"
    gap = data.get("opening_mm")
    if type(gap) is not int or not max(70, part["depth_width_mm"] + 10) <= gap <= 80:
        return "check_opening"
    if (
        data.get("carried")
        or compact.hold_state(data) != "unconfirmed"
        or (data.get("execution") or {}).get("contact_only")
    ):
        return "verify_load"
    return None


def pinch(data, r):
    if refusal(data, r):
        return None
    return dict(skill="grasp", args=dict(r["raised_geometry"]["depth_contact"], lift=0))


def binding(data, action):
    """Bind the selected pose again at dispatch, independent of proposal source."""
    if action["skill"] != "grasp":
        return None
    pose = {k: v for k, v in action["args"].items() if k != "lift"}
    parts = [
        r for r in data["regions"] if r.get("raised_geometry", {}).get("depth_contact") == pose
    ]
    if not parts:
        return None
    if len(parts) != 1 or pinch(data, parts[0]) != action:
        raise ValueError("unbound or modified part pinch")
    return parts[0]["raised_geometry"]


def report(data, r):
    """Expose partial evidence, keeping surface and action coordinates separate."""
    p = r["raised_geometry"]
    reason = refusal(data, r)
    return dict(
        id=r["id"],
        source_tick=r["part_tick"],
        top_z_mm=p["depth_top_mm"],
        support_z_mm=p["support_z_mm"],
        rise_mm=p["depth_top_mm"] - p["support_z_mm"],
        measured_xyz_mm=r["measurement"]["xyz_mm"],
        closing_xyz_mm=p["xyz_mm"],
        span_mm=p["depth_width_mm"],
        yaw_deg=p["depth_contact"]["yaw"],
        next_check=reason or "verify_again_at_hover",
        contact_only=True,
    )


def wrist_check(s, part, yaw, *, closing):
    """Check actual TCP against the current part, not just the commanded pose.

    The central band extends 14 mm along the part. The observed pad footprint
    uses a 10 mm half-length. Reserve 2 mm for pixel-to-mm rounding and
    account for the measured in-plane angular difference at the pad edge.
    """
    import numpy as np

    from . import depth, raised_contacts, scene_geometry

    if yaw is None or s.get("depth_m") is None or s.get("opening") is None:
        return {"reason": "missing_wrist_observation"}
    hand = 1000 * np.asarray(s["pos"], dtype=float)
    gap = round(float(s["opening"]) * 1000)
    delta = hand[:2] - part["xyz_mm"][:2]
    along, across = delta @ raised_contacts._frame(yaw)
    angle = abs((yaw - part["depth_contact"]["yaw"] + 90) % 180 - 90)
    lateral = abs(across) + 10 * math.sin(math.radians(angle)) + 2
    width = part["depth_width_mm"]
    margins = {
        "center": width / 2 - lateral,
        "gap": (gap - width) / 2 - lateral,
        "pad": 14 - 10 - abs(along),
        "support": hand[2] - part["support_z_mm"] - 21,
    }
    if closing:
        margins["height"] = 3 - abs(hand[2] - part["xyz_mm"][2])
    diag = dict(margins_mm={k: round(float(v), 2) for k, v in margins.items()}, yaw_error_deg=angle)
    if not 70 <= gap <= 80 or angle > 3 or not np.isfinite(hand).all() or min(margins.values()) < 0:
        return dict(diag, reason="pad_misalignment")
    # Re-read BOTH paths at the measured TCP and wrist yaw. A small lateral
    # residual close to a neighbouring wall can invalidate a nominal grasp.
    points = depth._points(s["depth_m"])
    local = points[np.all(abs(points[:, :, :2] - hand[:2]) <= 60, axis=2)]
    fwd, side = ((local[:, :2] - hand[:2]) @ raised_contacts._frame(yaw)).T
    band = (abs(fwd) <= 10) & (abs(side) >= 40) & (abs(side) <= 53)
    level = part["support_z_mm"]
    if np.any(abs(local[band, 2] - level) > 3) or not scene_geometry.corridors_observed(
        local[:, None, :], hand[:2], yaw, part["xyz_mm"][2]
    ):
        return dict(diag, reason="wrist_corridor_unconfirmed")
    reason = raised_contacts._closing_sweep(fwd, side, local[:, 2], level, width)
    return dict(diag, reason=reason or "verified")
