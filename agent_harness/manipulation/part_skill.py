"""Link registered depth parts to frame-local, explicitly chosen contacts.

The geometry pass has no language input. A local support is evidence about
height, never a change to the camera, TCP origin or workspace envelope.
"""

import math
from collections import Counter

from . import compact, feedback, rig


def _same_surface(item, shape):
    """Associate only co-located measurements of the same visible material.

    A generic cap's command height can differ from its measured top. Match
    the *measured* pixel and height, never the commanded TCP coordinates.
    """
    m = item.get("measurement") or {}
    pixel = item.get("measurement_pixel") or m.get("pixel")
    if shape.get("shape") == "side_loop":
        # The centre of an RGB silhouette may see through the hole to a
        # surface behind it. The rim's top and that surface need not agree.
        x, y, w, h = shape["bbox"]
        if "u" in item:
            pixel = [round(item[k] * 256 / 999) for k in ("u", "v")]
        return bool(pixel and x <= pixel[0] < x + w and y <= pixel[1] < y + h)
    top = item.get("depth_top_mm")
    if top is None and m.get("status") == "measured":
        top = m["xyz_mm"][2]
    if not pixel or top is None or not shape.get("measurement_pixel"):
        return False
    return (
        abs(top - shape["depth_top_mm"]) <= 4
        and math.dist(pixel, shape["measurement_pixel"]) <= 6
        and abs(item.get("support_z_mm", shape["support_z_mm"]) - shape["support_z_mm"]) <= 4
    )


def scan(s, data, *, counts=None, observe_only=False):
    """Extend the scene before semantic association. Never add an action here."""
    import numpy as np

    from . import contact_shapes, depth, raised_contacts, scene_geometry, support_surfaces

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
    rejected, observed = [], []
    parts = raised_contacts.discover(
        s, points=points, planes=planes, counts=counts, rejected=rejected,
        observations=observed, observe_only=observe_only,
    )
    data["observed_parts"] = observed
    denied = []
    shapes = contact_shapes.discover(s, points=points, planes=planes, counts=counts, rejected=denied)
    rejected.extend(denied)
    profiles = shapes + denied
    for q in profiles:
        if any(_same_surface(r["raised_geometry"], q) for r in observed):
            continue
        px = q["measurement_pixel"]
        m = scene_geometry._measurement(points, *px, hand)
        if not m.get("in_workspace") or abs(m["xyz_mm"][2] - q["depth_top_mm"]) > 4:
            continue
        # Preserve a visible top across a temporary loss of finger clearance.
        # Intermediate control ticks can refresh geometry but carry no poses.
        ref = {k: q[k] for k in (
            "shape", "depth_width_mm", "length_mm", "support_z_mm",
            "depth_top_mm", "bbox", "measurement_pixel",
        )}
        observed.append(dict(
            kind=q["shape"], width_mm=q["depth_width_mm"], measurement=m,
            read_only=True, raised_geometry=dict(ref, read_only=True),
        ))
    if observe_only:
        return planes
    # A known profile owns its own approach checks. If these fail, neither
    # a legacy ridge nor a generic cap may offer an easier grasp of it.
    parts = shapes + [p for p in parts if not any(_same_surface(p, q) for q in profiles)]
    # Keep occluded alternatives visible as *diagnostics*. Never give them an
    # action binding, even if there is only one visible object.
    if rejected:
        data["part_rejections"] = [
            {k: p[k] for k in (
                "shape", "measurement_pixel", "support_z_mm", "depth_top_mm", "material_offset_mm", "reasons",
            ) if k in p}
            for p in rejected[:4]
        ]
    regions = data["regions"]
    for r in regions:
        if any(_same_surface(r, q) for q in profiles):
            r.pop("depth_contact", None)
            r["contact_rejected"] = True
            r["grasp_hypotheses"] = []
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
        # Keep the ID printed on the image sheet when replacing a depth cap.
        matches = [r for r in regions if r.get("contact_rejected") and _same_surface(r, part)]
        if len(matches) > 1 or any(_same_surface(part, q) for q in denied):
            counts["ambiguous_part"] += 1
            continue
        candidate = dict(
            id=matches[0]["id"] if matches else start,
            u=u,
            v=v,
            width_px=3 * w,
            height_px=3 * h,
            width_mm=part["depth_width_mm"],
            kind="compact" if part.get("shape") in ("cylinder", "button") else "elongated",
            split=False,
            z_hint_mm=m["xyz_mm"][2],
            xyz_mm=m["xyz_mm"],
            grasp_hypotheses=[],
            measurement=m,
            raised_geometry=part,
            part_tick=data["control_tick"],
        )
        if matches:
            regions[regions.index(matches[0])] = candidate
        else:
            regions.append(candidate)
            start += 1
        counts["part_regions"] += 1
        observed[:] = [
            x for x in observed if not _same_surface(x["raised_geometry"], part)
        ]
    return planes


def refusal(data, r):
    """A precise point has no implied identity or permission to lift."""
    from .target_guard import contact_veto

    if veto := contact_veto(data):
        return veto
    part = r["raised_geometry"]
    press = part.get("skill") == "press"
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
        or not (part.get("raised_part") or press)
        or part.get("read_only")
    ):
        return "reacquire_geometry"
    args = part["press_pose" if press else "depth_contact"]
    if (
        rig.locate_mm(args["u"], args["v"], args["height"]) != part["xyz_mm"]
        or (not press and feedback.finger_margin(args) < 0)
        or math.dist(part["xyz_mm"][:2], m["xyz_mm"][:2]) > 5
        or (not press and not part["support_z_mm"] + 21 <= args["height"] < part["depth_top_mm"])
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
    intent = (data.get("language") or {}).get("intent")
    if press:
        if not data.get("sim_press") or intent != "press":
            return "require_press_intent"
        if (not 26 <= args["height"] <= 190 or args["height"] != part["depth_top_mm"]
                or any(not lo + 58 <= p <= hi - 58
                       for p, (lo, hi) in zip(part["xyz_mm"][:2], rig.LIMITS[:2], strict=True))):
            return "check_press_frame"
    elif intent == "press":
        return "press_is_not_pinch"
    gap = data.get("opening_mm")
    lower = 70 if press else max(70, part["depth_width_mm"] + 10)
    if type(gap) is not int or not lower <= gap <= 80:
        return "check_opening"
    if (
        data.get("carried")
        or compact.hold_state(data) != "unconfirmed"
        or (data.get("execution") or {}).get("contact_only")
    ):
        return "verify_load"
    return None


def pinch(data, r):
    if refusal(data, r) or r["raised_geometry"].get("skill") == "press":
        return None
    return dict(skill="grasp", args=dict(r["raised_geometry"]["depth_contact"], lift=0))


def action_for(data, r):
    if r["raised_geometry"].get("skill") != "press":
        return pinch(data, r)
    if not refusal(data, r):
        return dict(skill="press", args=dict(r["raised_geometry"]["press_pose"]))
    return None


def binding(data, action):
    """Bind the selected pose again at dispatch, independent of proposal source."""
    if action["skill"] not in {"grasp", "press"}:
        return None
    pose = {k: v for k, v in action["args"].items() if k != "lift"}
    parts = [
        r for r in data["regions"]
        if pose in (r.get("raised_geometry", {}).get("depth_contact"), r.get("raised_geometry", {}).get("press_pose"))
    ]
    if not parts:
        return None
    if len(parts) != 1 or action_for(data, parts[0]) != action:
        raise ValueError("unbound or modified part pinch")
    return parts[0]["raised_geometry"]


def report(data, r):
    """Expose partial evidence, keeping surface and action coordinates separate."""
    p = r["raised_geometry"]
    reason = refusal(data, r)
    press = p.get("skill") == "press"
    return dict(
        id=r["id"],
        shape=p.get("shape", "raised_part"),
        skill=p.get("skill", "pinch"),
        track=r.get("track"),
        source_tick=r["part_tick"],
        top_z_mm=p["depth_top_mm"],
        support_z_mm=p["support_z_mm"],
        rise_mm=p["depth_top_mm"] - p["support_z_mm"],
        measured_xyz_mm=r["measurement"]["xyz_mm"],
        **{"press_xyz_mm" if press else "closing_xyz_mm": p["xyz_mm"]},
        span_mm=p["depth_width_mm"],
        yaw_deg=p["press_pose" if press else "depth_contact"]["yaw"],
        next_check=reason or "verify_again_at_hover",
        contact_only=not press,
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
