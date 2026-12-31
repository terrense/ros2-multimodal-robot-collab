"""Optional compact horizontal contacts from registered image-plane depth."""

import cv2
import numpy as np

from . import rig
from .vision import project


def _points(depth):
    if not isinstance(depth, np.ndarray) or depth.shape != (256, 256) or depth.dtype != np.float32:
        raise ValueError("expected 256-square float32 depth in metres")
    # OpenGL rays in the same reversed pixel convention as rig.ray. Axial
    # depth multiplies these rays directly, without unit normalization.
    a = (0.5 - (np.arange(256, dtype=np.float32) + 0.5) / 256) * rig.SPAN
    x, y = np.meshgrid(a, a)
    rays = np.stack((x, y, -np.ones_like(x)), axis=-1) @ np.asarray(rig.ROT, np.float32).T
    good = np.isfinite(depth) & (depth > 0) & (depth < 20) & (rays[:, :, 2] < -0.01)
    points = (np.asarray(rig.CAM, np.float32) + rays * np.where(good, depth, 0)[:, :, None]) * 1000
    points[~good, 2] = -1000
    return points


def _finger_obstacle(points, center, yaw, height, top):
    """Positive evidence in either open finger's descent path, in mm.

    Look along the jaw's local Y axis, outside the 70 mm maximum cap
    width. Exclude the table and high returns from the arm itself. Missing
    returns cannot certify clearance.
    """
    z = points[:, :, 2]
    sample = points[(z >= height - 4) & (z <= top + 25), :2] - center
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    along, across = (sample @ [[c, -s], [s, c]]).T
    for side in (-1, 1):
        strip = (abs(along) <= 10) & (side * across >= 40) & (side * across <= 53)
        if strip.sum() >= 5 and np.ptp(along[strip]) >= 7:
            return True
    return False


def _support_height(heights, mask, rim, top):
    """Return the observed support in mm, or None for an unsupported patch.

    Keep the calibrated table test. To infer a different plane locally, require
    a dominant level with returns beyond all four sides of the patch. A single
    wall, shelf edge or annular void cannot establish a new table height.
    """
    border = heights[rim]
    if not border.size or np.mean(border == -1000) > 0.12:
        return None
    if np.mean(abs(border) <= 15) >= 0.18:
        return 0
    level = round(float(np.median(border)))
    if not 16 <= level <= top - 26:
        return None
    band = rim & (abs(heights - level) <= 3)
    if band.sum() < max(24, 0.6 * border.size):
        return None
    for patch, plane in zip(np.nonzero(mask), np.nonzero(band), strict=True):
        if (plane < patch.min()).sum() < 4 or (plane > patch.max()).sum() < 4:
            return None
    return level


def _caps(s):
    points = _points(s["depth_m"])
    z = np.ascontiguousarray(points[:, :, 2])
    kernel = np.ones((3, 3), np.uint8)
    flat = (z >= 26) & (z <= 260) & (cv2.dilate(z, kernel) - cv2.erode(z, kernel) <= 4)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(flat.astype(np.uint8))
    for label in np.argsort(-stats[1:, 4])[:32] + 1:
        x, y, w, h, count = map(int, stats[label])
        if count < 20 or min(w, h) < 3 or min(x, y) < 5 or x + w > 251 or y + h > 251:
            continue
        roi = np.s_[y - 5 : y + h + 5, x - 5 : x + w + 5]
        core = labels[roi] == label
        heights = z[roi]
        top = round(float(np.median(heights[core])))
        if np.ptp(heights[core]) > 7:
            continue
        # Recover the boundary removed by the flatness test. Require visible
        # surrounding support, and reject a cut through a higher occluder.
        mask = cv2.dilate(core.astype(np.uint8), kernel).astype(bool) & (abs(heights - top) <= 4)
        rim = cv2.dilate(mask.astype(np.uint8), kernel, iterations=4).astype(bool) & ~mask
        border = heights[rim]
        support = _support_height(heights, mask, rim, top)
        if support is None or np.mean(border > top + 6) > 0.05:
            continue
        xy = np.ascontiguousarray(points[roi][mask, :2])
        center, (a, b), angle = cv2.minAreaRect(xy)
        short, long = sorted((a, b))
        if not (12 <= short <= 70 and long <= 155 and long <= 5 * short):
            continue
        if cv2.contourArea(cv2.convexHull(xy)) < 0.65 * short * long:
            continue
        # A rim or hole has no measured material at its proposed centre.
        if np.min(np.linalg.norm(xy - center, axis=1)) > 0.23 * short:
            continue
        if np.linalg.norm(np.r_[center, top] - 1000 * np.asarray(s["pos"])) < 55:
            continue
        yaw = (round(angle) + (90 if b > a else 0) + 90) % 180 - 90
        height = max(21, support + 21, top - min(18, (top - support) // 2))
        u, v = project([center[0] / 1000, center[1] / 1000, height / 1000], 999)
        if not (0 <= u <= 999 and 0 <= v <= 999):
            continue
        xyz = rig.locate_mm(u, v, height)
        if not all(lo <= n <= hi for n, (lo, hi) in zip(xyz, rig.LIMITS, strict=True)):
            continue
        contact = dict(u=u, v=v, height=height, yaw=yaw)
        box = ((x - 1) * 3, (y - 1) * 3, (w + 2) * 3, (h + 2) * 3, False)
        yield (
            box,
            dict(
                u=u,
                v=v,
                width_px=box[2],
                height_px=box[3],
                width_mm=round(short),
                xyz_mm=xyz,
                z_hint_mm=height,
                kind="elongated" if long > 1.75 * short else "compact",
                split=False,
                depth_top_mm=top,
                support_z_mm=support,
                depth_width_mm=round(short),
                finger_obstacle=_finger_obstacle(points, center, yaw, height, top),
                depth_contact=contact,
            ),
        )


def _reliefs(s, *, points=None, tracking=False):
    """Measure compact non-planar ridges over a fully observed table.

    This is separate from _caps. A curved patch need not pass a flat-top
    test, but an incomplete outline, a rim with an unsupported centre,
    or either invisible finger corridor disqualifies it as a new contact.
    """
    from .scene_geometry import corridors_observed

    if points is None:
        points = _points(s["depth_m"])
    z = points[:, :, 2]
    raised = ((z >= 26) & (z <= 260)).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(raised)
    kernel = np.ones((3, 3), np.uint8)
    for label in np.argsort(-stats[1:, 4])[:32] + 1:
        x, y, w, h, count = map(int, stats[label])
        if count < 36 or min(w, h) < 5 or min(x, y, 256 - x - w, 256 - y - h) < 6:
            continue
        roi = np.s_[y - 5:y + h + 5, x - 5:x + w + 5]
        mask = labels[roi] == label
        heights = z[roi][mask]
        top = round(float(np.max(heights)))
        low = round(float(np.min(heights)))
        if not 8 <= top - low <= 36:
            continue
        rim = cv2.dilate(mask.astype(np.uint8), kernel, iterations=4).astype(bool) & ~mask
        # No interpolated depths or elevated supports in the alternate path.
        if not np.all(np.abs(z[roi][rim]) <= 15):
            continue
        xy = np.ascontiguousarray(points[roi][mask, :2])
        center, (a, b), angle = cv2.minAreaRect(xy)
        short, long = sorted((a, b))
        if not 12 <= short <= 66 or not 1.3 * short <= long <= min(155, 5 * short):
            continue
        if cv2.contourArea(cv2.convexHull(xy)) < 0.76 * short * long:
            continue
        # Demand solid occupied bands across the centre of the opposing
        # finger sweep. A convex hull alone would bridge a hollow handle.
        yaw = (round(angle) + (90 if b > a else 0) + 90) % 180 - 90
        c, sn = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        along, across = ((xy - center) @ [[c, -sn], [sn, c]]).T
        middle = abs(along) <= 0.2 * long
        band = np.histogram(across[middle], bins=5, range=(-short / 2, short / 2))[0]
        if band.min() < 2 or np.min(np.linalg.norm(xy - center, axis=1)) > 0.15 * short:
            continue
        if not tracking and np.linalg.norm(np.r_[center, top] - 1000 * np.asarray(s["pos"])) < 55:
            continue
        height = max(21, low - 10)
        u, v = project([center[0] / 1000, center[1] / 1000, height / 1000], 999)
        if not (0 <= u <= 999 and 0 <= v <= 999):
            continue
        xyz = rig.locate_mm(u, v, height)
        if not all(lo <= n <= hi for n, (lo, hi) in zip(xyz, rig.LIMITS, strict=True)):
            continue
        if np.linalg.norm(xyz[:2] - np.asarray(center)) > 3:
            continue
        if _finger_obstacle(points, xyz[:2], yaw, height, top):
            continue
        if not corridors_observed(points, xyz[:2], yaw, height):
            continue
        yield dict(
            depth_contact=dict(u=u, v=v, height=height, yaw=yaw),
            depth_width_mm=round(short), depth_top_mm=top, support_z_mm=0,
            length_mm=round(long), xyz_mm=xyz, finger_obstacle=False, measured_relief=True,
        )


def add_contacts(s, pairs):
    """Keep RGB identities stable. Attach only unambiguous overlapping contacts."""
    added = []
    for box, cap in _caps(s):
        u, v = cap["u"] * 768 / 999, cap["v"] * 768 / 999
        matches = [
            r
            for (x, y, w, h, _), r in pairs
            if abs(u - x - w / 2) < 0.4 * w
            and abs(v - y - h / 2) < 0.4 * h
            and not r.get("center_span_exceeds_jaw")
            and not r.get("surface")
        ]
        if len(matches) == 1 and "depth_contact" not in matches[0]:
            matches[0].update(
                {
                    k: cap[k]
                    for k in ("depth_top_mm", "depth_width_mm", "depth_contact", "finger_obstacle")
                }
            )
        elif len(added) < 4:
            cap["depth_only"] = True
            added.append((box, cap))
    from .scene_geometry import annotate

    result = pairs + added
    if not result:
        return result
    points = _points(s["depth_m"])
    proposals = {}
    if any("depth_contact" not in r for _, r in pairs):
        for cap in _reliefs(s, points=points):
            a = cap["depth_contact"]
            u, v = a["u"] * 768 / 999, a["v"] * 768 / 999
            candidates = [
                r for (x, y, w, h, _), r in result
                if abs(u - x - w / 2) < 0.4 * w and abs(v - y - h / 2) < 0.4 * h
            ]
            if len(candidates) != 1:
                continue
            r = candidates[0]
            if r.get("surface") or r.get("center_span_exceeds_jaw") or r.get("finger_obstacle"):
                continue
            # Ambiguity in either direction disqualifies the association.
            proposals[id(r)] = cap if id(r) not in proposals else None
    annotate(points, 1000 * np.asarray(s["pos"]), result, proposals)
    return result


class ContactTrack:
    """Short-lived track of one selected cap, measured in mm per sensor tick."""

    @classmethod
    def start(cls, sensors, args, *, part=None):
        if sensors.get("depth_m") is None:
            return None
        if part is not None:
            if part.get("shape"):
                from .contact_shapes import discover
            else:
                from .raised_contacts import discover

            if type(args.get("lift")) is not int or args != dict(part["depth_contact"], lift=0):
                return None
            matches = [v for v in discover(sensors) if v.get("depth_contact") == part["depth_contact"]]
            if len(matches) != 1 or matches[0] != part:
                return None
            return cls(matches[0])
        # A pinch changes what happens *after* closure, not which measured
        # patch to follow. Keep the geometry and any other fields exact.
        if "lift" in args:
            if type(args["lift"]) is not int or args["lift"] != 0:
                return None
            args = {k: v for k, v in args.items() if k != "lift"}
        matches = [r for _, r in _caps(sensors) if r["depth_contact"] == args]
        if not matches:
            matches = [r for r in _reliefs(sensors) if r["depth_contact"] == args]
        return cls(matches[0]) if len(matches) == 1 else None

    def __init__(self, cap):
        self.width = cap["depth_width_mm"]
        self.top = cap["depth_top_mm"]
        self.support = cap.get("support_z_mm", 0)
        self.yaw = cap["depth_contact"]["yaw"]
        self.part = cap if cap.get("raised_part") else None
        self.measured_relief = self.part is not None or cap.get("measured_relief", False)
        self.length = cap.get("length_mm")
        self.height = cap["depth_contact"]["height"]
        self.samples = [(0, *cap["xyz_mm"][:2])]
        self.obstructed = int(cap.get("finger_obstacle", False))
        self.lost = False
        self.ambiguous = False

    def observe(self, tick, sensors):
        if self.measured_relief:
            if self.lost:
                return
            if tick != self.samples[-1][0] + 1 or sensors.get("depth_m") is None:
                self.ambiguous = self.lost = True
                return
            fresh = self.nearby(tick, sensors)
            if len(fresh) != 1:
                self.ambiguous = self.lost = True
                return
            self.samples.append((tick, *fresh[0]["xyz_mm"][:2]))
            return
        if self.lost or tick % 3:
            return
        t = self.samples[-1][0]
        if tick <= t or tick - t > 12 or sensors.get("depth_m") is None:
            self.lost = True
            return
        near = self.nearby(tick, sensors)
        if len(near) > 1:
            self.lost = True
            self.ambiguous = True
        elif near:
            px, py = near[0]["xyz_mm"][:2]
            blocked = near[0].get("finger_obstacle", False)
            self.samples.append((tick, px, py))
            self.obstructed = self.obstructed + 1 if blocked else 0

    def nearby(self, tick, sensors):
        t, x, y = self.samples[-1]
        if self.part is not None:
            if self.part.get("shape"):
                from .contact_shapes import recheck
            else:
                from .raised_contacts import recheck

            fresh = recheck(sensors, self.part)
            if fresh is None:
                return []
            self.part = fresh
            return [fresh]
        if self.measured_relief:
            return [
                r for r in _reliefs(sensors, tracking=True)
                if abs(r["length_mm"] - self.length) <= 5
                and abs(r["depth_width_mm"] - self.width) <= 5
                and abs(r["depth_top_mm"] - self.top) <= 4
                and abs(r["depth_contact"]["height"] - self.height) <= 3
                and abs((r["depth_contact"]["yaw"] - self.yaw + 90) % 180 - 90) <= 8
                and np.linalg.norm(np.subtract(r["xyz_mm"][:2], (x, y))) <= 6
            ]
        return [
            r for _, r in _caps(sensors)
            if abs(r["depth_width_mm"] - self.width) <= 5
            and abs(r["depth_top_mm"] - self.top) <= 4
            and abs(r.get("support_z_mm", 0) - self.support) <= 4
            and abs((r["depth_contact"]["yaw"] - self.yaw + 90) % 180 - 90) <= 10
            and np.linalg.norm(np.subtract(r["xyz_mm"][:2], (x, y))) <= 4 + 2 * (tick - t)
        ]

    def motion(self, tick):
        """No extrapolation from a single displacement or a stale hover view."""
        if self.lost or len(self.samples) < 5 or tick - self.samples[-1][0] > 6:
            return None
        recent = np.asarray(self.samples[-12:], dtype=float)
        time, xy = recent[:, 0], recent[:, 1:]
        dt = time - time.mean()
        velocity = dt @ xy / (dt @ dt)
        center = xy.mean(axis=0)
        errors = np.linalg.norm(xy - center - dt[:, None] * velocity, axis=1)
        if not 0.4 <= np.linalg.norm(velocity) <= 2 or errors.max() > 3:
            return None
        return center + (tick - time.mean()) * velocity, velocity

    def measured_motion(self, tick):
        """Timestamp the fitted position at the last measurement, never at a prediction."""
        estimate = self.motion(tick)
        if estimate is None:
            return None
        stamp = self.samples[-1][0]
        center, velocity = estimate
        return stamp, center - (tick - stamp) * velocity, velocity

    def descent_reference(self, tick):
        """Confirm the tracked patch again at clearance before a single descent."""
        estimate = self.measured_motion(tick)
        if estimate is None or self.obstructed or len(self.samples) < 8:
            return None
        stamp, center, velocity = estimate
        if not 0 <= tick - stamp <= 2:
            return None
        recent = np.asarray(self.samples[-8:], dtype=float)
        period = 1 if self.measured_relief else 3
        if not np.all(np.diff(recent[:, 0]) == period):
            return None
        # Reject a velocity change hidden by the fit over the entire track.
        for window in (recent[:4], recent[4:]):
            slope = (window[-1, 1:] - window[0, 1:]) / (3 * period)
            if np.linalg.norm(slope - velocity) > 0.4:
                return None
        if np.linalg.norm(center - self.samples[0][1:]) > 95:
            return None
        return center


class ExcludedContact:
    """Short optical continuity for one verified conflict, never a positive ID."""

    def __init__(self):
        self.track = None
        self.tick = 0

    def advance(self, s):
        if self.track is None:
            return
        self.tick += 1
        if self.tick > 36 or s.get("depth_m") is None or s["opening"] < 0.07:
            self.track = None
            return
        self.track.observe(self.tick, s)
        # A negative match cannot bridge a single missed measurement.
        if self.track.lost or self.tick - self.track.samples[-1][0] > 2:
            self.track = None

    def mark(self, s, data):
        receipt = data.get("execution") or {}
        if receipt.get("label_conflict"):
            self.track = None
            if s.get("depth_m") is None or s["opening"] < 0.07:
                return False
            nearby = [
                cap for _, cap in _caps(s)
                if np.linalg.norm(np.subtract(cap["xyz_mm"], receipt["target_mm"])) <= 15
            ]
            if len(nearby) != 1:
                return False
            self.tick = 0
            self.track = ContactTrack(nearby[0])
        if self.track is None:
            return False
        live = self.track.nearby(self.tick, s)
        if len(live) == 1:
            matches = [
                r for r in data["regions"] if r.get("depth_contact") == live[0]["depth_contact"]
            ]
            if len(matches) == 1:
                # Preserve visual and placement evidence. Do not close again
                # on the same rejected patch under a new pixel or region ID.
                matches[0]["grasp_hypotheses"] = []
                matches[0]["label_conflict"] = True
                return True
        self.track = None
        return False
