"""Registered surface evidence, independent of whether the hand can grasp it.

A point is a *visible part* of a region, not its centre of mass or a jaw
target.  All coordinates are in the calibrated workspace.  ticks count
controller observations, never elapsed language-model or host time.
"""

import math
from collections import Counter, deque

from . import rig


def comparable_contact(region, args):
    """Only an exact, independently checked proposal may enter comparison.

    Keep this predicate usable by the lightweight policy process.  It is
    not permission to execute: the controller checks new sensor frames.
    """
    if not isinstance(args, dict) or not isinstance(region, dict):
        return False
    if "lift" in args and (type(args["lift"]) is not int or args["lift"] != 0):
        return False
    pose = {k: v for k, v in args.items() if k != "lift"}
    if set(pose) != {"u", "v", "height", "yaw"} or any(type(v) is not int for v in pose.values()):
        return False
    m = region.get("measurement") or {}
    if (
        m.get("status") != "measured" or m.get("in_workspace") is not True
        or m.get("finger_obstacle") is not False
        or m.get("corridors_observed") is not True
        or region.get("finger_obstacle") or region.get("label_conflict")
        or region.get("center_span_exceeds_jaw") or region.get("surface")
    ):
        return False
    return pose == m.get("alternative") or pose == region.get("depth_contact")


def _pixel(u, v):
    # Input addresses use 999 as the full image width. Depth pixels are
    # sampled at (i + .5) / 256, as in depth._points.
    return round(u * 256 / 999 - 0.5), round(v * 256 / 999 - 0.5)


def _measurement(points, x, y, hand, *, allow_near_hand=False):
    """Require a locally coherent registered return at the requested pixel."""
    import cv2
    import numpy as np

    from .vision import project

    def unknown(reason):
        return dict(status="unknown", reason=reason)

    if not (3 <= x <= 252 and 3 <= y <= 252):
        return unknown("image_border")
    anchor = points[y, x]
    if anchor[2] == -1000:
        return unknown("no_return")
    # Objects may enter the work area later. Retain a measured point outside
    # the motion limits, but make its ineligibility explicit to the planner.
    inside = all(lo <= n <= hi for n, (lo, hi) in zip(anchor, rig.LIMITS, strict=True))
    if not allow_near_hand and np.linalg.norm(anchor - hand) < 55:
        return unknown("near_hand")
    patch = points[y - 3:y + 4, x - 3:x + 4]
    # Select a connected layer containing the measured centre. In particular,
    # never fill a hollow centre with the median of an unrelated rim.
    layer = (patch[:, :, 2] != -1000) & (np.linalg.norm(patch - anchor, axis=2) <= 18)
    labels = cv2.connectedComponents(layer.astype(np.uint8), connectivity=4)[1]
    keep = labels == labels[3, 3]
    sample = patch[keep]
    if len(sample) < 9 or keep[2:5, 2:5].sum() < 5:
        return unknown("sparse_layer")
    # Check actual projected coordinates, not just raw depth-array indices.
    # This catches disagreements between two coordinate conventions. A round
    # trip alone cannot certify the rig's extrinsic calibration.
    xyz = np.rint(anchor).astype(int).tolist()
    uv = project(np.asarray(xyz) / 1000, 999)
    if math.dist(_pixel(*uv), (x, y)) > 1 or math.dist(rig.locate_mm(*uv, xyz[2]), xyz) > 5:
        return unknown("projection_disagreement")
    span = round(float(np.ptp(sample[:, 2])))
    boundary = (~layer & (patch[:, :, 2] != -1000) & (abs(patch[:, :, 2] - anchor[2]) > 20))
    shape = "edge" if boundary.sum() >= 5 else ("sloped" if span > 7 else "patch")
    return dict(
        status="measured", reason="registered_surface", xyz_mm=xyz, pixel=[x, y],
        shape=shape, samples=len(sample), spread_mm=span, in_workspace=inside,
        # A local support fraction, not a calibrated grasp probability.
        coverage_permille=round(1000 * len(sample) / keep.size),
        finger_obstacle=None, corridors_observed=False,
    )


def measure(sensors, u, v):
    """Query a single visible point, without constructing or authorizing an action."""
    import numpy as np

    from .depth import _points

    if sensors.get("depth_m") is None:
        return dict(status="unknown", reason="no_depth")
    if any(type(p) is not int or not 0 <= p <= 999 for p in (u, v)):
        raise ValueError("expected an image coordinate on the 0..999 grid")
    return _measurement(_points(sensors["depth_m"]), *_pixel(u, v), 1000 * np.asarray(sensors["pos"]))


class PointReader:
    """One immutable public depth snapshot. No reference to the sensor source."""

    def __init__(self, sensors, seq, tick, *, planes=None):
        import numpy as np

        self.seq, self.tick = seq, tick
        self.planes = planes
        self.calibration = (rig.CAM, rig.ROT, rig.SPAN)
        self.depth = np.array(sensors["depth_m"], copy=True)
        self.depth.setflags(write=False)
        self.hand = tuple(sensors["pos"])

    def current(self, view):
        d = view["data"]
        return (
            self.seq == view["seq"] and d.get("control_tick") == self.tick
            and self.calibration == (rig.CAM, rig.ROT, rig.SPAN) and d.get("depth_available")
            and list(d["xyz_mm"]) == [round(1000 * float(n)) for n in self.hand]
        )

    def read(self, view, u, v):
        if not self.current(view):
            raise ValueError("stale point query")
        sample = measure(dict(pos=self.hand, depth_m=self.depth), u, v)
        if self.planes is not None and sample["status"] == "measured":
            from .support_surfaces import relative

            sample["support"] = relative(self.planes, sample["xyz_mm"])
        return dict(source_tick=self.tick, uv=[u, v], surface=sample, measured_contact=False)


def corridors_observed(points, center, yaw, height):
    """Require observed low returns on *both* sides of a proposed grasp.

    Missing returns are never treated as empty space. This additional
    screen supplements the existing positive finger-obstacle veto.
    """
    import numpy as np

    theta = math.radians(yaw)
    c, s = math.cos(theta), math.sin(theta)
    # Crop before rotation. Restrict to the local footprint on the observed plane.
    samples = points[np.all(abs(points[:, :, :2] - center) <= 56, axis=2)]
    along, across = ((samples[:, :2] - center) @ [[c, -s], [s, c]]).T
    for side in (-1, 1):
        strip = (abs(along) <= 10) & (side * across >= 40) & (side * across <= 53)
        z = samples[strip, 2]
        if len(z) < 5 or np.ptp(along[strip]) < 7 or np.any(z < -15) or np.any(z >= height - 4):
            return False
        # A row of returns along one edge does not observe the corridor.
        # Require samples in the inner and outer halves along the full pad.
        coverage = np.histogram2d(
            along[strip], side * across[strip], bins=(3, 2), range=((-10, 10), (40, 53)),
        )[0]
        if coverage.min() == 0:
            return False
    return True


def annotate(points, hand, pairs, reliefs):
    """Attach measurements to the existing visual regions, never renumber them."""
    import numpy as np

    from .depth import _finger_obstacle

    for _, region in pairs:
        m = _measurement(points, *_pixel(region["u"], region["v"]), hand)
        region["measurement"] = m
        if m["status"] != "measured" or not m["in_workspace"]:
            continue
        cap = region if "depth_contact" in region else reliefs.get(id(region))
        if cap is None:
            continue
        a = cap["depth_contact"]
        center = np.asarray(rig.locate_mm(a["u"], a["v"], a["height"])[:2])
        blocked = cap["finger_obstacle"] or _finger_obstacle(
            points, center, a["yaw"], a["height"], cap["depth_top_mm"]
        )
        m["finger_obstacle"] = bool(blocked)
        m["corridors_observed"] = corridors_observed(points, center, a["yaw"], a["height"])
        if cap is not region and not blocked and m["corridors_observed"]:
            # Match the visible surface to the footprint before offering it.
            if math.dist(center, m["xyz_mm"][:2]) <= 0.45 * cap["depth_width_mm"]:
                m["alternative"] = dict(a)


def _trend(line):
    """Fit in the workspace and retain the true observation time."""
    import numpy as np

    evidence = dict(tick=line[-1][0], samples=len(line))
    if len(line) < 5:
        return evidence
    times = np.asarray([t for t, _ in line], float)
    xy = np.asarray([a["xyz_mm"][:2] for _, a in line], float)
    dt = times - times.mean()
    velocity = dt @ xy / (dt @ dt)
    error = np.linalg.norm(xy - xy.mean(axis=0) - dt[:, None] * velocity, axis=1).max()
    if 0.4 <= np.linalg.norm(velocity) <= 2 and error <= 3:
        evidence["velocity_um_per_tick"] = np.rint(1000 * velocity).astype(int).tolist()
        evidence["max_error_um"] = round(float(1000 * error))
    return evidence


def _corroborated_motion(features):
    """Require independent nearby features to agree on the velocity.

    This describes visible co-motion, not object identity or intercept
    authorization. Never use a mean location over empty space.
    """
    moving = []
    for line in features:
        trend = _trend(line)
        if "velocity_um_per_tick" in trend:
            last = line[-1][1]
            moving.append(dict(trend, xyz_mm=last["xyz_mm"], pixel=last["pixel"]))
    result = []
    for point in sorted(moving, key=lambda p: (-p["samples"], p["max_error_um"])):
        if not any(
            math.dist(point["pixel"], other["pixel"]) >= 5
            and math.dist(point["xyz_mm"], other["xyz_mm"]) <= 150
            and math.dist(point["velocity_um_per_tick"], other["velocity_um_per_tick"]) <= 280
            for other in moving
        ):
            continue
        if all(math.dist(point["pixel"], other["pixel"]) >= 20 for other in result):
            result.append(point)
        if len(result) == 3:
            break
    return result


class SurfaceObserver:
    """Per-session optical/metric continuity. No actuator or simulator access.

    A forward-backward optical match must agree with a fresh depth return.
    A discontinuity drops the track rather than carrying a predicted point.
    No region or task identifier connects observations.
    """

    def __init__(self):
        self._tick = None
        self._rig = None
        self._gray = None
        self._tracks = []
        self._features = []
        self.motion_evidence = []

    def _seed_features(self, points, hand):
        """Search independently of the RGB box detector or gripper model."""
        import cv2
        import numpy as np

        if len(self._features) >= 24:
            return
        bounds = np.asarray(rig.LIMITS)
        mask = np.all((points >= bounds[:, 0]) & (points <= bounds[:, 1]), axis=2)
        corners = cv2.goodFeaturesToTrack(
            self._gray, 48, 0.03, 4, mask=mask.astype(np.uint8), blockSize=5
        )
        if corners is None:
            return
        for x, y in corners.reshape(-1, 2).astype(int).tolist():
            if any(math.dist((x, y), line[-1][1]["pixel"]) < 4 for line in self._features):
                continue
            m = _measurement(points, x, y, hand)
            if m.get("in_workspace"):
                self._features.append(deque([(self._tick, m)], maxlen=12))
            if len(self._features) >= 24:
                break

    def landmarks(self, image, limit=8):
        """Spatially spread, unlabeled work-surface samples for text-only point queries."""
        result = []
        for line in self._features:
            tick, m = line[-1]
            x, y = m["pixel"]
            if tick != self._tick or not m["in_workspace"]:
                continue
            if any(math.dist((x, y), e["pixel"]) < 12 for e in result):
                continue
            result.append(dict(pixel=[x, y], rgb=image[y, x].tolist(), xyz_mm=m["xyz_mm"],
                               uv=[round((p + 0.5) * 999 / 256) for p in (x, y)]))
            if len(result) >= limit:
                break
        return result

    def advance(self, s, tick):
        import cv2
        import numpy as np

        from .depth import _points

        if type(tick) is not int or tick < 0:
            raise ValueError("nonnegative control tick required")
        if self._tick is not None and tick < self._tick:
            raise ValueError("control tick moved backwards")
        calibration = (rig.CAM, rig.ROT, rig.SPAN)
        if s.get("depth_m") is None or s.get("images") is None:
            self._gray, self._tracks, self._tick = None, [], tick
            self._features, self.motion_evidence = [], []
            return
        if self._tick == tick and self._rig == calibration and self._gray is not None:
            return
        gray = cv2.cvtColor(s["images"][0], cv2.COLOR_RGB2GRAY)
        prev, previous_tick = self._gray, self._tick
        self._gray, self._tick = gray, tick
        points = _points(s["depth_m"])
        hand = 1000 * np.asarray(s["pos"])
        if self._rig != calibration or prev is None or tick - previous_tick > 12:
            self._rig, self._tracks = calibration, []
            self._features, self.motion_evidence = [], []
            self._seed_features(points, hand)
            return
        tracks = self._tracks + self._features
        if not tracks:
            self._seed_features(points, hand)
            return
        before = np.asarray([m.get("flow", m["pixel"]) for _, m in (line[-1] for line in tracks)], np.float32)
        opts = dict(winSize=(13, 13), maxLevel=2)
        after, ok, err = cv2.calcOpticalFlowPyrLK(prev, gray, before, None, **opts)
        reverse, seen, _ = cv2.calcOpticalFlowPyrLK(gray, prev, after, None, **opts)
        valid, features = [], []
        for i, line in enumerate(tracks):
            if (
                not ok[i, 0] or not seen[i, 0] or not np.isfinite(after[i]).all()
                or not np.isfinite(reverse[i]).all() or math.dist(reverse[i], before[i]) > 0.8
                or not 0 <= err[i, 0] <= 12
            ):
                continue
            current = _measurement(points, *np.rint(after[i]).astype(int).tolist(), hand)
            old = line[-1][1]
            if (
                current["status"] != "measured"
                or math.dist(current["xyz_mm"], old["xyz_mm"]) > 5 + 2 * (tick - previous_tick)
                or abs(current["xyz_mm"][2] - old["xyz_mm"][2]) > 6
            ):
                continue
            current["flow"] = after[i].tolist()
            line.append((tick, current))
            if i < len(self._tracks):
                valid.append(line)
            elif current["in_workspace"]:
                features.append(line)
        self._tracks, self._features = valid, features
        self.motion_evidence = _corroborated_motion(features)
        if tick % 3 == 0 or tick - previous_tick >= 3:
            self._seed_features(points, hand)

    def observe(self, s, regions, tick):
        """Bind fresh measurements to unique local tracks. Return aggregate diagnostics."""
        import numpy as np

        from .depth import _points

        self.advance(s, tick)
        if self._gray is None:
            return {}
        points = _points(s["depth_m"])
        hand = 1000 * np.asarray(s["pos"])
        stats = Counter(visible_features=len(self._features), motion_hints=len(self.motion_evidence))
        links = []
        for region in regions:
            # Wide silhouettes may have been created after depth.add_contacts.
            if "measurement" not in region:
                region["measurement"] = _measurement(points, *_pixel(region["u"], region["v"]), hand)
            m = region["measurement"]
            if m["status"] != "measured":
                stats[m["reason"]] += 1
                continue
            stats["measured"] += 1
            stats["in_workspace" if m["in_workspace"] else "outside_workspace"] += 1
            if "alternative" in m:
                stats["alternatives"] += 1
            nearby = [
                i for i, line in enumerate(self._tracks)
                if math.dist(m["pixel"], line[-1][1]["pixel"]) <= 3
                and math.dist(m["xyz_mm"], line[-1][1]["xyz_mm"]) <= 10
            ]
            links.append((m, nearby))
        counts = Counter(i for _, near in links for i in near)
        active = []
        for m, near in links:
            if len(near) == 1 and counts[near[0]] == 1:
                line = self._tracks[near[0]]
                stats["associated"] += 1
            else:
                line = deque([(tick, dict(m))], maxlen=12)
                if near:
                    stats["ambiguous"] += 1
            active.append(line)
            evidence = _trend(line)
            m["track"] = evidence
            if "velocity_um_per_tick" in evidence:
                stats["moving"] += 1
        self._tracks = active
        return dict(stats)
