"""Measured motion feedback in SI units. No dispatch, scheduling or simulator access.

Pose and opening trackers adapted from uni-robot-agent 96c72ba, MIT.
See third_party/UNI_LICENSE.txt and docs/SYSTEM1_SOURCES.md.
"""

from __future__ import annotations

import math
from collections import deque
from numbers import Real


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError("a finite measurement is required")
    return float(value)


def _limit(value):
    value = _finite(value)
    if value < 0:
        raise ValueError("a non-negative bound is required")
    return value


def _vector(values, size=None):
    result = tuple(_finite(v) for v in values)
    if not result or (size is not None and len(result) != size):
        raise ValueError("missing or mismatched vector dimensions")
    return result


def joint_feedback(target_rad, measured_rad, velocity_rad_s, *, tolerance_rad, stop_rad_s):
    """One simultaneous sample of an ordered revolute chain, without angle wrapping.

    A low speed is evidence for this instant only. Confirm a stop via the native
    controller and fresh consecutive observations. Arrival and rest are separate.
    """
    target = _vector(target_rad)
    measured = _vector(measured_rad, len(target))
    velocity = _vector(velocity_rad_s, len(target))
    error = max(abs(a - b) for a, b in zip(target, measured, strict=True))
    speed = max(map(abs, velocity))
    return {
        "error_rad": _finite(error),
        "speed_rad_s": speed,
        "reached": error <= _limit(tolerance_rad),
        "stopped": speed <= _limit(stop_rad_s),
    }


def _quaternion(xyzw):
    vector = _vector(xyzw, 4)
    norm = _finite(math.hypot(*vector))
    if norm <= 1e-12:
        raise ValueError("a zero quaternion has no orientation")
    return tuple(v / norm for v in vector)


def _orientation_error(left, right):
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    return 2 * math.acos(min(1.0, abs(dot)))


class PoseTracker:
    """Uni's fixed-target progress checks, with canonical xyzw on both sides.

    Update once per advanced sample. The first reached measurement is the hold
    reference. Continued acceptance is always assessed against the original goal.
    """

    def __init__(self, target_xyz, target_xyzw, *, tolerance_m, tolerance_rad):
        self.xyz = _vector(target_xyz, 3)
        self.xyzw = _quaternion(target_xyzw)
        self.tolerance_m = _limit(tolerance_m)
        self.tolerance_rad = _limit(tolerance_rad)
        self.positions = deque(maxlen=4)
        self.rotations = deque(maxlen=4)
        self.prior_score = None
        self.worsening = 0
        self.hold_pose = None

    def update(self, xyz, xyzw):
        xyz = _vector(xyz, 3)
        xyzw = _quaternion(xyzw)
        position = _finite(math.dist(xyz, self.xyz))
        orientation = _orientation_error(xyzw, self.xyzw)
        self.positions.append(position)
        self.rotations.append(orientation)
        reached = position <= self.tolerance_m and orientation <= self.tolerance_rad
        score = position + 0.1 * orientation
        if reached:
            self.worsening = 0
            if self.hold_pose is None:
                self.hold_pose = (xyz, xyzw)
            status = "reached"
        else:
            worse = self.prior_score is not None and score > self.prior_score + 0.01
            self.worsening = self.worsening + 1 if worse else 0
            if self.worsening >= 2:
                status = "diverging"
            elif (
                len(self.positions) == 4
                and self.positions[0] - min(self.positions) <= self.tolerance_m * 0.1
                and self.rotations[0] - min(self.rotations) <= self.tolerance_rad * 0.1
            ):
                status = "stalled"
            else:
                status = "pending"
        self.prior_score = score
        return {
            "position_error_m": position,
            "orientation_error_rad": orientation,
            "reached": reached,
            "status": status,
        }


class OpeningTracker:
    """Uni's metric pad-gap tracker. Adapters own the drive-to-gap calibration."""

    tolerance_m = 0.002
    progress_m = 0.0005
    window_steps = 8

    def __init__(self, target_m):
        self.target_m = _limit(target_m)
        self.errors = deque(maxlen=self.window_steps)

    def update(self, actual_m, *, advanced=True):
        """Missing feedback invalidates the window. Refused commands do not advance it."""
        if not isinstance(advanced, bool):
            raise ValueError("advanced must be a boolean")
        if actual_m is None:
            self.errors.clear()
            error = reached = None
            status = "unknown"
        else:
            actual_m = _limit(actual_m)
            error = abs(actual_m - self.target_m)
            reached = error <= self.tolerance_m
            if advanced:
                self.errors.append(error)
            stalled = (
                len(self.errors) == self.window_steps
                and self.errors[0] - min(self.errors) <= self.progress_m
            )
            status = "reached" if reached else "stalled" if stalled else "pending"
        return {
            "target_opening_m": self.target_m,
            "actual_opening_m": actual_m,
            "opening_error_m": error,
            "opening_tolerance_m": self.tolerance_m,
            "opening_reached": reached,
            "opening_status": status,
        }


def _visible_tops(points, top, width, yaw, center, radius, support=0):
    """Measure an existing horizontal patch, never propose a new contact.

    A raised object in the surrounding pixels can obscure the outline and
    disqualify it as a new grasp. Keep only independently visible, connected
    depth returns. No inpainting or insertion of the predicted position.
    """
    import cv2
    import numpy as np

    from .depth import _support_height

    z = points[:, :, 2]
    kernel = np.ones((3, 3), np.uint8)
    level = (np.abs(z - top) <= 3).astype(np.uint8)
    mask = cv2.morphologyEx(level, cv2.MORPH_OPEN, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    for label in range(1, count):
        x, y, w, h, n = stats[label]
        if n < 20 or min(x, y) < 5 or x + w > 251 or y + h > 251:
            continue
        roi = np.s_[y - 5 : y + h + 5, x - 5 : x + w + 5]
        patch = labels[roi] == label
        xy = np.ascontiguousarray(points[roi][patch, :2])
        measured, (a, b), angle = cv2.minAreaRect(xy)
        short, long = sorted((a, b))
        orientation = (round(angle) + (90 if b > a else 0) + 90) % 180 - 90
        if (
            math.dist(measured, center) > radius
            or abs((orientation - yaw + 90) % 180 - 90) > 10
            or abs(short - width) > 5
            or not 12 <= short <= 70
            or long > min(155, 5 * short)
            or cv2.contourArea(cv2.convexHull(xy)) < 0.65 * short * long
            or np.min(np.linalg.norm(xy - measured, axis=1)) > 0.23 * short
        ):
            continue
        rim = cv2.dilate(patch.astype(np.uint8), kernel, iterations=4).astype(bool) & ~patch
        border = z[roi][rim]
        plane = _support_height(z[roi], patch, rim, top)
        if plane is None or abs(plane - support) > 4:
            continue
        yield measured, long, n, orientation, np.mean(border > top + 6) > 0.05


class MovingContactTrack:
    """Secondary depth measurements only within an active moving approach.

    Keep the original detector, ambiguity checks and motion estimator. A
    partial view can refine a previously verified trajectory but cannot
    start one, renew a long gap, or become a new descent reference. The
    independent exclusion tracker for rejected labels never uses this path.
    """

    @classmethod
    def start(cls, sensors, args, *, part=None):
        from .depth import ContactTrack, _points

        primary = ContactTrack.start(sensors, args, part=part) if part is not None else ContactTrack.start(sensors, args)
        if primary is None:
            return None
        if primary.measured_relief:
            # No partial-view extrapolation for a newly proposed non-flat
            # contact. The entire measured footprint must remain supported.
            return cls(primary, args["height"], None)
        tops = list(_visible_tops(
            _points(sensors["depth_m"]), primary.top, primary.width, primary.yaw,
            primary.samples[0][1:], 4, primary.support,
        ))
        return cls(primary, args["height"], tops[0] if len(tops) == 1 else None)

    def __init__(self, primary, height, reference):
        self.primary = primary
        self.height = height
        self.reference = reference
        self.last_full = 0
        self.last_partial = None
        self.recovered = 0
        self.rejected_obstacle = 0

    @property
    def samples(self):
        return self.primary.samples

    @property
    def measured_relief(self):
        return self.primary.measured_relief

    def confirmed(self, tick, goal):
        """Require a second observation and a fresh fix before descending or closing."""
        if not self.measured_relief or self.lost or self.ambiguous or self.obstructed:
            return False
        stamp, x, y = self.samples[-1]
        return (
            len(self.samples) >= 2 and stamp == tick
            and math.dist((x, y), (1000 * goal[0], 1000 * goal[1])) <= 5
            and abs(self.height - 1000 * goal[2]) <= 3
        )

    @property
    def obstructed(self):
        return self.primary.obstructed

    @property
    def ambiguous(self):
        return self.primary.ambiguous

    @property
    def lost(self):
        return self.primary.lost

    def measured_motion(self, tick):
        return self.primary.measured_motion(tick)

    def descent_reference(self, tick):
        if self.last_partial is not None and self.samples[-1][0] - self.last_partial < 24:
            return None
        return self.primary.descent_reference(tick)

    def observe(self, tick, sensors):
        if self.measured_relief:
            self.primary.observe(tick, sensors)
            return
        if self.lost or tick % 3:
            return
        after_partial = self.last_partial is not None and self.last_partial > self.last_full
        previous = self.measured_motion(self.samples[-1][0]) if after_partial else None
        self.primary.observe(tick, sensors)
        if self.lost:
            return
        if self.samples[-1][0] == tick:
            if previous is not None:
                stamp, origin, velocity = previous
                predicted = origin + (tick - stamp) * velocity
                if math.dist(self.samples[-1][1:], predicted) > 5:
                    # A nearby lookalike can satisfy the original search
                    # radius but contradict the pre-occlusion trajectory.
                    self.samples.pop()
                    self.primary.lost = self.primary.ambiguous = True
                    return
            self.last_full = tick
            return
        self._recover(tick, sensors)

    def _recover(self, tick, sensors):
        """Validate current measured support after a miss by the full detector."""
        import numpy as np

        from .depth import _finger_obstacle, _points

        stamp, x, y = self.samples[-1]
        if (
            self.reference is None or self.lost or self.ambiguous or self.obstructed
            or not 0 < tick - stamp <= 12 or not 0 < tick - self.last_full <= 12
            or sensors.get("depth_m") is None or not 0.070 <= sensors.get("opening", 0) <= 0.085
        ):
            return
        fit = self.measured_motion(stamp)
        if fit is None:
            return
        _, origin, velocity = fit
        predicted = origin + (tick - stamp) * velocity
        track = self.primary
        points = _points(sensors["depth_m"])
        tops = list(_visible_tops(
            points, track.top, track.width, track.yaw, (x, y), 4 + 2 * (tick - stamp), track.support
        ))
        if len(tops) > 1:
            track.lost = track.ambiguous = True
            return
        if not tops:
            return
        measured, length, n, angle, obscured = tops[0]
        _, original_length, original_n, _, _ = self.reference
        # Limit recovery to the two visibility failures in the primary
        # detector. Do not rescue a failed fit in an otherwise clear view.
        near_hand = math.dist((*measured, track.top), 1000 * np.asarray(sensors["pos"])) < 55
        if not (obscured or near_hand):
            return
        if abs(length - original_length) > 0.1 * original_length or n < 0.75 * original_n:
            return
        if _finger_obstacle(points, measured, angle, self.height, track.top) or _finger_obstacle(
            points, predicted, track.yaw, self.height, track.top
        ):
            # A partial outline cannot clear an earlier obstruction or gain
            # a fresh time stamp when the jaw corridor has conflicting data.
            self.rejected_obstacle += 1
            return
        if np.linalg.norm(measured - predicted) > 3:
            return
        self.samples.append((tick, *measured))
        if self.measured_motion(tick) is None:
            self.samples.pop()
            return
        self.recovered += 1
        self.last_partial = tick
