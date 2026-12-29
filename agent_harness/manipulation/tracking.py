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
