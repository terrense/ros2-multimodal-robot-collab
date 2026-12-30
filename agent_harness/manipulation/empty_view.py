"""Optional startup dwell on an empty, depth-observed work surface."""

import math
import os

import numpy as np

from . import rgb, rig
from .arm import Arm


class EmptyViewHold:
    """One initial dwell only. Any change hands the current frame to the planner.

    A zero OSC vector leaves the jaw drive unchanged. It consumes a real
    control tick even when no language query or arm motion is dispatched.
    Never wait through a grasp, a tracking loss or an interrupted transport.
    """

    @classmethod
    def configured(cls, horizon):
        raw = os.environ.get("RUA_EMPTY_VIEW_HOLD_STEPS", "0")
        if not raw.isascii() or not raw.isdecimal():
            raise ValueError("RUA_EMPTY_VIEW_HOLD_STEPS must be a nonnegative integer")
        requested = int(raw)
        # Leave at least a third of the original control horizon and a
        # minimum movement allowance. Short episodes skip this feature.
        reserve = max(120, (horizon + 2) // 3)
        limit = min(requested, horizon - reserve)
        return cls(limit, reserve) if limit > 0 else None

    def __init__(self, limit, reserve):
        self.limit = limit
        self.reserve = reserve
        self.steps = 0
        self.anchor = None
        self.reason = None

    def _stop_reason(self, s, remaining):
        if self.steps >= self.limit or remaining <= self.reserve:
            return "budget"
        gap = s.get("opening")
        if (
            gap is None
            or not Arm.OPEN_MM <= gap * 1000 <= 100
            or s.get("opening_source") is not None
        ):
            return "jaw"
        depth = s.get("depth_m")
        if (
            not isinstance(depth, np.ndarray)
            or depth.shape != (256, 256)
            or depth.dtype != np.float32
            or np.count_nonzero((depth > 0) & (depth < 20)) < depth.size // 8
        ):
            return "depth"
        point = np.asarray(s["pos"], dtype=float) * 1000
        quat = np.asarray(s["quat"], dtype=float)
        if (
            point.shape != (3,)
            or quat.shape != (4,)
            or not np.isfinite(point).all()
            or not np.isfinite(quat).all()
            or not math.isclose(float(np.linalg.norm(quat)), 1.0, abs_tol=0.001)
        ):
            raise ValueError("invalid hold pose")
        if point[2] < 150 or any(
            not lo + rig.XY_TOL_MM <= p <= hi - rig.XY_TOL_MM
            for p, (lo, hi) in zip(point, rig.LIMITS, strict=True)
        ):
            return "clearance"
        quat = quat / np.linalg.norm(quat)
        if self.anchor is None:
            self.anchor = point, quat, gap
        start, orientation, opening = self.anchor
        if (
            np.linalg.norm(point - start) > rig.XY_TOL_MM
            or abs(np.dot(quat, orientation)) < math.cos(math.radians(3) / 2)
            or abs(gap - opening) > 0.003
        ):
            return "drift"
        # Apply the same public RGB/depth front end as the normal decision.
        # Even a weak region merits an immediate look by the full planner.
        current, _ = rgb.observe(s)
        if current["carried"]:
            return "possible_load"
        if current["regions"]:
            return "region"
        return None

    def step(self, s, remaining):
        if self.reason is not None:
            return None
        self.reason = self._stop_reason(s, remaining)
        if self.reason is not None:
            return None
        self.steps += 1
        return np.zeros(7)
