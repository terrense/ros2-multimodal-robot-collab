"""Optional simulated OSC startup for a missing two-finger observation."""

import numpy as np
from scipy.spatial.transform import Rotation

from . import rig


class VisibilityProbe:
    """Follow a calibrated visibility request while preserving the drive targets."""

    STEP = 0.025
    TRAVEL = 0.24
    LIMIT = 20
    HOLD_TOL = 0.008

    def __init__(self):
        self.start = self.goal = self.previous = None
        self.steps = self.stale = 0
        self.holds = 0
        self.spent = 0.0
        self.finished = False

    @staticmethod
    def _point(value):
        p = np.asarray(value, dtype=float)
        if p.shape != (3,) or not np.isfinite(p).all():
            raise ValueError("invalid observation pose")
        for v, (lo, hi) in zip(p, rig.LIMITS, strict=True):
            if not lo <= v * 1000 <= hi:
                raise ValueError("observation pose outside workspace")
        if p[2] < 0.18:
            raise ValueError("insufficient height for visibility motion")
        return p.copy()

    def _observe(self, sensors):
        here = self._point(sensors["pos"])
        if self.start is not None:
            if max(abs((here - self.start)[[0, 2]])) > self.HOLD_TOL:
                raise ValueError("visibility motion drift")
            progress = abs(self.previous[1]) - abs(here[1])
            if progress < -0.002 or abs(here[1] - self.previous[1]) > self.STEP + self.HOLD_TOL:
                raise ValueError("unexpected lateral response")
            self.stale = self.stale + 1 if progress < 0.001 else 0
            self.spent += abs(here[1] - self.previous[1])
            if self.spent > self.TRAVEL + 1e-6:
                raise ValueError("lateral travel limit")
        self.previous = here
        return here

    def step(self, sensors):
        if self.finished:
            raise ValueError("opening lost after initialization")
        if sensors.get("opening_source") != "unobserved" or sensors["opening"] is not None:
            raise ValueError("inconsistent missing aperture")
        if self.steps >= self.LIMIT:
            raise ValueError("observation control limit")
        here = self._observe(sensors)
        goal = self._point(sensors["observation_target"])
        if sensors.get("observation_hold") is True:
            if (
                self.start is None
                or self.holds >= 3
                or not np.allclose(goal, self.goal, rtol=0, atol=1e-6)
                or abs(here[1] - goal[1]) > 0.006
            ):
                raise ValueError("invalid visibility hold")
            self.steps += 1
            self.holds += 1
            return np.zeros(7)
        if self.holds:
            raise ValueError("cannot move during visibility confirmation")
        if self.start is None:
            self.start, self.goal = here, goal
        if (
            max(abs((goal - here)[[0, 2]])) > self.HOLD_TOL
            or abs(goal[1] - self.goal[1]) > self.HOLD_TOL
            or goal[1] * here[1] < 0
            or abs(goal[1]) >= abs(here[1])
            or abs(goal[1] - self.start[1]) > self.TRAVEL + 1e-6
        ):
            raise ValueError("invalid lateral visibility target")
        if self.stale >= 4:
            raise ValueError("visibility motion stalled")
        advance = min(self.STEP, abs(self.goal[1] - here[1]), self.TRAVEL - self.spent)
        if advance < 0.001 or abs(here[1]) <= abs(self.goal[1]):
            raise ValueError("observation target reached without visible fingers")
        command = np.zeros(7)
        command[1] = np.copysign(advance / 0.05, -here[1])
        self.steps += 1
        return command

    def confirm(self, sensors):
        if self.steps:
            self._observe(sensors)
            if self.holds and abs(self.previous[1] - self.goal[1]) > 0.006:
                raise ValueError("drift during visibility confirmation")
            gap = sensors["opening"]
            if not np.isfinite(gap) or not 0 <= gap <= 0.096:
                raise ValueError("invalid observed aperture")
            if sensors.get("opening_source") != "two_view_rgb_estimate":
                raise ValueError("missing two-finger evidence")
        self.finished = True


class CameraRecovery:
    """A short observation gap may interrupt a skill, never invent a measurement."""

    LIMIT = 7

    def __init__(self):
        self.anchor = None
        self.ticks = 0
        self.confirming = None
        self.retreated = False

    @staticmethod
    def _pose(s):
        p = np.asarray(s["pos"], dtype=float)
        q = np.asarray(s["quat"], dtype=float)
        if (
            p.shape != (3,) or q.shape != (4,)
            or not np.isfinite(p).all() or not np.isfinite(q).all()
            or abs(float(np.linalg.norm(q)) - 1) > 0.001
        ):
            raise ValueError("invalid camera recovery pose")
        return p.copy(), Rotation.from_quat(q)

    def _visible(self, s):
        gap = s["opening"]
        if s.get("opening_source") != "two_view_rgb_estimate" or not 0 <= gap <= 0.096:
            raise ValueError("invalid visible gap")
        return gap

    def remember(self, s, cmd):
        if not self.ticks and s.get("opening") is not None:
            pos, rot = self._pose(s)
            self.anchor = pos, rot, self._visible(s), int(cmd[-1])

    def step(self, s, receipt):
        """Return a neutral or retracing control, or None to resume a fresh frame."""
        if self.anchor is None:
            raise ValueError("missing confirmed camera pose")
        p, r = self._pose(s)
        cmd = np.zeros(7)
        if s["opening"] is not None:
            gap = self._visible(s)
            if self.confirming is not None and abs(gap - self.confirming) <= 0.003:
                return None
            self.confirming = gap
        else:
            if s.get("opening_source") != "occluded":
                raise ValueError("unknown aperture source")
            self.confirming = None
            start, initial, gap, drive = self.anchor
            # With a possible load or near the table, only preserve setpoints.
            # Retrace at most the last observed high, open-handed free motion.
            if (
                self.ticks >= 1 and gap >= 0.070 and drive <= 0
                and receipt.get("skill") in {"grasp", "move"}
                and receipt.get("stage") in {"transit", "move", "raise"}
                and min(start[2], p[2]) >= 0.18
            ):
                dp = start - p
                dr = (initial * r.inv()).as_rotvec()
                d, a = float(np.linalg.norm(dp)), float(np.linalg.norm(dr))
                if d > 0.030 or a > 0.15:
                    raise ValueError("excessive displacement while occluded")
                for point in (start, p):
                    VisibilityProbe._point(point)
                if d > 0.001 or a > 0.008:
                    fraction = min(1.0, 0.010 / max(d, 1e-8), 0.055 / max(a, 1e-8))
                    cmd[:3] = dp * fraction / 0.05
                    cmd[3:6] = dr * fraction / 0.3
                    self.retreated = True
        if self.ticks >= self.LIMIT:
            raise ValueError("visual recovery exhausted")
        self.ticks += 1
        return cmd

    def clear(self):
        self.__init__()
