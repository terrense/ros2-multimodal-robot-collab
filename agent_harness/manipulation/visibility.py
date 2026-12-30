"""Optional simulated OSC startup for a missing two-finger observation."""

import numpy as np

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
