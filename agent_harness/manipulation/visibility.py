"""Optional simulated OSC startup for a missing two-finger observation."""

from collections import deque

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
        self._losses = deque(maxlen=4)
        self._visible_ticks = 0
        self.attempts = self.restored = 0
        self._reset()

    def _reset(self):
        self._status = "idle"
        self._similar = 0
        self.anchor = None
        self.ticks = 0
        self.confirming = None
        self.retreated = False
        self.unexpected_closure = False
        self._trail = []
        self._restored = False
        self._origin = None
        self._extra = False
        self._travel = np.zeros(2)
        self._measured = np.zeros(2)
        self._last = None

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

    def remember(self, s, cmd, *, drive=None):
        if not self.ticks and s.get("opening") is not None:
            pos, rot = self._pose(s)
            self._visible_ticks += 1
            if self._visible_ticks > 2 * self.LIMIT:
                self._losses.clear()
            # Only consecutive recoveries preserve a witnessed segment. Even
            # one ordinary intervening motion might have introduced a corner.
            applied = int(cmd[-1]) if drive is None else int(drive)
            if self.anchor is not None or applied > 0:
                self._trail.clear()
            self.anchor = pos, rot, self._visible(s), applied

    @staticmethod
    def _along(offset, motion):
        # The shorter segment must lie on the measured outbound path.
        length = np.linalg.norm(motion)
        if not 0.004 <= length <= 0.030:
            return False
        unit = motion / length
        distance = np.dot(offset, unit)
        return 0.004 <= distance <= length and np.linalg.norm(offset - distance * unit) <= 0.001

    def _previous(self, p, r):
        """One more measured waypoint, only after reaching the newest one."""
        if len(self._trail) < 2 or not self.retreated or self.ticks > self.LIMIT - 3:
            return None
        start, initial, gap, _ = self.anchor
        old, via = self._trail[-2:]
        if len(self._trail) == 3 and np.linalg.norm(start - old[0]) <= 0.001:
            # A separate excursion returned to the same verified waypoint.
            old, via = self._trail[:2]
        tip, attitude, opening, _ = old
        joint, middle, _, lost = via
        if (
            max(np.linalg.norm(joint - p), np.linalg.norm(joint - start)) > 0.001
            or abs(opening - gap) > 0.003
            or max((rot * r.inv()).magnitude() for rot in (initial, middle, attitude)) > 0.008
            or not self._along(joint - tip, lost - tip)
            or not self._along(start - tip, self._origin - start)
            or np.linalg.norm(tip - p) > 0.010
        ):
            return None
        VisibilityProbe._point(tip)
        return tip, attitude

    def _open_transit(self, s, receipt):
        if self.anchor is None:
            return False
        start, _, opening, drive = self.anchor
        return (
            opening >= 0.070 and drive <= 0
            and receipt.get("skill") in {"grasp", "move", "press"}
            and receipt.get("stage") in {"transit", "move", "raise"}
            and min(start[2], s["pos"][2]) >= 0.18
            and not receipt.get("contact_only") and not s.get("carried")
        )

    def conflict(self, s, receipt):
        """A stationary image can repeat a bad match on the same background edge."""
        if s.get("opening") is None or not self._open_transit(s, receipt):
            return False
        gap = self._visible(s)
        return gap < 0.070 and (
            self.unexpected_closure or self.anchor[2] - gap >= 0.015
        )

    def evidence(self):
        """Explain a visibility stop without treating it as a collision or a drop."""
        e = dict(
            status=self._status, attempts=self.attempts, restored=self.restored,
            ticks=self.ticks, retraced=self.retreated, unexpected_closure=self.unexpected_closure,
            recent_similar_losses=self._similar,
            next_check="change_view_or_path" if self._similar else "verify_two_fingers",
        )
        if self._origin is not None:
            e["observed_loss_delta_mm"] = np.rint(1000 * (self._origin - self.anchor[0])).astype(int).tolist()
        e["opening_mm"] = self._confirmed_mm if self._status == "restored" else None
        return e

    def _remember_loss(self, p):
        start = self.anchor[0]
        delta = p - start
        length = np.linalg.norm(delta)
        if not 0.004 <= length <= 0.03:
            return
        direction = delta / length
        # Only actual losses near the same observed origin and along the
        # same measured direction count. Never generalize across the workspace.
        self._similar = sum(bool(
            np.linalg.norm(origin - start) <= 0.030 and direction @ prior >= 0.95
        ) for origin, prior in self._losses)
        self._losses.append((start, direction))

    def step(self, s, receipt):
        """Return a neutral or retracing control, or None to resume a fresh frame."""
        try:
            return self._recover(s, receipt)
        except ValueError:
            if self._status != "exhausted":
                self._status = "aborted"
            raise

    def _recover(self, s, receipt):
        if self.anchor is None:
            raise ValueError("missing confirmed camera pose")
        p, r = self._pose(s)
        if not self.ticks:
            self._origin = p
            self._status = "reacquiring"
            self._visible_ticks = 0
            self.attempts += 1
            if s.get("opening_source") == "occluded" and self._open_transit(s, receipt):
                self._remember_loss(p)
        if self._last is not None:
            prev, rot = self._last
            self._measured += (np.linalg.norm(p - prev), (r * rot.inv()).magnitude())
        self._last = p, r
        start, initial, _, _ = self.anchor
        free = self._open_transit(s, receipt)
        # Drop older waypoints after any off-axis excursion during this
        # retrace. Maintaining the ordinary last-pose hold is still possible.
        path = self._origin - start
        progress = np.clip(np.dot(p - start, path) / max(np.dot(path, path), 1e-12), 0, 1)
        if (not free or np.linalg.norm(p - start - progress * path) > 0.001
                or (initial * r.inv()).magnitude() > 0.008):
            self._trail.clear()
        cmd = np.zeros(7)
        if self.conflict(s, receipt) or (
            self.unexpected_closure and s["opening"] is not None and self._visible(s) < 0.070
        ):
            # A visible contradiction is not permission to move. Only an actual
            # missing frame can enter the bounded, separately guarded retrace.
            self.unexpected_closure = True
            self.confirming = None
        elif s["opening"] is not None:
            gap = self._visible(s)
            if self.confirming is not None and abs(gap - self.confirming) <= 0.003:
                first, rot = self._candidate
                if (
                    free and self.retreated and not self._extra
                    and min(gap, self.confirming) >= 0.070 and first[2] >= 0.18
                    and np.linalg.norm(first - p) <= 0.001
                    and (rot * r.inv()).magnitude() <= 0.008
                ):
                    VisibilityProbe._point(p)
                    self._trail = self._trail[-2:] + [(p, r, gap, self._origin)]
                    self._restored = True
                self._status = "restored"
                self._confirmed_mm = round(float(gap) * 1000)
                self.restored += 1
                return None
            self.confirming = gap
            self._candidate = p, r
        else:
            if s.get("opening_source") != "occluded":
                raise ValueError("unknown aperture source")
            self.confirming = None
            if self.ticks >= 1 and free and not self._extra:
                dp = start - p
                dr = (initial * r.inv()).as_rotvec()
                d, a = float(np.linalg.norm(dp)), float(np.linalg.norm(dr))
                if d > 0.030 or a > 0.15:
                    raise ValueError("excessive displacement while occluded")
                for point in (start, p):
                    VisibilityProbe._point(point)
                if d <= 0.001 and a <= 0.008:
                    waypoint = self._previous(p, r)
                    if waypoint is not None:
                        dp = waypoint[0] - p
                        dr = (waypoint[1] * r.inv()).as_rotvec()
                        d, a = np.linalg.norm(dp), np.linalg.norm(dr)
                        self._extra = True
                if d > 0.001 or a > 0.008:
                    fraction = min(1.0, 0.010 / max(d, 1e-8), 0.055 / max(a, 1e-8))
                    delta = np.array([d, a]) * fraction
                    total = np.maximum(self._travel, self._measured) + delta
                    if total[0] <= 0.03000001 and total[1] <= 0.15000001:
                        self._travel += delta
                        cmd[:3] = dp * fraction / 0.05
                        cmd[3:6] = dr * fraction / 0.3
                        self.retreated = True
        if self.ticks >= self.LIMIT:
            self._status = "exhausted"
            raise ValueError("visual recovery exhausted")
        self.ticks += 1
        return cmd

    def clear(self):
        trail = self._trail if self._restored else []
        self._reset()
        self._trail = trail
