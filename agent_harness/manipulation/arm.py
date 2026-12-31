"""Bounded OSC skills. All progress checks use the public end-effector sensors."""

from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation

from . import feedback, motion_evidence, rig
from .tracking import OpeningTracker
from .vision import locate


class _Stop(Exception):
    """An interrupted motion must never fall through to the next gripper command."""


def _millimetres(x):
    return np.rint(np.asarray(x) * 1000).astype(int).tolist()


class Arm:
    # Finger-pad-scale tolerances, relative to the working surface. A low
    # requested centre is raised to leave clearance for the fingertips.
    XY_TOL = rig.XY_TOL_MM / 1000
    Z_TOL = 0.006
    ROT_TOL = 0.06
    MIN_GRASP_Z = 0.021
    STALL_STEPS = 6
    SETTLE_STEPS = 4  # Additional stall grace only, never extend the stage or skill budget.
    REPOSITION_XY = 0.010
    EMPTY_MM = 5
    OPEN_MM = 70
    CLOSE_SETTLE_STEPS = 5

    def __init__(self, *, ramped_lift=False, allow_press=False):
        if type(ramped_lift) is not bool:
            raise TypeError("ramped_lift must be a boolean")
        if type(allow_press) is not bool:
            raise TypeError("allow_press must be a boolean")
        self.ramped_lift = ramped_lift
        self.allow_press = allow_press
        self.grip = -1
        self.contact_only = False
        self.yaw = 0
        self._report = {}
        self._track = None
        self._part = None
        self._requested_label = self._last_label = None
        self._fixed_attitude = None
        self._hidden_path = self._avoid_path = None

    def receipt(self):
        """Detached integer telemetry. 'reached' does not imply task success."""
        record = deepcopy(self._report)
        if record:
            record["motion_evidence"] = motion_evidence.describe(record)
        return record

    def _orientation_error(self, s):
        ref = self._fixed_attitude
        if ref is None:
            ref = Rotation.from_euler("z", self.yaw, degrees=True) * Rotation.from_quat([1, 0, 0, 0])
        return (ref * Rotation.from_quat(s["quat"]).inv()).as_rotvec()

    @staticmethod
    def measured_yaw(s):
        """Work-frame yaw is meaningful only near the calibrated downward pose."""
        matrix = Rotation.from_quat(s["quat"]).as_matrix()
        if matrix[2, 2] > -np.cos(0.055):
            return None
        return round(float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0]))))

    def _read(self, s):
        actual = _millimetres(s["pos"])
        if self._report.get("stage") == "turn":
            self._report["measured_yaw"] = self.measured_yaw(s)
        self._report.update(
            actual_mm=actual,
            error_mm=[x - y for x, y in zip(self._report["target_mm"], actual, strict=True)],
            orientation_error_mrad=round(float(np.linalg.norm(self._orientation_error(s))) * 1000),
            opening_mm=round(float(s["opening"]) * 1000),
        )

    def _stage(self, s, stage, goal):
        if (stage in {"move", "raise"} and s.get("absolute_pose_servo") is True) or (
            self._report["skill"] == "press" and stage in {"raise", "retreat"}
        ):
            # A translation in a calibrated pose interface has no implicit
            # wrist target. Do not sweep through the camera's line of sight.
            self._fixed_attitude = Rotation.from_quat(s["quat"])
        else:
            self._fixed_attitude = None
        if stage != self._report.get("stage") or stage == "guard":
            self._report.pop("residuals_mm_mrad", None)
            self._report["stage_goal_mm"] = _millimetres(goal)
        self._report.update(stage=stage, target_mm=_millimetres(goal))
        self._read(s)

    def visibility_tick(self):
        """Account for a camera recovery tick without reading a fictitious gap."""
        self._require(1)
        self._report["steps"] += 1
        stages = self._report["stage_steps"]
        stages["visibility"] = stages.get("visibility", 0) + 1

    def interrupt_for_visibility(self, s, evidence=None):
        """The servo moved back to a verified viewpoint. Replan from this pose."""
        self._read(s)
        self._report.pop("residuals_mm_mrad", None)
        self._report.update(status="blocked", visibility_retreat=True)
        if evidence:
            self._report["visibility"] = deepcopy(evidence)
            if (
                evidence.get("status") == "restored" and evidence.get("recent_similar_losses")
                and self._report["opening_mm"] >= self.OPEN_MM
                and self._report["stage"] in {"transit", "move"}
            ):
                self._hidden_path = (
                    self._report["stage"], self._report["actual_mm"], self._report["target_mm"],
                    self.yaw, evidence.get("observed_loss_delta_mm")
                )

    def _repeats_hidden_path(self, s, stage):
        # Refuse only the immediate replay of a repeatedly hidden approach.
        # A view change, different hand target or new approach remains possible.
        if self._avoid_path is None or s.get("absolute_pose_servo") is not True:
            return False
        previous, start, goal, yaw, loss = self._avoid_path
        if (
            previous != stage
            or np.linalg.norm(np.subtract(start, self._report["actual_mm"])) > 5
            or np.linalg.norm(np.subtract(goal, self._report["target_mm"])) > 8
        ):
            return False
        if yaw == self.yaw:
            return True
        # Changing the final grasp yaw alone still crosses the same lost
        # segment on a long approach. An explicit turn remains available.
        if stage != "transit" or self._report["skill"] != "grasp" or loss is None:
            return False
        travel = np.subtract(goal, start)
        length = np.linalg.norm(loss)
        return (
            0 < 2 * length <= np.linalg.norm(travel[:2])
            and travel @ loss >= 0.95 * np.linalg.norm(travel) * length
        )

    def _confirm_relief(self, goal):
        if getattr(self._track, "measured_relief", False) and not self._track.confirmed(
            self._report["steps"], goal
        ):
            self._report["relief_unconfirmed"] = True
            raise _Stop("blocked")

    def _verify_part(self, s, *, closing):
        if self._part is None:
            return
        from .part_skill import wrist_check

        current = self._track.primary.part
        check = wrist_check(s, current, self.measured_yaw(s), closing=closing)
        self._report["part_at_closure" if closing else "part_at_hover"] = check
        if check["reason"] != "verified":
            self._report["relief_unconfirmed"] = True
            raise _Stop("blocked")

    def _left(self):
        return np.inf if self._budget is None else self._budget - self._report["steps"]

    def _require(self, steps):
        if self._left() < steps:
            raise _Stop("insufficient_budget")

    def _send(self, cmd, *, confirming_open=False):
        self._require(1)
        self._report["steps"] += 1
        if cmd[-1]:
            self._report["grip_changed"] |= self.grip != int(cmd[-1])
            self.grip = int(cmd[-1])
        s = yield cmd
        if self._report["skill"] == "press" and not self._press_sample(s):
            self._report["press_sensor_interrupted"] = True
            if self._report["stage"] == "guard":
                # The request was already rejected. Its single neutral tick
                # has no next phase and must not consume another control.
                return s
            raise _Stop("blocked")
        self._read(s)
        # Count only fresh responses. A stage may recur after wrist correction.
        counts = self._report["stage_steps"]
        stage = self._report["stage"]
        counts[stage] = counts.get(stage, 0) + 1
        if self._report["skill"] == "press":
            if stage != "guard" and s.get("carried"):
                raise _Stop("blocked")
            if stage in {"close", "open"} and max(map(abs, self._report["error_mm"])) > 10:
                raise _Stop("blocked")
            if (
                stage in {"raise", "transit"} and not confirming_open
                and self._report["opening_mm"] < self.OPEN_MM
            ):
                if (
                    s.get("opening_source") != "two_view_rgb_estimate" or self.grip != -1
                    or self._report["grip_changed"] or s["pos"][2] < 0.180
                    or self._report.get("press_open_checks") or self._left() < 2
                ):
                    raise _Stop("open_unconfirmed")
                # One visual outlier while crossing at clearance is not a
                # load or a release request. Stop all six axes, retain the
                # drive, and demand two fresh and consistent open readings.
                origin = np.asarray(s["pos"]).copy()
                attitude = Rotation.from_quat(s["quat"])
                gaps = []
                self._report["press_open_checks"] = gaps
                for _ in range(2):
                    s = yield from self._send(np.zeros(7), confirming_open=True)
                    gaps.append(self._report["opening_mm"])
                    if (
                        s.get("opening_source") != "two_view_rgb_estimate"
                        or gaps[-1] < self.OPEN_MM or max(gaps) - min(gaps) > 3
                        or s["pos"][2] < 0.180
                        or np.linalg.norm(s["pos"] - origin) > 0.010
                        or (attitude * Rotation.from_quat(s["quat"]).inv()).magnitude() > 0.060
                    ):
                        raise _Stop("open_unconfirmed")
            if stage == "retreat" and self._report["opening_mm"] > self.EMPTY_MM:
                raise _Stop("close_unconfirmed")
        if self.contact_only and stage == "wait":
            gap = self._report["opening_mm"]
            if not self.EMPTY_MM < gap < self.OPEN_MM:
                self.contact_only = False
                self._report["contact_lost"] = True
                raise _Stop("empty_closure" if gap <= self.EMPTY_MM else "close_unconfirmed")
        if self._requested_label and stage == "descend" and self._report["skill"] == "grasp":
            self._check_label(s)
        if self._track is not None and stage in {"raise", "transit", "descend"}:
            self._track.observe(self._report["steps"], s)
            for field in ("recovered", "rejected_obstacle"):
                if count := getattr(self._track, field, 0):
                    self._report["track_" + field] = count
            if self._track.ambiguous:
                self._report["track_ambiguous"] = True
                raise _Stop("blocked")
            if stage in {"transit", "descend"} and self._track.obstructed >= 2:
                self._report["finger_obstacle"] = True
                raise _Stop("blocked")
        return s

    def _check_label(self, s):
        """Two consecutive reads during an aligned approach may veto closing."""
        from .printed_label import read_digit

        images = s.get("images")
        aligned = np.linalg.norm(self._report["error_mm"][:2]) <= 15
        seen = read_digit(images[1]) if aligned and images is not None and len(images) > 1 else None
        if seen is not None and seen == self._last_label:
            self._report["label_read_tick"] = self._report["steps"]
            if seen != self._requested_label:
                self._report["label_conflict"] = True
                raise _Stop("blocked")
        self._last_label = seen

    @staticmethod
    def _check_bounds(goal):
        lo, hi = np.asarray(rig.LIMITS).T / 1000
        if not np.all(np.isfinite(goal)):
            raise ValueError("non-finite goal")
        if np.any(goal < lo - 1e-9) or np.any(goal > hi + 1e-9):
            raise _Stop("out_of_bounds")

    @staticmethod
    def _travel_steps(start, end):
        # Conservative lower estimate for a planning hint, never a guarantee.
        return 2 + int(np.ceil(np.max(np.abs(np.subtract(start, end))) / 0.020))

    def target(self, s, xyz, limit=36, *, stage="move", reserve=0, grip=None, follow=None):
        goal = np.asarray(xyz, dtype=float)
        self._stage(s, stage, goal)
        self._check_bounds(goal)
        window = motion_evidence.ResidualWindow(self._report["target_mm"])
        self._report.update(window.export())
        if (
            self._report["steps"] == 0 and self._track is None and follow is None
            and not s.get("carried") and self.grip <= 0
            and self._report["opening_mm"] >= self.OPEN_MM
            and self._repeats_hidden_path(s, stage)
        ):
            self.yaw = self._avoid_path[3]
            self._report["visibility_path_repeated"] = True
            raise _Stop("blocked")
        # Slow down on final approach with a possible payload. Two samples
        # inside tolerance can still reflect a fast crossing, not a hold.
        # A view adjustment can carry the same load as an explicit release.
        # Only arm the guard for a free move when closure was commanded and
        # the *starting* aperture is consistent with retaining something.
        gap = self._report["opening_mm"]
        initial_gap = gap
        loaded_move = (
            stage in {"move", "turn"} and self.grip >= 0 and self.EMPTY_MM < gap < self.OPEN_MM
        )
        placing = self._report["skill"] == "release" or loaded_move
        if loaded_move:
            self._report["guarded_move"] = True
        previous_pos = None
        stable = 0
        best, stale = np.inf, 0
        previous, closing, grace = None, 0, 0
        lifting = stage == "lift"
        if lifting:
            start_z = last_z = float(s["pos"][2])
            rising = 0
            recent_gaps = []
            brake = 0
            intentional_hold = False
            held_samples = 0
            # Sample zero is closure. The next entries are measured replies.
            self._report["lift_z_gap_mm"] = []
            self._report["ramped_lift"] = self.ramped_lift
            witness = motion_evidence.LiftWitness(s)
        # Rate-limited joints may need longer on a tall approach. Permit one
        # bounded extension only while fresh samples show actual progress.
        cap = limit
        residuals = []
        for n in range(2 * limit + 1):
            if follow is None and stage == "transit" and self._track is not None:
                # Once the selected patch has a reliable velocity, stop
                # chasing the original waypoint. Keep the same clearance.
                tick = self._report["steps"]
                estimate = self._track.measured_motion(tick)
                if estimate is not None:
                    follow = estimate
                    self._report["track_start_tick"] = tick
                    self._report["track_samples"] = len(self._track.samples)
                    self._report["velocity_um_per_tick"] = _millimetres(estimate[2])
                    best, stale, stable = np.inf, 0, 0
            if follow is not None:
                # A short lead covers the final settling samples and initial
                # finger travel. Stop extrapolating through long occlusions.
                tick = self._report["steps"]
                current = self._track.measured_motion(tick)
                if current is not None:
                    follow = current
                self._follow = follow
                stamp, center, velocity = follow
                predicted = center + (tick - stamp + 3) * velocity
                correction = predicted - self._track.samples[0][1:]
                age = tick - stamp
                # The absolute correction is still measured from the original
                # pick. The descent guard can use a freshly verified hover fix.
                delta = correction if self._descent_origin is None else predicted - self._descent_origin
                shift = float(np.linalg.norm(delta))
                if age > 18 or shift > 95:
                    # Keep correction_mm as the last accepted offset. The
                    # rejected request can hit either guard, or both.
                    self._report.update(
                        track_expired=True,
                        track_age_ticks=age,
                        rejected_shift_um=round(1000 * shift),
                        track_stale=age > 18,
                        track_shift_exceeded=shift > 95,
                    )
                    raise _Stop("blocked")
                goal[:2] = predicted / 1000
                self._check_bounds(goal)
                self._stage(s, stage, goal)
                self._report["correction_mm"] = [*np.rint(correction).astype(int).tolist(), 0]
            window.observe(self._report)
            self._report.update(window.export())
            if lifting:
                z = float(s["pos"][2])
                rising = rising + 1 if z - last_z >= 0.0003 else 0
                last_z = z
                if n <= 24:
                    self._report["lift_z_gap_mm"].append(
                        [self._report["actual_mm"][2], self._report["opening_mm"]]
                    )
            if placing or lifting:
                # A transient loss can disappear by the endpoint. Preserve the
                # first contradictory measurement and stop before the next tick.
                gap = self._report["opening_mm"]
                self._report["min_gap_mm"] = min(gap, self._report.get("min_gap_mm", gap))
                if not self.EMPTY_MM < gap < self.OPEN_MM:
                    self._report["transport_gap_lost"] = True
                    raise _Stop("empty_closure" if gap <= self.EMPTY_MM else "close_unconfirmed")
            if lifting:
                rise_mm = round((z - start_z) * 1000)
                witness.observe(s, rise_mm)
                self._report["co_motion"] = witness.result()
                # A rapidly shrinking aperture *inside* the admissible range
                # can precede an empty close. Use a short window so that slow
                # compression or a one-mm quantisation step cannot latch it.
                # Maintain finger effort, remeasure, then resume in two steps.
                # This is not a grasp classifier. Keep the ordinary stall,
                # empty-close, progress and skill budget checks in force.
                recent_gaps.append(gap)
                recent_gaps = recent_gaps[-3:]
                drop = max(recent_gaps) - gap
                if drop >= max(3, (initial_gap + 11) // 12) and gap < recent_gaps[-2]:
                    brake = 4
                    self._report.setdefault(
                        "lift_brake_at_mm", [self._report["actual_mm"][2], gap]
                    )
                elif (
                    not self._report.get("lift_brake_at_mm") and 0 <= rise_mm <= 30
                    and len(recent_gaps) == 3 and recent_gaps[0] > recent_gaps[1] > gap
                    and initial_gap - gap >= max(4, (initial_gap + 4) // 5)
                ):
                    # A slow but sustained squeeze can escape the three-frame
                    # drop test. Use the existing bounded settle/brake envelope.
                    brake = 4
                    self._report["lift_brake_at_mm"] = [self._report["actual_mm"][2], gap]
                    self._report["cumulative_gap_brake"] = True
                if brake:
                    stable = 0
            dp = goal - s["pos"]
            dr = self._orientation_error(s)
            angle = float(np.linalg.norm(dr))
            near = (
                np.linalg.norm(dp[:2]) <= self.XY_TOL
                and abs(dp[2]) <= self.Z_TOL
                and angle <= self.ROT_TOL
            )
            open_approach = (
                self._report["skill"] == "grasp" and stage in {"transit", "descend"}
                and self._track is None and follow is None
                and not self.contact_only and not s.get("carried")
                and not s.get("absolute_pose_servo")
                and (self.grip if grip is None else grip) == -1
                and self._report["opening_mm"] >= self.OPEN_MM
            )
            if placing or open_approach:
                travel = s["pos"] - previous_pos if previous_pos is not None else np.zeros(3)
                if placing and np.linalg.norm(travel) > 0.003:
                    stable = 0
                previous_pos = np.asarray(s["pos"]).copy()
            else:
                previous_pos = None
            stable = stable + 1 if near else 0
            if stable >= 2:
                return s
            if (
                not near and stage in {"transit", "move"} and not placing and not self.contact_only
                and follow is None and self._track is None and not s.get("carried")
                and self._report["opening_mm"] >= self.OPEN_MM and window.separating()
            ):
                self._report["pose_separating"] = True
                raise _Stop("blocked")
            # Account for a turn in place as progress. A stationary or oscillating
            # pose outside tolerance cannot be converted into a completed phase.
            distance = float(np.linalg.norm(dp)) + 0.05 * angle
            residuals.append(distance)
            if distance < best - 0.001:
                best, stale = distance, 0
            elif lifting and intentional_hold and held_samples < 8:
                # The preceding translation and rotation request was zero.
                # A stationary reply is expected. Do not purchase unlimited
                # stall grace or reset any genuine previous failed advances.
                # The lift cap, global budget and gap guards count every tick.
                held_samples += 1
                self._report["lift_hold_samples"] = held_samples
            else:
                stale += 1
            # After overshoot the best-ever sample can be a single pass
            # through the goal. Allow a short return toward it only for free
            # travel, with two consecutive measurable decreases. This never
            # accepts the pose or relaxes the contact/rotation tolerances.
            closing = closing + 1 if previous is not None and previous - distance >= 0.0003 else 0
            previous = distance
            if not near and stale >= self.STALL_STEPS:
                if (
                    stage not in {"transit", "move"}
                    or distance > 3 * self.Z_TOL
                    or closing < 2
                    or grace >= self.SETTLE_STEPS
                ):
                    raise _Stop("blocked")
                grace += 1
                self._report["settling_steps"] = self._report.get("settling_steps", 0) + 1
            if n == cap:
                approaching = stage == "transit" and distance <= 0.030
                # A rate-limited arm carrying a load can still be far from
                # its receiver. Estimate time to settle from six measured
                # ticks. A static hand, retreat, or shrinking grip cannot
                # purchase more travel. Keep the downstream step reserve.
                extra = 0
                if (
                    placing and stage == "transit" and cap == limit
                    and len(residuals) >= 7 and closing >= 6
                    and initial_gap - self._report["min_gap_mm"] <= 2
                    and 0.030 < distance <= 0.090
                ):
                    speed = (residuals[-7] - distance) / 6
                    eta = int(np.ceil(distance / speed)) + 5
                    if eta <= min(limit, 30, self._left() - reserve):
                        extra = eta
                        self._report["transit_eta_steps"] = eta
                extend = extra or approaching or stage == "descend" or (lifting and rising >= 3)
                if not extend or cap != limit or closing < 3:
                    raise _Stop("timeout")
                cap += extra or (min(limit, 12) if approaching else limit)
                self._report["extended_" + ("descent" if stage == "descend" else stage)] = True
            self._require(1 + reserve)
            gain = 18 if placing else 36
            if placing and stage in {"transit", "move"}:
                # Brake a moving load before the pose gate. Subtract up to
                # two measured steps along the approach, never more than
                # 10 mm or the residual itself. Never accelerate a retreat.
                distance_left = float(np.linalg.norm(dp))
                if distance_left > 0:
                    toward = float(np.dot(travel, dp)) / distance_left
                    brake = min(0.010, distance_left, 2 * max(0, toward))
                    dp = dp * (1 - brake / distance_left)
            if stage == "descend" and not placing:
                # At 50 mm per full OSC command, gain 36 can request 1.8 times
                # the remaining displacement. Taper to 0.9 near contact. Keep
                # the same pose gates, stall logic, and two-sample acceptance.
                blend = np.clip((np.linalg.norm(dp) - 0.010) / 0.020, 0, 1)
                gain = 18 * (1 + blend)
            cmd = np.r_[
                np.clip(dp * gain, -1, 1),
                np.clip(dr * 3, -0.6, 0.6),
                self.grip if grip is None else grip,
            ]
            if open_approach and not near and np.linalg.norm(dp) <= 0.050:
                # Subtract up to two measured ticks on each approaching axis.
                # Preserve lateral corrections during a fast descent. Keep at
                # least a quarter of the residual and never reverse the drive.
                toward = np.sign(dp) * travel
                reduction = np.minimum(0.020, np.minimum(2 * toward, 0.75 * np.abs(dp)))
                damped = dp - np.sign(dp) * np.where(toward >= 0.001, reduction, 0.0)
                translation = np.clip(damped * gain, -1, 1)
                if not np.array_equal(cmd[:3], translation):
                    cmd[:3] = translation
                    self._report["approach_brakes"] = self._report.get("approach_brakes", 0) + 1
            if s.get("absolute_pose_servo") is True:
                # A positional servo can apply almost the full displacement
                # in one sample. Never ask for 1.8 times the residual on a
                # free move. Limit the *vector*, including diagonal motion.
                cmd[:3] = dp * min(gain, 16)
                cmd[:3] *= 0.36 / max(0.36, float(np.linalg.norm(cmd[:3])))
                cmd[3:6] *= 0.30 / max(0.30, float(np.linalg.norm(cmd[3:6])))
            if placing and stage in {"transit", "move"} and min(initial_gap, gap) <= 12:
                # A thin pinch has little measurable margin before the
                # empty threshold. Bound lateral acceleration by *observed*
                # arm travel and brake again if the pads are converging.
                speed = float(np.linalg.norm(travel[:2]))
                ceiling = min(0.55, 0.14 + 32 * speed)
                if gap < initial_gap:
                    ceiling = min(ceiling, 0.18)
                lateral = float(np.linalg.norm(cmd[:2]))
                if lateral > ceiling:
                    cmd[:2] *= ceiling / lateral
                    self._report["thin_load_brakes"] = self._report.get("thin_load_brakes", 0) + 1
            if lifting and self.ramped_lift:
                # Bound translation by measured rise, so delayed observations
                # cannot accelerate the launch. On a 50 mm OSC scale, request
                # 5 mm initially and at most 12.5 mm until 30 mm above closure.
                rise = max(0.0, z - start_z)
                ceiling = min(1.0, 0.10 + 5 * rise + 12 * max(0.0, rise - 0.030))
                norm = np.linalg.norm(cmd[:3])
                if norm > ceiling:
                    cmd[:3] *= ceiling / norm
            intentional_hold = lifting and brake >= 3
            if lifting and brake:
                ceiling = (0.35, 0.15, 0.0, 0.0)[brake - 1]
                norm = np.linalg.norm(cmd[:6])
                if norm > ceiling:
                    cmd[:6] *= ceiling / norm
                brake -= 1
                self._report["lift_brake_steps"] = self._report.get("lift_brake_steps", 0) + 1
            if stage == "retreat" and self._report["skill"] == "press":
                # Withdraw vertically before any further horizontal motion.
                cmd[:6] = 0
                cmd[2] = np.clip(dp[2] * 16, 0, 0.28)
            s = yield from self._send(cmd)

    def keep(self, s, n, *, grip=None):
        self._require(n)
        command = self.grip if grip is None else grip
        for _ in range(n):
            s = yield from self._send(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, command]))
        return s

    def _jaw(self, s, close, n, goal=None, *, lift=True):
        self._stage(s, "close" if close else "open", s["pos"] if goal is None else goal)
        self._require(n)
        # Track preload closure or the minimum open clearance, without assuming
        # a particular maximum jaw span. Retain the original command duration.
        target = 0 if close else self.OPEN_MM
        tracker = OpeningTracker(target / 1000)
        jaw = dict(
            start_mm=self._report["opening_mm"],
            target_mm=target,
            tolerance_mm=round(1000 * tracker.tolerance_m),
            samples_mm=[],
        )
        self._report["jaw"] = jaw

        def closing_fast():
            samples = jaw["samples_mm"]
            return (
                len(samples) >= 3
                and samples[-3] >= samples[-2] >= samples[-1]
                and samples[-3] - samples[-1] > jaw["tolerance_mm"]
                and self.EMPTY_MM < samples[-1] < self.OPEN_MM
            )

        # A fixed number of finger commands can expire while the pads are
        # still travelling. Never launch a grasp from a rapidly closing jaw.
        picking = close and goal is not None
        extra = self.CLOSE_SETTLE_STEPS if picking else 0
        for tick in range(n + extra):
            if tick >= n:
                if not closing_fast():
                    break
                reserve = self._travel_steps(s["pos"][2], max(0.225, goal[2] + 0.13)) if lift else 0
                self._require(1 + reserve)
                jaw["settle_steps"] = tick - n + 1
            s = yield from self.keep(s, 1, grip=1 if close else -1)
            gap = max(0.0, float(s["opening"]))
            measured = gap if close else min(gap, tracker.target_m)
            result = tracker.update(measured)
            jaw["samples_mm"].append(self._report["opening_mm"])
            jaw["tracking"] = result["opening_status"]
        # A plateau above zero may reflect contact or an obstruction. The
        # tracking tolerance never overrides the skill's original aperture gate.
        opening = self._report["opening_mm"]
        if close and (opening >= self.OPEN_MM or (picking and closing_fast())):
            raise _Stop("close_unconfirmed")
        if not close and opening < self.OPEN_MM:
            raise _Stop("open_unconfirmed")
        return s

    @staticmethod
    def _press_sample(s):
        """Require a complete, finite pose and aperture before another stroke."""
        try:
            p, q = np.asarray(s["pos"], float), np.asarray(s["quat"], float)
            gap = float(s["opening"])
        except (KeyError, TypeError, ValueError):
            return False
        return (
            p.shape == (3,) and q.shape == (4,) and np.isfinite(p).all()
            and abs(np.linalg.norm(q) - 1) <= 0.001 and 0 <= gap <= 0.100
        )

    def _press_reference(self, s, goal):
        """Only a stationary, freshly reacquired top can support a part press."""
        if self._part is None:
            return True
        from .contact_shapes import recheck

        current = recheck(s, self._part)
        if (
            current is None or current.get("skill") != "press"
            or np.linalg.norm(np.asarray(current["xyz_mm"]) - np.asarray(goal) * 1000) > 3
            or current["press_pose"]["yaw"] != self._part["press_pose"]["yaw"]
        ):
            self._report["relief_unconfirmed"] = True
            return False
        self._report["press_verified_tick"] = self._report["steps"]
        return True

    def _press_down(self, s, goal, reserve, cap):
        """Bound the final stroke and keep time for a vertical retreat.

        No force or contact sensor is assumed. A stall above the requested
        height is a blockage, even if a compliant surface might have moved.
        """
        self._stage(s, "descend", goal)
        best = previous = float(s["pos"][2])
        stagnant = settled = 0
        for tick in range(cap + 1):
            z = float(s["pos"][2])
            dz = z - goal[2]
            if not self._press_reference(s, goal):
                return s, "blocked"
            if dz <= 0.040 and self._report["stage"] != "press":
                self._stage(s, "press", goal)
            if self._report["opening_mm"] > self.EMPTY_MM:
                return s, "close_unconfirmed"
            if (
                dz < -0.002 or np.linalg.norm(goal[:2] - s["pos"][:2]) > self.XY_TOL
                or np.linalg.norm(self._orientation_error(s)) > self.ROT_TOL
            ):
                return s, "blocked"
            if dz <= 0.002:
                settled = settled + 1 if abs(previous - z) <= 0.001 else 0
                if settled >= 2:
                    return s, "reached"
            else:
                settled = 0
                if best - z >= 0.0005:
                    best, stagnant = z, 0
                elif tick:
                    stagnant += 1
                    if stagnant >= self.STALL_STEPS:
                        return s, "blocked"
            if tick == cap:
                return s, "timeout"
            if self._left() <= reserve:
                return s, "insufficient_budget"
            # On the nominal 50 mm OSC scale, at most 10 mm per tick far
            # from the surface, 3 mm nearby and 1.5 mm in the last 10 mm.
            limit = 0.20 if dz > 0.040 else 0.06 if dz > 0.010 else 0.03
            down = min(limit, dz * 16) if dz > 0.002 else 0.0
            if previous - z > 0.075 * limit:
                down = 0.0
            previous = z
            s = yield from self._send(np.array([0., 0., -down, 0., 0., 0., 1.]))

    def _press(self, s, args):
        """Simulation-only empty-jaw stroke. Completion is a pose measurement."""
        from .protocol import BOUNDS

        if (
            not self.allow_press or self.contact_only or self.grip > 0
            or self._report["opening_mm"] < self.OPEN_MM or s.get("carried")
        ):
            raise _Stop("blocked")
        bounds = BOUNDS["press"]
        if set(args) != set(bounds) or any(
            type(args[k]) is not int or not lo <= args[k] <= hi for k, (lo, hi) in bounds.items()
        ):
            raise _Stop("out_of_bounds")
        start = np.asarray(s["pos"], float)
        try:
            goal = locate(args["u"], args["v"], args["height"])
        except ValueError as exc:
            raise _Stop("out_of_bounds") from exc
        if goal[2] >= rig.CAM[2]:
            raise _Stop("out_of_bounds")
        self._report["requested_mm"] = _millimetres(goal)
        self._stage(s, "guard", goal)
        self._check_bounds(start)
        self._check_bounds(goal)
        if any(
            not lo + 58 <= 1000 * p <= hi - 58
            for p, (lo, hi) in zip(goal[:2], rig.LIMITS[:2], strict=True)
        ):
            raise _Stop("out_of_bounds")
        travel = max(216, _millimetres(start)[2], args["height"] + 90)
        hover = np.r_[goal[:2], travel / 1000]
        self._check_bounds(hover)
        estimate = feedback.lower_bound(dict(xyz_mm=_millimetres(start)), dict(skill="press", args=args))
        self._report.update(estimated_steps=estimate, press_target_mm=_millimetres(goal))
        if not self._press_reference(s, goal):
            raise _Stop("blocked")
        if self._budget is None:
            raise _Stop("insufficient_budget")
        self._require(estimate)
        dz = travel - args["height"]
        retreat = 12 + (dz + 4) // 5
        descent = 20 + (dz - 40 + 9) // 10
        reserve = retreat + 14
        if travel - _millimetres(start)[2] > 6:
            high = np.r_[start[:2], travel / 1000]
            s = yield from self.target(s, high, stage="raise", grip=-1, reserve=13+descent+reserve)
        # Closing near the image boundary can take one finger out of view.
        # Cross at clearance with a verified open hand. Close over the site
        # where the fingers will actually descend, then check the pose again.
        self.yaw = args["yaw"]
        limit = max(36, 2 * self._travel_steps(s["pos"], hover) + 8)
        s = yield from self.target(
            s, hover, limit, stage="transit", grip=-1, reserve=13 + descent + reserve
        )
        self._require(13 + descent + reserve)
        if not self._press_reference(s, goal):
            raise _Stop("blocked")
        s = yield from self._jaw(s, True, 13)
        gaps = self._report["jaw"]["samples_mm"][-3:]
        self._report["press_close_mm"] = gaps
        if max(gaps) > self.EMPTY_MM or max(gaps) - min(gaps) > 2:
            raise _Stop("close_unconfirmed")
        if (
            abs(s["pos"][2] - hover[2]) > 0.010
            or np.linalg.norm(s["pos"][:2] - hover[:2]) > self.XY_TOL
            or np.linalg.norm(self._orientation_error(s)) > self.ROT_TOL
        ):
            raise _Stop("blocked")
        s, result = yield from self._press_down(s, goal, reserve, 3 * descent)
        self._report.update(press_status=result, press_stop_mm=_millimetres(s["pos"]))
        if result == "close_unconfirmed":
            # A reopened jaw invalidates the unloaded withdrawal assumption.
            raise _Stop(result)
        high = np.r_[s["pos"][:2], hover[2]]
        s = yield from self.target(s, high, retreat, stage="retreat", reserve=14, grip=1)
        self._report["press_retracted"] = True
        yield from self._jaw(s, False, 14)
        if result != "reached":
            raise _Stop(result)

    def _plan(self, s, name, a):
        source = s
        start = np.asarray(s["pos"])
        if name == "press":
            yield from self._press(s, a)
            return
        if self.contact_only:
            if not self.EMPTY_MM < self._report["opening_mm"] < self.OPEN_MM:
                self.contact_only = False
                self._report["contact_lost"] = True
                if name != "open":
                    raise _Stop("empty_closure" if self._report["opening_mm"] <= self.EMPTY_MM
                                else "close_unconfirmed")
            elif name not in {"wait", "move", "turn", "open"} or (
                name == "move" and np.linalg.norm([a[k] for k in "xyz"]) > 60
            ):
                # In-place contact may involve a constrained object. A release
                # trajectory would automatically lift it before opening.
                raise _Stop("blocked")
        if name in ("wait", "open", "close"):
            n = a["steps"] if name == "wait" else 12
            if n < 1:
                raise ValueError("positive hold duration required")
            self._report["estimated_steps"] = n
            if name == "wait":
                self._stage(s, "wait", start)
                yield from self.keep(s, n)
            else:
                yield from self._jaw(s, name == "close", n)
                if name == "open":
                    self.contact_only = False
            return
        if name == "turn":
            current = self.measured_yaw(s)
            delta = a["dyaw"]
            if (current is None or type(delta) is not int or not 5 <= abs(delta) <= 30
                    or self.EMPTY_MM < self._report["opening_mm"] <= 12
                    or feedback.outside({"xyz_mm": _millimetres(start)}, {"skill": name, "args": a})):
                raise _Stop("blocked")
            self._require(3 + int(np.ceil(abs(delta) / 10)))
            self.yaw = (current + delta + 180) % 360 - 180
            self._report.update(target_yaw=self.yaw, start_yaw=current)
            try:
                yield from self.target(s, start.copy(), stage="turn", limit=24, grip=0)
            except _Stop:
                # A following translation must not retry a blocked rotation.
                measured = self._report.get("measured_yaw")
                self.yaw = current if measured is None else measured
                raise
            return
        if name == "move":
            goal = start + np.array([a[k] for k in "xyz"]) / 1000
            self._report["requested_mm"] = _millimetres(goal)
            self._report["estimated_steps"] = self._travel_steps(start, goal)
            self._stage(s, "move", goal)
            self._require(self._report["estimated_steps"])
            yield from self.target(s, goal)
            return
        if name not in ("grasp", "release"):
            raise ValueError("unknown skill")

        grasp = name == "grasp"
        x, y, z = locate(a["u"], a["v"], a["height"])
        goal = np.array([x, y, max(self.MIN_GRASP_Z, z) if grasp else z + a["clearance"] / 1000])
        self._report["requested_mm"] = _millimetres([x, y, z] if grasp else goal)
        travel = max(0.216, z + 0.09, goal[2], start[2])
        hover = np.array([x, y, travel])
        raised = np.array([*start[:2], travel]) if start[2] < travel - 0.02 else start
        # A disturbance can move the measured pose outside the command envelope.
        # Only recover small lateral overshoots on the intermediate retreat. Never
        # saturate a requested grasp, release, or free-motion endpoint.
        if raised is not start:
            lo, hi = np.asarray(rig.LIMITS[:2]).T / 1000
            inside = np.clip(start[:2], lo, hi)
            if np.linalg.norm(inside - start[:2]) > 0.020:
                raise _Stop("out_of_bounds")
            if not np.array_equal(inside, start[:2]):
                raised[:2] = np.clip(inside, lo + self.XY_TOL, hi - self.XY_TOL)
                self._report["retreat_mm"] = _millimetres(raised)
        lift_z = max(0.225, z + 0.13)
        opening_steps = 14
        closing_steps = 13
        lift = a.get("lift", 1) != 0
        reserve = closing_steps if grasp else opening_steps
        if grasp and lift:
            reserve += self._travel_steps(goal[2], lift_z)
        estimate = self._travel_steps(raised, hover) + self._travel_steps(hover, goal) + reserve
        if raised is not start:
            estimate += self._travel_steps(start, raised)
        self._report["estimated_steps"] = estimate
        self._stage(s, "guard", goal)
        self._check_bounds(goal)
        self._check_bounds(hover)
        self._require(estimate)
        if grasp:
            self.yaw = a["yaw"]
            if s.get("depth_m") is not None:
                from .tracking import MovingContactTrack as ContactTrack

                if self._part is not None:
                    self._track = ContactTrack.start(s, a, part=self._part)
                    if self._track is None:
                        self._report["relief_unconfirmed"] = True
                        raise _Stop("blocked")
                    self._report["part_support_z_mm"] = self._part["support_z_mm"]
                    self._report["part_top_z_mm"] = self._part["depth_top_mm"]
                else:
                    self._track = ContactTrack.start(s, a)
                if self._track is not None and self._track.obstructed:
                    self._report["finger_obstacle"] = True
                    raise _Stop("blocked")
        # During a release, never issue an opening pulse on the way to the goal.
        # A fresh client may not know the active setpoint, so hold it with zero.
        transit_grip = -1 if grasp else max(0, self.grip)
        if raised is not start:
            s = yield from self.target(s, raised, stage="raise", reserve=reserve, grip=transit_grip)
        # A long horizontal move can exceed 36 steps, even with a clear path.
        transit_limit = max(36, self._travel_steps(raised, hover) * 2 + 8)
        s = yield from self.target(
            s, hover, limit=transit_limit, stage="transit", reserve=reserve, grip=transit_grip
        )
        follow = self._follow
        if grasp:
            tick = self._report["steps"]
            measured = self._track.measured_motion(tick) if self._track is not None else None
            if follow is not None:
                # Transit already settled against the moving pose. Preserve
                # the same observation age through a brief occlusion.
                goal[:2] = hover[:2]
            elif measured is not None:
                _, _, velocity = measured
                self._report["track_samples"] = len(self._track.samples)
                self._report["velocity_um_per_tick"] = _millimetres(velocity)
                follow = measured
                # Recenter at full clearance before descending.
                s = yield from self.target(
                    s, hover, stage="transit", reserve=reserve, grip=transit_grip, follow=follow
                )
            elif s.get("images") and not getattr(self._track, "measured_relief", False):
                from .rgb import refine

                original = np.array([x, y, z])
                x, y, z = refine(s, (x, y, z), source=source)
                goal = np.array([x, y, max(self.MIN_GRASP_Z, z)])
                self._check_bounds(goal)
                self._report["correction_mm"] = _millimetres(np.array([x, y, z]) - original)
                if np.linalg.norm(goal[:2] - original[:2]) > self.REPOSITION_XY:
                    # Recenter above the refined point, never cut diagonally
                    # across neighboring objects on the way down.
                    s = yield from self.target(
                        s, [x, y, travel], stage="transit", reserve=reserve, grip=transit_grip
                    )
            if self._report["opening_mm"] < self.OPEN_MM:
                raise _Stop("open_unconfirmed")
            if follow is not None and getattr(self._track, "measured_relief", False):
                goal[:2] = hover[:2]
            self._confirm_relief(goal)
            self._verify_part(s, closing=False)
            if follow is not None:
                # Exactly one handoff after reaching hover. Never renew the
                # reference while descending, extrapolating or retrying.
                tick = self._report["steps"]
                self._descent_origin = self._track.descent_reference(tick)
                if self._descent_origin is not None:
                    prior = self._track.samples[0][1:]
                    self._report.update(
                        track_handoff_tick=tick,
                        track_handoff_age=tick - self._track.samples[-1][0],
                        track_handoff_mm=round(float(np.linalg.norm(self._descent_origin - prior))),
                    )
        # A release height can coincide exactly with the transit waypoint.
        # In that case the very same target has just passed the checks above.
        if grasp or not np.array_equal(hover, goal):
            s = yield from self.target(
                s, goal, stage="descend", reserve=reserve, grip=transit_grip, follow=follow
            )
            if follow is not None:
                x, y = goal[:2]
        if not grasp:
            yield from self._jaw(s, False, opening_steps, goal)
            return
        self._require(reserve)
        self._confirm_relief(goal)
        self._verify_part(s, closing=True)
        self._report["contact_goal_mm"] = _millimetres(goal)
        s = yield from self._jaw(s, True, closing_steps, goal, lift=lift)
        if self._report["opening_mm"] <= self.EMPTY_MM:
            raise _Stop("empty_closure")
        if not lift:
            self.contact_only = True
            return
        yield from self.target(s, [x, y, lift_z], stage="lift")

    def execute(self, s, action, remaining=None, *, requested_label=None, part=None):
        """Yield bounded 7D OSC controls for one skill, consuming only fresh public sensors.

        Pass a positive remaining control horizon when known. A rejected action
        consumes one neutral control if no control has yet been sent. A zero
        gripper increment preserves the existing Panda finger setpoint.
        """
        if remaining is not None and (type(remaining) is not int or remaining < 1):
            raise ValueError("remaining must be a positive integer or None")
        self._budget = remaining
        self._avoid_path, self._hidden_path = self._hidden_path, None
        self._last_label = None
        self._requested_label = requested_label
        self._part = part
        self._track = None
        self._descent_origin = None
        self._follow = None
        self._report = dict(
            skill=action["skill"],
            status="running",
            steps=0,
            estimated_steps=0,
            grip_changed=False,
            stage_steps={},
        )
        if action["skill"] == "press" and not self._press_sample(s):
            self._report.update(status="blocked", press_sensor_interrupted=True)
            raise ValueError("press requires a fresh complete wrist sample")
        self._stage(s, "guard", s["pos"])
        try:
            if part is not None and (s.get("depth_m") is None or not (
                action["skill"] == "grasp" and action["args"].get("lift") == 0 and part.get("depth_contact")
                or action["skill"] == "press" and part.get("skill") == "press"
                and action["args"] == part.get("press_pose")
            )):
                self._report["relief_unconfirmed"] = True
                raise _Stop("blocked")
            yield from self._plan(s, action["skill"], action["args"])
        except GeneratorExit:
            if action["skill"] == "press":
                self._report.update(status="blocked", press_interrupted=True)
            raise
        except _Stop as stopped:
            if self._report.get("transport_gap_lost"):
                self.contact_only = False
            self._report["status"] = str(stopped)
            if self._report["steps"] == 0:
                yield from self._send(np.zeros(7))
            return
        finally:
            if self.contact_only:
                self._report["contact_only"] = True
        self._report["status"] = "reached"
