"""Phase-local motion evidence from public measurements, also usable on archived receipts.

A commanded pose, an observed TCP and an object moving with the hand are
different claims. These summaries neither infer a collision nor award a score.
"""

from collections import deque
from math import dist


def _trend(values, deadband, acceptable):
    if len(values) < 4:
        return "unknown"
    if max(values) - min(values) <= deadband:
        return "steady" if max(values) <= acceptable else "stalled"
    delta = values[-1] - values[0]
    if delta > deadband and min(values[-2:]) > min(values[:2]) + deadband:
        return "diverging"
    if delta < -deadband and max(values[-2:]) < max(values[:2]) - deadband:
        return "converging"
    return "oscillating"


class ResidualWindow:
    """One controller phase only. Do not let a changed goal manufacture progress."""

    def __init__(self, goal):
        self.goal = list(goal)
        self._latest = None
        self._samples = deque(maxlen=5)

    def observe(self, receipt):
        goal = receipt["target_mm"]
        if self._latest != goal:
            self._samples.clear()
            self._latest = list(goal)
        self._samples.append((
            round(dist(goal, receipt["actual_mm"])), receipt["orientation_error_mrad"],
        ))

    def separating(self):
        """Strong evidence of runaway motion on an unchanged, free-space target."""
        if len(self._samples) < 4:
            return False
        recent = list(self._samples)[-4:]
        increasing = all(b[0] - a[0] >= 3 for a, b in zip(recent[:-1], recent[1:], strict=True))
        return (increasing and recent[-1][0] - recent[0][0] >= 12
                and recent[-1][1] >= recent[0][1] - 10)

    def export(self):
        return dict(
            stage_goal_mm=self.goal.copy(),
            residuals_mm_mrad=[list(row) for row in self._samples],
        )


def _lift(receipt):
    samples = receipt.get("lift_z_gap_mm") or []
    if receipt.get("transport_gap_lost") or receipt.get("contact_lost"):
        return "gap_lost"
    if receipt.get("status") == "empty_closure" and receipt.get("stage") == "close":
        return "empty"
    if not samples:
        return "unknown"
    if any(not 5 < gap < 70 for _, gap in samples):
        return "gap_lost"
    # A cropped history, a single final reading or an in-band closure cannot
    # certify retention. Describe only what was seen during the initial rise.
    if len(samples) >= 3 and samples[-1][0] - samples[0][0] >= 10:
        gaps = [gap for _, gap in samples]
        if max(gaps) - min(gaps) <= 3:
            return "gap_stable_unverified"
        return "gap_changed_unverified"
    return "unknown"


def _assessment(r, e):
    status, stage = r.get("status"), r.get("stage")
    if r.get("visibility_path_repeated"):
        return "repeated_visibility_loss", "change_view_or_path"
    if r.get("visibility_retreat"):
        return "visibility_interrupted", "change_view_or_path"
    if r.get("finger_obstacle"):
        return "finger_obstacle", "inspect_swept_volume"
    for field in ("part_at_closure", "part_at_hover"):
        if check := r.get(field):
            if check.get("reason") == "pad_misalignment":
                return "pad_misalignment", "recenter_wrist"
            if check.get("reason") != "verified":
                return check["reason"], "inspect_swept_volume"
    if r.get("track_expired") or r.get("track_ambiguous") or r.get("relief_unconfirmed"):
        return "target_unconfirmed", "relocalize_contact"
    if r.get("label_conflict"):
        return "identity_conflict", "reidentify_subject"
    if e["load"] == "gap_lost":
        return "gap_lost", "check_support_and_object"
    if status in ("empty_closure", "close_unconfirmed", "open_unconfirmed"):
        return status, "reobserve_jaw_and_contact"
    if status == "insufficient_budget":
        return status, "check_remaining_steps"
    if status == "out_of_bounds":
        return status, "check_workspace"
    if status == "reached":
        return "none", "verify_effect"
    if status not in ("blocked", "timeout"):
        return "unknown", "await_observation"
    if r.get("pose_separating"):
        return "pose_diverging", "check_frame_and_direction"
    if stage == "guard":
        return "guard_stop", "check_preconditions"
    if stage == "descend" and e.get("xy_error_mm") is not None:
        if e["xy_error_mm"] <= 8 and e["z_error_mm"] > 6:
            return "vertical_shortfall", "remeasure_height_and_clearance"
    if (r.get("orientation_error_mrad") or 0) > 60:
        return "orientation_residual", "check_approach_attitude"
    if stage in ("transit", "raise", "descend", "move"):
        return "position_residual", "reconsider_path"
    return status, "remeasure_pose"


def describe(receipt):
    """Summarize an Arm receipt. Absent motion windows stay unknown on old data."""
    goal = receipt.get("target_mm")
    actual = receipt.get("actual_mm")
    samples = receipt.get("residuals_mm_mrad", [])
    e = dict(
        requested_mm=receipt.get("requested_mm"),
        stage_goal_mm=receipt.get("stage_goal_mm"),
        executed_goal_mm=goal,
        contact_goal_mm=receipt.get("contact_goal_mm"),
        position_trend=_trend([p for p, _ in samples], 1, 5),
        rotation_trend=_trend([a for _, a in samples], 5, 60),
        load=_lift(receipt),
        co_motion=receipt.get("co_motion", "unknown"),
    )
    if goal is not None and actual is not None:
        e.update(xy_error_mm=round(dist(actual[:2], goal[:2])), z_error_mm=actual[2] - goal[2])
    e["fault"], e["next_check"] = _assessment(receipt, e)
    return e


class LiftWitness:
    """Check a textured patch below the TCP against two competing image locations.

    The fixed external RGB camera, rather than the wrist, makes these predictions
    distinguishable. A following patch can include a finger, so it is only a
    visual cue. It never authorizes movement, certifies identity or proves a lift.
    """

    def __init__(self, s):
        self.reference = self._patch(s, require_texture=True)
        self.last_rise = 0
        self.votes = []

    @staticmethod
    def _crop(image, center):
        x, y = center
        if not (5 <= x <= 250 and 0 <= y <= 242):
            return None
        return image[y + 5:y + 14, x - 5:x + 6].astype("int16")

    @classmethod
    def _patch(cls, s, *, require_texture=False):
        import numpy as np

        from .vision import project

        images = s.get("images")
        if images is None or len(images) == 0:
            return None
        rgb = images[0]
        if (not isinstance(rgb, np.ndarray) or rgb.shape != (256, 256, 3)
                or rgb.dtype != np.uint8):
            return None
        pt = project(s["pos"], 256)
        patch = cls._crop(rgb, pt)
        if patch is None or (require_texture and float(np.max(np.std(patch, axis=(0, 1)))) < 15):
            return None
        return pt, patch

    def observe(self, s, rise_mm):
        if (self.reference is None or rise_mm < 10 or rise_mm < self.last_rise + 5
                or len(self.votes) >= 4):
            return
        current = self._patch(s)
        if current is None:
            return
        origin, reference = self.reference
        point, following = current
        if dist(origin, point) < 10:
            return
        still = self._crop(s["images"][0], origin)
        self.last_rise = rise_mm
        moving_error = abs(following - reference).mean()
        still_error = abs(still - reference).mean()
        if min(moving_error, still_error) <= 20 and abs(moving_error - still_error) >= 15:
            self.votes.append("patch_follows" if moving_error < still_error else "patch_stays")

    def result(self):
        if len(self.votes) < 2:
            return "unknown"
        return self.votes[0] if len(set(self.votes)) == 1 else "conflicting"
