"""Measured feedback tests for CPU and simulator-specific interpreters."""

import math
import unittest

from agent_harness.manipulation.tracking import OpeningTracker, PoseTracker, joint_feedback


class TrackingTests(unittest.TestCase):
    def test_arrival_and_rest_are_independent(self):
        target = (0.01,) + (0,) * 5
        limits = dict(tolerance_rad=0.002, stop_rad_s=0.01)
        transit = joint_feedback(target, target, [0.04] * 6, **limits)
        self.assertTrue(transit["reached"])
        self.assertFalse(transit["stopped"])
        missed = joint_feedback(target, [0] * 6, [0] * 6, **limits)
        self.assertFalse(missed["reached"])
        self.assertTrue(missed["stopped"])
        self.assertAlmostEqual(missed["error_rad"], 0.01)
        self.assertEqual(missed["speed_rad_s"], 0)

    def test_multi_turn_target_is_not_equivalent_to_start(self):
        result = joint_feedback([math.tau], [0], [0], tolerance_rad=0.01, stop_rad_s=0.1)
        self.assertFalse(result["reached"])

    def test_missing_invalid_or_mismatched_sample(self):
        for x, y, z in [
            ([], [], []),
            ([0], [0], [0, 0]),
            ([0], [0, 0], [0]),
            ([0], [math.nan], [0]),
            ([0], [0], [math.inf]),
            ([True], [0], [0]),
        ]:
            with self.assertRaises(ValueError):
                joint_feedback(x, y, z, tolerance_rad=0.01, stop_rad_s=0.01)
        with self.assertRaises(ValueError):
            joint_feedback([0], [0], [0], tolerance_rad=0.001, stop_rad_s=-0.01)
        with self.assertRaises(ValueError):
            OpeningTracker(-0.01)
        with self.assertRaises(ValueError):
            OpeningTracker(0.01).update(float("nan"))

    def tracker(self):
        return PoseTracker([0, 0, 0], [0, 0, 0, 1], tolerance_m=0.001, tolerance_rad=0.01)

    def test_xyzw_shortest_rotation_and_hold(self):
        tracker = self.tracker()
        turn = tracker.update([0, 0, 0], [0, 0, 1, 1])
        self.assertAlmostEqual(turn["orientation_error_rad"], math.pi / 2)
        self.assertFalse(turn["reached"])
        self.assertTrue(tracker.update([0, 0, 0], [0, 0, 0, -1])["reached"])
        hold = tracker.hold_pose
        overshoot = tracker.update([0, 0.003, 0], [0, 0, 0, 1])
        self.assertFalse(overshoot["reached"])
        self.assertEqual(tracker.hold_pose, hold)
        with self.assertRaises(ValueError):
            tracker.update([0, 0, 0], [0] * 4)

    def test_stall_requires_four_samples_in_both_dimensions(self):
        tracker = self.tracker()
        sequence = [tracker.update([0.01, 0, 0], [0, 0, 0, 1])["status"] for _ in range(4)]
        self.assertEqual(sequence, ["pending"] * 3 + ["stalled"])
        turn = tracker.update([0.009, 0, 0], [0, 0, 0, 1])
        self.assertEqual(turn["status"], "pending")

    def test_divergence(self):
        tracker = self.tracker()
        for x in (0.1, 0.12, 0.14):
            result = tracker.update([x, 0, 0], [0, 0, 0, 1])
        self.assertEqual(result["status"], "diverging")

    def test_metric_opening_feedback(self):
        tracker = OpeningTracker(0.02)
        for _ in range(7):
            self.assertEqual(tracker.update(0.04)["opening_status"], "pending")
        self.assertEqual(tracker.update(0.04, advanced=False)["opening_status"], "pending")
        self.assertEqual(tracker.update(0.04)["opening_status"], "stalled")
        self.assertEqual(tracker.update(None)["opening_status"], "unknown")
        self.assertEqual(tracker.update(0.04)["opening_status"], "pending")
        self.assertTrue(tracker.update(0.021)["opening_reached"])
