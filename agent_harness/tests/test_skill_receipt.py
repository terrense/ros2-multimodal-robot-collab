"""Closed-loop skill tests with synthetic public readings only."""

import json
import unittest

from agent_harness.manipulation import rig

try:
    import numpy as np
    from scipy.spatial.transform import Rotation
except ImportError:
    HAS_CONTROL = False
else:
    HAS_CONTROL = True
    from agent_harness.manipulation.arm import Arm
    from agent_harness.manipulation.vision import project


def sensors(x=0.0, y=0.0, z=0.225, opening=0.08):
    return dict(pos=np.array([x, y, z]), quat=np.array([1.0, 0.0, 0.0, 0.0]), opening=opening)


def skill(name, **args):
    return {"skill": name, "args": args}


def pixel_skill(name, x=0.0, y=0.0, h=50):
    u, v = project([x, y, h / 1000], 999)
    extra = dict(yaw=0) if name == "grasp" else dict(clearance=60)
    return skill(name, u=u, v=v, height=h, **extra)


def feedback(s, cmd, speed=0.012, pinch=0.04):
    q = Rotation.from_rotvec(cmd[3:6] * 0.15) * Rotation.from_quat(s["quat"])
    w = pinch if cmd[6] > 0 else 0.078 if cmd[6] < 0 else s["opening"]
    return dict(pos=s["pos"] + cmd[:3] * speed, quat=q.as_quat(), opening=w)


@unittest.skipUnless(HAS_CONTROL, "NumPy and SciPy required")
class TestSkillReceipts(unittest.TestCase):
    def setUp(self):
        rig.configure("floor")

    def tearDown(self):
        rig.configure("floor")

    def run_skill(self, arm, s, action, read=feedback, remaining=None):
        stream = arm.execute(s, action, remaining=remaining)
        controls = []
        try:
            cmd = next(stream)
            while True:
                self.assertEqual(cmd.shape, (7,))
                self.assertTrue(np.isfinite(cmd).all())
                self.assertLessEqual(np.max(abs(cmd)), 1)
                controls.append(cmd.copy())
                self.assertLessEqual(len(controls), remaining or 256)
                s = read(s, cmd)
                cmd = stream.send(s)
        except StopIteration:
            pass
        self.assertTrue(controls)
        rec = arm.receipt()
        self.assertEqual(rec["steps"], len(controls))
        self.assertEqual(rec["actual_mm"], np.rint(s["pos"] * 1000).tolist())
        self.assertEqual(
            rec["error_mm"],
            [a - b for a, b in zip(rec["target_mm"], rec["actual_mm"], strict=True)],
        )
        # The wire protocol deliberately disallows floating-point and non-finite numbers.
        json.loads(json.dumps(rec, allow_nan=False), parse_float=lambda token: self.fail(token))
        return rec, np.asarray(controls), s

    def test_frozen_motion_keeps_jaws_closed_before_release(self):
        arm = Arm()
        arm.grip = 1
        rec, controls, _ = self.run_skill(
            arm, sensors(opening=0.042), pixel_skill("release"), lambda s, cmd: s
        )
        self.assertEqual((rec["stage"], rec["status"]), ("descend", "blocked"))
        self.assertEqual(rec["error_mm"][2], -115)
        self.assertLessEqual(rec["steps"], Arm.STALL_STEPS + 2)
        self.assertTrue((controls[:, 6] > 0).all())
        self.assertFalse(rec["grip_changed"])

    def test_new_arm_never_issues_early_release(self):
        rec, controls, _ = self.run_skill(
            Arm(), sensors(opening=0.043), pixel_skill("release"), lambda s, cmd: s
        )
        self.assertEqual(rec["status"], "blocked")
        self.assertTrue((controls[:, 6] == 0).all())

    def test_stopped_descent_does_not_close(self):
        def contact(s, cmd):
            result = feedback(s, cmd)
            result["pos"][2] = max(0.125, result["pos"][2])
            return result

        rec, controls, _ = self.run_skill(Arm(), sensors(), pixel_skill("grasp"), contact)
        self.assertEqual((rec["stage"], rec["status"]), ("descend", "blocked"))
        self.assertTrue((controls[:, 6] < 0).all())
        self.assertEqual(rec["error_mm"][2], -75)

    def test_transit_timeout_cannot_advance_to_release(self):
        arm = Arm()
        arm.grip = 1
        rec, controls, _ = self.run_skill(
            arm,
            sensors(opening=0.04),
            pixel_skill("release", x=0.2),
            lambda s, cmd: feedback(s, cmd, speed=0.0015),
        )
        self.assertEqual((rec["stage"], rec["status"]), ("transit", "timeout"))
        self.assertTrue((controls[:, 6] > 0).all())
        self.assertAlmostEqual(controls[:, 2].max(), 0)

    def test_grasp_lift_and_place_with_each_rig(self):
        for profile in rig.PROFILES:
            rig.configure(profile)
            arm = Arm()
            rec, controls, end = self.run_skill(arm, sensors(), pixel_skill("grasp", x=0.04))
            self.assertEqual((rec["stage"], rec["status"]), ("lift", "reached"))
            self.assertTrue(rec["grip_changed"])
            self.assertGreaterEqual(end["pos"][2], 0.219)
            self.assertEqual(rec["opening_mm"], 40)
            self.assertTrue((controls[:, 6] == 1).any())
            rec, controls, _ = self.run_skill(arm, end, pixel_skill("release", y=-0.06))
            self.assertEqual((rec["stage"], rec["status"]), ("open", "reached"))
            self.assertTrue(rec["grip_changed"])
            self.assertEqual(rec["opening_mm"], 78)

    def test_stalled_jaws_are_reported(self):
        arm = Arm()
        arm.grip = 1
        rec, _, _ = self.run_skill(arm, sensors(opening=0.041), skill("open"), lambda s, cmd: s)
        self.assertEqual(rec["status"], "open_unconfirmed")
        rec, _, _ = self.run_skill(arm, sensors(), skill("close"), lambda s, cmd: s)
        self.assertEqual(rec["status"], "close_unconfirmed")

    def test_empty_grasp_is_not_a_lift(self):
        rec, _, final = self.run_skill(
            Arm(), sensors(), pixel_skill("grasp"), lambda s, cmd: feedback(s, cmd, pinch=0.001)
        )
        self.assertEqual((rec["stage"], rec["status"]), ("close", "empty_closure"))
        self.assertLess(final["pos"][2], 0.06)

    def test_outside_envelope_does_not_clip_and_execute(self):
        rec, controls, _ = self.run_skill(Arm(), sensors(x=0.22), skill("move", x=150, y=0, z=0))
        self.assertEqual(rec["status"], "out_of_bounds")
        self.assertEqual(rec["error_mm"], [150, 0, 0])
        self.assertEqual(rec["steps"], 1)
        self.assertFalse(controls.any())

    def test_budget_too_short_holds_instead_of_opening(self):
        arm = Arm()
        arm.grip = 1
        for action in [
            pixel_skill("release"),
            pixel_skill("grasp"),
            skill("open"),
            skill("wait", steps=3),
        ]:
            rec, controls, _ = self.run_skill(arm, sensors(opening=0.043), action, remaining=2)
            self.assertEqual(rec["status"], "insufficient_budget")
            self.assertFalse(controls.any())
            self.assertEqual(arm.grip, 1)

    def test_reserve_for_jaws_checked_after_slow_travel(self):
        arm = Arm()
        arm.grip = 1
        rec, controls, _ = self.run_skill(
            arm,
            sensors(opening=0.043),
            pixel_skill("release", x=0.1),
            lambda s, cmd: feedback(s, cmd, speed=0.005),
            remaining=32,
        )
        self.assertEqual(rec["status"], "insufficient_budget")
        self.assertEqual(rec["steps"], 18)
        self.assertTrue((controls[:, 6] > 0).all())

    def test_detached_and_reset_each_command(self):
        arm = Arm()
        rec, _, _ = self.run_skill(arm, sensors(), skill("wait", steps=2), remaining=2)
        rec["actual_mm"][0] = 999
        self.assertEqual(arm.receipt()["actual_mm"][0], 0)
        rec, _, _ = self.run_skill(arm, sensors(), skill("move", x=0, y=0, z=0))
        self.assertEqual(rec["status"], "reached")
        self.assertEqual(rec["steps"], 1)

    def test_no_hidden_feedback(self):
        clean = sensors()
        fake = dict(
            clean, reward=1, goal="secret", sim=object(), success=True, object_pos=[9, 9, 9]
        )
        a, c, _ = self.run_skill(Arm(), clean, pixel_skill("grasp"))
        b, d, _ = self.run_skill(Arm(), fake, pixel_skill("grasp"))
        self.assertEqual(a, b)
        np.testing.assert_array_equal(c, d)


if __name__ == "__main__":
    unittest.main()
