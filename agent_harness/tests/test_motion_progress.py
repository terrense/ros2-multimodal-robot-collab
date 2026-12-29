"""Synthetic sensor streams only. No simulator, policy or task fixtures."""

import numpy as np
import pytest

from agent_harness.manipulation import rgb, rig
from agent_harness.manipulation.arm import Arm
from agent_harness.manipulation.vision import project


def sample(pos, gap=0.04):
    return dict(pos=np.asarray(pos), quat=[1, 0, 0, 0], opening=gap)


def pixel_action(skill, xyz):
    u, v = project(xyz, 999)
    extra = dict(clearance=60) if skill == "release" else dict(yaw=0)
    return dict(skill=skill, args=dict(u=u, v=v, height=round(1000 * xyz[2]), **extra))


@pytest.mark.parametrize("axis", [0, 1])
def test_return_after_an_overshoot_needs_two_consecutive_in_tolerance_samples(axis):
    arm = Arm()
    direction = np.eye(3)[axis]
    goal = np.array([0.0, 0.0, 0.22])
    move = dict(skill="move", args=dict(zip("xyz", (direction * 60).astype(int), strict=True)))
    motion = arm.execute(sample(goal - direction * 0.06), move, remaining=30)
    next(motion)
    # Brief passage, overshoot, turn, and return. After the sixth frame
    # without a new record, the arm is still converging but outside 5 mm.
    for error in (0.5, -6, -9, -11, -11, -10, -8, -6, -4):
        motion.send(sample(goal - direction * error / 1000))
        assert arm.receipt()["status"] == "running"
    with pytest.raises(StopIteration):
        motion.send(sample(goal))
    assert arm.receipt()["status"] == "reached"
    assert arm.receipt()["settling_steps"] == 2


def test_stagnating_just_outside_tolerance_must_not_release():
    arm = Arm()
    arm.grip = 1
    action = pixel_action("release", [0.06, 0, 0.05])
    s = sample([0.054, 0, 0.225])
    motion = arm.execute(s, action)
    cmd = next(motion)
    with pytest.raises(StopIteration):
        for _ in range(20):
            assert cmd[6] == 1
            cmd = motion.send(s)
    assert arm.receipt()["status"] == "blocked"
    assert arm.receipt()["steps"] == Arm.STALL_STEPS


@pytest.mark.parametrize("gap,status", [(0.002, "empty_closure"), (0.078, "close_unconfirmed")])
def test_transport_losing_aperture_feedback_cannot_open(gap, status):
    arm = Arm()
    arm.grip = 1
    s = sample([0, 0, 0.22])
    motion = arm.execute(s, pixel_action("release", [0.12, -0.02, 0.05]))
    assert next(motion)[6] == 1
    with pytest.raises(StopIteration):
        motion.send(sample([0.01, -0.01, 0.22], gap))
    assert arm.receipt()["transport_gap_lost"]
    assert arm.receipt()["status"] == status
    assert arm.receipt()["stage"] == "transit"
    assert not arm.receipt()["grip_changed"]


@pytest.mark.parametrize("offset,can_move", [(0.007, True), (0.033, True), (0.033, False)])
def test_wrist_correction_requires_clear_horizontal_motion(monkeypatch, offset, can_move):
    arm = Arm()
    action = pixel_action("grasp", [0, 0, 0.05])
    q = action["args"]
    x, y, _ = rig.locate(q["u"], q["v"], q["height"])
    s = dict(sample([x, y, 0.22], 0.08), images=[object()])
    source_pose = s["pos"].copy()

    def correction(obs, xyz, *, source):
        np.testing.assert_array_equal(source["pos"], source_pose)
        return np.asarray(xyz) + [offset, 0, 0]

    monkeypatch.setattr(rgb, "refine", correction)
    motion = arm.execute(s, action, remaining=130)
    cmd = next(motion)
    seen = False
    try:
        for _ in range(20):
            assert cmd[6] == -1
            rec = arm.receipt()
            if rec["stage"] == "descend":
                assert can_move
                assert seen == (offset > 0.01)
                assert rec["correction_mm"] == [round(1000 * offset), 0, 0]
                return
            if "correction_mm" in rec:
                seen = True
                assert rec["stage"] == "transit" and rec["target_mm"][2] == 220
                assert abs(cmd[2]) < 1e-9
            if can_move:
                s = dict(s, pos=s["pos"] + cmd[:3] * 0.012)
            cmd = motion.send(s)
    except StopIteration:
        assert not can_move and seen
        assert arm.receipt()["status"] == "blocked"
        return
    pytest.fail("unbounded transit")


def test_fast_crossing_cannot_open_and_level_release_has_one_waypoint():
    arm = Arm()
    arm.grip = 1
    action = pixel_action("release", [0.0, 0.0, 0.14])
    q = action["args"]
    q["clearance"] = 100
    x, y, _ = rig.locate(q["u"], q["v"], q["height"])
    goal = np.array([x, y, 0.24])
    motion = arm.execute(sample(goal - [0.004, 0, 0]), action, remaining=60)
    assert next(motion)[6] == 1
    assert motion.send(sample(goal + [0.004, 0, 0]))[6] == 1
    assert arm.receipt()["stage"] == "transit"
    assert motion.send(sample(goal + [0.003, 0, 0]))[6] == -1
    assert arm.receipt()["stage"] == "open"
