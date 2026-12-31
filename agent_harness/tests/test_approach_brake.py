"""Synthetic, task-independent tests of the open-hand OSC approach."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from agent_harness.manipulation.arm import Arm, _Stop

GOAL = np.array([0.0, 0.0, 0.1])


def sample(x=0, z=0, opening=0.080, **flags):
    pos = GOAL - np.array([x, 0.0, z]) / 1000
    return dict(pos=pos, quat=[1, 0, 0, 0], opening=opening, **flags)


def arm_for_target(budget=36):
    arm = Arm()
    arm._budget = budget
    arm._report = dict(skill="grasp", steps=0, stage_steps={}, grip_changed=False)
    return arm


@pytest.mark.parametrize("stage", ["transit", "descend"])
def test_damping_preserves_lateral_correction_and_never_reverses(stage):
    arm = arm_for_target()
    stream = arm.target(sample(x=2, z=-34), GOAL, stage=stage)
    first = next(stream)
    assert first[2] == -1
    # The hand fell 14 mm but drifted 2 mm farther from the requested x.
    cmd = stream.send(sample(x=4, z=-20))
    gain = 36 if stage == "transit" else 9 + 0.9 * np.hypot(4, 20)
    np.testing.assert_allclose(cmd, [0.004 * gain, 0, -0.005 * gain, 0, 0, 0, -1])
    assert json.loads(json.dumps(arm.receipt()))["approach_brakes"] == 1
    # An unchanged reading restores the original drive. An overshoot must
    # allow a full correction in the other direction.
    assert stream.send(sample(x=4, z=-20))[2] == pytest.approx(-0.020 * gain)
    assert stream.send(sample(z=10))[2] == pytest.approx(0.36 if stage == "transit" else 0.18)
    assert arm.receipt()["approach_brakes"] == 1


@pytest.mark.parametrize(
    "flags", [{"opening": 0.040}, {"carried": True}, {"absolute_pose_servo": True}]
)
def test_other_interfaces_and_possible_loads_keep_their_controller(flags):
    arm = arm_for_target()
    stream = arm.target(sample(x=35, **flags), GOAL, stage="transit")
    next(stream)
    cmd = stream.send(sample(x=20, **flags))
    assert cmd[0] == pytest.approx(0.32 if flags.get("absolute_pose_servo") else 0.72)
    assert "approach_brakes" not in arm.receipt()


def test_existing_tracker_keeps_motion_even_before_its_velocity_is_known():
    arm = arm_for_target()
    arm._track = SimpleNamespace(
        observe=lambda *_: None, measured_motion=lambda *_: None, ambiguous=False, obstructed=0
    )
    stream = arm.target(sample(x=35), GOAL, stage="transit")
    next(stream)
    assert stream.send(sample(x=20))[0] == pytest.approx(0.72)
    assert "approach_brakes" not in arm.receipt()


def test_open_approach_does_not_consume_reserve_or_relax_the_gate():
    arm = arm_for_target(budget=5)
    stream = arm.target(sample(x=35), GOAL, stage="transit", reserve=2)
    next(stream)
    stream.send(sample(x=20))
    stream.send(sample(x=3))
    with pytest.raises(_Stop, match="insufficient_budget"):
        stream.send(sample(x=-7))
    assert arm.receipt()["steps"] == 3


def test_delayed_descent_stays_inside_gate_for_two_replies():
    arm = arm_for_target()
    height, speed = 45.0, 13.0
    stream = arm.target(sample(z=-height), GOAL, stage="descend")
    cmd = next(stream)
    heights = []
    for _ in range(12):
        # Discrete inertial response in mm per sensor tick, with no noise.
        speed = 0.65 * speed - 5 * cmd[2]
        height -= speed
        heights.append(height)
        try:
            cmd = stream.send(sample(z=-height))
        except StopIteration:
            break
    else:
        pytest.fail("descent did not settle")
    assert max(map(abs, heights[-2:])) <= 6
    assert arm.receipt()["approach_brakes"] > 0
