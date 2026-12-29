import numpy as np
import pytest

from agent_harness.manipulation.ik import joint_target


def test_redistributes_motion_when_an_axis_saturates():
    # Two redundant actuators. The first is already at its positive stop.
    q = np.array([1.0, 0.0])
    out = joint_target([[1, 1]], [0.08], q, q, [0.1, 0.1], [-1, -1], [1, 1])
    assert out[0] == 1.0
    assert abs(sum(out - q) - 0.08) < 0.001


def test_slew_is_relative_to_the_command_and_the_task_is_relative_to_measurement():
    out = joint_target(np.eye(2), [-0.06, 0.02], [0, 0], [0.13, 0], [0.05, 0.05], [-1, -1], [1, 1])
    np.testing.assert_allclose(out, [0.08, 0.02], atol=0.0001)
    nominal = joint_target(np.eye(1), [0.01], [0], [0], [0.1], [-1], [1])
    np.testing.assert_allclose(nominal, [0.01 / 1.0016])


@pytest.mark.parametrize("previous", [[np.nan], [3], [0, 1]])
def test_bad_joint_window_rejected(previous):
    with pytest.raises(ValueError):
        joint_target([[0]], [0], [0], previous, [0.1], [-1], [1])
