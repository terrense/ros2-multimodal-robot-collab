"""Current-frame wrist rotation requires measured progress and stable position."""

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from agent_harness.manipulation import metric_policy, protocol, reason, rig
from agent_harness.manipulation.arm import Arm
from agent_harness.manipulation.model_transport import LocalModel


def sample(angle=0, height=0.2, gap=80):
    rot = Rotation.from_euler("z", angle, degrees=True) * Rotation.from_quat([1, 0, 0, 0])
    return dict(pos=np.array([0, 0, height]), quat=rot.as_quat(), opening=gap / 1000)


def turn(n):
    return {"skill": "turn", "args": {"dyaw": n}}


def request():
    rig.configure("floor")
    return reason.public(
        [],
        dict(
            seq=0,
            data=dict(
                instruction="rotate the wrist",
                xyz_mm=[0, 0, 200],
                wrist_yaw=4,
                opening_mm=80,
                remaining=90,
                hand_pixels=0,
                carried=False,
                regions=[],
            ),
        ),
        True,
    )


def test_model_can_propose_a_measured_turn(monkeypatch):
    req = request()
    model = LocalModel(lambda *a, **kw: None, interface="metric")

    def choose(stage, system, payload, schema):
        if stage == "proposal":
            assert payload["wrist_yaw"] == 4 and "turn" in payload["tools"]
            return json.dumps(dict(tool="turn", dx=0, dy=0, dz=0, dyaw=-20))
        label = next(k for k, v in payload["choices"].items() if v["skill"] == "turn")
        return json.dumps(dict(choice=label))

    monkeypatch.setattr(model, "call", choose)
    chosen, _ = reason.deliberate(req, [], req["view"], model.transact)
    assert chosen == turn(-20)
    arm = Arm()
    stream = arm.execute(sample(4), chosen, remaining=90)
    command = next(stream)
    assert command[5] < 0 and command[-1] == 0 and np.allclose(command[:3], 0)
    stream.send(sample(-12))
    stream.send(sample(-16))
    with pytest.raises(StopIteration):
        stream.send(sample(-16))
    assert arm.receipt()["status"] == "reached"
    assert arm.receipt()["measured_yaw"] == -16


def test_blocked_turn_never_carries_an_unmet_goal_forward():
    arm = Arm()
    seq = arm.execute(sample(45), turn(15), remaining=50)
    next(seq)
    with pytest.raises(StopIteration):
        for _ in range(11):
            seq.send(sample(46))
    assert arm.receipt()["status"] == "blocked" and arm.yaw == 46


def test_turn_rechecks_height_and_load_on_the_servo_thread():
    arm = Arm()
    motion = arm.execute(sample(height=0.03), turn(15), remaining=50)
    assert np.allclose(next(motion), 0)
    assert arm.receipt()["status"] == "blocked"
    thin = arm.execute(sample(gap=8), turn(15), remaining=50)
    assert np.allclose(next(thin), 0)
    assert arm.receipt()["status"] == "blocked"
    arm.grip = 1
    motion = arm.execute(sample(gap=25), turn(15), remaining=50)
    next(motion)
    with pytest.raises(StopIteration):
        motion.send(sample(gap=3))
    assert arm.receipt()["transport_gap_lost"]


@pytest.mark.parametrize("angle", [0, 3, -4, 31, True])
def test_reject_unmeasurable_or_large_rotation(angle):
    with pytest.raises(ValueError):
        protocol.interpret(json.dumps(turn(angle)))


def test_invalid_offset_retry_conditions_on_tool_semantics():
    req = request()
    anchors, _ = metric_policy._anchors(req)
    for key, field in (("turn", "dx"), ("translate", "dyaw"), ("wait", "dy")):
        schema = metric_policy.retry_schema(
            anchors, json.dumps(dict(tool=key)), req["view"]["data"]
        )
        assert schema["properties"][field]["enum"] == [0]
    req["view"]["data"]["wrist_yaw"] = None
    assert "turn" not in metric_policy._anchors(req)[0]
