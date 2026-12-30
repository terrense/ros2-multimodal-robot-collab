"""Public synthetic OSC stream for in-place contacts. No simulator state."""

import json

import numpy as np
import pytest

from agent_harness.manipulation import feedback, protocol, recovery, rig
from agent_harness.manipulation.arm import Arm
from agent_harness.manipulation.vision import project


def approach():
    rig.configure("floor")
    u, v = project((0, 0, 0.06), 999)
    args = dict(u=u, v=v, height=60, yaw=0, lift=0)
    x, y, _ = rig.locate(u, v, 60)
    state = dict(pos=np.array([x, y, 0.225]), quat=np.array([1, 0, 0, 0]), opening=0.08)
    return state, dict(skill="grasp", args=args)


def run(arm, state, action, *, gap=0.032, budget=150):
    motion = arm.execute(state, action, remaining=budget)
    commands = []
    try:
        cmd = next(motion)
        while len(commands) < budget:
            commands.append(cmd)
            aperture = gap if cmd[-1] > 0 else 0.08 if cmd[-1] < 0 else state["opening"]
            state = dict(state, pos=state["pos"] + 0.015 * cmd[:3], opening=aperture)
            cmd = motion.send(state)
    except StopIteration:
        return state, np.array(commands), arm.receipt()
    raise AssertionError("control budget overrun")


def test_pinching_reaches_closure_without_upward_motion_and_rechecks_on_move():
    state, action = approach()
    arm = Arm()
    state, commands, result = run(arm, state, action)
    assert result["contact_only"] and result["stage"] == "close"
    assert result["status"] == "reached" and "lift" not in result["stage_steps"]
    assert np.all(commands[-13:, :6] == 0) and np.all(commands[-13:, -1] == 1)
    assert abs(state["pos"][2] - 0.060) <= 0.006
    move = dict(skill="move", args=dict(x=-35, y=0, z=0))
    state, controls, result = run(arm, state, move)
    assert result["status"] == "reached" and result["guarded_move"]
    assert result["contact_only"] and np.all(controls[:, -1] == 1)
    _, controls, result = run(arm, state, move, gap=0.001)
    assert result["status"] == "empty_closure" and result["transport_gap_lost"]
    assert not arm.contact_only and len(controls) == 1


def test_contact_rejects_automatic_lift_and_long_translation_until_open():
    state, action = approach()
    arm = Arm()
    state, _, _ = run(arm, state, action)
    for request in (
        dict(skill="release", args=dict(u=480, v=500, height=40, clearance=90)),
        dict(skill="move", args=dict(x=60, y=10, z=0)),
        action,
    ):
        state, commands, result = run(arm, state, request)
        assert result["status"] == "blocked" and result["stage"] == "guard"
        assert np.all(commands == 0) and arm.contact_only
    _, commands, result = run(arm, state, dict(skill="open", args={}))
    assert np.all(commands[:, :6] == 0) and np.all(commands[:, -1] == -1)
    assert result["status"] == "reached" and not arm.contact_only


def test_contact_guards_empty_jaws_at_closure_and_while_waiting():
    state, action = approach()
    arm = Arm()
    _, _, result = run(arm, state, action, gap=0.0)
    assert not arm.contact_only and result["status"] == "empty_closure"
    state, _, _ = run(arm, state, action)
    _, commands, result = run(arm, state, dict(skill="wait", args=dict(steps=10)), gap=0.002)
    assert len(commands) == 1 and result["contact_lost"]
    assert result["status"] == "empty_closure" and not arm.contact_only


def test_contact_is_an_explicit_option_not_evidence_of_pickup():
    _, action = approach()
    ordinary = dict(skill="grasp", args={k: v for k, v in action["args"].items() if k != "lift"})
    assert protocol.interpret(json.dumps(action)) == action
    assert recovery._options([action, ordinary]) == [action, ordinary]
    start = dict(seq=0, xyz_mm=[0, 0, 225], opening_mm=80, carried=False, hand_pixels=0)
    after = dict(seq=1, xyz_mm=[0, 0, 60], opening_mm=32, carried=True, hand_pixels=300)
    assert not recovery._evidence(start, action, after)["hold_supported"]
    assert feedback.lower_bound(start, action) < feedback.lower_bound(start, ordinary)
    assert recovery.nominal_cost(start, action) < recovery.nominal_cost(start, ordinary)
    for invalid in (True, False, 1, -1, 2, "0", None):
        bad = dict(skill="grasp", args=dict(action["args"], lift=invalid))
        with pytest.raises(ValueError):
            protocol.interpret(json.dumps(bad))
        with pytest.raises(ValueError):
            recovery._options([bad])
