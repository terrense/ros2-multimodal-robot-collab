"""Synthetic regressions for common control bounds and small-model selection."""
import json

import numpy as np
import pytest

from agent_harness.manipulation import grounding, reason, rig
from agent_harness.manipulation.arm import Arm


def test_extra_is_optional_and_declining_is_valid():
    rig.configure("floor")
    d = dict(
        instruction="move the green prism to a rack",
        xyz_mm=[0, 0, 215],
        remaining=240,
        opening_mm=80,
        carried=False,
        hand_pixels=0,
        regions=[dict(
            id=17, u=401, v=525, kind="compact", xyz_mm=[0, 0, 51],
            width_mm=52, z_hint_mm=55,
            grasp_hypotheses=[dict(u=401, v=525, height=55, yaw=0)],
        )],
        matches={"subject": dict(best_id=17, status="candidate", margin_milli=18,
                                 ranking=[dict(id=17, score_milli=224)])},
    )
    frame = dict(seq=0, data=d)
    req = reason.public([], frame, True)
    reply = '{"first":"move_x+","second":"wait"}'
    options = json.loads(grounding.expand("proposal", req, reply))["options"]
    assert [opt["skill"] for opt in options] == ["move", "wait", "grasp"]
    req["proposed"] = options
    assert json.loads(grounding.expand("selection", req, '{"first":"wait"}'))["selected"] == 1
    d["matches"]["subject"]["status"] = "uncertain"
    assert len(json.loads(grounding.expand("proposal", req, reply))["options"]) == 2
    assert grounding.queries(d["instruction"], '{"subject":"move the green prism","destination":"rack"}')["subject"] == "green prism"


@pytest.mark.parametrize("overshoot", [0.009, 0.051])
def test_raise_reentry_is_bounded(overshoot):
    rig.configure("floor")
    arm = Arm()
    s = dict(pos=np.array([0.0, 0.410 + overshoot, 0.09]), opening=0.08, quat=[1, 0, 0, 0])
    action = dict(skill="grasp", args=dict(u=500, v=533, height=54, yaw=0))
    command = next(arm.execute(s, action, remaining=200))
    if overshoot < 0.020:
        assert arm.receipt()["stage"] == "raise"
        assert arm.receipt()["target_mm"][1] == 405
        assert command[1] < 0 < command[2] and command[-1] < 0
    else:
        assert arm.receipt()["status"] == "out_of_bounds"
        assert not command.any()
    invalid = dict(skill="move", args=dict(x=0, y=30, z=0))
    assert not next(arm.execute(s, invalid, remaining=200)).any()
    assert arm.receipt()["status"] == "out_of_bounds"
