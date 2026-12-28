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


def test_blocked_release_keeps_the_reference_but_does_not_assert_identity(monkeypatch):
    from agent_harness.manipulation import compact, geometry3d

    monkeypatch.setattr(geometry3d, "augment", lambda *args: None)

    class Engine:
        def verify(self, before, current, candidate, phrase):
            assert before == "source" and candidate["id"] == 15
            return {"status": "uncertain"}

    o = grounding.Observer(Engine(), {})
    target = dict(u=411, v=450, height=54, yaw=0)
    region = dict(id=15, grasp_hypotheses=[target])
    o.remember("source", {"regions": [region]}, dict(skill="grasp", args=target))
    o.remember("held", {}, {"skill": "release"})
    d = dict(regions=[], opening_mm=38, carried=False, hand_pixels=0,
             execution=dict(skill="release", status="blocked", opening_mm=38))
    assert compact.hold_state(d) == "uncertain"
    o.enrich("after", d)
    assert d["identity"]["status"] == "uncertain" and o.reference is not None
    assert compact.hold_state(dict(d, execution={"skill": "wait"})) == "uncertain"
    opened = dict(regions=[], opening_mm=77, carried=False,
                  execution=dict(skill="open", status="reached", opening_mm=77))
    o.enrich("open", opened)
    assert "identity" not in opened and o.reference is None
    assert compact.hold_state(opened) == "unconfirmed"


def test_only_progressing_transit_may_reoffer_a_blocked_option():
    from agent_harness.manipulation import compact

    pick = dict(skill="grasp", args=dict(u=303, v=532, height=46, yaw=0))
    failure = dict(action=pick, suspect="blocked", moved_mm=101)
    rec = dict(skill="grasp", stage="transit", status="blocked", error_mm=[8, 1, -4])
    data = dict(execution=rec, opening_mm=79)
    assert not compact.suppress(pick, data, [failure])
    assert compact.suppress(pick, data, [failure, failure])
    assert compact.suppress(pick, data, [dict(failure, moved_mm=3)])
    assert compact.suppress(pick, data, [dict(failure, suspect="out_of_bounds")])
    assert compact.suppress(pick, dict(data, opening_mm=39), [failure])
    assert compact.suppress(pick, dict(data, execution=dict(rec, stage="descend")), [failure])
    assert compact.suppress(pick, dict(data, execution=dict(rec, skill="move")), [failure])
