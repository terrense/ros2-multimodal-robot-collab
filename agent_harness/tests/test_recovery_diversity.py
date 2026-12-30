"""Recovery from measured stalls, without a simulator or model backend."""

import json
from copy import deepcopy

import pytest

from agent_harness.manipulation import compact, feedback, grounding, reason
from agent_harness.manipulation import metric_policy as mp
from agent_harness.tests.test_metric_policy import answer, scene


def _step(prefix, frame, skill, gap, *, args=None, status="reached", delta=0):
    action = dict(skill=skill, args=args or (dict(steps=5) if skill == "wait" else {}))
    prefix.append(dict(frame=frame, action=action, options=[action]))
    now = deepcopy(frame)
    now["seq"] += 1
    d = now["data"]
    d["xyz_mm"][0] += delta
    d.update(
        opening_mm=gap,
        execution=dict(skill=skill, stage=skill, status=status, opening_mm=gap, steps=5),
    )
    return now


def _high_start(x=-180, z=595):
    frame, prefix = scene()["view"], []
    frame["data"].update(
        xyz_mm=[x, -15, z], opening_mm=41, carried=True, hand_pixels=315
    )
    frame = _step(prefix, frame, "wait", 43)
    frame = _step(prefix, frame, "open", 78)
    frame = _step(prefix, frame, "wait", 79)
    return prefix, frame


def test_high_open_conflict_needs_measured_dwell_then_offers_only_vertical_entry():
    history, frame = _high_start()
    first = reason.public([], history[0]["frame"], True)
    assert {a["skill"] for a in grounding.actions(first).values()} == {"wait"}
    opened = reason.public(history[:2], history[2]["frame"], True)
    assert {a["skill"] for a in grounding.actions(opened).values()} == {"wait"}
    req = reason.public(history, frame, True)
    assert feedback.high_entry(frame["data"]) is None
    choices = grounding.actions(req)
    assert set(choices) == {"enter_workspace", "wait"}
    assert choices["enter_workspace"]["args"] == dict(x=0, y=0, z=-205)
    assert frame["data"]["carried"] and not req["memory"]["accepted"]
    # Another legitimate inspection is not a reason to reopen or start over.
    frame = _step(history, frame, "wait", 79)
    assert set(grounding.actions(reason.public(history, frame, True))) == set(choices)
    frame["data"]["remaining"] = 12
    rejected = {}
    assert "enter_workspace" not in grounding.actions(
        reason.public(history, frame, True), rejected=rejected
    )
    assert rejected["enter_workspace"] == "below_controller_minimum"


@pytest.mark.parametrize(
    "change",
    ["xy", "z", "earlier_contact", "identity", "drift", "open_failed", "stale", "no_wait", "gap"],
)
def test_high_entry_requires_full_history_and_geometry(change):
    history, frame = _high_start(
        x=-359 if change == "xy" else 0, z=701 if change == "z" else 595
    )
    old = history[-1]["frame"]["data"]
    if change == "earlier_contact":
        history[0]["action"].update(skill="close", args={})
    elif change == "identity":
        history[0]["frame"]["data"]["identity"] = dict(status="uncertain")
    elif change == "drift":
        history[0]["frame"]["data"]["xyz_mm"][0] += 9
    elif change == "open_failed":
        old["execution"]["status"] = "open_unconfirmed"
    elif change == "stale":
        old["execution"]["opening_mm"] = 43
    elif change == "no_wait":
        frame["data"]["execution"]["steps"] = 0
    elif change == "gap":
        frame["data"]["opening_mm"] = frame["data"]["execution"]["opening_mm"] = 69
    assert "enter_workspace" not in grounding.actions(reason.public(history, frame, True))


def test_active_aperture_check_is_not_reoffered_after_wait():
    frame, history = scene()["view"], []
    frame["data"].update(xyz_mm=[0, 10, 560], carried=True)
    assert "open" in grounding.actions(reason.public(history, frame, True))
    frame = _step(history, frame, "open", 79)
    frame = _step(history, frame, "wait", 80)
    assert "open" not in grounding.actions(reason.public(history, frame, True))


def test_empty_close_and_stationary_jaw_reversal_do_not_repeat():
    req, history = scene(), []
    frame = _step(history, req["view"], "close", 2)
    after = reason.public(history, frame, True)
    for options in [grounding.actions(after), compact.available(after), mp._anchors(after)[0]]:
        assert "close" not in options and "open" in options
    with pytest.raises(ValueError, match="redundant jaw"):
        mp.compile_tool(after, mp._anchors(req)[0], answer(tool="close", dx=0, dy=0, dz=0, dyaw=0))
    frame = _step(history, frame, "open", 78)
    options = grounding.actions(reason.public(history, frame, True))
    assert "open" not in options and "close" not in options and "grasp_7" in options
    frame = _step(history, frame, "move", 78, args=dict(x=30, y=0, z=0), delta=30)
    assert "close" in grounding.actions(reason.public(history, frame, True))


def _stalled(delta=1):
    frame, history = scene()["view"], []
    frame = _step(
        history, frame, "move", 78, args=dict(x=35, y=3, z=0), status="blocked", delta=delta
    )
    return reason.public(history, frame, True)


def test_stalled_direction_cannot_be_rescaled_but_is_not_a_permanent_veto():
    req = _stalled()
    anchors, _ = mp._anchors(req)
    assert "move_x+" not in anchors and "move_x-" in anchors and "move_y+" in anchors
    alias = answer(tool="translate", dx=60, dy=-5, dz=0, dyaw=0)
    with pytest.raises(ValueError, match="same stalled direction"):
        mp.compile_tool(req, anchors, alias)
    lateral = answer(tool="translate", dx=0, dy=28, dz=0, dyaw=0)
    assert mp.compile_tool(req, anchors, lateral)[1]["args"]["y"] == 28
    changed = _stalled(18)
    assert "move_x+" in mp._anchors(changed)[0]
    assert mp.compile_tool(changed, mp._anchors(changed)[0], alias)[1]["args"]["x"] == 60


def test_checked_probe_instead_of_three_grasp_variants_is_still_a_model_choice():
    req = _stalled()
    d = req["view"]["data"]
    hypotheses = d["regions"][0]["grasp_hypotheses"]
    hypotheses.extend([dict(hypotheses[0], yaw=yaw) for yaw in (30, 60)])
    original = deepcopy(req)

    class Scripted:
        refine_enabled = False

        def log(self, *args, **kwargs):
            pass

        def call(self, stage, prompt, payload, schema):
            assert "recovery" in payload
            if stage == "proposal":
                return answer(dx=0, dy=0, dz=0, dyaw=0)
            return json.dumps(dict(choice=next(
                k for k, v in payload["choices"].items() if v["skill"] == "grasp"
            )))

    plan = mp.propose(Scripted(), req)
    assert req == original
    assert plan.options[0]["skill"] == "grasp"
    probe = next(a for a in plan.options if a["skill"] == "move")
    assert probe in grounding.actions(req).values()
    assert probe["args"]["z"] >= 0
    selection = mp.select(Scripted(), dict(req, proposed=plan.options), plan)
    assert plan.options[selection]["skill"] == "grasp"


def test_low_stall_only_offers_upward_probe_and_never_claims_a_load():
    req = _stalled()
    req["history"][0]["before"]["xyz_mm"][2] = req["view"]["data"]["xyz_mm"][2] = 50
    assert grounding.recovery_option(req, grounding.actions(req)) == "move_z+"
    req["view"]["data"].update(opening_mm=28, carried=True, hand_pixels=350)
    assert grounding.recovery_option(req, grounding.actions(req)) is None
