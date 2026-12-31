"""Sensor-only revision of physical contacts and malformed tool proposals."""

import json
from copy import deepcopy

import pytest

from agent_harness.manipulation import feedback, grounding, reason
from agent_harness.manipulation import metric_policy as mp
from agent_harness.tests.test_metric_policy import answer, scene


def failed_contact(*, empty=False, retreat=False):
    frame = scene()["view"]
    pose = frame["data"]["regions"][0]["grasp_hypotheses"][0]
    command = dict(skill="grasp", args=dict(pose, lift=0) if empty else pose)
    history = [dict(frame=frame, action=command, options=[command])]
    current = dict(deepcopy(frame), seq=1)
    gap = 3 if empty else 80
    end = [2, -7, 50 if empty else 58]
    current["data"].update(
        opening_mm=gap,
        xyz_mm=end,
        execution=dict(
            skill="grasp",
            status="empty_closure" if empty else "blocked",
            stage="close" if empty else "descend",
            grip_changed=empty,
            target_mm=frame["data"]["regions"][0]["xyz_mm"],
            actual_mm=end,
            opening_mm=gap,
            orientation_error_mrad=5,
        ),
    )
    if retreat:
        move = dict(skill="move", args=dict(x=0, y=0, z=60))
        history.append(dict(frame=current, action=move, options=[move]))
        current = dict(deepcopy(current), seq=2)
        current["data"].update(
            xyz_mm=[2, -7, 118],
            execution=dict(
                skill="move",
                status="reached",
                stage="move",
                grip_changed=False,
                opening_mm=gap,
                actual_mm=[2, -7, 118],
            ),
        )
    # The next segmentation has a fresh ID and a slightly different center.
    region = current["data"]["regions"][0]
    region.update(id=4, grasp_hypotheses=[dict(pose, u=pose["u"] + 2, yaw=yaw) for yaw in (0, 25)])
    current["data"].pop("matches")
    return reason.public(history, current, True)


@pytest.mark.parametrize("empty,retreat", [(False, False), (False, True), (True, False)])
def test_revise_same_silhouette_even_after_short_retreat(empty, retreat):
    req = failed_contact(empty=empty, retreat=retreat)
    original = deepcopy(req)
    assert "vertical_stops" not in req["memory"]
    misses = feedback.recent_misses(req)
    assert len(misses) == 1
    choices = grounding.actions(req)
    assert feedback.similar_contact(misses, choices["grasp_4"])
    assert not feedback.similar_contact(misses, choices["angle1_4"])
    previous = choices["grasp_4"]["args"]
    for yaw, repeated in ((-179, True), (14, True), (15, False)):
        a = dict(skill="grasp", args=dict(previous, lift=0, yaw=yaw))
        assert feedback.similar_contact(misses, a) is repeated
    anchors, ordered = mp._anchors(req)
    assert dict(ordered) == choices
    assert anchors["pick_4"][1] == choices["angle1_4"]
    assert anchors["pinch_4"][1]["args"]["yaw"] == 25
    assert req == original


@pytest.mark.parametrize(
    "change",
    [
        dict(track_start_tick=0),
        dict(stage="lift"),
        dict(stage="transit"),
        dict(actual_mm=[30, 0, 8]),
        dict(status="timeout"),
        dict(transport_gap_lost=True),
        dict(opening_mm=37),
        dict(target_mm=[70, -10, 50]),
    ],
)
def test_skip_unrelated_receipts(change):
    req = failed_contact()
    req["view"]["data"]["execution"].update(change)
    assert not feedback.recent_misses(req)


def test_stale_or_dynamic_contact_does_not_reorder_new_anchors():
    req = failed_contact(retreat=True)
    req["view"]["data"]["depth_available"] = True
    assert not feedback.recent_misses(req)
    req["view"]["data"]["depth_available"] = False
    req["memory"]["evidence"][0]["seq"] -= 1
    assert not feedback.recent_misses(req)
    assert mp._anchors(req)[0]["pick_4"][1]["args"]["yaw"] == 0


class Scripted:
    refine_enabled = False

    def __init__(self, *answers):
        self.answers = iter(answers)
        self.calls, self.logs = [], []

    def call(self, stage, prompt, payload, schema):
        self.calls.append((stage, payload, schema["properties"]))
        return next(self.answers)

    def log(self, event, **data):
        self.logs.append((event, data))


def fixed(name):
    return answer(tool=name, dx=0, dy=0, dz=0, dyaw=0)


@pytest.mark.parametrize(
    "invalid",
    [
        fixed("translate"),
        answer(tool="move_z+"),
        answer(tool="wait"),
        answer(tool="translate", dx=100, dy=99, dyaw=0),
        "wrong format",
    ],
)
def test_second_call_is_a_checked_menu_even_in_recovery(invalid):
    req = failed_contact()
    scripted = Scripted(invalid, fixed("pick_4"), json.dumps(dict(choice="A")))
    plan = mp.propose(scripted, req)
    _, initial, _ = scripted.calls[0]
    _, retry, schema = scripted.calls[1]
    assert "recovery" in initial and "revise" not in initial
    assert "translate" in initial["tools"] and "translate" not in retry["tools"]
    assert "turn" not in retry["tools"]
    assert retry["tools"] == schema["tool"]["enum"]
    assert "recent_contacts_without_load" in retry and retry["revise"]
    assert retry["moves_mm"]["move_z+"]["z"] == 60
    assert all(schema[k]["enum"] == [0] for k in ("dx", "dy", "dz", "dyaw"))
    assert plan.options[0] == grounding.actions(req)["angle1_4"]
    assert any(a["skill"] == "move" for a in plan.options)
    selected = mp.select(scripted, dict(req, proposed=plan.options), plan)
    assert plan.options[selected] == grounding.actions(req)["angle1_4"]
    assert not scripted.calls[2][1]["choices"]["A"]["repeats_contact"]


def test_untrusted_client_cannot_sneak_a_valid_offset_into_the_fixed_retry():
    req = scene()
    model = Scripted(fixed("translate"), answer())
    assert mp.propose(model, req) is None
    assert len(model.calls) == 2
    assert model.logs[-1][1]["reason"] == "revision requires an unmodified anchor"


def test_keep_choice_if_no_alternative_and_warn_on_lift_toggle():
    req = failed_contact(empty=True)
    req["view"]["data"]["regions"][0]["grasp_hypotheses"].pop()
    anchors, _ = mp._anchors(req)
    info = mp.context(req, anchors)
    assert all(info["anchors"][k]["repeats_contact"] for k in ("pick_4", "pinch_4"))
    assert "grasp_4" in grounding.actions(req)


def test_revision_looks_back_at_most_two_receipts():
    req = failed_contact(retreat=True)
    original = feedback.recent_misses(req)
    req["history"].insert(0, {})
    req["memory"]["evidence"].insert(0, {})
    assert feedback.recent_misses(req) == original


def test_continuous_retry_keeps_revised_angle_and_safe_probe():
    req = failed_contact()
    model = Scripted(answer(tool="pick_4", dx=8, dy=0, dz=0, dyaw=-25))
    plan = mp.propose(model, req)
    assert len(model.calls) == 1 and plan.origin == "metric"
    assert [a["args"]["yaw"] for a in plan.options if a["skill"] == "grasp"] == [0, 25]
    assert any(a["skill"] == "move" for a in plan.options)


def test_unrelated_negative_fit_does_not_overtake_a_positive_fit_retry():
    req = failed_contact()
    choices = grounding.actions(req)
    options = [choices["grasp_4"], choices["angle1_4"]]
    plan = mp.Plan(req["view"], options, [4, 9], "anchor")
    branches = [
        dict(action=a, score=score, duration_steps=40)
        for a, score in zip(options, (2, -2), strict=True)
    ]
    model = Scripted(json.dumps(dict(choice="A")))
    query = dict(req, proposed=options, comparison=dict(branches=branches))
    assert mp.select(model, query, plan) == 0
    assert model.calls[0][1]["choices"]["A"]["repeats_contact"]
