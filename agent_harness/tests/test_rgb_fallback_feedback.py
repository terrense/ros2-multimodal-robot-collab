"""Depth is available, but a particular RGB pinch has no metric support."""

import json
from copy import deepcopy

import pytest

from agent_harness.manipulation import contact_proposal, feedback, grounding, metric_policy, reason
from agent_harness.manipulation.model_transport import LocalModel
from agent_harness.tests.test_metric_policy import answer, scene


def after_empty():
    frame = scene()["view"]
    frame["data"]["depth_available"] = True
    frame["data"]["matches"] = {"subject": dict(status="uncertain", best_id=None, ranking=[])}
    pose = frame["data"]["regions"][0]["grasp_hypotheses"][0]
    low = [2, 0, 54]
    history = []
    actions = [
        dict(skill="grasp", args=dict(pose, lift=0)),
        dict(skill="move", args=dict(x=0, y=0, z=60)),
        dict(skill="open", args={}),
        dict(skill="wait", args=dict(steps=5)),
    ]
    for i, action in enumerate(actions):
        history.append(dict(frame=frame, action=action, options=[action]))
        frame = dict(deepcopy(frame), seq=i + 1)
        end = low[:] if i == 0 else [2, 0, 114]
        gap = 0 if i <= 1 else 80
        frame["data"].update(
            opening_mm=gap,
            xyz_mm=end,
            execution=dict(
                skill=action["skill"],
                stage="close" if i == 0 else action["skill"],
                status="empty_closure" if i == 0 else "reached",
                opening_mm=gap,
                actual_mm=end,
                grip_changed=i in (0, 2),
            ),
            stroke=dict(low_xyz_mm=end, lift_mm=0),
        )
    frame["data"]["regions"][0].update(id=9, grasp_hypotheses=[dict(pose, u=pose["u"] + 2)])
    return reason.public(history, frame, True)


def grasp(req, **updates):
    pose = req["view"]["data"]["regions"][0]["grasp_hypotheses"][0]
    return dict(skill="grasp", args=dict(pose, **updates))


def test_both_contact_modes_and_previous_action_aliases_are_checked():
    req = after_empty()
    before = deepcopy(req)
    rejected = {}
    choices = grounding.actions(req, rejected=rejected)
    assert rejected["grasp_9"] == "unverified_empty_site"
    assert "wait" in choices and "move_z+" in choices and len(choices) >= 2
    assert "empty" in grounding.recovery_hint(req)
    anchors, _ = metric_policy._anchors(req)
    assert not {"pick_9", "pinch_9"} & set(anchors)
    for action in (grasp(req), grasp(req, lift=0)):
        assert feedback.repeats_descent(req, action)
        stale = {"pick_9": (9, action)}
        with pytest.raises(ValueError):
            metric_policy.compile_tool(req, stale, answer(tool="pick_9", dx=0, dy=0, dz=0, dyaw=0))
    assert not contact_proposal.opportunity(req)
    assert req == before


def test_new_angle_is_available_on_same_region():
    req = after_empty()
    req["view"]["data"]["regions"][0]["grasp_hypotheses"].append(grasp(req, yaw=25)["args"])
    choices = grounding.actions(req)
    assert "grasp_9" not in choices and "angle1_9" in choices
    anchors, _ = metric_policy._anchors(req)
    for name in ("pick_9", "pinch_9"):
        assert anchors[name][1]["args"]["yaw"] == 25
    assert feedback.repeats_empty_site(req, grasp(req, yaw=179))
    for edited in (dict(yaw=15), dict(height=70), dict(v=410)):
        assert not feedback.repeats_empty_site(req, grasp(req, **edited))


@pytest.mark.parametrize(
    "new", ["depth", "stereo", "subject", "tracking", "release", "expired", "plain_rgb"]
)
def test_new_evidence_or_expiry_releases_only_the_local_veto(new):
    req = after_empty()
    d = req["view"]["data"]
    r = d["regions"][0]
    if new == "depth":
        r["depth_contact"] = grasp(req)["args"]
    elif new == "stereo":
        r["stereo_confidence"] = 45
    elif new == "subject":
        d["matches"]["subject"].update(status="candidate", best_id=9)
    elif new == "tracking":
        d["execution"]["track_start_tick"] = 0
    elif new == "expired":
        req["view"]["seq"] += 1
    elif new == "release":
        req["memory"]["evidence"][-1]["action"]["skill"] = "release"
    elif new == "plain_rgb":
        d["depth_available"] = False
    assert "grasp_9" in grounding.actions(req)
    d["opening_mm"] = 32
    d["identity"] = dict(status="supported")
    assert "grasp_9" not in grounding.actions(req)


def test_new_measurement_elsewhere_cannot_unlock_the_empty_point():
    req = after_empty()
    d = req["view"]["data"]
    other = dict(d["regions"][0], id=1, grasp_hypotheses=[grasp(req, v=425)["args"]])
    other["depth_contact"] = other["grasp_hypotheses"][0]
    d["regions"].append(other)
    d["matches"]["subject"].update(status="candidate", best_id=1)
    assert feedback.repeats_empty_site(req, grasp(req))


@pytest.mark.parametrize(
    "change",
    [
        dict(suspect="lift_gap_lost"),
        dict(opening_mm=7),
        dict(stroke=None),
        dict(stroke=dict(low_xyz_mm=[2, 0, 54], lift_mm=36)),
        dict(stroke=dict(low_xyz_mm=[-22, 0, 54], lift_mm=0)),
        dict(seq=4),
        dict(hold_supported=True),
    ],
)
def test_unverified_close_or_invalid_prefix_does_not_veto(change):
    req = after_empty()
    req["memory"]["failures"][0].update(change)
    assert not feedback.repeats_empty_site(req, grasp(req))


def test_menu_fallback_and_refinement_cannot_reintroduce_a_rejected_site(monkeypatch):
    req = after_empty()
    model = LocalModel(lambda *_args, **_kwargs: None, interface="metric")
    stages = []

    def call(stage, system, payload, schema):
        stages.append(stage)
        if "tools" in payload:
            assert "pinch_9" not in payload["tools"]
            return "{}"
        assert "grasp_9" not in payload["actions"]
        if stage == "proposal":
            return json.dumps(dict(first="move_z+", second="wait"))
        return json.dumps(dict(first="move_z+"))

    monkeypatch.setattr(model, "call", call)
    options = reason.candidates(model.transact("proposal", req))
    assert all(a["skill"] != "grasp" for a in options)
    query = dict(req, proposed=options, comparison=None)
    assert json.loads(model.transact("selection", query))["selected"] == 0
    assert stages == ["proposal", "proposal", "proposal", "selection"]
    with pytest.raises(ValueError):
        grounding.expand("direct", req, '{"first":"grasp_9"}')
    injected = grasp(req)
    query["proposed"].append(injected)
    with pytest.raises(ValueError):
        grounding.expand("selection", query, '{"first":"contact_refined"}', refined=injected)
    with pytest.raises(ValueError):
        grounding.prepare("selection", query, refined=injected)
