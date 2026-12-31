"""Synthetic public geometry for a simulation-only vertical contact tool."""

import json

import pytest

from agent_harness.manipulation import feedback, grounding, recovery, rig
from agent_harness.manipulation import metric_policy as policy
from agent_harness.manipulation.model_transport import LocalModel
from agent_harness.manipulation.vision import project
from agent_harness.tests.test_metric_policy import answer, scene


@pytest.fixture(autouse=True)
def camera():
    previous = rig.PROFILE
    yield
    rig.configure(previous)


def request_at_surface():
    req = scene()
    d = req["view"]["data"]
    d.update(sim_press=True, language={"intent": "press"}, instruction="Push down on the top")
    r = d["regions"][0]
    r.update(width_mm=105, width_px=116, center_span_exceeds_jaw=True, grasp_mode="edge")
    r["grasp_hypotheses"][0]["u"] += 48
    return req


def test_vertical_target_uses_center_not_ungraspable_span():
    req = request_at_surface()
    anchors, _ = policy._anchors(req)
    d = req["view"]["data"]
    r = d["regions"][0]
    rid, action = policy.compile_tool(
        req, anchors, answer(tool="press_7", dx=0, dy=0, dz=0, dyaw=0)
    )
    assert action["skill"] == "press" and rid == 7
    assert action["args"]["u"] == r["u"] != anchors["pick_7"][1]["args"]["u"]
    with pytest.raises(ValueError):
        policy.compile_tool(req, anchors, answer(tool="press_7"))
    _, branches = recovery._trials(recovery._frame(req["view"], 0), [], [action])
    branch, = branches
    assert branch["duration_steps"] == feedback.lower_bound(d, action)
    assert not branch["gain"] and not branch["after"]["held"] and not branch["delta"]
    assert branch["target_mm"] == r["xyz_mm"]


@pytest.mark.parametrize("update", [
    dict(sim_press=False), dict(language={"intent": "push"}), dict(opening_mm=60),
    dict(remaining=30), dict(carried=True), dict(depth_available=True),
    dict(identity={"status": "supported"}), dict(matches={}),
])
def test_press_requires_a_clear_empty_hand_and_observed_top(update):
    req = request_at_surface()
    req["view"]["data"].update(update)
    assert "press_7" not in policy._anchors(req)[0]


def test_depth_observation_reprojects_surface_above_close_height():
    req = request_at_surface()
    d = req["view"]["data"]
    d["depth_available"] = True
    r = d["regions"][0]
    point = dict(u=r["u"], v=r["v"], height=50, yaw=0)
    r.update(grasp_hypotheses=[point], depth_contact=point, depth_top_mm=68)
    press = policy._anchors(req)[0]["press_7"][1]
    assert press["args"]["height"] == 68
    assert max(map(abs, policy._site(press)[:2])) <= 2
    r["finger_obstacle"] = True
    assert "press_7" not in policy._anchors(req)[0]


def test_second_decision_can_compare_distinct_effects_and_choose_inspection(monkeypatch):
    req = request_at_surface()
    model = LocalModel(lambda *a, **kw: None, interface="metric")

    def respond(stage, question, context, schema):
        if stage == "proposal":
            return answer(tool="press_7", dx=0, dy=0, dz=0, dyaw=0)
        assert stage == "selection"
        choices = context["choices"]
        assert {a["skill"] for a in choices.values()} == {"press", "wait", "grasp"}
        assert len({a["effect"] for a in choices.values()}) == 3
        inspect = next(key for key, a in choices.items() if a["skill"] == "wait")
        return json.dumps(dict(choice=inspect))

    monkeypatch.setattr(model, "call", respond)
    options = json.loads(model.transact("proposal", req))["options"]
    _, trials = recovery._trials(recovery._frame(req["view"], 0), [], options)
    result = model.transact("selection", dict(req, proposed=options, comparison=dict(branches=trials)))
    assert options[json.loads(result)["selected"]]["skill"] == "wait"


def test_failed_descent_with_a_distant_ambiguous_replacement_needs_inspection():
    req = request_at_surface()
    d = req["view"]["data"]
    d["identity"] = dict(status="uncertain")
    d["matches"]["destination"] = dict(status="candidate", best_id=7)
    d["xyz_mm"] = [130, -180, 90]
    d["execution"] = dict(skill="grasp", stage="descend", status="blocked", grip_changed=False,
                          target_mm=[130, -180, 30], actual_mm=d["xyz_mm"], opening_mm=79)
    u, v = project((0.130, -0.180, 0.030), 999)
    req["history"] = [dict(action=dict(skill="grasp", args=dict(u=u, v=v, height=30, yaw=0)),
                           before=dict(xyz_mm=[0, 0, 216]))]
    assert feedback.displaced_subject(req)
    assert set(grounding.actions(req)) == {"move_z+", "wait"}
    assert set(policy._anchors(req)[0]) == {"move_z+", "wait"}
    d["execution"]["track_start_tick"] = 8
    assert not feedback.displaced_subject(req)
    del d["execution"]["track_start_tick"]
    d["regions"][0]["stereo_confidence"] = 75
    assert not feedback.displaced_subject(req)


def test_visual_conflict_during_open_transit_does_not_authorize_release():
    req = request_at_surface()
    d = req["view"]["data"]
    d.update(carried=True, opening_mm=59, hand_pixels=400)
    d["execution"] = dict(skill="press", stage="transit", status="open_unconfirmed",
                          grip_changed=False, opening_mm=59)
    assert {a["skill"] for a in grounding.actions(req).values()} == {"wait"}


def test_open_hand_stalled_near_support_and_lost_all_visual_contacts():
    req = scene()
    d = req["view"]["data"]
    args = d["regions"][0]["grasp_hypotheses"][0]
    req["history"] = [dict(action=dict(skill="grasp", args=args), before=dict(xyz_mm=[0, 0, 216]))]
    d.update(xyz_mm=[19, 30, 32], regions=[], identity=dict(status="uncertain"), matches={})
    d["execution"] = dict(skill="grasp", stage="descend", status="blocked", grip_changed=False,
                          target_mm=[0, 0, 26], actual_mm=d["xyz_mm"], opening_mm=79)
    assert set(policy._anchors(req)[0]) == {"move_z+", "wait"}
    for change in ({"opening_mm": 55}, {"carried": True}, {"identity": {"status": "supported"}},
                   {"depth_available": True}):
        altered = dict(req, view=dict(req["view"], data=dict(d, **change)))
        assert not feedback.displaced_subject(altered)
    d["execution"]["stage"] = "lift"
    assert not feedback.displaced_subject(req)
