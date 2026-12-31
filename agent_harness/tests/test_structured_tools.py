"""Contracts between a text planner, optional skill provider, and checked motion."""

import json
from itertools import permutations

import numpy as np
import pytest

from agent_harness.manipulation import (
    action_review,
    grounding,
    metric_policy,
    reason,
    skill_backend,
)
from agent_harness.manipulation.model_transport import LocalModel, ModelReply
from agent_harness.tests.test_metric_policy import scene


class RecordedText:
    def __init__(self, *replies):
        self.replies = iter(replies)
        self.calls = []
        self.events = []

    def complete(self, *, stage, payload, schema, **kwargs):
        body = json.loads(payload)
        self.calls.append((stage, body, schema))
        reply = next(self.replies)
        if callable(reply):
            reply = reply(body)
        return ModelReply("recorded", json.dumps(reply), 2, 3)

    def client(self, skill=None):
        client = LocalModel(
            lambda event, **kw: self.events.append((event, kw)),
            backend=self, skill_backend=skill, interface="metric",
        )
        client.refine_enabled = False
        return client


def yaw_choice(body):
    return {"choice": next(k for k, a in body["choices"].items() if a.get("yaw") == 17)}


def run(req, client):
    return reason.deliberate(req, [], req["view"], client.transact)


def test_query_then_generate_new_contact_on_same_frame():
    req = scene()
    d = req["view"]["data"]
    d["control_tick"] = 13
    d["regions"][0]["measurement"] = dict(status="unavailable", reason="no_depth")
    text = RecordedText({"tool": "measure_7"}, {"tool": "adjust_pick_7"},
                        dict(dx=5, dy=-3, dz=3, dyaw=17), yaw_choice)
    action, options = run(req, text.client())
    assert action["args"]["height"] == 53 and action not in grounding.actions(req).values()
    assert [i[0] for i in text.calls] == ["proposal", "proposal", "parameters", "selection"]
    assert text.calls[0][2]["required"] == ["tool"]
    assert text.calls[1][1]["measurement"]["source_tick"] == 13
    assert "measure_7" not in text.calls[1][2]["properties"]["tool"]["enum"]
    assert "consult_skill" not in text.calls[0][1]["tools"]
    assert any(a["skill"] == "wait" for a in options)
    assert set(text.calls[2][2]["required"]) == {"dx", "dy", "dz", "dyaw"}


def test_read_is_bounded_and_depth_and_unassigned_cues_do_not_grant_offsets():
    req = scene()
    d = req["view"]["data"]
    d.update(depth_available=True, surface_motion=[dict(tick=4)])
    d["regions"][0]["measurement"] = dict(status="measured", in_workspace=False)
    text = RecordedText({"tool": "measure_7"}, {"tool": "measure_7"}, {"tool": "wait"})
    act, _ = run(req, text.client())
    assert act["skill"] == "wait" and len(text.calls) == 3
    assert "adjust_pick_7" not in text.calls[0][1]["tools"]
    assert text.calls[0][1]["capabilities"]["outside_workspace"] == [7]
    assert text.calls[1][1]["measurement"]["surface"]["in_workspace"] is False
    assert any(e == "tool_rejected" for e, _ in text.events)


@pytest.mark.parametrize("bad", [True, 29, 7.2, "0"])
def test_invalid_parameter_cannot_reach_motion_or_spend_an_extra_read(bad):
    text = RecordedText({"tool": "adjust_pick_7"}, dict(dx=bad, dy=0, dz=0, dyaw=0), {"tool": "wait"})
    assert run(scene(), text.client())[0]["skill"] == "wait"
    assert [v[0] for v in text.calls] == ["proposal", "parameters", "proposal"]
    assert not set(text.calls[-1][1]["tools"]) & {"adjust_pick_7", "turn", "translate", "measure_7"}


def test_explicit_decline_after_seeing_comparisons():
    text = RecordedText({"tool": "pick_7"}, {"choice": "inspect"})
    assert run(scene(), text.client())[0]["skill"] == "wait"
    assert len(text.calls) == 2 and "inspect" in text.calls[-1][2]["properties"]["choice"]["enum"]


@pytest.mark.parametrize("what", ["before", "arguments", "during"])
def test_selection_sealed_against_in_place_changes(what):
    req = scene()

    def mutate(body):
        if what == "during":
            req["view"]["data"]["remaining"] -= 1
        return {"choice": "inspect"}

    client = RecordedText({"tool": "pick_7"}, mutate).client()
    plan = metric_policy.propose(client, req)
    if what == "before":
        req["view"]["data"]["xyz_mm"][0] += 3
    elif what == "arguments":
        plan.options[0]["args"]["yaw"] += 1
    with pytest.raises(ValueError, match="stale|changed"):
        metric_policy.select(client, dict(req, proposed=plan.options), plan)


def test_order_independent_binding_for_all_permutations():
    req = scene()
    model = RecordedText({"tool": "adjust_pick_7"}, dict(dx=6, dy=1, dz=1, dyaw=17)).client()
    plan = metric_policy.propose(model, req)
    assert len(plan.options) == 3
    for perm in permutations(range(3)):
        opts = [plan.options[i] for i in perm]
        ids = [plan.ids[i] for i in perm]
        p = metric_policy.Plan(req["view"], opts, ids, "metric", action_review.signature(req["view"], opts, ids))
        selected = metric_policy.select(RecordedText(yaw_choice).client(), dict(req, proposed=opts), p)
        assert opts[selected] == plan.options[0]


def test_failure_history_needs_continuity_and_different_wrist_axis():
    req = scene()
    action = metric_policy._anchors(req)[0]["pick_7"][1]
    d = req["view"]["data"]
    d["execution"] = dict(skill="grasp", stage="descend", status="blocked", opening_mm=d["opening_mm"])
    history = [dict(frame=dict(seq=i, data=d), action=action, options=[action]) for i in range(2)]
    refreshed = reason.public(history, dict(seq=2, data=d), True)
    assert action_review.exhausted(refreshed, action)
    assert not action_review.exhausted(refreshed, dict(action, args=dict(action["args"], yaw=35)))
    assert action_review.exhausted(refreshed, dict(action, args=dict(action["args"], lift=0)))
    assert action not in grounding.actions(refreshed).values()
    d["execution"]["track_start_tick"] = 4
    assert not action_review.exhausted(refreshed, action)
    assert not action_review.recent_sites(history, dict(seq=5, data=d))


class Skill:
    def __init__(self, accepts=False, stale=False, excess=False):
        self.spec = skill_backend.SkillSpec("test", accepts, ("grasp",))
        self.stale, self.excess = stale, excess

    def suggest(self, frame, *, tools, subgoal):
        assert all(a.startswith(("pick_", "pinch_")) for a in tools)
        self.goal = subgoal
        return skill_backend.SkillOffer(
            "old" if self.stale else frame.token, "pick_7", dx=500 if self.excess else 6, dyaw=17,
        )


@pytest.mark.parametrize("accepts,stale,excess", [(False, False, False), (True, False, False),
                                                  (True, True, False), (True, False, True)])
def test_skill_contract(accepts, stale, excess):
    req = scene()
    provider = Skill(accepts, stale, excess)
    text = RecordedText({"tool": "consult_skill"}, {"tool": "wait"} if stale or excess else yaw_choice)
    client = text.client(provider)
    req["task_plan"] = {"effect": "raise"}
    d = req["view"]["data"]
    d.update(opening_source="observed", control_tick=14)
    im = np.zeros((4, 5, 3), np.uint8)
    client.skill_frame = skill_backend.capture(d, [im], 0)
    im[:] = 99
    assert client.skill_frame.rgb[0][1] == bytes(60)
    act, _ = run(req, client)
    assert client.skill_frame is None
    assert provider.goal == ("raise" if accepts else None)
    if stale or excess:
        assert act["skill"] == "wait"
    else:
        assert act["args"]["yaw"] == 17 and len(text.calls) == 2


def test_stale_frame_disables_consultation():
    req = scene()
    client = RecordedText().client(Skill())
    d = req["view"]["data"]
    d.update(opening_source="observed", control_tick=1)
    client.skill_frame = skill_backend.capture(d, [], 0)
    d["control_tick"] += 1
    assert not skill_backend.offered(client, req, metric_policy._anchors(req)[0])
    with pytest.raises(ValueError):
        LocalModel(print, skill_backend=Skill())


def test_read_arbitrary_pixel_without_a_grasp_binding():
    from agent_harness.manipulation import scene_geometry
    from agent_harness.manipulation.vision import project
    from agent_harness.tests.test_scene_geometry import slope_scene

    req = scene()
    d = req["view"]["data"]
    d.update(depth_available=True, control_tick=1, xyz_mm=[0, 0, 260])
    sensors = slope_scene()
    u, v = project((0.035, -0.030, 0.068), 999)
    text = RecordedText({"tool": "measure_point"}, {"u": u, "v": v}, {"tool": "wait"})
    client = text.client()
    reader = scene_geometry.PointReader(sensors, 0, 1)
    client.point_reader = reader
    sensors["depth_m"][:] = 0
    assert run(req, client)[0]["skill"] == "wait"
    assert text.calls[-1][1]["measurement"]["surface"]["status"] == "measured"
    assert text.calls[-1][1]["measurement"]["measured_contact"] is False
    assert "measure_point" not in text.calls[-1][2]["properties"]["tool"]["enum"]
    d["control_tick"] += 1
    with pytest.raises(ValueError, match="stale point"):
        reader.read(req["view"], u, v)


def test_occluded_low_descent_prevents_refinement_on_all_paths():
    from agent_harness.manipulation import contact_proposal
    from agent_harness.tests.test_contact_proposal import ask, request

    req = request()
    assert contact_proposal.opportunity(req)
    d = req["view"]["data"]
    d.update(xyz_mm=[0, 0, 76], identity=dict(status="uncertain"))
    d["execution"] = dict(
        skill="grasp", status="blocked", stage="descend", actual_mm=d["xyz_mm"],
        target_mm=[0, 0, 47], grip_changed=False, opening_mm=d["opening_mm"],
    )
    req["history"] = [dict(action=dict(skill="grasp"))]
    assert contact_proposal.opportunity(req) is None
    with pytest.raises(ValueError, match="no fresh contact"):
        contact_proposal.resolve(req, ask(), {})


def test_final_tick_closes_without_requesting_impossible_comparison(tmp_path):
    from agent_harness.manipulation.session import Session

    text = RecordedText()
    session = Session("hold", 1, engine=object(), model=text.client(), directory=tmp_path)
    assert session.step({}) is None
    assert session.closed and not session.failed and not text.calls
    assert session.remaining == 1
    events = [json.loads(line)["event"] for line in (session.path / "events.jsonl").read_text().splitlines()]
    assert "budget_tail" in events and "dispatch" not in events


def test_current_association_read_before_a_new_plan():
    from agent_harness.tests.test_task_plan import GOAL, miss, model, reply

    client, backend, _, _ = model(reply())
    client.phrases(GOAL)
    for budget in (100, 80, 60):
        d = dict(miss(budget), identity=dict(status="uncertain"))
        assert client.review_plan(d, released=False) is None
    assert len(backend.calls) == 1
    assert client.plan_context()["challenge"] == "reacquire"


def test_mutation_during_proposal_is_not_sealed_as_current():
    req = scene()

    def mutate(body):
        req["view"]["data"]["remaining"] -= 1
        return {"tool": "wait"}

    with pytest.raises(ValueError, match="changed while proposing"):
        metric_policy.propose(RecordedText(mutate).client(), req)


@pytest.mark.parametrize("name,values", [
    ("translate", {"dx": 4, "dy": 8, "dz": 7}),
    ("turn", {"dyaw": -15}),
])
def test_distinct_parameter_spaces(name, values):
    req = scene()
    req["view"]["data"]["wrist_yaw"] = 0
    text = RecordedText({"tool": name}, values, {"choice": "inspect"})
    action, options = run(req, text.client())
    assert set(text.calls[1][2]["required"]) == set(values)
    assert action["skill"] == "wait"
    assert options[0]["skill"] == ("turn" if name == "turn" else "move")
