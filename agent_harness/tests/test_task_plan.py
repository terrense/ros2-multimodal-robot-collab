"""In-memory planner fixtures only. No server, simulator, model or task registry."""

import json

import pytest

from agent_harness.manipulation import focus, model_transport, task_plan

GOAL = (
    "Pull the latch of the drawer with the right arm, then put both discs on the shelf "
    "without tilting them."
)


def reply(**changes):
    row = dict(
        operation="pull", subject="drawer", destination="", part="latch",
        effect="Pull the latch", verify="motion", constraints=["without tilting them"],
        pending=["put both discs on the shelf"],
    )
    return json.dumps(dict(row, **changes))


class Backend:
    def __init__(self, *answers):
        self.answers = iter(answers)
        self.calls = []

    def complete(self, **kwargs):
        self.calls.append(kwargs)
        return model_transport.ModelReply("fixture", next(self.answers), 20, 3)


def model(*answers):
    backend = Backend(*answers)
    events, usage = [], []
    instance = model_transport.LocalModel(
        lambda tag, **row: events.append((tag, row)),
        lambda **row: usage.append(row),
        interface="metric", backend=backend,
    )
    return instance, backend, events, usage


def miss(remaining, **changes):
    execution = dict(
        skill="grasp", status="blocked", stage="descend", grip_changed=False, steps=20,
        opening_mm=78, target_mm=[1, 2, 20], actual_mm=[3, 5, 64],
        motion_evidence={"next_check": "remeasure_height_and_clearance"},
    )
    execution.update(changes)
    return dict(remaining=remaining, execution=execution, opening_mm=78, carried=False)


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.setenv("RUA_TASK_PLAN", "1")
    monkeypatch.setenv("RUA_MODEL_URL", "http://127.0.0.1:18875/v1/chat/completions")
    monkeypatch.delenv("RUA_SIM_PRESS", raising=False)


def test_part_actor_effect_and_original_obligations_reach_all_planner_calls():
    m, backend, _, usage = model(reply(destination="right arm"), "{}", "{}", "{}", "{}")
    query = m.phrases(GOAL)
    assert query == {"subject": "latch", "destination": "", "intent": "pull"}
    assert backend.calls[0]["payload"] == GOAL
    assert set(task_plan.FIELDS) <= set(backend.calls[0]["schema"]["required"])
    assert backend.calls[0]["max_tokens"] > 80
    for stage in ("proposal", "parameters", "selection", "contact"):
        payload = {"extra": "unchanged"}
        m.call(stage, "choose", payload, {})
        assert payload == {"extra": "unchanged"}
        request = json.loads(backend.calls[-1]["payload"])
        assert request["instruction"] == GOAL
        ctx = request["task_plan"]
        assert ctx["actor"] == "right" and ctx["object"] == "drawer"
        assert ctx["part"] == "latch" and ctx["active"] == query
        assert ctx["quantities"] == ["both"]
        assert ctx["constraints"] == ["without tilting them"]
        assert ctx["pending"] == ["put both discs on the shelf"]
        assert ctx["progress"] == "unverified" and ctx["verify"] == "motion"
    assert len(usage) == 5 and all(u["model"] == "fixture" for u in usage)


def test_revision_preserves_constraints_scopes_and_evidence():
    m, backend, events, _ = model(
        reply(part=""), reply(constraints=[], pending=[]), reply(),
    )
    query = m.phrases(GOAL)
    assert query["subject"] == "drawer"
    state = focus.TransferFocus(GOAL)
    for _ in range(3):
        assert state.update(miss(370), query, m) is None
    assert len(backend.calls) == 1
    revised = state.update(miss(350), query, m)
    assert revised["subject"] == "latch"
    prompt = json.loads(backend.calls[-1]["payload"])
    assert prompt["instruction"] == GOAL
    assert prompt["evidence"]["last_motion"]["actual_mm"] == [3, 5, 64]
    assert prompt["evidence"]["check"] == "remeasure_height_and_clearance"
    assert m.plan_context()["progress"] == "interrupted"
    assert m.plan_context()["revision"] == 1
    assert m.plan_context()["challenge"] == "change_approach"
    assert m.plan_context()["constraints"] and m.plan_context()["pending"]
    for n in range(330, 10, -20):
        assert state.update(miss(n), revised, m) is None
    assert len(backend.calls) == 1 + task_plan.MAX_REVISIONS
    assert sum(name == "plan_revision" for name, _ in events) == 2


@pytest.mark.parametrize(
    "changes",
    [
        {"grip_changed": True}, {"transport_gap_lost": True}, {"contact_lost": True},
        {"opening_mm": 65}, {"track_ambiguous": True}, {"steps": 0},
        {"contact_only": True}, {"visibility_retreat": True}, {"finger_obstacle": True},
        {"motion_evidence": {"load": "gap_lost"}},
    ],
)
def test_no_revision_in_uncertain_contact_or_visibility(changes):
    m, backend, _, _ = model(reply())
    m.phrases(GOAL)
    for n in (80, 60, 40):
        assert m.review_plan(miss(n, **changes), released=False) is None
    assert len(backend.calls) == 1


def test_confirmation_is_partial_and_public_no_evaluator_or_repeated_transfer():
    m, backend, _, _ = model(reply())
    m.phrases(GOAL)
    plan = m.task_plan
    lift = miss(80, status="reached", stage="lift", motion_evidence={"load": "gap_stable_unverified"})
    plan.review(lift)
    plan.observe(dict(lift, control_tick=10, identity={"status": "supported"}, score=1))
    context = plan.context()
    assert context["evidence"]["load"] == "gap_stable_unverified"
    assert context["progress"] == "contact_only"
    assert "score" not in json.dumps(context)
    assert "success" not in json.dumps(context)
    assert plan.review(miss(50, skill="release", status="reached"), released=True) is None
    assert plan.context()["progress"] == "transfer_unverified"
    assert plan.context()["attempts_unverified"] == ["latch"]
    assert plan.context()["pending"]
    assert len(backend.calls) == 1


def test_inconsistent_or_invented_revision_leaves_the_previous_grounding():
    m, _, events, _ = model(reply(), reply(subject="invented", part=""), reply(verify="success"))
    m.phrases(GOAL)
    for n in (120, 100, 80, 60):
        assert m.review_plan(miss(n), released=False) is None
    assert m.plan_context()["revision"] == 0
    assert m.plan_context()["active"]["subject"] == "latch"
    assert sum(tag == "plan_rejected" for tag, _ in events) == 2


def test_legacy_interface_does_not_gain_extra_stages(monkeypatch):
    monkeypatch.setenv("RUA_TASK_PLAN", "0")
    basic = json.dumps(dict(operation="pull", subject="drawer", destination=""))
    m, backend, _, _ = model(basic, "{}")
    assert m.phrases(GOAL)["subject"] == "drawer"
    assert backend.calls[0]["payload"] == focus.first_clause(GOAL)
    assert "effect" not in backend.calls[0]["schema"]["properties"]
    assert m.plan_context() is None
    for n in (90, 70, 50):
        assert m.review_plan(miss(n), released=False) is None
    m.call("selection", "select", {}, {})
    assert len(backend.calls) == 2
    assert backend.calls[-1]["payload"] == "{}"


def test_actor_is_not_a_destination_but_a_lateral_location_can_be():
    text = "Move two items to the right hand side."
    m, *_ = model(reply(subject="items", destination="right hand side", part="", operation="lift"))
    assert m.phrases(text)["destination"] == "right hand side"
    assert m.plan_context()["actor"] is None
    assert m.plan_context()["quantities"] == ["two"]


@pytest.mark.parametrize("fields", [
    {"constraints": ["two"] * 4}, {"part": 9}, {"verify": "done"}, {"complete": True},
    {"operation": "press"}, {"pending": "next"},
])
def test_proposal_cannot_extend_schema_or_override_effect_verification(fields):
    m, _, _, usage = model(reply(**fields))
    with pytest.raises(ValueError):
        m.phrases(GOAL)
    assert m.task_plan is None
    assert len(usage) == 1


def test_injected_planner_is_accounted_before_rejecting_empty_output():
    m, _, events, usage = model("")
    with pytest.raises(ValueError, match="missing model text"):
        m.phrases(GOAL)
    assert usage[0]["output_tokens"] == 3
    assert events[-1][0] == "inference_error"
