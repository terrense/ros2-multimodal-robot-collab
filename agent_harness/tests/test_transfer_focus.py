"""A verified release can refresh a query but cannot certify goal completion."""

import json

import pytest

from agent_harness.manipulation import focus
from agent_harness.manipulation.model_transport import LocalModel

INSTRUCTION = "Move the book and the bottle to the shelf."
PHRASES = {"subject": "book", "destination": "shelf"}
HELD = {"opening_mm": 25, "identity": {"status": "supported"}}
OPENED = {
    "opening_mm": 75,
    "execution": {
        "skill": "release",
        "stage": "open",
        "status": "reached",
        "grip_changed": True,
        "steps": 14,
        "opening_mm": 75,
    },
}


def test_reconsideration_uses_exact_words_and_records_an_attempt(monkeypatch):
    model = LocalModel(lambda *a, **kw: None, interface="metric")
    state = focus.TransferFocus(INSTRUCTION)

    def reply(stage, system, payload, schema):
        assert stage == "language"
        assert payload == "Move the bottle to the shelf."
        return json.dumps({"operation": "lift", "subject": "the bottle", "destination": "shelf"})

    monkeypatch.setattr(model, "call", reply)
    state.remember({"skill": "release"}, HELD)
    assert state.update(OPENED, PHRASES, model) == {
        "subject": "bottle",
        "destination": "shelf",
        "intent": "lift",
    }
    assert state.attempts == ["book"]
    assert state.update(OPENED, PHRASES, model) is None
    assert focus.TransferFocus(INSTRUCTION).attempts == []


@pytest.mark.parametrize(
    "change",
    [
        {"skill": "open"},
        {"stage": "transit"},
        {"status": "blocked"},
        {"grip_changed": False},
        {"steps": 0},
        {"opening_mm": 55},
        {"transport_gap_lost": True},
        {"contact_only": True},
    ],
)
def test_release_requires_a_fresh_supported_completion(change):
    state = focus.TransferFocus(INSTRUCTION)
    state.remember({"skill": "release"}, HELD)
    data = dict(OPENED, execution=dict(OPENED["execution"], **change))
    assert state.update(data, PHRASES, object()) is None
    assert not state.attempts


@pytest.mark.parametrize("subject", ["tray", "book", "shelf", "it", ""])
def test_unmentioned_or_reused_subject_keeps_original_focus(monkeypatch, subject):
    model = LocalModel(lambda *a, **kw: None, interface="metric")
    monkeypatch.setattr(model, "reconsider", lambda *a: {"subject": subject})
    state = focus.TransferFocus(INSTRUCTION)
    state.remember({"skill": "release"}, HELD)
    assert state.update(OPENED, PHRASES, model) is None


def test_single_transfer_or_unconfirmed_load_never_changes_subject():
    state = focus.TransferFocus("Lift the book and put it on the shelf.")
    state.remember({"skill": "release"}, HELD)
    assert state.update(OPENED, PHRASES, object()) is None
    state = focus.TransferFocus(INSTRUCTION)
    state.remember({"skill": "release"}, dict(HELD, identity={"status": "uncertain"}))
    assert state.update(OPENED, PHRASES, object()) is None
    assert not state.attempts


def test_independent_steps_and_coreference_are_different():
    assert focus.first_clause("Lift the cap and then move the cup.") == "Lift the cap"
    pair = "Lift the cap then place it in the bin."
    assert focus.first_clause(pair) == pair


def test_a_list_is_not_one_destination(monkeypatch):
    model = LocalModel(lambda *a, **kw: None, interface="metric")
    raw = json.dumps(dict(operation="other", subject="items", destination="a1, b2, and c3"))
    monkeypatch.setattr(model, "call", lambda *a: raw)
    assert model.phrases("Sort the items in order a1, b2, and c3.")["destination"] == ""


@pytest.mark.parametrize("last", ["turn", "budget", "more"])
def test_session_refreshes_on_next_decision_only(monkeypatch, tmp_path, last):
    from agent_harness.manipulation import grounding, session

    model = LocalModel(lambda *a, **kw: None, interface="metric")
    query = {"subject": "bottle", "destination": "shelf", "intent": "lift"}
    calls = []

    def reconsider(goal, attempts):
        calls.append((goal, attempts))
        return query

    monkeypatch.setattr(model, "reconsider", reconsider)
    s = session.Session(INSTRUCTION, 60, model=model, engine=object(), directory=tmp_path, turns=2)
    s.observer = old = grounding.Observer(s.engine, PHRASES)
    s.seq = 2 if last == "turn" else 1
    s.remaining = 0 if last == "budget" else 30
    s.low = [0, 0, 50]
    s.focus.remember({"skill": "release"}, HELD)
    monkeypatch.setattr(s.arm, "receipt", lambda: OPENED["execution"])
    monkeypatch.setattr(session.Arm, "measured_yaw", lambda _: 0)
    monkeypatch.setattr(session.rgb, "observe", lambda _: (dict(regions=[], carried=False), None))
    monkeypatch.setattr(s.excluded, "mark", lambda *args: 0)

    def enrich(self, sensors, data):
        data.update(language=self.phrases, matches={})

    monkeypatch.setattr(grounding.Observer, "enrich", enrich)
    try:
        data = s._sense({"pos": [0, 0, 0.15], "opening": 0.075})
        assert data["instruction"] == INSTRUCTION
        if last == "more":
            assert calls == [(INSTRUCTION, ("book",))]
            assert data["language"] == query
            assert s.observer is not old and data["attempted_subjects"] == ["book"]
        else:
            assert not calls and s.observer is old
    finally:
        s.close()
