"""Offline negative checks for the shared local model and sensor session."""

import io
import json
import sqlite3
from email.message import Message
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.request import HTTPHandler
from urllib.response import addinfourl

import numpy as np
import pytest

from agent_harness.manipulation import episode, rig
from agent_harness.manipulation.model_transport import MAX_RESPONSE, LocalModel
from agent_harness.manipulation.session import Session
from agent_harness.tests.test_cross_benchmark import Recorder


@pytest.fixture
def local(monkeypatch):
    monkeypatch.setenv("RUA_MODEL_URL", "http://127.0.0.1:18875/v1/chat/completions")
    return LocalModel(Mock(), Mock())


@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
def test_redirect_never_issues_a_second_request(local, monkeypatch, code):
    calls = []

    def fake_http(handler, request):
        calls.append(request.full_url)
        headers = Message()
        headers["Location"] = "http://example.invalid/other"
        response = addinfourl(io.BytesIO(), headers, request.full_url, code)
        response.msg = "redirect"
        return response

    monkeypatch.setattr(HTTPHandler, "http_open", fake_http)
    with pytest.raises(HTTPError) as failure:
        local.call("proposal", "system", "private input", {})
    failure.value.close()
    assert calls == [local.url]
    local.usage.assert_not_called()
    local.log.assert_called_once_with("inference_error", stage="proposal", kind="HTTPError")


@pytest.mark.parametrize(
    "url",
    [
        "http://elsewhere.invalid/model",
        "http://:secret@localhost/path",
        "http://127.0.0.1:0/",
        "http://127.0.0.1:65536/",
        "http://localhost:/",
    ],
)
def test_reject_invalid_local_address(url, monkeypatch):
    monkeypatch.setenv("RUA_MODEL_URL", url)
    with pytest.raises(ValueError):
        LocalModel(Mock())


def response(**override):
    payload = {
        "model": "cpu",
        "choices": [{"message": {"content": "{}"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 3},
    }
    return json.dumps({**payload, **override}).encode()


@pytest.mark.parametrize(
    "raw",
    [
        response().ljust(MAX_RESPONSE + 1),
        response(model=""),
        response(usage={"prompt_tokens": True, "completion_tokens": 1}),
        response(usage={"prompt_tokens": 3, "completion_tokens": -1}),
        response(usage={"prompt_tokens": 7}),
    ],
    ids=["oversize", "model", "boolean", "negative", "missing"],
)
def test_invalid_response_or_usage_is_a_transport_error(local, raw):
    local.client.open = Mock(return_value=io.BytesIO(raw))
    with pytest.raises(ValueError):
        local.call("proposal", "system", "text", {})
    local.usage.assert_not_called()
    local.log.assert_called_once_with("inference_error", stage="proposal", kind="ValueError")


def test_missing_answer_still_accounts_for_measured_usage(local):
    local.client.open = Mock(return_value=io.BytesIO(response(choices=[])))
    with pytest.raises(ValueError):
        local.call("proposal", "system", "text", {})
    assert local.usage.call_args.kwargs["output_tokens"] == 3
    local.log.assert_called_once_with("inference_error", stage="proposal", kind="ValueError")


def test_exact_size_limit_and_valid_zero_counts_are_allowed(local):
    raw = response(usage={"prompt_tokens": 0, "completion_tokens": 0}).ljust(MAX_RESPONSE)
    local.client.open = Mock(return_value=io.BytesIO(raw))
    assert local.call("proposal", "system", "text", {}) == "{}"
    local.usage.assert_called_once()
    assert local.log.call_args.args[0] == "inference"


@pytest.fixture
def sensors():
    rig.configure("suite_table")
    image = np.full((256, 256, 3), 167, np.uint8)
    try:
        yield dict(
            pos=np.array([0.0, 0.0, 0.15]),
            quat=np.array([1.0, 0.0, 0.0, 0.0]),
            opening=0.08,
            images=(image, image.copy()),
        )
    finally:
        rig.configure("floor")


def events(session):
    return [json.loads(row) for row in (session.path / "events.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("stage", ["language", "proposal", "selection"])
def test_model_error_reaches_caller_without_dispatch(tmp_path, sensors, stage):
    class Broken(Recorder):
        def phrases(self, instruction):
            if stage == "language":
                raise TimeoutError
            return super().phrases(instruction)

        def transact(self, current, payload):
            if stage == current:
                raise TimeoutError
            return super().transact(current, payload)

    s = Session("Move item.", 60, model=Broken(), engine=object(), directory=tmp_path, turns=2)
    try:
        with pytest.raises(TimeoutError):
            s.step(sensors)
        with pytest.raises(RuntimeError, match="failed session"):
            s.step(sensors)
    finally:
        s.close()
    rows = events(s)
    assert not any(row["event"] in ("dispatch", "motion") for row in rows)
    assert rows[-1]["event"] == "end" and rows[-1]["failed"]
    assert not s.backend.history


def test_early_close_records_unobserved_control_without_extra_model_turn(tmp_path, sensors):
    model = Recorder()
    s = Session("Move item.", 60, model=model, engine=object(), directory=tmp_path, turns=2)
    try:
        assert s.step(sensors).shape == (7,)
    finally:
        s.close()
    rows = events(s)
    assert model.calls == ["language", "proposal", "selection"]
    assert sum(row["event"] == "motion_unverified" for row in rows) == 1
    assert not any(row["event"] == "motion" for row in rows)
    assert not rows[-1]["failed"]
    ledger = sqlite3.connect(s.path / "ledger.sqlite")
    try:
        assert ledger.execute(
            "SELECT status, call_ok, physical_effect_verified FROM commands"
        ).fetchall() == [("completed", 1, None)]
    finally:
        ledger.close()


def test_unexpected_end_from_planner_is_not_a_normal_stream_close(tmp_path, sensors):
    model = Recorder()
    model.transact = Mock(side_effect=episode.End)
    s = Session("Move item.", 60, model=model, engine=object(), directory=tmp_path, turns=2)
    try:
        with pytest.raises(episode.End):
            s.step(sensors)
    finally:
        s.close()
    assert events(s)[-1]["failed"]


def test_unexpected_exit_during_shutdown_cannot_look_like_normal_completion(
    monkeypatch, tmp_path, sensors
):
    def stopped(backend, ledger_path, ready):
        backend.read_frame(0)
        backend.emit(dict(skill="wait", args=dict(steps=1)))
        return Mock(failure="interrupted", receipts=[])

    monkeypatch.setattr(episode, "run_closed_loop", stopped)
    s = Session("Move item.", 60, model=Recorder(), engine=object(), directory=tmp_path, turns=2)
    assert s.step(sensors).shape == (7,)
    with pytest.raises(RuntimeError, match="interrupted"):
        s.close()
    assert events(s)[-1]["failed"]
