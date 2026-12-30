"""Public image/pose samples only. No model service or simulator."""

import json

import numpy as np
import pytest

from agent_harness.manipulation import empty_view, rig
from agent_harness.manipulation.session import Session

SETTING = "RUA_EMPTY_VIEW_HOLD_STEPS"


def sample(**changes):
    gray = np.full((256, 256, 3), 176, dtype=np.uint8)
    data = {
        "pos": np.array([0, 0, 0.32]),
        "quat": np.array([0.0, 0.0, 0.0, 1.0]),
        "opening": 0.080,
        "images": (gray, gray.copy()),
        "depth_m": np.ones((256, 256), np.float32),
    }
    return dict(data, **changes)


def session(tmp_path, monkeypatch, limit, horizon=450, **options):
    if limit is None:
        monkeypatch.delenv(SETTING, raising=False)
    else:
        monkeypatch.setenv(SETTING, str(limit))
    rig.configure("floor")
    agent = Session(
        "Inspect the visible work surface",
        horizon,
        model=object(),
        engine=object(),
        directory=tmp_path,
        turns=4,
        **options,
    )
    received = []

    def decide(frame):
        received.append(frame)
        # A recognizable ordinary control so a hidden extra dwell is visible.
        agent.seq += 1
        yield np.array([0.25, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])

    monkeypatch.setattr(agent, "_decide", decide)
    return agent, received


def events(agent):
    return [json.loads(line) for line in (agent.path / "events.jsonl").read_bytes().splitlines()]


@pytest.mark.parametrize("limit", [None, 0])
def test_disabled_by_default(tmp_path, monkeypatch, limit):
    agent, received = session(tmp_path, monkeypatch, limit)
    frame = sample()
    assert agent.step(frame)[0] == 0.25 and received[0] is frame
    assert not any(e["event"].startswith("empty_view") for e in events(agent))
    agent.close()


@pytest.mark.parametrize("raw", ["-1", "1.5", "yes"])
def test_malformed_setting_is_not_a_duration(monkeypatch, raw):
    monkeypatch.setenv(SETTING, raw)
    with pytest.raises(ValueError, match=SETTING):
        empty_view.EmptyViewHold.configured(400)


def test_real_frontend_empty_and_budget_exit(tmp_path, monkeypatch):
    agent, received = session(tmp_path, monkeypatch, 3)
    for tick in range(1, 4):
        assert np.array_equal(agent.step(sample()), np.zeros(7))
        assert agent.remaining == 450 - tick and not agent.seq
        assert not received and agent.thread is None and agent.observer is None
    latest = sample()
    assert agent.step(latest)[0] == 0.25 and received[0] is latest
    assert agent.remaining == 446 and agent.empty_view is None
    assert [e["remaining"] for e in events(agent) if e["event"] == "empty_view_hold"] == [
        449,
        448,
        447,
    ]
    assert events(agent)[-1]["reason"] == "budget"
    agent.close()


def test_reserve_protects_short_episodes_and_oversize_requests(tmp_path, monkeypatch):
    agent, received = session(tmp_path, monkeypatch, 999999, horizon=122)
    assert np.array_equal(agent.step(sample()), np.zeros(7))
    assert np.array_equal(agent.step(sample()), np.zeros(7))
    assert agent.remaining == 120
    agent.step(sample())
    assert len(received) == 1 and agent.remaining == 119
    agent.close()
    assert empty_view.EmptyViewHold.configured(120) is None
    assert empty_view.EmptyViewHold.configured(601).limit == 400


@pytest.mark.parametrize("cause", ["region", "possible_load"])
def test_even_weak_visual_evidence_wakes_on_that_sample(tmp_path, monkeypatch, cause):
    agent, received = session(tmp_path, monkeypatch, 40)
    assert np.array_equal(agent.step(sample()), np.zeros(7))
    frame = sample()

    def observe(s):
        assert s is frame
        return {
            "regions": [{}] if cause == "region" else [],
            "carried": cause == "possible_load",
        }, []

    monkeypatch.setattr(empty_view.rgb, "observe", observe)
    assert agent.step(frame)[0] == 0.25
    assert len(received) == 1 and received[0] is frame and agent.remaining == 448
    assert agent.empty_view is None and events(agent)[-1]["reason"] == cause
    agent.close()


@pytest.mark.parametrize(
    "changes,reason",
    [
        (dict(depth_m=None), "depth"),
        (dict(depth_m=np.full((256, 256), np.inf, np.float32)), "depth"),
        (dict(opening=0.043), "jaw"),
        (dict(opening_source="two_view_rgb_estimate"), "jaw"),
        (dict(opening=0.075), "drift"),
        (dict(pos=[0, 0, 0.10]), "clearance"),
        (dict(pos=[0.32, 0, 0.32]), "clearance"),
        (dict(pos=[0, 0.008, 0.32]), "drift"),
        (dict(quat=[0.0, 0.0, 0.1, np.sqrt(0.99)]), "drift"),
    ],
)
def test_sensor_loss_or_drift_cannot_rearm(tmp_path, monkeypatch, changes, reason):
    agent, received = session(tmp_path, monkeypatch, 500)
    assert np.array_equal(agent.step(sample()), np.zeros(7))
    frame = sample(**changes)
    assert agent.step(frame)[0] == 0.25
    assert received[0] is frame and events(agent)[-1]["reason"] == reason
    assert agent.empty_view is None
    agent.close()


def test_original_anchor_and_sign_invariant_attitude(tmp_path, monkeypatch):
    agent, _ = session(tmp_path, monkeypatch, 80)
    for dy in (0, 0.002, 0.004):
        assert np.array_equal(
            agent.step(sample(pos=[0, dy, 0.32], quat=[0, 0, 0, -1 if dy else 1])), np.zeros(7)
        )
    assert agent.step(sample(pos=[0, 0.006, 0.32]))[0] == 0.25
    assert events(agent)[-1]["reason"] == "drift"
    agent.close()


def test_controller_can_end_before_first_model_turn(tmp_path, monkeypatch):
    agent, received = session(tmp_path, monkeypatch, 60)
    agent.step(sample())
    agent.close()
    assert agent.step(sample()) is None and agent.remaining == 449 and not received
    assert events(agent)[-1] == dict(event="end", seq=0, remaining=449, failed=False)
