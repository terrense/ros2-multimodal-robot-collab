import json

import numpy as np
import pytest

from agent_harness.manipulation.session import Session
from agent_harness.manipulation.visibility import VisibilityProbe


def frame(y=0.30, target=0.10):
    return dict(
        pos=np.array([0.18, y, 0.20]),
        opening=None,
        opening_source="unobserved",
        observation_target=np.array([0.18, target, 0.20]),
    )


@pytest.mark.parametrize("sign", [-1, 1])
def test_signed_motion_preserves_pose_and_drive(sign):
    probe = VisibilityProbe()
    y = sign * 0.30
    for _ in range(8):
        cmd = probe.step(frame(y, sign * 0.10))
        assert np.count_nonzero(cmd) == 1 and cmd[1] == pytest.approx(-sign * 0.5)
        y += 0.05 * cmd[1]
    assert y == pytest.approx(sign * 0.10)
    probe.confirm(dict(frame(y), opening=0.032, opening_source="two_view_rgb_estimate"))
    with pytest.raises(ValueError, match="lost"):
        probe.step(frame())


@pytest.mark.parametrize(
    "bad",
    [
        dict(pos=[0, 0.3, 0.08]),
        dict(pos=[0.18, float("nan"), 0.2]),
        dict(observation_target=[0, 0.20, 0.20]),
        dict(observation_target=[0.18, 0.07, 0.23]),
        dict(observation_target=[0.18, 0.31, 0.20]),
        dict(observation_target=[0.18, -0.02, 0.20]),
        dict(observation_target=[0.18, 0.01, 0.20]),
        dict(opening=0.06),
        dict(opening_source="requested_drive"),
    ],
)
def test_no_descending_or_outward_motion_or_invented_gap(bad):
    with pytest.raises(ValueError):
        VisibilityProbe().step(dict(frame(), **bad))


def test_missing_view_cannot_extend_budget_or_escape_stall():
    probe = VisibilityProbe()
    for _ in range(4):
        probe.step(frame())
    with pytest.raises(ValueError, match="stalled"):
        probe.step(frame())
    probe = VisibilityProbe()
    for i in range(probe.LIMIT):
        probe.step(frame(0.3 - 0.002 * i))
    with pytest.raises(ValueError, match="limit"):
        probe.step(frame(0.26))


def test_visibility_confirmation_is_stationary_and_bounded():
    probe = VisibilityProbe()
    probe.step(frame(0.125))
    hold = dict(frame(0.10), observation_hold=True)
    for _ in range(3):
        assert not probe.step(hold).any()
    assert probe.steps == 4
    with pytest.raises(ValueError, match="hold"):
        probe.step(hold)
    with pytest.raises(ValueError, match="hold"):
        VisibilityProbe().step(hold)


def test_visibility_confirmation_cannot_move_goal_or_restart_motion():
    probe = VisibilityProbe()
    probe.step(frame(0.125))
    with pytest.raises(ValueError, match="hold"):
        probe.step(dict(frame(0.11, 0.11), observation_hold=True))
    probe.step(dict(frame(0.103), observation_hold=True))
    with pytest.raises(ValueError, match="cannot move"):
        probe.step(frame(0.103))
    with pytest.raises(ValueError, match="drift"):
        probe.confirm(dict(frame(0.09), opening=0.09, opening_source="two_view_rgb_estimate"))


def test_drift_or_false_confirmation_stops_the_probe():
    probe = VisibilityProbe()
    probe.step(frame())
    with pytest.raises(ValueError, match="drift"):
        probe.step(dict(frame(), pos=[0.20, 0.28, 0.20]))
    with pytest.raises(ValueError, match="evidence"):
        probe.confirm(dict(frame(0.28), opening=0.08, opening_source="drive"))


def test_session_charges_every_step_and_never_calls_the_model_blind(tmp_path):
    s = Session(
        "inspect",
        2,
        model=object(),
        engine=object(),
        directory=tmp_path,
        allow_visibility_probe=True,
    )
    assert s.step(frame())[1] == pytest.approx(-0.50)
    assert s.step(frame(0.275))[6] == 0
    assert s.step(frame(0.25)) is None
    assert s.remaining == s.seq == 0 and s.closed and s.thread is None
    rows = [json.loads(r) for r in (s.path / "events.jsonl").read_bytes().splitlines()]
    assert [r["event"] for r in rows] == ["begin", "visibility_probe", "visibility_probe", "end"]


def test_acquisition_hands_the_real_frame_to_the_planner_once(tmp_path, monkeypatch):
    s = Session(
        "inspect",
        8,
        model=object(),
        engine=object(),
        directory=tmp_path,
        allow_visibility_probe=True,
    )
    received = []

    def decide(data):
        received.append(data)
        yield np.zeros(7)

    monkeypatch.setattr(s, "_decide", decide)
    try:
        s.step(frame())
        seen = dict(frame(0.275), opening=0.03, opening_source="two_view_rgb_estimate")
        s.step(seen)
        assert received == [seen] and s.remaining == 6
        with pytest.raises(ValueError, match="lost"):
            s.step(frame(0.26))
    finally:
        s.close()
