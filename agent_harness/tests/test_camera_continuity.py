"""Step-level checks with measured poses. No simulation or model calls."""

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from agent_harness.manipulation.arm import Arm
from agent_harness.manipulation.session import Session
from agent_harness.manipulation.visibility import CameraRecovery


def observation(x, opening=0.080, *, z=0.2):
    return dict(
        pos=np.array([x, 0.10, z]),
        quat=Rotation.from_euler("y", 1.4).as_quat(),
        absolute_pose_servo=True, opening=opening,
        opening_source="two_view_rgb_estimate" if opening is not None else "occluded",
    )


def action():
    return dict(skill="move", args=dict(x=40, y=0, z=0))


def test_position_servo_does_not_reorient_or_overshoot_translation():
    arm = Arm()
    s = observation(0.12)
    gen = arm.execute(s, action())
    cmd = next(gen)
    for _ in range(12):
        assert not np.any(cmd[3:6])
        delta = 0.05 * cmd[0]
        assert 0 <= delta <= 0.018 + 1e-10
        s = observation(s["pos"][0] + delta)
        assert s["pos"][0] <= 0.16001
        try:
            cmd = gen.send(s)
        except StopIteration:
            break
    assert arm.receipt()["status"] == "reached"


def run_session(tmp_path, monkeypatch, horizon=36):
    sess = Session(
        "place object", horizon, model=object(), engine=object(), directory=tmp_path,
        allow_camera_recovery=True, allow_visibility_probe=True, turns=3,
    )
    seen = []

    def decide(s):
        assert s["opening"] is not None
        seen.append(s["pos"][0])
        sess.seq += 1
        sess.low = [round(v * 1000) for v in s["pos"]]
        return sess.arm.execute(s, action(), remaining=sess.remaining)

    monkeypatch.setattr(sess, "_decide", decide)
    return sess, seen


def test_one_missing_frame_rechecks_before_resuming_same_skill(tmp_path, monkeypatch):
    sess, seen = run_session(tmp_path, monkeypatch)
    try:
        assert sess.step(observation(0.12))[0] > 0
        assert not sess.step(observation(0.137, None)).any()
        assert not sess.step(observation(0.137)).any()
        assert sess.step(observation(0.137))[0] > 0
        assert seen == [0.12] and sess.remaining == 32
        receipt = sess.arm.receipt()
        assert receipt["steps"] == 4 and receipt["stage_steps"]["visibility"] == 2
    finally:
        sess.close()


def test_retrace_replans_only_with_two_consistent_current_frames(tmp_path, monkeypatch):
    sess, seen = run_session(tmp_path, monkeypatch)
    try:
        sess.step(observation(0.12))
        assert not sess.step(observation(0.137, None)).any()
        cmd = sess.step(observation(0.137, None))
        assert cmd[0] == pytest.approx(-0.2) and not cmd[1:].any()
        assert not sess.step(observation(0.127)).any()
        assert not sess.step(observation(0.127, 0.075)).any()
        assert seen == [0.12]
        assert sess.step(observation(0.127, 0.075))[0] > 0
        assert seen == [0.12, 0.127] and sess.remaining == 30
        events = [json.loads(line) for line in (sess.path / "events.jsonl").read_bytes().splitlines()]
        (receipt,) = [e["receipt"] for e in events if e["event"] == "motion"]
        assert receipt["visibility_retreat"] and receipt["status"] == "blocked"
        assert receipt["opening_mm"] == 75 and receipt["steps"] == 5
    finally:
        sess.close()


@pytest.mark.parametrize("stage, gap, z, drive", [
    ("descend", 0.08, 0.2, -1), ("move", 0.03, 0.2, 1), ("move", 0.08, 0.16, -1),
    ("move", 0.08, 0.2, 1), ("lift", 0.08, 0.2, 0),
])
def test_no_unknown_gap_motion_in_contact_and_strict_timeout(stage, gap, z, drive):
    track = CameraRecovery()
    track.remember(observation(0.12, gap, z=z), np.r_[np.zeros(6), drive])
    last = dict(skill="move", stage=stage)
    for _ in range(track.LIMIT):
        assert not track.step(observation(0.134, None, z=z), last).any()
    with pytest.raises(ValueError, match="exhausted"):
        track.step(observation(0.134, None, z=z), last)


def test_no_budget_extension(tmp_path, monkeypatch):
    sess, _ = run_session(tmp_path, monkeypatch, 6)
    sess.step(observation(0.12))
    for _ in range(5):
        assert not sess.step(observation(0.12, None)).any()
    assert sess.step(observation(0.12, None)) is None and sess.remaining == 0


def test_repeated_short_gap_on_clear_transit_is_never_a_new_load(tmp_path, monkeypatch):
    sess, seen = run_session(tmp_path, monkeypatch)
    try:
        sess.step(observation(0.12, 0.089))
        for gap in (0.059, 0.059, 0.059, 0.089, 0.066, 0.089):
            assert not sess.step(observation(0.137, gap)).any()
        assert sess.step(observation(0.137, 0.090))[0] > 0
        assert seen == [0.12] and sess.remaining == 28
        assert sess.arm.receipt()["stage_steps"]["visibility"] == 6
    finally:
        sess.close()


def test_persistent_conflicting_estimate_expires_without_a_release():
    track = CameraRecovery()
    track.remember(observation(0.12, 0.089), np.zeros(7), drive=-1)
    receipt = dict(skill="press", stage="transit")
    invalid = observation(0.137, 0.059)
    for _ in range(track.LIMIT):
        assert not track.step(invalid, receipt).any()
    with pytest.raises(ValueError, match="exhausted"):
        track.step(invalid, receipt)


@pytest.mark.parametrize("stage, drive, z", [
    ("descend", -1, 0.20), ("transit", 1, 0.20), ("transit", -1, 0.14),
    ("close", 1, 0.20), ("lift", 1, 0.20),
])
def test_no_rejection_of_contact_or_closed_drive(stage, drive, z):
    track = CameraRecovery()
    track.remember(observation(0.12, 0.089, z=z), np.zeros(7), drive=drive)
    assert not track.conflict(observation(0.130, 0.039, z=z), dict(skill="grasp", stage=stage))


def test_missing_open_fingers_on_high_press_can_retrace_before_closure():
    track = CameraRecovery()
    track.remember(observation(0.12), np.zeros(7), drive=-1)
    last = dict(skill="press", stage="transit")
    assert not track.step(observation(0.137, None), last).any()
    cmd = track.step(observation(0.137, None), last)
    assert cmd[0] == pytest.approx(-0.2) and not cmd[1:].any()
