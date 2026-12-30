"""Synthetic public pad-gap and TCP sequences. No task or simulator dependency."""

import json

import numpy as np
import pytest

from agent_harness.manipulation.arm import Arm
from agent_harness.manipulation.protocol import parse
from agent_harness.manipulation.vision import project


def sample(gap_mm, xyz=(0, 0, 0.225)):
    return dict(pos=np.asarray(xyz), quat=[1, 0, 0, 0], opening=gap_mm / 1000)


def drive(arm, skill, initial, measure, remaining=130):
    args = {}
    if skill in {"grasp", "release"}:
        u, v = project([0, 0, 0.05], 999)
        extra = {"yaw": 0} if skill == "grasp" else {"clearance": 60}
        args = dict(u=u, v=v, height=50, **extra)
    s = initial
    motion = arm.execute(s, dict(skill=skill, args=args), remaining=remaining)
    cmd = next(motion)
    for tick in range(1, remaining + 1):
        receipt = arm.receipt()
        stage = receipt["stage"]
        step = receipt["stage_steps"].get(stage, 0) + 1
        gap = measure(stage, step, cmd)
        s = sample(gap, s["pos"] + cmd[:3] * 0.012)
        try:
            cmd = motion.send(s)
        except StopIteration:
            report = arm.receipt()
            assert report["steps"] == sum(report["stage_steps"].values()) == tick
            assert report == parse(json.dumps(report, allow_nan=False))
            return report
    pytest.fail("exceeded motion budget")


def test_closure_plateau_and_open_gate_are_separate_from_load_identity():
    arm = Arm()
    closing = [61, 46, 35] + [32] * 10

    def grasp(stage, step, cmd):
        if stage == "close":
            assert cmd[6] == 1
            return closing[step - 1]
        return 32 if stage == "lift" else 80

    report = drive(arm, "grasp", sample(80), grasp)
    assert (report["stage"], report["status"]) == ("lift", "reached")
    assert report["jaw"]["samples_mm"] == closing
    assert report["jaw"]["tracking"] == "stalled"
    assert report["stage_steps"]["close"] == 13
    assert "held" not in report and "success" not in report
    report["jaw"]["samples_mm"][0] = 999
    assert arm.receipt()["jaw"]["samples_mm"] == closing

    placed = drive(arm, "release", sample(32), lambda stage, *_: 78 if stage == "open" else 32)
    assert placed["jaw"]["tracking"] == "reached"
    assert placed["jaw"]["samples_mm"] == [78] * 14
    assert placed["stage_steps"]["open"] == 14
    assert "lift" not in placed["stage_steps"]


@pytest.mark.parametrize("gap,reason", [(5, "empty_closure"), (70, "close_unconfirmed")])
@pytest.mark.parametrize("lost_at", [1, 3, 8])
def test_one_lost_measurement_during_lift_stops_before_an_apparent_recovery(gap, reason, lost_at):
    def read(stage, step, cmd):
        if stage == "lift":
            assert cmd[6] == 1 and step <= lost_at
            return gap if step == lost_at else 35
        return 35 if stage == "close" else 80

    report = drive(Arm(), "grasp", sample(80), read)
    assert (report["stage"], report["status"]) == ("lift", reason)
    assert report["transport_gap_lost"] and report["opening_mm"] == gap
    assert report["stage_steps"]["lift"] == lost_at
    assert report["jaw"]["samples_mm"] == [35] * 13


@pytest.mark.parametrize("gap", [6, 69])
def test_retained_range_preserves_motion(gap):
    report = drive(Arm(), "grasp", sample(80), lambda _, __, cmd: gap if cmd[6] > 0 else 80)
    assert report["status"] == "reached"
    assert "transport_gap_lost" not in report


@pytest.mark.parametrize(
    "skill,gap,tracking,status",
    [
        ("open", 70, "reached", "reached"),
        ("open", 69, "reached", "open_unconfirmed"),
        ("open", 40, "stalled", "open_unconfirmed"),
        ("close", 80, "stalled", "close_unconfirmed"),
        ("close", 0, "reached", "reached"),
    ],
)
def test_tracking_tolerance_cannot_override_skill_gate(skill, gap, tracking, status):
    report = drive(Arm(), skill, sample(40), lambda *_: gap, remaining=12)
    assert report["jaw"]["tracking"] == tracking
    assert report["status"] == status
    assert len(report["jaw"]["samples_mm"]) == report["steps"] == 12


@pytest.mark.parametrize("tail,status,ticks", [
    ([18, 17, 17], "reached", 16),
    ([15, 5], "empty_closure", 15),
    ([28, 26, 24, 22, 20], "close_unconfirmed", 18),
])
def test_launch_waits_for_measured_closure(tail, status, ticks):
    readings = [75] * 10 + [40, 35, 30] + tail

    def read(stage, step, cmd):
        if stage == "close":
            assert not cmd[:6].any() and cmd[-1] == 1
            return readings[step - 1]
        return tail[-1] if stage == "lift" else 80

    report = drive(Arm(), "grasp", sample(80), read)
    assert report["status"] == status
    assert report["jaw"]["settle_steps"] == ticks - 13
    assert report["stage_steps"]["close"] == ticks
    assert ("lift" in report["stage_steps"]) == (status == "reached")


def test_insufficient_budget_never_starts_opening():
    def read(_, __, cmd):
        assert not cmd.any()
        return 40

    report = drive(Arm(), "open", sample(40), read, remaining=11)
    assert report["status"] == "insufficient_budget"
    assert not report["grip_changed"] and "jaw" not in report


def test_view_change_cannot_hide_lost_grip():
    arm = Arm()
    drive(arm, "close", sample(80), lambda *_: 24)
    move = dict(skill="move", args=dict(x=20, y=0, z=0))
    stream = arm.execute(sample(24), move, remaining=15)
    cmd = next(stream)
    assert cmd[0] == pytest.approx(0.36) and cmd[6] == 1
    with pytest.raises(StopIteration):
        stream.send(sample(5, (0.004, 0, 0.225)))
    receipt = arm.receipt()
    assert receipt["guarded_move"] and receipt["transport_gap_lost"]
    assert receipt["status"] == "empty_closure" and receipt["min_gap_mm"] == 5
    # An empty gripper may still need to retreat.
    assert next(arm.execute(sample(5), move, remaining=15))[0] == pytest.approx(0.72)


def test_loaded_transit_brakes_only_on_approach_without_accepting_an_overshoot():
    arm = Arm()
    drive(arm, "close", sample(80), lambda *_: 24)
    move = dict(skill="move", args=dict(x=30, y=0, z=0))
    motion = arm.execute(sample(24), move, remaining=20)
    assert next(motion)[0] == pytest.approx(0.54)
    assert motion.send(sample(24, (0.012, 0, 0.225)))[0] == pytest.approx(0.144)
    assert motion.send(sample(24, (0.022, 0, 0.225)))[0] == pytest.approx(0)
    assert motion.send(sample(24, (0.019, 0, 0.225)))[0] == pytest.approx(0.198)
    motion.send(sample(24, (0.027, 0, 0.225)))
    motion.send(sample(24, (0.034, 0, 0.225)))
    with pytest.raises(StopIteration):
        motion.send(sample(24, (0.033, 0, 0.225)))
    assert arm.receipt()["status"] == "reached"


def test_thin_load_limits_lateral_motion_but_never_credits_a_lost_grip():
    arm = Arm()
    arm.grip = 1
    action = dict(skill="move", args=dict(x=110, y=48, z=0))
    stream = arm.execute(sample(8), action, remaining=50)
    assert np.linalg.norm(next(stream)[:2]) == pytest.approx(0.14)
    assert np.linalg.norm(stream.send(sample(8, (0.004, 0, 0.225)))[:2]) == pytest.approx(0.268)
    assert np.linalg.norm(stream.send(sample(7, (0.008, 0, 0.225)))[:2]) == pytest.approx(0.18)
    with pytest.raises(StopIteration):
        stream.send(sample(5, (0.012, 0, 0.225)))
    assert arm.receipt()["thin_load_brakes"] == 3
    assert arm.receipt()["transport_gap_lost"]
    assert arm.receipt()["status"] == "empty_closure"


def test_final_descent_damps_overshoot_and_still_demands_two_in_tolerance_samples():
    arm = Arm()
    arm._budget = 20
    arm._report = dict(skill="grasp", steps=0, stage_steps={}, grip_changed=False)
    stream = arm.target(sample(80), [0, 0, 0.215], stage="descend")
    cmd = next(stream)
    assert cmd[2] == pytest.approx(-0.18)
    assert stream.send(sample(80, (0, 0, 0.216)))[2] == pytest.approx(-0.018)
    assert stream.send(sample(80, (0, 0, 0.222)))[2] < 0
    stream.send(sample(80, (0, 0, 0.216)))
    with pytest.raises(StopIteration):
        stream.send(sample(80, (0, 0, 0.215)))
