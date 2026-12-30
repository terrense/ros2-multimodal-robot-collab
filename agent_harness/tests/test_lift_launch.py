"""Synthetic public TCP and aperture sequences. No dynamics or object labels."""

import json

import numpy as np
import pytest

from agent_harness.manipulation import protocol, rig
from agent_harness.manipulation.arm import Arm
from agent_harness.manipulation.vision import project


def stream(*, controller=None, scale=0.012, delay=0, stop_at=None, gap=34, loss=None,
           samples=None, budget=170):
    """Apply deterministic sensor increments to test the command envelope."""
    arm = controller() if controller else Arm(ramped_lift=True)
    u, v = project([0, 0, 0.050], 999)
    action = dict(skill="grasp", args=dict(u=u, v=v, height=50, yaw=0))
    x, y, _ = rig.locate(u, v, 50)
    s = dict(pos=np.array([x, y, 0.225]), quat=np.array([1, 0, 0, 0]), opening=0.08)
    motion = arm.execute(s, action, remaining=budget)
    cmd = next(motion)
    launch, measured, before = [], [], []
    for tick in range(budget):
        report = arm.receipt()
        stage = report["stage"]
        mm = 80
        gain = 0.012
        if stage == "lift":
            if not launch:
                measured.append([round(1000 * s["pos"][2]), round(1000 * s["opening"])])
            launch.append(cmd.copy())
            n = len(launch)
            mm = gap if loss is None or n != loss[0] else loss[1]
            if samples:
                mm = samples[min(n, len(samples)) - 1]
            gain = 0 if n <= delay or (stop_at is not None and n >= stop_at) else scale
        else:
            before.append(cmd.copy())
            if stage == "close":
                index = report["stage_steps"].get("close", 0)
                mm = max(gap, (63, 49, 37)[index]) if index < 3 else gap
        s = dict(s, pos=s["pos"] + cmd[:3] * gain, opening=mm / 1000)
        if stage == "lift":
            measured.append([round(s["pos"][2] * 1000), mm])
        try:
            cmd = motion.send(s)
        except StopIteration:
            result = arm.receipt()
            assert result["steps"] == tick + 1
            assert protocol.parse(json.dumps(result, allow_nan=False)) == result
            return result, np.asarray(launch), measured, np.asarray(before)
    raise AssertionError("control exceeded its budget")


@pytest.mark.parametrize("ramped", [False, True])
def test_accelerating_gap_loss_brakes_before_empty_without_reopening(ramped):
    gaps = [34, 35, 35, 36, 36, 31, 25, 16, 7, 2]
    result, controls, _, _ = stream(controller=lambda: Arm(ramped_lift=ramped), samples=gaps)
    assert result["lift_brake_at_mm"][1] == 31
    assert result["lift_brake_steps"] == 4
    assert result["status"] == "empty_closure" and result["transport_gap_lost"]
    assert len(controls) == len(gaps)
    assert np.all(controls[:6, 2] > 0)
    assert np.all(controls[6:, :6] == 0) and np.all(controls[:, -1] == 1)


def test_settled_grip_resumes_bounded_lift_without_extending_budget():
    result, controls, _, _ = stream(controller=Arm, samples=[34, 32, 30, 30])
    assert result["status"] == "reached"
    assert result["lift_brake_steps"] == 4
    np.testing.assert_allclose(controls[3:7, 2], [0, 0, 0.15, 0.35])
    assert np.all(controls[:, -1] == 1)


def test_gap_jitter_or_slow_compression_does_not_change_launch():
    for samples in ([35, 33, 34, 33, 35], [33, 32, 31, 30, 29]):
        result, _, _, _ = stream(controller=Arm, samples=samples)
        assert result["status"] == "reached" and "lift_brake_steps" not in result


def test_loss_during_measured_hold_is_not_a_transit_stall():
    # Sensor sequence from a local lift. The final 2 mm sample tests the
    # loss guard on the same skill rather than a second transport request.
    gaps = [33, 34, 34, 34, 32, 23, 18, 15, 13, 12, 10, 9, 9, 2]
    result, controls, _, _ = stream(controller=Arm, gap=33, samples=gaps)
    assert result["status"] == "empty_closure"
    assert result["transport_gap_lost"] and result["opening_mm"] == 2
    assert result["lift_hold_samples"] >= 6
    assert len(controls) == len(gaps)
    assert controls[5, 2] > 0
    assert np.all(controls[6:, :6] == 0)


def test_grip_stabilizing_after_a_long_brake_can_resume_but_not_hide_a_stall():
    gaps = [33, 34, 34, 34, 32, 23, 18, 15, 13, 12, 10, 9, 9, 9]
    result, controls, _, _ = stream(controller=Arm, gap=33, samples=gaps)
    assert result["status"] == "reached"
    assert 6 <= result["lift_hold_samples"] <= 8
    assert np.all(controls[:, -1] == 1)
    failed, _, _, _ = stream(controller=Arm, gap=33, samples=gaps, stop_at=6)
    assert failed["status"] == "blocked"
    assert failed["stage_steps"]["lift"] <= 5 + Arm.STALL_STEPS + 8


def test_repeated_brakes_have_a_finite_hold_allowance():
    result, _, _, _ = stream(controller=Arm, gap=34, samples=[30, 34] * 20, stop_at=1)
    assert result["status"] == "blocked"
    assert result["lift_hold_samples"] == 8
    assert result["stage_steps"]["lift"] == Arm.STALL_STEPS + 8


def test_default_preserves_full_command_and_still_records_height_and_loss():
    default, controls, measured, before = stream(controller=Arm, loss=(10, 4))
    ramped, slow, _, other = stream(loss=(10, 4))
    assert not default["ramped_lift"] and ramped["ramped_lift"]
    assert default["lift_z_gap_mm"] == measured
    assert default["status"] == ramped["status"] == "empty_closure"
    assert default["transport_gap_lost"]
    assert controls[0, 2] == pytest.approx(1.0)
    assert np.linalg.norm(slow[0, :3]) == pytest.approx(0.1)
    np.testing.assert_array_equal(before, other)
    with pytest.raises(TypeError):
        Arm(ramped_lift="false")


@pytest.mark.parametrize("scale", [0.012, 0.025, 0.050])
@pytest.mark.parametrize("gap", [6, 34, 69])
def test_bounded_launch_and_measured_progress(scale, gap):
    result, controls, samples, _ = stream(scale=scale, gap=gap)
    assert result["status"] == "reached"
    assert result["lift_z_gap_mm"] == samples[:25]
    assert abs(result["error_mm"][2]) <= 6
    assert np.all(controls[:, -1] == 1)
    assert np.linalg.norm(controls[0, :3]) == pytest.approx(0.10)
    for control, pair in zip(controls, samples[:-1], strict=True):
        if pair[0] - samples[0][0] < 30:
            assert np.linalg.norm(control[:3]) <= 0.25


@pytest.mark.parametrize("value,reason", [(4, "empty_closure"), (70, "close_unconfirmed")])
def test_latest_gap_stops_lift_before_another_command(value, reason):
    result, controls, samples, _ = stream(loss=(10, value))
    assert result["status"] == reason
    assert result["jaw"]["samples_mm"] == [63, 49, 37] + [34] * 10
    assert result["transport_gap_lost"]
    assert len(controls) == 10
    assert result["lift_z_gap_mm"] == samples
    assert result["lift_z_gap_mm"][-1][1] == value


def test_delayed_start_cannot_accelerate_before_measurement():
    result, controls, _, _ = stream(delay=3)
    np.testing.assert_allclose(controls[:4, 2], 0.10)
    assert result["status"] == "reached"


def test_no_extension_when_progress_stops():
    result, controls, _, _ = stream(scale=0.007, stop_at=36)
    assert result["status"] == "timeout"
    assert len(controls) == 36
    assert "extended_lift" not in result
    stalled, controls, _, _ = stream(scale=0)
    assert stalled["status"] == "blocked"
    assert len(controls) == Arm.STALL_STEPS


def test_progress_extension_stays_inside_stage_and_skill_budget():
    result, controls, _, _ = stream(scale=0.007)
    assert result["extended_lift"] and result["status"] == "reached"
    assert 36 < len(controls) <= 72
    limited, controls, _, _ = stream(scale=0.007, budget=result["steps"] - 4)
    assert limited["extended_lift"] and limited["status"] == "insufficient_budget"
    assert limited["steps"] == result["steps"] - 4
    expired, controls, _, _ = stream(scale=0.004)
    assert expired["extended_lift"] and expired["status"] == "timeout"
    assert len(controls) == 72
