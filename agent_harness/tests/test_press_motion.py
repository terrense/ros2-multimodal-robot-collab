"""Measured simulation press with a deterministic public wrist sensor fixture."""

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from agent_harness.manipulation import feedback, protocol, rig, vision
from agent_harness.manipulation.arm import Arm


def action(height=70, x=0.015, yaw=20):
    rig.configure("floor")
    u, v = vision.project([x, -0.020, height / 1000], 999)
    return dict(skill="press", args=dict(u=u, v=v, height=height, yaw=yaw))


def sample(**extra):
    return dict(
        pos=np.array([-0.050, 0.025, 0.110]),
        quat=np.array([1.0, 0.0, 0.0, 0.0]),
        opening=0.080,
        **extra,
    )


def estimate(request):
    return feedback.lower_bound(dict(xyz_mm=[-50, 25, 110]), request)


def drive(request, *, arm=None, start=None, budget=350, change=None):
    s = sample() if start is None else start
    arm = Arm(allow_press=True) if arm is None else arm
    stream = arm.execute(s, request, remaining=budget)
    ticks = []
    cmd = next(stream)
    while True:
        stage = arm.receipt()["stage"]
        ticks.append((stage, s["pos"].copy(), cmd.copy()))
        assert len(ticks) <= (budget or 1)
        assert np.isfinite(cmd).all() and np.max(abs(cmd)) <= 1
        rot = Rotation.from_rotvec(0.30 * cmd[3:6]) * Rotation.from_quat(s["quat"])
        s = dict(
            s,
            pos=s["pos"] + 0.025 * cmd[:3],
            quat=rot.as_quat(),
            opening=float(np.clip(s["opening"] - 0.012 * cmd[-1], 0, 0.080)),
        )
        if change:
            s = change(stage, s)
        try:
            cmd = stream.send(s)
        except StopIteration:
            break
    receipt = arm.receipt()
    assert receipt["steps"] == len(ticks)
    return receipt, ticks


@pytest.mark.parametrize("height,yaw", [(26, -90), (70, 20), (190, 90)])
def test_stroke_is_empty_vertical_and_retracted(height, yaw):
    request = action(height, yaw=yaw)
    assert protocol.interpret(json.dumps(request)) == request
    r, ticks = drive(request)
    assert r["status"] == r["press_status"] == "reached"
    assert r["estimated_steps"] == estimate(request)
    assert sum(r["stage_steps"].values()) == len(ticks)
    assert list(r["stage_steps"]) == [
        "raise",
        "transit",
        "close",
        "descend",
        "press",
        "retreat",
        "open",
    ]
    assert r["stage_steps"]["close"] == 13 and r["stage_steps"]["open"] == 14
    assert r["press_close_mm"] == [0, 0, 0]
    assert abs(r["press_stop_mm"][2] - height) <= 2
    assert r["press_retracted"] and r["opening_mm"] >= 70
    for stage, pos, cmd in ticks:
        if stage in {"close", "transit", "open"}:
            assert pos[2] * 1000 >= max(216, height + 90) - 6
        if stage == "transit":
            assert cmd[-1] == -1
        if stage == "close":
            np.testing.assert_allclose(pos[:2], [0.015, -0.020], atol=0.006)
        if stage in {"descend", "press", "retreat"}:
            assert np.all(cmd[[0, 1, 3, 4, 5]] == 0) and cmd[-1] == 1
        if stage == "descend":
            assert -0.20 <= cmd[2] <= 0
        if stage == "press":
            assert -0.06 <= cmd[2] <= 0
            if pos[2] * 1000 <= height + 10:
                assert cmd[2] >= -0.03
        if stage == "retreat":
            assert 0 <= cmd[2] <= 0.28


@pytest.mark.parametrize(
    "bad", [dict(height=25), dict(height=191), dict(u=True), dict(yaw=91), dict(lift=0)]
)
def test_press_arguments_fail_closed_at_both_interfaces(bad):
    a = action()
    a["args"].update(bad)
    with pytest.raises(ValueError):
        protocol.interpret(json.dumps(a))
    r, ticks = drive(a)
    assert r["status"] == "out_of_bounds" and len(ticks) == 1 and not ticks[0][-1].any()


def test_no_press_without_enable_open_unloaded_workspace_and_budget():
    request = action()
    with pytest.raises(TypeError):
        Arm(allow_press=1)
    for kwargs in (
        dict(arm=Arm()),
        dict(start=sample(carried=True)),
        dict(start=dict(sample(), opening=0.035)),
    ):
        r, ticks = drive(request, **kwargs)
        assert r["status"] == "blocked" and len(ticks) == 1 and not ticks[0][-1].any()
    for field in ("grip", "contact_only"):
        arm = Arm(allow_press=True)
        setattr(arm, field, 1)
        assert drive(request, arm=arm)[0]["status"] == "blocked"
    for budget in (None, estimate(request) - 1):
        r, ticks = drive(request, budget=budget)
        assert r["status"] == "insufficient_budget" and len(ticks) == 1 and not ticks[0][-1].any()
    assert drive(action(x=0.290))[0]["status"] == "out_of_bounds"


@pytest.mark.parametrize("fault", ["obstruction", "drift", "gap"])
def test_high_closure_and_transit_are_checked(fault):
    def change(stage, s):
        if stage == "close":
            if fault == "obstruction":
                s["opening"] = max(s["opening"], 0.022)
            elif fault == "drift":
                s["pos"][2] -= 0.014
        if stage == "transit" and fault == "gap":
            s["opening"] = 0.010
        return s

    r, _ = drive(action(), change=change)
    assert r["status"] == {
        "drift": "blocked", "obstruction": "close_unconfirmed", "gap": "open_unconfirmed"
    }[fault]
    assert not {"descend", "press", "retreat", "open"}.intersection(r["stage_steps"])
    if fault == "gap":
        assert "close" not in r["stage_steps"]


@pytest.mark.parametrize("readings", [[59, 80, 80], [59, 59], [59, 80, 74]])
def test_high_visual_outlier_stops_and_requires_two_fresh_open_readings(readings):
    samples = iter(readings)

    def change(stage, s):
        if stage == "transit":
            s["opening"] = next(samples, 80) / 1000
        return s

    r, ticks = drive(action(), start=sample(opening_source="two_view_rgb_estimate"), change=change)
    expected = readings[1:]
    assert r["press_open_checks"] == expected
    i = next(i for i, (stage, _, _) in enumerate(ticks) if stage == "transit")
    assert all(not cmd.any() for _, _, cmd in ticks[i + 1:i + 1 + len(expected)])
    if expected == [80, 80]:
        assert r["status"] == "reached"
    else:
        assert r["status"] == "open_unconfirmed" and "close" not in r["stage_steps"]


def test_lateral_or_angular_drift_while_closing_cancels_descent():
    def shift(stage, s):
        if stage == "close":
            s["pos"][0] += 0.0006
        return s

    r, _ = drive(action(), change=shift)
    assert r["status"] == "blocked" and "descend" not in r["stage_steps"]


@pytest.mark.parametrize("fault", ["stall", "drift", "overshoot"])
def test_unmet_stroke_retracts_without_overwriting_failure(fault):
    def change(stage, s):
        if stage == "press":
            if fault == "stall":
                s["pos"][2] = max(s["pos"][2], 0.088)
            elif fault == "drift":
                s["pos"][0] += 0.012
            else:
                s["pos"][2] = 0.066
        return s

    r, _ = drive(action(), change=change)
    assert r["status"] == r["press_status"] == "blocked"
    assert r["press_retracted"] and r["actual_mm"][2] >= 210 and r["opening_mm"] >= 70
    if fault == "stall":
        assert r["press_stop_mm"][2] == 88


def test_reserved_steps_are_not_spent_trying_to_press():
    a = action()
    r, ticks = drive(a, budget=estimate(a) + 6)
    assert r["status"] == r["press_status"] == "insufficient_budget"
    assert r["press_retracted"] and r["opening_mm"] >= 70 and len(ticks) <= estimate(a) + 6


@pytest.mark.parametrize("stage", ["press", "retreat", "open"])
def test_no_completion_when_empty_jaw_withdrawal_or_reopening_fails(stage):
    def change(now, s):
        if now == stage:
            if now == "retreat":
                s["pos"][2] = 0.079
            else:
                s["opening"] = 0.012
        return s

    r, ticks = drive(action(), change=change)
    assert ticks[-1][0] == stage
    if stage == "press":
        assert r["status"] == r["press_status"] == "close_unconfirmed"
    else:
        assert r["press_status"] == "reached"
        assert r["status"] == ("blocked" if stage == "retreat" else "open_unconfirmed")
    assert bool(r.get("press_retracted")) == (stage == "open")


def test_sensor_interruption_does_not_blindly_finish_or_retreat():
    def change(stage, s):
        return None if stage == "press" else s

    r, ticks = drive(action(), change=change)
    assert ticks[-1][0] == "press" and r["status"] == "blocked" and r["press_sensor_interrupted"]
    assert sum(r["stage_steps"].values()) == r["steps"] - 1
    assert "press_retracted" not in r
    arm = Arm(allow_press=True)
    with pytest.raises(ValueError):
        next(arm.execute(dict(sample(), opening=np.nan), action(), remaining=350))
    assert arm.receipt()["steps"] == 0
    stream = arm.execute(sample(), action(), remaining=350)
    next(stream)
    stream.close()
    assert arm.receipt()["status"] == "blocked" and arm.receipt()["press_interrupted"]
    r, ticks = drive(action(), arm=Arm(), change=lambda *_: None)
    assert len(ticks) == 1 and r["press_sensor_interrupted"] and r["status"] == "blocked"
