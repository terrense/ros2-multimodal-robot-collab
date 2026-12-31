"""Recorded-sensor contracts. No simulator, inference endpoint or scoring hook."""

import json

import numpy as np
import pytest

from agent_harness.manipulation import motion_evidence as ev
from agent_harness.manipulation import protocol, rgb, rig, tracking
from agent_harness.manipulation.arm import Arm
from agent_harness.manipulation.visibility import CameraRecovery
from agent_harness.manipulation.vision import project


@pytest.fixture(autouse=True)
def calibrated():
    rig.configure("floor")
    yield
    rig.configure("floor")


def sample(x=0, y=0, z=225, gap=80, **kw):
    return dict(
        pos=np.array([x, y, z], float) / 1000, quat=np.array([1., 0., 0., 0.]),
        opening=None if gap is None else gap / 1000,
        opening_source="occluded" if gap is None else "two_view_rgb_estimate", **kw
    )


def action():
    return dict(skill="move", args=dict(x=60, y=0, z=0))


def pick():
    u, v = project([0., 0., 0.050], 999)
    return dict(skill="grasp", args=dict(u=u, v=v, height=50, yaw=0))


def consume(arm, s, move, observe, budget=120):
    run = arm.execute(s, move, remaining=budget)
    cmd = next(run)
    for tick in range(budget):
        try:
            s = observe(s, arm.receipt(), cmd)
            cmd = run.send(s)
        except StopIteration:
            receipt = arm.receipt()
            assert receipt["steps"] == tick + 1
            assert protocol.parse(json.dumps(receipt, allow_nan=False)) == receipt
            return receipt
    pytest.fail("controller exceeded the available control steps")


def follow_pose(s, receipt, cmd):
    gap = 40 if receipt["stage"] in {"close", "lift"} else 80
    return dict(s, pos=s["pos"] + 0.012 * cmd[:3], opening=gap / 1000)


def test_archive_no_invented_history_or_collision():
    r = dict(stage="descend", status="blocked", target_mm=[8, 9, 42], actual_mm=[11, 13, 93])
    e = ev.describe(r)
    assert e["fault"] == "vertical_shortfall"
    assert e["xy_error_mm"] == 5 and e["z_error_mm"] == 51
    assert e["position_trend"] == e["rotation_trend"] == e["load"] == "unknown"
    assert e["requested_mm"] is None and e["stage_goal_mm"] is None
    assert ev.describe(dict(r, finger_obstacle=True))["fault"] == "finger_obstacle"
    assert ev.describe(dict(r, track_expired=True))["fault"] == "target_unconfirmed"
    assert ev.describe(dict(r, visibility_retreat=True))["fault"] == "visibility_interrupted"


def test_separating_free_approach_stops_before_static_stall():
    def retreat(s, receipt, cmd):
        assert cmd[0] > 0 and cmd[-1] <= 0
        return dict(s, pos=s["pos"] - [0.005, 0, 0])

    r = consume(Arm(), sample(), action(), retreat)
    assert r["status"] == "blocked" and r["steps"] == 3
    e = r["motion_evidence"]
    assert e["fault"] == "pose_diverging"
    assert e["position_trend"] == "diverging" and e["rotation_trend"] == "steady"
    assert e["requested_mm"] == e["stage_goal_mm"] == e["executed_goal_mm"] == [60, 0, 225]


def test_stationary_approach_retains_original_timeout_and_limits():
    r = consume(Arm(), sample(), action(), lambda s, *_: s)
    assert r["steps"] == Arm.STALL_STEPS
    assert r["motion_evidence"]["position_trend"] == "stalled"
    assert len(r["residuals_mm_mrad"]) == 5
    assert r["status"] == "blocked"


def test_motion_reset_on_corrected_target():
    win = ev.ResidualWindow([10, 2, 100])
    for i in range(4):
        win.observe(dict(
            target_mm=[10, 2, 100], actual_mm=[10, 2, 116 - i], orientation_error_mrad=300 - 20 * i
        ))
    assert ev.describe(win.export())["rotation_trend"] == "converging"
    win.observe(dict(target_mm=[12, 2, 100], actual_mm=[10, 2, 100], orientation_error_mrad=180))
    assert ev.describe(win.export())["rotation_trend"] == "unknown"
    assert win.export()["stage_goal_mm"] == [10, 2, 100]


def test_corrected_contact_separate_from_original_and_lift_target(monkeypatch):
    monkeypatch.setattr(rgb, "refine", lambda *a, **kw: (0.024, 0, 0.048))
    r = consume(Arm(), sample(images=[None]), pick(), follow_pose)
    e = r["motion_evidence"]
    assert e["requested_mm"][2] == 50 and e["contact_goal_mm"] == [24, 0, 48]
    assert e["executed_goal_mm"] == [24, 0, 225]
    assert e["load"] == "gap_stable_unverified" and e["co_motion"] == "unknown"
    assert e["next_check"] == "verify_effect"


def test_slow_cumulative_contraction_brakes_inside_existing_lift_budget():
    def contracting(s, receipt, cmd):
        result = follow_pose(s, receipt, cmd)
        if receipt["stage"] == "lift":
            i = receipt["stage_steps"].get("lift", 0)
            result.update(pos=s["pos"] + 0.007 * cmd[:3], opening=max(32, 39 - i) / 1000)
        return result

    r = consume(Arm(ramped_lift=True), sample(), pick(), contracting)
    assert r["cumulative_gap_brake"] and r["lift_brake_steps"] == 4
    assert r["motion_evidence"]["load"] == "gap_changed_unverified"
    assert r["motion_evidence"]["co_motion"] == "unknown"


def test_loss_takes_precedence_over_ephemeral_gap_stability():
    r = dict(
        status="empty_closure", stage="lift", transport_gap_lost=True,
        lift_z_gap_mm=[[100, 40], [108, 40], [116, 40]]
    )
    assert ev.describe(r)["load"] == "gap_lost"
    assert ev.describe(dict(r, transport_gap_lost=False, lift_z_gap_mm=[]))["load"] == "unknown"


@pytest.mark.parametrize("moves", [True, False])
def test_witness_compares_fixed_and_following_hypotheses_without_certifying_load(moves):
    texture = np.random.default_rng(17).integers(0, 256, size=(9, 11, 3), dtype=np.uint8)

    def frame(z):
        rgb = np.zeros((256, 256, 3), dtype=np.uint8)
        s = sample(z=z, images=[rgb])
        x, y = project(s["pos"] if moves else sample(z=50)["pos"], 256)
        rgb[y + 5:y + 14, x - 5:x + 6] = texture
        return s

    witness = ev.LiftWitness(frame(50))
    witness.observe(frame(100), 50)
    assert witness.result() == "unknown"
    witness.observe(frame(100), 50)
    assert witness.result() == "unknown"
    witness.observe(frame(150), 100)
    assert witness.result() == ("patch_follows" if moves else "patch_stays")
    assert ev.describe(dict(co_motion=witness.result()))["load"] == "unknown"


@pytest.mark.parametrize("decline", [1, 2])
def test_non_planar_observation_must_be_fresh_at_descent_and_closure(monkeypatch, decline):
    class Probe:
        measured_relief = True
        obstructed = ambiguous = recovered = rejected_obstacle = 0
        checks = 0

        def observe(self, tick, s):
            pass

        def measured_motion(self, tick):
            return None

        def confirmed(self, tick, goal):
            assert goal[2] == pytest.approx(0.050)
            self.checks += 1
            return self.checks < decline

    target = Probe()
    monkeypatch.setattr(tracking.MovingContactTrack, "start", lambda *_: target)
    monkeypatch.setattr(rgb, "refine", lambda *_a, **_k: pytest.fail("unexpected RGB override"))
    r = consume(Arm(), sample(depth_m=True, images=[None]), pick(), follow_pose)
    assert r["status"] == "blocked" and r["relief_unconfirmed"]
    assert "close" not in r["stage_steps"] and r["motion_evidence"]["fault"] == "target_unconfirmed"
    assert target.checks == decline


def test_camera_reports_budget_exhaustion_without_fabricating_an_opening():
    track = CameraRecovery()
    track.remember(sample(), np.zeros(7))
    for _ in range(track.LIMIT):
        assert not track.step(sample(gap=None), dict(skill="move", stage="move")).any()
    with pytest.raises(ValueError, match="exhausted"):
        track.step(sample(gap=None), dict(skill="move", stage="move"))
    e = track.evidence()
    assert e["status"] == "exhausted" and e["attempts"] == 1 and not e["restored"]
    assert e["ticks"] == track.LIMIT and e["opening_mm"] is None


def test_recurrent_verified_view_loss_vetoes_only_immediate_identical_open_approach():
    camera = CameraRecovery()
    arm = Arm()
    s = sample(absolute_pose_servo=True)
    for i in (1, 2):
        motion = arm.execute(s, action())
        cmd = next(motion)
        assert cmd[0] > 0
        camera.remember(s, cmd)
        for lost in (sample(x=12, gap=None), sample(x=12, gap=None), s):
            assert camera.step(lost, arm.receipt()) is not None
            arm.visibility_tick()
        assert camera.step(s, arm.receipt()) is None
        e = camera.evidence()
        assert e["attempts"] == e["restored"] == i and e["recent_similar_losses"] == i - 1
        assert e["observed_loss_delta_mm"] == [12, 0, 0]
        motion.close()
        arm.interrupt_for_visibility(s, e)
        camera.clear()
    vetoed = arm.execute(s, action())
    assert not next(vetoed).any()
    with pytest.raises(StopIteration):
        vetoed.send(s)
    assert arm.receipt()["motion_evidence"]["fault"] == "repeated_visibility_loss"
    assert next(arm.execute(s, dict(skill="move", args=dict(x=0, y=60, z=0))))[1] > 0


@pytest.mark.parametrize("loss,blocked", [([15, 0, 0], True), ([0, 15, 0], False)])
def test_changed_final_yaw_does_not_clear_a_repeated_loss_along_a_long_approach(loss, blocked):
    arm = Arm()
    s = sample(absolute_pose_servo=True)
    grasp = pick()
    u, v = project([0.12, 0., 0.05], 999)
    grasp["args"].update(u=u, v=v)
    motion = arm.execute(s, grasp)
    assert next(motion)[0] > 0
    motion.close()
    arm.interrupt_for_visibility(s, dict(
        status="restored", recent_similar_losses=1, observed_loss_delta_mm=loss
    ))
    grasp["args"]["yaw"] = 35
    again = arm.execute(s, grasp)
    assert bool(next(again).any()) != blocked
    assert arm.yaw == (0 if blocked else 35)
    again.close()
