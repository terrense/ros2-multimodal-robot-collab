"""Observation loss tests with measured poses and no simulator."""

import numpy as np
import pytest

from agent_harness.manipulation.visibility import CameraRecovery

FREE = {"skill": "move", "stage": "move"}


def frame(x, z=200, gap=None):
    return dict(pos=np.array([x, 100, z]) / 1000, quat=[0, 0, 0, 1], opening=gap,
                opening_source="occluded" if gap is None else "two_view_rgb_estimate")


def depart(track, x, z=200):
    track.remember(frame(x, z, 0.08), np.array([0.36, 0, 0, 0, 0, 0, -1]))


def recover(track, lost, confirmed, *, drift=0):
    assert not track.step(frame(lost), FREE).any()
    assert track.step(frame(lost), FREE)[0] == pytest.approx(-0.2)
    assert not track.step(frame(confirmed - drift, gap=0.08), FREE).any()
    assert track.step(frame(confirmed, gap=0.08), FREE) is None
    track.clear()
    depart(track, confirmed)


def pair(drift=0):
    track = CameraRecovery()
    depart(track, 110)
    recover(track, 127, 118, drift=drift)
    recover(track, 135, 126)
    return track


def test_revisit_after_closed_excursion_requires_two_new_observations():
    t = pair()
    # A vertical excursion has to return to the previous waypoint first.
    for z in (217, 217, 208):
        assert not t.step(frame(126, z), FREE)[:2].any()
    assert not t.step(frame(126, 200.4, 0.08), FREE).any()
    assert t.step(frame(126, 200.4, 0.08), FREE) is None
    t.clear()
    depart(t, 126, 200.4)
    controls = [t.step(frame(x, 200.4), FREE) for x in (143, 143, 134, 126)]
    assert [c[0] for c in controls] == pytest.approx([0, -0.2, -0.16, -0.16])
    assert controls[-1][2] == pytest.approx(-0.008)
    assert sum(np.linalg.norm(c[:3]) * 0.05 for c in controls) <= 0.03
    assert not t.step(frame(118), FREE).any()  # Never bounce back to the edge.
    assert not t.step(frame(118, gap=0.08), FREE).any()
    assert t.step(frame(118, gap=0.08), FREE) is None


def test_never_skip_the_latest_waypoint_on_a_turn():
    t = pair()
    for z in (217, 217, 208, 200):
        cmd = t.step(frame(126, z), FREE)
        assert not cmd[:2].any()
    assert not cmd.any()


@pytest.mark.parametrize("condition", ["drift", "intervening", "contact", "reverse", "budget"])
def test_unverified_or_out_of_budget_paths_hold(condition):
    t = pair(2 if condition == "drift" else 0)
    if condition == "intervening":
        depart(t, 126)
    seq = {"budget": [151, 151, 141, 131], "reverse": [109, 109, 119]}.get(
        condition, [143, 143, 134]
    )
    for x in seq:
        t.step(frame(x), FREE)
    state = {"skill": "grasp", "stage": "descend"} if condition == "contact" else FREE
    assert not t.step(frame(126), state).any()


def test_stalled_retreat_cannot_accumulate_unbounded_travel():
    t = pair()
    commands = [t.step(frame(143), FREE) for _ in range(7)]
    assert sum(np.linalg.norm(c[:3]) * 0.05 for c in commands) == pytest.approx(0.03)
    with pytest.raises(ValueError, match="exhausted"):
        t.step(frame(143), FREE)


def test_measured_drift_rejects_an_otherwise_valid_extra_step():
    t = pair()
    for x, z in [(143, 200), (143, 200), (134, 202)]:
        t.step(frame(x, z), FREE)
    assert not t.step(frame(126), FREE).any()


def test_actual_distance_can_exhaust_budget_before_commands_do():
    t = pair()
    for x in [155, 155, 126]:
        cmd = t.step(frame(x), FREE)
    assert not cmd.any()
