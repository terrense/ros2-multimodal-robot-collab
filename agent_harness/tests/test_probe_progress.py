"""Recovery behavior with only measured frames and the public action history."""

import numpy as np
import pytest

from agent_harness.manipulation import grounding
from agent_harness.manipulation.arm import Arm, _Stop
from agent_harness.manipulation.vision import project


def frame(z):
    return dict(pos=np.array([0.0, 0.0, z]), quat=[1, 0, 0, 0], opening=0.08)


def test_long_rate_limited_approach_can_finish_only_with_measured_progress():
    arm = Arm()
    arm._budget = 63
    arm._report = dict(skill="grasp", steps=0, stage_steps={}, grip_changed=False)
    stream = arm.target(frame(0.32), [0, 0, 0.08], stage="descend", reserve=10)
    cmd = next(stream)
    with pytest.raises(StopIteration):
        for k in range(1, 55):
            assert cmd[-1] == -1
            cmd = stream.send(frame(max(0.08, 0.32 - 0.005 * k)))
    assert arm.receipt()["extended_descent"]
    assert 36 < arm.receipt()["steps"] <= 53
    assert abs(arm.receipt()["error_mm"][2]) <= 6


@pytest.mark.parametrize("budget,status", [(120, "timeout"), (49, "insufficient_budget")])
def test_no_extension_on_stale_measurements_or_spending_jaw_reserve(budget, status):
    arm = Arm()
    arm._budget = budget
    arm._report = dict(skill="grasp", steps=0, stage_steps={}, grip_changed=False)
    stream = arm.target(frame(0.32), [0, 0, 0.08], stage="descend", reserve=10)
    next(stream)
    with pytest.raises(_Stop) as interrupted:
        for k in range(1, 49):
            sample = min(k, 35) if budget == 120 else k
            stream.send(frame(0.32 - 0.005 * sample))
    assert str(interrupted.value) == status
    assert arm.receipt()["steps"] <= budget - 10
    assert not arm.receipt()["grip_changed"]


@pytest.mark.parametrize("axis", list("xyz"))
@pytest.mark.parametrize("sign", [-1, 1])
def test_probe_filter_only_removes_a_third_identical_empty_move_with_a_feasible_contact(axis, sign):
    u, v = project([0, 0, 0.05], 999)
    point = dict(u=u, v=v, height=50, yaw=0)
    region = dict(id=1, u=u, v=v, z_hint_mm=50, grasp_hypotheses=[point])
    view = dict(
        xyz_mm=[0, 0, 200],
        opening_mm=80,
        remaining=400,
        carried=False,
        regions=[region],
        execution=dict(skill="move", status="reached", stage="move"),
    )
    move = dict(skill="move", args={k: sign * 60 if k == axis else 0 for k in "xyz"})
    history = [dict(action=move, before=dict(opening_mm=80)) for _ in range(2)]
    request = dict(view=dict(data=view), history=history, memory=dict(failures=[]))
    rejected = {}
    assert move not in grounding.actions(request, rejected=rejected).values()
    assert "repeated_open_probe" in rejected.values()
    for gap, status, regions in [
        (32, "reached", [region]),
        (80, "blocked", [region]),
        (80, "reached", []),
    ]:
        view.update(opening_mm=gap, regions=regions)
        view["execution"]["status"] = status
        assert move in grounding.actions(request).values()
    view["regions"] = [region]
    history.pop()
    assert move in grounding.actions(request).values()


def test_supported_delivery_does_not_bypass_release_via_raw_open():
    u, v = project([0, 0, 0.05], 999)
    region = dict(id=1, u=u, v=v, z_hint_mm=50)
    data = dict(
        xyz_mm=[0, 0, 200],
        opening_mm=24,
        remaining=400,
        carried=True,
        hand_pixels=500,
        language=dict(destination="surface"),
        identity=dict(status="supported"),
        regions=[region],
    )
    request = dict(view=dict(data=data), history=[], memory=dict(failures=[]))
    rejected = {}
    choices = grounding.actions(request, rejected=rejected)
    assert "release_1" in choices and "open" not in choices and "wait" in choices
    assert rejected["open"] == "unguarded_drop"
    data["carried"] = False
    assert "open" not in grounding.actions(request)
    data["opening_mm"] = 5
    assert "open" in grounding.actions(request)
    data["opening_mm"] = 24
    data["identity"]["status"] = "mismatch"
    assert "open" in grounding.actions(request)
    data["identity"]["status"] = "supported"
    data["language"]["destination"] = ""
    assert "open" in grounding.actions(request)


@pytest.mark.parametrize("offset", [0, 8, 17])
def test_immediate_return_uses_recent_positions_and_keeps_unvisited_axes(offset):
    u, v = project([0, 0, 0.05], 999)
    region = dict(id=1, u=u, v=v, z_hint_mm=50, grasp_hypotheses=[dict(u=u, v=v, height=50, yaw=0)])
    data = dict(
        xyz_mm=[0, 0, 200],
        opening_mm=80,
        remaining=400,
        carried=False,
        regions=[region],
        execution=dict(skill="move", status="reached", stage="move"),
    )
    history = [
        dict(
            action=dict(skill="move", args=dict(x=-60, y=0, z=0)),
            before=dict(xyz_mm=[x, offset, 200], opening_mm=80),
        )
        for x in (120, 60)
    ]
    request = dict(view=dict(data=data), history=history, memory=dict(failures=[]))
    rejected = {}
    options = grounding.actions(request, rejected=rejected)
    assert ("move_x+" in options) == (offset > 10)
    assert "move_x-" not in options and "move_y+" in options and "move_y-" in options
    if offset <= 10:
        assert rejected["move_x+"] == "recent_viewpoint"
    data["opening_mm"] = 30
    assert "move_x+" in grounding.actions(request)


@pytest.mark.parametrize("delta_mm", [9, 40])
def test_nearly_finished_transit_requires_convergence_and_stays_bounded(delta_mm):
    arm = Arm()
    arm._budget = 100
    arm._report = dict(skill="grasp", steps=0, stage_steps={}, grip_changed=False)
    stream = arm.target(frame(0.23 + delta_mm / 1000), [0, 0, 0.19], limit=20, stage="transit")
    next(stream)
    if delta_mm == 40:
        with pytest.raises(_Stop, match="timeout"):
            for tick in range(1, 21):
                stream.send(frame(0.23 + (delta_mm - 2 * tick) / 1000))
        assert "extended_transit" not in arm.receipt()
    else:
        with pytest.raises(StopIteration):
            for tick in range(1, 26):
                stream.send(frame(0.23 + (delta_mm - 2 * tick) / 1000))
        assert arm.receipt()["extended_transit"]
