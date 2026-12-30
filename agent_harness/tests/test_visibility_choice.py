import pytest

from agent_harness.manipulation import feedback, rig


def grasp(yaw, **extra):
    return dict(skill="grasp", args=dict(u=550, v=490, height=30, yaw=yaw, **extra))


def record():
    x, y, _ = rig.locate_mm(550, 490, 30)
    end = [x + 3, y, 216]
    receipt = dict(
        skill="grasp", stage="transit", status="blocked", grip_changed=False,
        visibility_retreat=True, target_mm=[x, y, 216], actual_mm=end, opening_mm=89,
    )
    return dict(
        view=dict(data=dict(execution=receipt, xyz_mm=end, opening_mm=89)),
        history=[dict(action=grasp(0, lift=0), before=dict(xyz_mm=[x + 22, y, 216]))],
    )


def test_reacquisition_does_not_retry_the_occluding_approach():
    req = record()
    assert feedback.repeats_stall(req, grasp(0))
    assert feedback.repeats_stall(req, grasp(10, lift=0))
    assert not feedback.repeats_stall(req, grasp(-30))
    assert not feedback.repeats_stall(req, {"skill": "move"})


@pytest.mark.parametrize("changes", [
    {"visibility_retreat": False}, {"track_start_tick": 0}, {"stage": "descend"},
    {"actual_mm": [270, 365, 28]}, {"grip_changed": True}, {"opening_mm": 50},
])
def test_retrace_evidence_requires_current_unloaded_transit(changes):
    req = record()
    req["view"]["data"]["execution"].update(changes)
    assert feedback.lost_grasp_view(req) is None
