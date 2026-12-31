"""Cross-turn shortfall is an alternative for review, never a completion signal."""
import json
from copy import deepcopy

import pytest

from agent_harness.manipulation import feedback, metric_policy, rig
from agent_harness.manipulation.model_transport import LocalModel
from agent_harness.tests.test_metric_policy import answer, scene


@pytest.fixture(autouse=True)
def camera():
    previous = rig.PROFILE
    yield
    rig.configure(previous)


def run():
    req = scene()
    d = req["view"]["data"]
    history = []
    pick = dict(skill="grasp", args=d["regions"][0]["grasp_hypotheses"][0])
    rise = dict(skill="move", args=dict(x=0, y=0, z=60))
    for action, end, goal in (
        (pick, [8, -5, 67], [0, 0, 50]),
        (rise, [8, -5, 127], [8, -5, 127]),
        (pick, [15, -6, 67], [6, -1, 50]),
        (rise, [16, -6, 127], [15, -6, 127]),
    ):
        history.append(dict(frame=deepcopy(req["view"]), action=action))
        d.update(xyz_mm=end, execution=dict(
            skill=action["skill"], stage="move" if action == rise else "descend",
            grip_changed=False, actual_mm=end, target_mm=goal, opening_mm=79,
            status="reached" if action == rise else "blocked", orientation_error_mrad=3,
        ))
    return req, history, pick


def test_alternate_is_reprojected_without_changing_initial_contact_or_depth_guards():
    req, history, pick = run()
    req["memory"]["approach_shortfall"] = feedback.consistent_shortfall(history, req["view"])
    assert req["memory"]["approach_shortfall"]["residual_mm"] == [9, -5, 17]
    higher = metric_policy._shallower(req, 7, pick)
    assert higher["args"]["height"] == 67 and pick["args"]["height"] == 50
    assert metric_policy._shallower(req, 8, pick) is None
    req["view"]["data"]["regions"][0]["finger_obstacle"] = True
    assert metric_policy._shallower(req, 7, pick) is None
    req["view"]["data"]["regions"][0]["finger_obstacle"] = False
    req["view"]["data"]["depth_available"] = True
    assert metric_policy._shallower(req, 7, pick) is None


def test_planner_can_review_a_higher_alternative_without_stacking_offsets(monkeypatch):
    req, history, _ = run()
    req["memory"]["approach_shortfall"] = feedback.consistent_shortfall(history, req["view"])
    for dz in (0, 8):
        model = LocalModel(lambda *a, **kw: None, interface="metric")
        monkeypatch.setattr(model, "call", lambda *a, dz=dz: answer(dx=0, dy=0, dz=dz, dyaw=0))
        options = json.loads(model.transact("proposal", req))["options"]
        heights = [a["args"]["height"] for a in options if a["skill"] == "grasp"]
        assert heights[0] == 50 + dz
        assert (67 in heights) is (dz == 0)


@pytest.mark.parametrize("change", [
    dict(orientation_error_mrad=61), dict(grip_changed=True), dict(contact_only=True),
    dict(finger_obstacle=True), dict(track_start_tick=0), dict(target_mm=[16, 0, 50]),
    dict(target_mm=[6, 0, 63]), dict(opening_mm=55), dict(status="reached"),
])
def test_shortfall_expires_on_one_contact_or_conflicting_measurement(change):
    req, history, _ = run()
    history[-1]["frame"]["data"]["execution"].update(change)
    assert feedback.consistent_shortfall(history, req["view"]) is None


def test_sideways_movement_and_an_isolated_stop_are_not_corroboration():
    req, history, _ = run()
    assert feedback.consistent_shortfall(history[1:], req["view"]) is None
    history[-1]["action"]["args"]["x"] = 15
    assert feedback.consistent_shortfall(history, req["view"]) is None


def test_overlap_on_rise_requires_a_fresh_view_and_preserves_the_two_stops():
    req, history, _ = run()
    history[-2]["frame"]["data"]["carried"] = True
    d = req["view"]["data"]
    d.update(carried=True, identity={"status": "uncertain"})
    req["memory"]["approach_shortfall"] = feedback.consistent_shortfall(history, req["view"])
    assert feedback.inspect_shortfall(req)
    anchors, _ = metric_policy._anchors(req)
    assert "move_z+" in anchors and set(anchors) <= {"move_z+", "wait", "observe"}
    d["xyz_mm"] = [15, -6, 204]
    anchors, _ = metric_policy._anchors(req)
    assert "translate" not in anchors and "move_z-" not in anchors
    assert any(name in anchors for name in ("move_x+", "move_y+"))
    d["carried"] = False
    assert not feedback.inspect_shortfall(req)
    d["identity"]["status"] = "supported"
    assert feedback.consistent_shortfall(history, req["view"]) is None
