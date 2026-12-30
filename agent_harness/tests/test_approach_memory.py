"""Short-lived position and visibility feedback from public action receipts."""
from copy import deepcopy

import pytest

from agent_harness.manipulation import feedback, metric_policy, rig
from agent_harness.tests.test_metric_policy import scene


@pytest.fixture(autouse=True)
def camera():
    previous = rig.PROFILE
    yield
    rig.configure(previous)


def attempts():
    req = scene()
    d = req["view"]["data"]
    args = d["regions"][0]["grasp_hypotheses"][0]
    history = []
    for kind, end in zip(("grasp", "move", "grasp"),
                         ([19, 5, 232], [51, 5, 232], [16, 6, 251]), strict=True):
        a = args if kind == "grasp" else dict(x=32, y=0, z=0)
        history.append(dict(frame=deepcopy(req["view"]), action=dict(skill=kind, args=a)))
        d["xyz_mm"] = end
        d["execution"] = dict(
            skill=kind, stage="transit" if kind == "grasp" else "move",
            grip_changed=False, opening_mm=79, actual_mm=end, target_mm=[0, 0, 216],
            status="blocked" if kind == "grasp" else "reached",
        )
    return req, history


def test_interleaved_moves_and_height_drift_do_not_erase_horizontal_stops():
    req, history = attempts()
    stops = feedback.approach_stops(history, req["view"])
    assert [s["error_mm"] for s in stops] == [[16, 6, 35], [19, 5, 16]]
    req["memory"]["approach_stops"] = stops
    anchors, _ = metric_policy._anchors(req)
    for name in ("pick_7", "pinch_7"):
        action = anchors[name][1]
        assert action["args"]["yaw"] == 30
        assert not feedback.stale_approach(stops, action)
    assert metric_policy.context(req, anchors)["recent_approaches"] == stops
    assert history[-1]["action"]["args"]["yaw"] == 0


@pytest.mark.parametrize("change", [
    dict(grip_changed=True), dict(contact_only=True), dict(track_start_tick=0),
    dict(opening_mm=50), dict(actual_mm=[19, 5, 234]), dict(stage="close"),
])
def test_invalidated_history_does_not_modify_candidates(change):
    req, history = attempts()
    req["view"]["data"]["execution"].update(change)
    assert not feedback.approach_stops(history, req["view"])


def test_retraced_visibility_supports_early_revision_but_depth_and_role_guards_win():
    req, history = attempts()
    d = req["view"]["data"]
    d["execution"]["visibility_retreat"] = True
    stops = feedback.approach_stops(history[-1:], req["view"])
    assert feedback.stale_approach(stops, history[-1]["action"])
    req["memory"]["approach_stops"] = stops
    anchors, _ = metric_policy._anchors(req)
    assert anchors["pick_7"][1]["args"]["yaw"] == 30
    for update in (dict(depth_available=True), dict(matches={"destination": dict(status="candidate", best_id=7)})):
        changed = deepcopy(req)
        changed["view"]["data"].update(update)
        anchors, _ = metric_policy._anchors(changed)
        assert "pick_7" not in anchors or anchors["pick_7"][1]["args"]["yaw"] == 0
