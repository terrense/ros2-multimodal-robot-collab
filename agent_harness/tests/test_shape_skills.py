"""Registered synthetic inputs through the same tool and dispatch boundaries."""

import json

import numpy as np
import pytest

from agent_harness.manipulation import (
    compact,
    depth,
    geometry3d,
    grounding,
    metric_policy,
    part_skill,
    reason,
    rgb,
    rig,
    scene_geometry,
)
from agent_harness.manipulation.arm import Arm
from agent_harness.manipulation.object_tracks import ObjectTracks
from agent_harness.manipulation.tracking import MovingContactTrack
from agent_harness.tests.test_contact_shapes import sensor


@pytest.fixture(autouse=True)
def restore_rig():
    old = rig._active.get()
    yield
    rig._active.set(old)


def scene(kind, *, colorful=False, **opts):
    s = sensor(kind, **opts)
    if colorful:
        image = np.full((256, 256, 3), 178, np.uint8)
        image[depth._points(s["depth_m"])[:, :, 2] > 63] = [250, 10, 10]
        s["images"] = [image, s["images"][1]]
    d = rgb.observe(s)[0]
    scene_geometry.SurfaceObserver().observe(s, d["regions"], 10)
    # Synthetic semantics and empty-hand inputs isolate the geometry contract.
    d.update(
        control_tick=10, remaining=300, instruction="interact with the part",
        xyz_mm=np.rint(np.asarray(s["pos"]) * 1000).astype(int).tolist(),
        depth_available=True, carried=False, hand_pixels=0, opening_mm=80,
        sim_press=True, language=dict(subject="part", intent="press" if kind == "button" else "pick"),
        matches=dict(subject=dict(status="candidate", best_id=1)),
    )
    part_skill.scan(s, d)
    geometry3d.augment(s, d["regions"])
    return s, d


def request(d):
    return reason.public([], {"seq": 0, "data": d}, True)


def tool(req, anchors, name):
    message = json.dumps(dict(tool=name, dx=0, dy=0, dz=0, dyaw=0))
    return metric_policy.compile_tool(req, anchors, message)[1]


@pytest.mark.parametrize("kind", ["cylinder", "thin_plate"])
def test_one_contact_only_through_semantic_compiler_and_tracker(kind):
    s, d = scene(kind)
    r, = d["regions"]
    assert r["raised_geometry"]["shape"] == kind
    assert not r["grasp_hypotheses"] and not d["observed_parts"]
    req = request(d)
    anchors = metric_policy._anchors(req)[0]
    assert [k for k, (_, a) in anchors.items() if a["skill"] == "grasp"] == ["pinch_1"]
    action = tool(req, anchors, "pinch_1")
    p = part_skill.binding(d, action)
    assert action["args"]["lift"] == 0 and p["xyz_mm"][2] < p["depth_top_mm"]
    assert MovingContactTrack.start(s, action["args"], part=p) is not None
    with pytest.raises(ValueError):
        part_skill.binding(d, dict(skill="grasp", args=dict(action["args"], lift=35)))


@pytest.mark.parametrize("kind", ["thin_plate", "cylinder", "button"])
def test_observation_during_motion_has_track_but_no_action(kind):
    s, d = scene(kind)
    tracks = ObjectTracks()
    tracks.update(d)
    old = d["regions"][0]["track"]
    partial = dict(control_tick=15, regions=[])
    part_skill.scan(s, partial, observe_only=True)
    tracks.update(partial, parts_only=True)
    assert not partial["regions"]
    observation, = partial["observed_parts"]
    assert observation["track"]["track_id"] == old["track_id"]
    assert observation["track"]["status"] == "continuous"
    assert not ({"press_pose", "depth_contact"} & observation["raised_geometry"].keys())


@pytest.mark.parametrize("kind,opts", [
    ("thin_plate", dict(angle=0)),
    ("thin_plate", dict(angle=0, colorful=True)),
    ("side_loop", dict(colorful=True)),
    ("cylinder", dict(angle=0, colorful=True)),
])
def test_refusal_cannot_fall_back_to_rgb_grasp_or_legacy_depth_cap(kind, opts):
    _, d = scene(kind, **opts)
    assert d["part_rejections"]
    assert any(r.get("contact_rejected") for r in d["regions"])
    assert not any(r.get("raised_geometry") or r.get("grasp_hypotheses") for r in d["regions"])
    assert not any(a["skill"] == "grasp" for a in compact.catalog(d).values())
    assert not any(a["skill"] in {"grasp", "press", "close"} for a in grounding.actions(request(d)).values())


@pytest.mark.parametrize("block", [
    dict(load_evidence=dict(status="conflict")),
    dict(target_continuity=dict(tick=10, block_new_contact=True)),
])
def test_previously_valid_anchors_blocked_at_recompilation_and_binding(block):
    _, d = scene("cylinder")
    req = request(d)
    anchors = metric_policy._anchors(req)[0]
    action = tool(req, anchors, "pinch_1")
    d.update(block)
    with pytest.raises(ValueError):
        tool(request(d), anchors, "pinch_1")
    with pytest.raises(ValueError):
        part_skill.binding(d, action)
    assert not any(a["skill"] in {"grasp", "press", "close"} for a in grounding.actions(request(d)).values())


def test_press_is_opt_in_intent_specific_and_rechecked_by_arm():
    s, d = scene("button", colorful=True)
    req = request(d)
    action = tool(req, metric_policy._anchors(req)[0], "press_1")
    p = part_skill.binding(d, action)
    assert p["skill"] == "press" and action["args"]["height"] == p["depth_top_mm"]
    d["sim_press"] = False
    assert not part_skill.action_for(d, d["regions"][0])
    d["sim_press"] = True
    d["language"]["intent"] = "pick"
    assert not part_skill.action_for(d, d["regions"][0])
    arm = Arm(allow_press=True)
    motion = arm.execute(s, action, remaining=300, part=p)
    next(motion)
    assert arm.receipt()["press_verified_tick"] == 0
    assert not arm._press_reference(sensor("button", shift=30), np.array(p["xyz_mm"]) / 1000)
    motion.close()
    for arm, sensors in [
        (Arm(), s),
        (Arm(allow_press=True), dict(s, depth_m=None)),
        (Arm(allow_press=True), sensor("button", shift=30)),
    ]:
        motion = arm.execute(sensors, action, remaining=300, part=p)
        assert np.array_equal(next(motion), np.zeros(7))
        assert arm.receipt()["status"] == "blocked"
        motion.close()
