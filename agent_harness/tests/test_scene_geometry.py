"""Calibrated synthetic measurements only, no policy calls or simulator."""

import json

import numpy as np
import pytest

from agent_harness.manipulation import depth, protocol, rgb, rig, scene_geometry, tracking
from agent_harness.manipulation.vision import project


@pytest.fixture(autouse=True)
def calibrated():
    previous = rig._active.get()
    rig.configure("suite_table")
    yield
    rig._active.set(previous)


def slope_scene(y=-0.030):
    # An oblique plane bounded by a rectangular footprint over the work surface.
    i, j = np.meshgrid(np.arange(256) + 0.5, np.arange(256) + 0.5)
    rays = np.stack([128 - i, 128 - j, np.full_like(i, -256 / rig.SPAN)], axis=-1)
    rays = (rays @ np.asarray(rig.ROT).T) * rig.SPAN / 256
    cam = np.asarray(rig.CAM)
    slope = 0.22
    distance = (0.068 - cam[2] - slope * (cam[1] - y)) / (rays[:, :, 2] + slope * rays[:, :, 1])
    xy = (cam + distance[:, :, None] * rays)[:, :, :2] - [0.035, y]
    mask = np.all(abs(xy) < [0.046, 0.025], axis=-1)
    image = np.full((256, 256, 3), 170, np.uint8)
    image[mask] = [240, 80, 0]
    return dict(
        depth_m=np.where(mask, distance, -cam[2] / rays[:, :, 2]).astype(np.float32),
        images=(image, image.copy()), opening=0.08, quat=[1, 0, 0, 0], pos=np.array([0, 0, 0.26]),
    )


def observed(s):
    data = rgb.observe(s)[0]
    assert protocol.parse(json.dumps(data, allow_nan=False)) == data
    return data["regions"][0]


def test_contiguous_non_flat_geometry_requires_both_corridors_and_exact_parameters():
    s = slope_scene()
    assert not list(depth._caps(s))
    r = observed(s)
    assert "depth_contact" not in r
    m = r["measurement"]
    assert m["status"] == "measured" and m["in_workspace"]
    assert m["corridors_observed"] and not m["finger_obstacle"]
    args = m["alternative"]
    assert scene_geometry.comparable_contact(r, args)
    assert scene_geometry.comparable_contact(r, dict(args, lift=0))
    for invalid in (dict(args, lift=False), dict(args, height=args["height"] - 1), {}, None):
        assert not scene_geometry.comparable_contact(r, invalid)
    for key in ("finger_obstacle", "label_conflict", "surface", "center_span_exceeds_jaw"):
        assert not scene_geometry.comparable_contact(dict(r, **{key: True}), args)
    for bad in (dict(in_workspace=False), dict(finger_obstacle=None), dict(corridors_observed=False)):
        assert not scene_geometry.comparable_contact(dict(r, measurement=dict(m, **bad)), args)


@pytest.mark.parametrize("issue", ["missing", "partial", "finger_obstacle", "hole", "no_support", "invalid"])
def test_no_contact_when_a_finger_corridor_or_material_is_missing(issue):
    s = slope_scene()
    points = depth._points(s["depth_m"])
    xy = points[:, :, :2] - [35, -30]
    if issue == "missing":
        s["depth_m"][(abs(xy[:, :, 0]) < 18) & (xy[:, :, 1] >= 34)] = np.nan
    elif issue == "partial":
        # Many low returns on each side. One finger pad still has a blind strip.
        s["depth_m"][(abs(xy[:, :, 0]) < 18) & (xy[:, :, 1] >= 46)] = 0
    elif issue == "finger_obstacle":
        points[0, :17] = [[35 + i, 15, 58] for i in range(-8, 9)]
        assert not list(depth._reliefs(s, points=points))
        assert not scene_geometry.corridors_observed(points, [35, -30], 0, 53)
        return
    elif issue == "hole":
        s["depth_m"][np.linalg.norm(xy, axis=2) < 10] = 0
    elif issue == "no_support":
        s["depth_m"][abs(points[:, :, 2]) < 10] = 0
    else:
        s["depth_m"][:] = np.inf
    assert not list(depth._reliefs(s))
    assert "alternative" not in observed(s)["measurement"]


def test_continuous_measurements_required_for_descent_and_closure():
    s = slope_scene()
    a = observed(s)["measurement"]["alternative"]
    track = tracking.MovingContactTrack.start(s, a)
    xyz = np.asarray(rig.locate(a["u"], a["v"], a["height"]))
    assert track.measured_relief and not track.confirmed(0, xyz)
    track.observe(1, slope_scene())
    assert track.confirmed(1, xyz) and not track.confirmed(2, xyz)
    assert not track.confirmed(1, xyz + [0.012, 0, 0])
    s["depth_m"][:] = 0
    track.observe(2, s)
    assert track.lost and track.ambiguous and not track.confirmed(2, xyz)
    track.observe(3, slope_scene())
    assert not track.confirmed(3, xyz)


def test_moving_relief_requires_a_fresh_goal_and_drops_a_discontinuity():
    s = slope_scene()
    a = observed(s)["measurement"]["alternative"]
    track = tracking.MovingContactTrack.start(s, a)
    for tick in range(1, 12):
        track.observe(tick, slope_scene(-0.030 + tick * 0.001))
    stamp, _, velocity = track.measured_motion(11)
    assert stamp == 11
    np.testing.assert_allclose(velocity, [0, 1], atol=0.1)
    assert track.confirmed(11, [0.035, -0.019, 0.053])
    assert not track.confirmed(11, [0.035, -0.030, 0.053])
    track.observe(12, slope_scene(0.015))
    assert track.lost and track.ambiguous and track.measured_motion(12) is None
    assert not track.confirmed(12, [0.035, -0.019, 0.053])


def test_valid_pixels_do_not_infer_unknown_support_or_reachability(monkeypatch):
    s = slope_scene()
    u, v = project([0.035, -0.03, 0.068], 999)
    m = scene_geometry.measure(s, u, v)
    assert m["status"] == "measured" and not m["corridors_observed"]
    x, y = m["pixel"]
    s["depth_m"][y, x] = np.nan
    assert scene_geometry.measure(s, u, v)["reason"] == "no_return"
    assert scene_geometry.measure({}, u, v)["reason"] == "no_depth"
    monkeypatch.setattr("agent_harness.manipulation.vision.project", lambda *_: (30, 30))
    assert scene_geometry.measure(slope_scene(), u, v)["reason"] == "projection_disagreement"


def test_region_motion_needs_no_cap_and_rejects_stale_or_ambiguous_views():
    obs = scene_geometry.SurfaceObserver()
    texture = np.random.default_rng(13).integers(0, 255, (30, 30, 3), dtype=np.uint8)
    for i in range(8):
        y = -0.030 + i * 0.004
        s = slope_scene(y)
        u, v = project([0.035, y, 0.068], 999)
        x, row = scene_geometry._pixel(u, v)
        s["images"][0][row - 15:row + 15, x - 15:x + 15] = texture
        regions = [dict(u=u, v=v)]
        obs.advance(s, 3 * i)
        obs.observe(s, regions, 3 * i)
        track = regions[0]["measurement"]["track"]
        if i < 4:
            assert "velocity_um_per_tick" not in track
    np.testing.assert_allclose(track["velocity_um_per_tick"], [0, 1333], atol=180)
    duplicate = [dict(u=u, v=v), dict(u=u, v=v)]
    assert obs.observe(s, duplicate, 24)["ambiguous"] == 2
    assert all(r["measurement"]["track"]["samples"] == 1 for r in duplicate)
    fresh = [dict(u=u, v=v)]
    obs.observe(s, fresh, 40)
    assert fresh[0]["measurement"]["track"] == dict(tick=40, samples=1)
    with pytest.raises(ValueError):
        obs.advance(s, 39)
    assert obs.observe({}, [], 41) == {}


def test_missing_depth_does_not_mask_the_original_rgb_hypothesis():
    s = slope_scene()
    del s["depth_m"]
    data = rgb.observe(s)[0]
    obs = scene_geometry.SurfaceObserver()
    assert obs.observe(s, data["regions"], 0) == {}
    assert data["regions"] and all("measurement" not in r for r in data["regions"])


def test_shared_motion_is_a_hint_without_boxes_or_action_parameters():
    obs = scene_geometry.SurfaceObserver()
    texture = np.random.default_rng(13).integers(0, 255, (30, 30, 3), dtype=np.uint8)
    for i in range(8):
        y = -0.030 + i * 0.004
        s = slope_scene(y)
        u, v = project([0.035, y, 0.068], 999)
        x, row = scene_geometry._pixel(u, v)
        s["images"][0][row - 15:row + 15, x - 15:x + 15] = texture
        assert not list(depth._caps(s))
        obs.advance(s, 3 * i)
        stats = obs.observe(s, [], 3 * i)
        if i < 4:
            assert not obs.motion_evidence
    assert stats["motion_hints"] > 0
    for hint in obs.motion_evidence:
        np.testing.assert_allclose(hint["velocity_um_per_tick"], [0, 1333], atol=300)
        assert set(hint) == {"velocity_um_per_tick", "tick", "max_error_um", "xyz_mm", "pixel", "samples"}
    assert not scene_geometry._corroborated_motion([obs._features[0]])
    obs.advance({}, 22)
    assert obs.motion_evidence == []
