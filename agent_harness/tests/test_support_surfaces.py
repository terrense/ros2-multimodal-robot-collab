"""Synthetic checks for metric supports, without models, simulator or task identities."""

import json

import numpy as np
import pytest

from agent_harness.manipulation import rig, support_surfaces

HIGH_HAND = [0, 0, 350]


def scene():
    y, x = np.mgrid[-160:161:5, -260:261:5]
    return np.stack((x, y, np.full_like(x, -32)), axis=-1).astype(np.float32)


def test_signed_support_and_arm_limits_are_independent():
    points = scene()
    original = points.copy()
    limits = rig.LIMITS
    planes = support_surfaces.find(points, HIGH_HAND)
    assert len(planes) == 1
    support = planes[0]
    assert json.loads(json.dumps(support.public())) == {
        "z0_mm": -32,
        "error_mm": 1,
        "extent_mm": [[-260, 260], [-160, 160]],
        "samples": points.shape[0] * points.shape[1],
    }
    assert support.mask.dtype == np.bool_ and support.mask.all()
    assert not support.mask.flags.writeable and not support.xy_mm.flags.writeable
    relative = support_surfaces.relative(planes, [12, 4, 2])
    assert relative == {"z0_mm": -32, "height_mm": 34, "support_error_mm": 1}
    assert 2 < rig.LIMITS[2][0] and rig.LIMITS == limits
    assert np.array_equal(original, points)


def test_nearest_local_layer_and_foreground_are_not_merged():
    points = scene()
    x, y = points[..., 0], points[..., 1]
    platform = (abs(x) < 105) & (abs(y) < 105)
    points[platform, 2] = 58
    stem = (abs(x) <= 15) & (abs(y) <= 40)
    points[stem, 2] = 110
    planes = support_surfaces.find(points, HIGH_HAND)
    assert [p.z0_mm for p in planes] == [-32, 58]
    assert np.array_equal(planes[1].mask, platform & ~stem)
    p = support_surfaces.below(planes[::-1], [0, 0, 110])
    assert p is planes[1]
    assert support_surfaces.relative(planes, [0, 0, 110])["height_mm"] == 52
    assert support_surfaces.below(planes, [170, 45, 110]) is planes[0]
    assert support_surfaces.below(planes, [170, 45, -40]) is None
    assert support_surfaces.below(planes, [0, 0, 30]) is None


def test_same_height_does_not_bridge_unobserved_channel_or_scene_boundary():
    points = scene()
    points[abs(points[..., 0]) <= 5, 2] = -1000
    planes = support_surfaces.find(points, HIGH_HAND)
    assert len(planes) == 2
    assert all(p.z0_mm == -32 for p in planes)
    assert not (planes[0].mask & planes[1].mask).any()
    assert support_surfaces.below(planes, [0, 0, 12]) is None
    assert support_surfaces.below(planes, [-259, 0, 12]) is None
    assert support_surfaces.below(planes, [1000, 0, 12]) is None


def test_local_hull_cannot_fill_large_hole_or_hand_shadow():
    points = scene()
    center = np.linalg.norm(points[..., :2], axis=2) <= 88
    points[center, 2] = np.nan
    planes = support_surfaces.find(points, [-170, 0, -30])
    assert len(planes) == 1 and not planes[0].mask[center].any()
    assert support_surfaces.below(planes, [0, 0, 58]) is None
    assert not planes[0].mask[32, 18]


def test_stable_under_conservative_quantization_noise():
    points = scene()
    points[..., 2] += np.random.default_rng(5).uniform(-1.5, 1.5, size=points.shape[:2])
    planes = support_surfaces.find(points, HIGH_HAND)
    assert len(planes) == 1 and planes[0].z0_mm == -32 and planes[0].error_mm == 2


def test_refuse_slope_and_thin_edge():
    points = scene()
    points[..., 2] = points[..., 0] * 0.058
    assert not support_surfaces.find(points, HIGH_HAND)
    points = scene()
    points[abs(points[..., 1]) > 10, 2] = -1000
    assert not support_surfaces.find(points, HIGH_HAND)


@pytest.mark.parametrize("value", [float("inf"), float("nan"), -1000.0, 1e6])
def test_unavailable_depth_never_creates_horizontal_plane(value):
    points = scene()
    points[..., 2] = value
    assert not support_surfaces.find(points, HIGH_HAND)


def test_invalid_public_inputs_rejected():
    with pytest.raises(ValueError):
        support_surfaces.find(scene(), [0, 0, np.nan])
    with pytest.raises(ValueError):
        support_surfaces.find(np.zeros((8, 8)), HIGH_HAND)
    with pytest.raises(ValueError):
        support_surfaces.below([], [0, 0, np.inf])
