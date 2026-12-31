"""Top-down silhouettes can locate a ray but cannot establish closing height."""

import json
import math

import numpy as np
import pytest

from agent_harness.manipulation import compact, depth, geometry3d, part_skill, rgb, rig
from agent_harness.tests.test_contact_shapes import sensor


@pytest.fixture(autouse=True)
def restore_rig():
    old = rig._active.get()
    yield
    rig._active.set(old)


def _colored(kind, angle=0, shift=0):
    s = sensor(kind, angle=angle, shift=shift)
    z = depth._points(s["depth_m"])[:, :, 2]
    front, wrist = s["images"]
    front[:] = wrist[:] = [178, 178, 178]
    front[z > 63] = [215, 16, 21]
    return s


@pytest.mark.parametrize("angle,shift", [(0, 0), (0, 55), (0.01, 0)])
@pytest.mark.parametrize("invalid", [False, True])
def test_unknown_height_has_no_rgb_grasp_even_when_view_is_off_center(angle, shift, invalid):
    s = _colored("button", angle, shift)
    s["depth_m"] = np.zeros_like(s["depth_m"]) if invalid else None
    with np.errstate(divide="raise", invalid="raise"):
        data = rgb.observe(s)[0]
        geometry3d.augment(s, data["regions"])
    region, = data["regions"]
    assert region["height_source"] == "unobservable"
    assert region["contact_rejected"] and not region["grasp_hypotheses"]
    assert not any(a["skill"] == "grasp" for a in compact.catalog(data).values())
    json.dumps(data, allow_nan=False)


def test_registered_top_can_be_used_after_refusing_visual_height():
    s = _colored("button")
    with np.errstate(divide="raise", invalid="raise"):
        data = rgb.observe(s)[0]
    region, = data["regions"]
    assert region["height_source"] == "registered_surface"
    assert region["z_hint_mm"] == region["xyz_mm"][2] == 70
    assert region["contact_rejected"]
    data.update(control_tick=0, depth_available=True)
    part_skill.scan(s, data)
    replacement, = data["regions"]
    assert replacement["id"] == region["id"]
    assert replacement["raised_geometry"]["press_pose"]["height"] == 70
    assert "depth_contact" not in replacement["raised_geometry"]


def test_registered_tip_uses_exact_depth_then_deferred_shape_checks():
    s = _colored("thin_plate")
    data = rgb.observe(s)[0]
    region, = data["regions"]
    assert region["height_source"] == "registered_contact"
    geometry3d.augment(s, [region])
    assert region["grasp_hypotheses"] == [region["depth_contact"]]
    assert region["depth_contact"]["height"] < region["xyz_mm"][2]
    # The current top is visible but the side wall is not. A more specific
    # shape check must still be able to veto the preliminary cap hypothesis.
    data.update(control_tick=0, depth_available=True)
    part_skill.scan(s, data)
    geometry3d.augment(s, data["regions"])
    assert all(not r["grasp_hypotheses"] for r in data["regions"])


def test_y_axis_camera_has_valid_parallax_without_an_x_component():
    angle = math.radians(35)
    rig.configure_public(
        origin=(0, 0, 0), camera=(0, 0.46, 0.8),
        wxyz=(math.cos(angle / 2), -math.sin(angle / 2), 0, 0), span=0.8,
        wrist_offset=(0, 0, 0), wrist_wxyz=(1, 0, 0, 0),
    )
    front = np.full((768, 768, 3), (210, 30, 20), dtype=np.uint8)
    with np.errstate(divide="raise", invalid="raise"):
        r = rgb.geometry(front, (354, 348, 60, 72, False))
    assert not r.get("contact_rejected")
    assert 16 <= r["z_hint_mm"] <= 160
