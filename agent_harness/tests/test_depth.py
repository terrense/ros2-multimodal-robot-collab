"""Analytic, pixel-registered depth. No simulator or recorded task scenes."""

import json

import numpy as np
import pytest

from agent_harness.manipulation import depth, geometry3d, protocol, rgb, rig


@pytest.fixture(autouse=True)
def camera():
    previous = rig.PROFILE
    rig.configure("suite_table")
    yield
    rig.configure(previous)


def scene(center=(0.035, -0.03), size=(0.084, 0.036), yaw=32, top=0.068):
    i, j = np.meshgrid(np.arange(256) + 0.5, np.arange(256) + 0.5)
    rays = np.stack((128 - i, 128 - j, np.full_like(i, -256 / rig.SPAN)), axis=-1)
    rays = (rays @ np.asarray(rig.ROT).T) * (rig.SPAN / 256)
    camera = np.asarray(rig.CAM)
    distance = (top - camera[2]) / rays[:, :, 2]
    xy = (camera + distance[:, :, None] * rays)[:, :, :2] - center
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    local = xy @ [[c, -s], [s, c]]
    inside = np.all(abs(local) < np.asarray(size) / 2, axis=2)
    depth_m = np.where(inside, distance, -camera[2] / rays[:, :, 2]).astype(np.float32)
    image = np.full((256, 256, 3), 170, np.uint8)
    return dict(
        depth_m=depth_m,
        images=(image, image.copy()),
        pos=np.array([0, 0, 0.26]),
        quat=[1, 0, 0, 0],
        opening=0.08,
    )


def test_depth_recovers_oblique_contact_and_yaw_from_blank_rgb():
    s = scene()
    data, _ = rgb.observe(s)
    (r,) = geometry3d.augment(s, data["regions"])
    assert r["depth_top_mm"] == 68
    assert abs(r["depth_width_mm"] - 36) <= 4
    np.testing.assert_allclose(r["grasp_xyz_mm"], [35, -30, 50], atol=3)
    (p,) = r["grasp_hypotheses"]
    assert abs(p["yaw"] - 32) <= 4
    protocol.interpret(json.dumps(dict(skill="grasp", args=p)))
    assert protocol.parse(json.dumps(data, allow_nan=False)) == data


def test_absent_and_empty_depth_preserve_rgb():
    s = scene()
    s.pop("depth_m")
    rgb_data, _ = rgb.observe(s)
    assert not rgb_data["regions"]
    s["depth_m"] = np.zeros((256, 256), np.float32)
    s["depth_m"][::2] = np.nan
    s["depth_m"][3, 8] = np.inf
    assert rgb.observe(s)[0] == rgb_data


@pytest.mark.parametrize("size", [(0.16, 0.14), (0.005, 0.005)])
def test_no_oversize_or_isolated_pixels(size):
    assert not depth.add_contacts(scene(size=size), [])


def test_missing_support_and_near_gripper():
    s = scene()
    s["pos"] = np.array([0.035, -0.03, 0.075])
    assert not depth.add_contacts(s, [])
    s = scene()
    s["depth_m"][abs(depth._points(s["depth_m"])[:, :, 2]) < 10] = 0
    assert not depth.add_contacts(s, [])


def test_out_of_bounds_and_missing_pixels():
    rig.configure("floor")
    assert not depth.add_contacts(scene(center=(-0.39, 0)), [])
    s = scene()
    s["depth_m"] = s["depth_m"][:, 1:]
    with pytest.raises(ValueError):
        depth.add_contacts(s, [])


def test_reliable_stereo_is_preserved(monkeypatch):
    s = scene()
    _, cap = depth.add_contacts(s, [])[0]
    x, y = (round(cap[k] * 768 / 999) for k in ("u", "v"))
    box = (x - 44, y - 44, 88, 88, False)
    r = {k: v for k, v in cap.items() if not k.startswith("depth_")}
    assert len(depth.add_contacts(s, [(box, r)])) == 1
    assert r["depth_contact"] == cap["depth_contact"]
    r["z_hint_mm"] = 32
    monkeypatch.setattr(geometry3d, "_surface", lambda *args: (64, 80, 95))
    geometry3d.augment(s, [r])
    assert r["grasp_hypotheses"][0]["height"] == 32
    monkeypatch.setattr(geometry3d, "_surface", lambda *args: (0, 0, 0))
    geometry3d.augment(s, [r])
    assert r["grasp_hypotheses"][0]["height"] == 50
    assert len(r["grasp_hypotheses"]) <= 3


def test_missing_centre_material_is_not_a_grasp():
    s = scene()
    points = depth._points(s["depth_m"])
    mask = np.linalg.norm(points[:, :, :2] - [35, -30], axis=2) < 11
    s["depth_m"][mask] = 0
    assert not depth.add_contacts(s, [])


def test_sparse_depth_faults_do_not_create_extra_contacts():
    s = scene()
    s["depth_m"][::21, ::17] = 0
    s["depth_m"][::19, ::23] = 0.06
    (cap,) = depth.add_contacts(s, [])
    np.testing.assert_allclose(cap[1]["xyz_mm"], [35, -30, 50], atol=3)


def test_border_crop_is_rejected():
    s = scene(center=(0.15, 0.23), size=(0.1, 0.045), yaw=90)
    assert (depth._points(s["depth_m"])[:, [0, -1], 2] > 50).any()
    assert not depth.add_contacts(s, [])
