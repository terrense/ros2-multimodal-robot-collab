"""Independent analytical axial-depth fixtures for contact geometry tests."""

import json
import math
from collections import Counter

import numpy as np
import pytest

from agent_harness.manipulation import contact_shapes, depth, rig


@pytest.fixture(autouse=True)
def restore_rig():
    old = rig._active.get()
    yield
    rig._active.set(old)


def sensor(kind, *, base=55, rise=None, angle=None, shift=0, hollow=False):
    """Signed support and camera rays intersect simple horizontal and vertical faces."""
    if rise is None:
        rise = {"button": 15, "cylinder": 60, "thin_plate": 30, "side_loop": 90}[kind]
    if angle is None:
        angle = {"button": 0, "cylinder": 22, "thin_plate": 15, "side_loop": 35}[kind]
    theta = math.radians(angle)
    eye = np.array([0.73 * math.tan(theta), 0, 0.8])
    rig.configure_public(
        origin=(0, 0, 0), camera=eye,
        wxyz=(math.cos(theta / 2), 0, math.sin(theta / 2), 0), span=0.8,
        wrist_offset=(0, 0, 0), wrist_wxyz=(1, 0, 0, 0),
    )
    cam = eye * 1000
    rays = (depth._points(np.ones((256, 256), np.float32)) - cam) / 1000
    rx, ry, rz = rays.transpose(2, 0, 1)
    cx = cam[0] - shift
    floor = (base - cam[2]) / rz
    z = base + rise
    t = (z - cam[2]) / rz
    x, y = cx + t * rx, t * ry
    if kind == "side_loop":
        # An upright frame oriented across the line of sight.
        with np.errstate(divide="ignore", invalid="ignore"):
            dt = -cx / rx
            a, b = dt * ry, cam[2] + dt * rz - z
        rim = (abs(a) < 55) & (abs(b) < 54) & ((abs(a) > 28) | (abs(b) > 23))
        ds = np.where(rim & (dt > 0), np.minimum(floor, dt), floor)
    else:
        circular = kind in {"button", "cylinder"}
        top = x ** 2 + y ** 2 <= 23 ** 2 if circular else ((abs(x) <= 26) & (abs(y) <= 52))
        if hollow:
            top &= x ** 2 + y ** 2 > 12 ** 2
        ds = np.where(top, t, floor)
        with np.errstate(divide="ignore", invalid="ignore"):
            if circular:
                aa = rx**2 + ry**2
                bb = cx * rx
                disc = bb**2 - aa * (cx**2 - 23**2)
                dt = (-bb - np.sqrt(disc)) / aa
                visible = disc >= 0
            else:
                dt = (26 - cx) / rx
                visible = abs(dt * ry) <= 52
            wall = visible & (dt >= t) & (dt < ds)
            ds[wall] = dt[wall]
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    return dict(
        depth_m=(ds / 1000).astype(np.float32), images=(image, image.copy()),
        pos=np.array([0, 0, 0.24]), quat=[1, 0, 0, 0], opening=0.08,
    )


@pytest.mark.parametrize("kind", ["button", "cylinder", "thin_plate"])
def test_visible_shape_has_one_bounded_pose_and_independent_readings(kind):
    s = sensor(kind)
    counts = Counter()
    part, = contact_shapes.discover(s, counts=counts)
    assert part["shape"] == kind
    assert counts[kind + "_ready"] == 1
    assert json.loads(json.dumps(part, allow_nan=False)) == part
    assert part["support_z_mm"] == 55
    key = "press_pose" if kind == "button" else "depth_contact"
    args = part[key]
    assert rig.locate_mm(args["u"], args["v"], args["height"]) == part["xyz_mm"]
    if kind == "button":
        assert "depth_contact" not in part and "raised_part" not in part
        assert args["height"] == part["depth_top_mm"] == 70
    else:
        assert "press_pose" not in part and part["raised_part"] and part["skill"] == "pinch"
        assert 55 + 21 <= args["height"] < part["depth_top_mm"]
    for height in (60, 15, 0):
        near = dict(s, pos=(np.array(part["xyz_mm"]) + [0, 0, height]) / 1000)
        assert contact_shapes.recheck(near, part)
    assert contact_shapes.discover(near) == []


@pytest.mark.parametrize("kind", ["button", "cylinder", "thin_plate"])
def test_missing_material_cannot_be_created_by_a_bounding_shape(kind):
    rejected = []
    assert not contact_shapes.discover(sensor(kind, hollow=True), rejected=rejected)
    assert any("missing_material" in r["reasons"] for r in rejected)


@pytest.mark.parametrize("kind", ["button", "cylinder", "thin_plate"])
def test_recheck_refuses_new_occlusion_and_missing_depth(kind):
    s = sensor(kind)
    part, = contact_shapes.discover(s)
    points = depth._points(s["depth_m"])
    xy = points[:, :, :2] - part["xyz_mm"][:2]
    near = dict(s, pos=np.array(part["xyz_mm"]) / 1000)
    assert contact_shapes.recheck(near, part)
    cover = np.linalg.norm(xy, axis=2) < 10
    near["depth_m"][cover] = np.nan
    assert contact_shapes.recheck(near, part) is None
    assert contact_shapes.recheck({}, part) is None


@pytest.mark.parametrize("kind", ["cylinder", "thin_plate"])
def test_a_top_face_alone_cannot_authorize_a_pinch(kind):
    denied = []
    assert not contact_shapes.discover(sensor(kind, angle=0), rejected=denied)
    assert "side_wall_unseen" in denied[0]["reasons"]


def test_plate_thinner_than_approach_clearance_is_read_only():
    denied = []
    assert not contact_shapes.discover(sensor("thin_plate", rise=12), rejected=denied)
    assert denied[0]["read_only"] and "depth_contact" not in denied[0]
    assert "insufficient_side_clearance" in denied[0]["reasons"]


def test_axial_press_does_not_promote_a_relative_height_to_robot_coordinates():
    denied = []
    assert not contact_shapes.discover(sensor("button", base=-15), rejected=denied)
    assert denied[0]["depth_top_mm"] == 0 and denied[0]["support_z_mm"] == -15
    assert "press_height" in denied[0]["reasons"]
    assert "press_pose" not in denied[0]
    assert not contact_shapes.discover(sensor("button", base=185))


def test_side_opening_requires_a_measured_background_and_stays_read_only():
    s = sensor("side_loop")
    denied = []
    assert not contact_shapes.discover(s, rejected=denied)
    loop, = [r for r in denied if r["shape"] == "side_loop"]
    assert "lateral_approach_unavailable" in loop["reasons"]
    assert "depth_contact" not in loop and "press_pose" not in loop
    assert not contact_shapes.recheck(s, loop)
    x, y, w, h = loop["bbox"]
    s["depth_m"][y+2:y+h-2, x+2:x+w-2] = np.nan
    denied.clear()
    assert not contact_shapes.discover(s, rejected=denied)
    assert not any(r["shape"] == "side_loop" for r in denied)


@pytest.mark.parametrize("missing", [True, False])
def test_outer_lane_blind_or_blocked_does_not_disappear_near_the_hand(missing):
    s = sensor("thin_plate")
    part, = contact_shapes.discover(s)
    points = depth._points(s["depth_m"])
    x, y = points[:, :, 0], points[:, :, 1]
    patch = (40 <= x) & (x < 56) & (abs(y) <= 14)
    s["depth_m"][patch] = np.nan if missing else 0.69
    assert not contact_shapes.discover(s)
    assert not contact_shapes.recheck(dict(s, pos=np.array(part["xyz_mm"]) / 1000), part)


def test_no_duplicate_or_teleport_when_rechecking(monkeypatch):
    s = sensor("button")
    part, = contact_shapes.discover(s)
    assert contact_shapes.recheck(sensor("button", shift=20), part) is None
    monkeypatch.setattr(contact_shapes, "discover", lambda *a, **kw: [part, part])
    assert contact_shapes.recheck(s, part) is None


def test_recheck_rejects_edited_pose_and_copies_anchor():
    s = sensor("button")
    first, = contact_shapes.discover(s)
    second = contact_shapes.recheck(s, first)
    first["press_pose"]["height"] += 1
    assert contact_shapes.recheck(s, first) is None
    assert contact_shapes.recheck(s, second)
    assert second["initial_geometry"]["press_pose"]["height"] == 70
    assert contact_shapes.recheck(s, dict(second, xyz_mm=[1, 0, 70])) is None
    assert contact_shapes.recheck(s, dict(second, press_pose={"yaw": 0})) is None
    assert contact_shapes.recheck(s, dict(second, initial_geometry={})) is None
