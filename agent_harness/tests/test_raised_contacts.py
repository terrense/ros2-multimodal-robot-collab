"""Public axial depth only, with synthetic support, part, void and obstacles."""

import json
from collections import Counter

import numpy as np
import pytest

from agent_harness.manipulation import depth, raised_contacts, rig


@pytest.fixture(autouse=True)
def down_camera():
    old = rig._active.get()
    rig.configure_public(
        origin=(0, 0, 0), camera=(0, 0, 0.8), wxyz=(1, 0, 0, 0), span=0.8,
        wrist_offset=(0, 0, 0), wrist_wxyz=(1, 0, 0, 0),
    )
    yield
    rig._active.set(old)


def sensor(*, base=55, rise=50, shift=0, width=20, yaw=0, void=False, gap=False, obstruct=False):
    """Render two registered horizontal surfaces in millimetres by ray intersection."""
    x, y = np.meshgrid((127.5 - np.arange(256)) * 0.8 / 256, (127.5 - np.arange(256)) * 0.8 / 256)
    z = np.full_like(x, base, dtype=float)
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    t = 800 - base - rise
    along = (t * x - shift) * c + t * y * s
    across = -(t * x - shift) * s + t * y * c
    part = (abs(along) < 45) & (abs(across) < width / 2)
    if void:
        part &= (abs(along) > 11) | (abs(across) > width / 4)
    z[part] += rise
    if gap:
        z[(abs(x * t) <= 19) & (y * t >= 33) & (y * t < 60)] = np.nan
    if obstruct:
        z[(abs(x * t) <= 18) & (y * t >= 38) & (y * t < 55)] = base + rise
    return dict(depth_m=((800 - z) / 1000).astype(np.float32), pos=np.array([0, 0, 0.24]))


@pytest.mark.parametrize("yaw", [0, 28, -45, 90])
def test_local_reference_and_distinct_closure(yaw):
    counts = Counter()
    s = sensor(yaw=yaw)
    parts = raised_contacts.discover(s, counts=counts)
    assert len(parts) == counts["clear"] == 1, counts
    part = parts[0]
    assert json.loads(json.dumps(part, allow_nan=False)) == part
    x, y = part["measurement_pixel"]
    actual = depth._points(s["depth_m"])[y, x]
    assert round(actual[2]) == part["depth_top_mm"] == 105
    assert part["support_z_mm"] == 55
    assert part["xyz_mm"][2] == part["depth_contact"]["height"] == 95
    assert abs((part["depth_contact"]["yaw"] - yaw + 90) % 180 - 90) <= 4
    assert not part["finger_obstacle"]


@pytest.mark.parametrize("params", [{"void": True}, {"width": 80}, {"rise": 15}, {"base": -45}])
def test_invalid_geometry_never_authorizes_a_pose(params):
    assert not raised_contacts.discover(sensor(**params))


@pytest.mark.parametrize("field,reason", [("gap", "corridor_blind"), ("obstruct", "finger_obstacle")])
def test_corridors_rechecked_even_after_a_good_start(field, reason):
    first, = raised_contacts.discover(sensor())
    bad = sensor(**{field: True})
    rejected = []
    assert not raised_contacts.discover(bad, rejected=rejected)
    assert any(reason in r["reasons"] and r["read_only"] for r in rejected)
    assert all("depth_contact" not in r for r in rejected)
    assert raised_contacts.recheck(bad, first) is None


def test_track_identity_and_motion_are_bounded_by_original_geometry(monkeypatch):
    first, = raised_contacts.discover(sensor())
    assert raised_contacts.recheck(sensor(shift=20), first) is None
    assert raised_contacts.recheck({}, first) is None
    assert raised_contacts.recheck(sensor(), {}) is None
    fresh = dict(first, length_mm=first["length_mm"] + 4)
    monkeypatch.setattr(raised_contacts, "discover", lambda *a, **kw: [fresh])
    second = raised_contacts.recheck(sensor(), first)
    assert second
    drift = dict(first, length_mm=first["length_mm"] + 8)
    monkeypatch.setattr(raised_contacts, "discover", lambda *a, **kw: [drift])
    assert raised_contacts.recheck(sensor(), second) is None
    monkeypatch.setattr(raised_contacts, "discover", lambda *a, **kw: [fresh, first])
    assert raised_contacts.recheck(sensor(), second) is None


def test_exclusion_near_hand_does_not_authorize_new_grasp():
    first, = raised_contacts.discover(sensor())
    near = dict(sensor(), pos=np.array([0.0, 0.0, 0.115]))
    assert not raised_contacts.discover(near)
    assert raised_contacts.recheck(near, first)
    below = dict(sensor(), pos=np.array([0.0, 0.0, 0.079]))
    assert raised_contacts.recheck(below, first) is None


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("blind", [False, True])
def test_blocked_or_unobserved_inward_sweep_stops_closing(side, blind):
    clean = sensor()
    first, = raised_contacts.discover(clean)
    points = depth._points(clean["depth_m"])
    x, y = points[:, :, 0], side * points[:, :, 1]
    # The descent strips are still clear. Only the inner part of one pad
    # trajectory is changed, without changing the object or support fit.
    if blind:
        zone = (abs(x) <= 16) & (y >= 11) & (y <= 35)
        clean["depth_m"][zone] = np.nan
    else:
        zone = (abs(x) <= 7) & (y >= 22) & (y <= 32)
        clean["depth_m"][zone] = 0.696
    rejected = []
    assert not raised_contacts.discover(clean, rejected=rejected)
    expected = "sweep_blind" if blind else "sweep_obstacle"
    assert any(expected in item["reasons"] for item in rejected)
    assert raised_contacts.recheck(clean, first) is None
