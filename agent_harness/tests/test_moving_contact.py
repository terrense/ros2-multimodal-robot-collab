"""Public sensor geometry only. No simulator, model, object labels or task IDs."""

import numpy as np
import pytest

from agent_harness.manipulation import depth, rig, tracking
from agent_harness.tests.test_depth import scene


@pytest.fixture(autouse=True)
def profile():
    original = rig.PROFILE
    rig.configure("suite_table")
    yield
    rig.configure(original)


def reading(tick, close=False, shift=0):
    center = (0.035 + shift, -0.03 + 0.001 * tick)
    sensors = scene(center=center, yaw=0)
    if close:
        sensors["pos"] = np.array([*center, 0.080])
        assert not list(depth._caps(sensors))
    return sensors


def start():
    s = reading(0)
    point = next(depth._caps(s))[1]["depth_contact"]
    return tracking.MovingContactTrack.start(s, point)


def active():
    contact = start()
    for tick in range(3, 24, 3):
        contact.observe(tick, reading(tick))
    assert contact.descent_reference(21) is not None
    return contact


def test_pinch_tracks_the_same_measured_patch_as_a_pick():
    s = reading(0)
    point = next(depth._caps(s))[1]["depth_contact"]
    pinch = dict(point, lift=0)
    start_track = tracking.MovingContactTrack.start
    pick_track, pinch_track = start_track(s, point), start_track(s, pinch)
    assert pinch == dict(point, lift=0)
    for tick in range(3, 24, 3):
        frame = reading(tick)
        for track in (pick_track, pinch_track):
            track.observe(tick, frame)
    assert pinch_track.samples == pick_track.samples
    np.testing.assert_allclose(pinch_track.measured_motion(21)[2], [0, 1], atol=0.1)
    assert pinch_track.descent_reference(21) is not None
    for change in (dict(u=point["u"] + 1), dict(height=point["height"] + 1),
                   dict(lift=False), dict(lift=1), dict(extra=0)):
        assert start_track(s, dict(pinch, **change)) is None


def test_follow_pinch_above_observed_support_until_plane_changes():
    def on_plane(tick, support):
        return scene(center=(0.035, -0.03 + tick * 0.001), yaw=0, top=0.126, support=support)

    s = on_plane(0, 0.064)
    point = next(depth._caps(s))[1]["depth_contact"]
    track = tracking.MovingContactTrack.start(s, dict(point, lift=0))
    for tick in range(3, 24, 3):
        track.observe(tick, on_plane(tick, 0.064))
    assert track.descent_reference(21) is not None
    assert track.reference is not None
    other = on_plane(24, 0.080)
    other["pos"] = np.array([0.035, -0.006, 0.150])
    track.observe(24, other)
    assert track.samples[-1][0] == 21 and track.recovered == 0
    assert track.descent_reference(24) is None


def test_partial_needs_live_motion_and_cannot_initiate_a_pick():
    s = reading(0)
    point = next(depth._caps(s))[1]["depth_contact"]
    assert tracking.MovingContactTrack.start(reading(0, True), point) is None
    assert tracking.MovingContactTrack.start(s, dict(point, u=point["u"] + 1)) is None
    contact = start()
    contact.observe(3, reading(3, True))
    assert contact.samples[-1][0] == 0
    for t in range(6, 24, 3):
        contact.observe(t, s)
    contact.observe(24, reading(0, True))
    assert not contact.recovered and contact.measured_motion(24) is None


def test_observed_contact_can_bridge_the_near_hand_blind_region():
    contact = active()
    contact.observe(24, reading(24, True))
    assert contact.samples[-1][0] == 24 and contact.recovered == 1
    np.testing.assert_allclose(contact.samples[-1][1:], [35, -6], atol=2)
    assert contact.measured_motion(24)[0] == 24
    assert contact.descent_reference(24) is None
    for t in range(27, 48, 3):
        contact.observe(t, reading(t))
        assert contact.descent_reference(t) is None
    contact.observe(48, reading(48))
    assert contact.descent_reference(48) is not None


@pytest.mark.parametrize("fault", ["hole", "wrong_motion", "closed", "missing", "obstacle", "previous"])
def test_untrusted_patch_never_renews_the_measurement(fault, monkeypatch):
    contact = active()
    s = reading(24, True)
    if fault == "hole":
        xyz = depth._points(s["depth_m"])
        s["depth_m"][np.linalg.norm(xyz[:, :, :2] - [35, -6], axis=2) < 13] = 0
    elif fault == "wrong_motion":
        s = reading(24, True, shift=0.008)
    elif fault == "closed":
        s["opening"] = 0.05
    elif fault == "missing":
        s["depth_m"][:] = 0
    elif fault == "obstacle":
        monkeypatch.setattr(depth, "_finger_obstacle", lambda *args: True)
    elif fault == "previous":
        contact.primary.obstructed = 1
    contact.observe(24, s)
    assert contact.samples[-1][0] == 21 and contact.recovered == 0
    assert contact.rejected_obstacle == int(fault == "obstacle")
    assert contact.obstructed == int(fault == "previous")


def test_partial_visibility_does_not_extend_its_own_window():
    contact = active()
    for t in range(24, 49, 3):
        contact.observe(t, reading(t, True))
    assert contact.recovered == 4
    assert contact.samples[-1][0] == 33
    assert contact.lost and contact.measured_motion(48) is None
    contact.observe(51, reading(51))
    assert contact.samples[-1][0] == 33


def test_truly_missing_readings_expire_at_original_deadline():
    contact = active()
    s = reading(24)
    s["depth_m"][:] = 0
    for t in range(24, 36, 3):
        contact.observe(t, s)
    contact.observe(36, reading(36))
    assert contact.lost and contact.samples[-1][0] == 21


def test_ambiguous_observations_and_inconsistent_returns_stop_tracking(monkeypatch):
    contact = active()
    with monkeypatch.context() as patch:
        patch.setattr(tracking, "_visible_tops", lambda *args: [contact.reference] * 2)
        contact.observe(24, reading(24, True))
    assert contact.lost and contact.ambiguous and not contact.recovered
    contact = active()
    contact.observe(24, reading(24, True))
    contact.observe(27, reading(27, shift=0.007))
    assert contact.lost and contact.ambiguous and contact.samples[-1][0] == 24
