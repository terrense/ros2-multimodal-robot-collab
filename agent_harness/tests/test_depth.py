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


def scene(center=(0.035, -0.03), size=(0.084, 0.036), yaw=32, top=0.068, support=0):
    i, j = np.meshgrid(np.arange(256) + 0.5, np.arange(256) + 0.5)
    rays = np.stack((128 - i, 128 - j, np.full_like(i, -256 / rig.SPAN)), axis=-1)
    rays = (rays @ np.asarray(rig.ROT).T) * (rig.SPAN / 256)
    camera = np.asarray(rig.CAM)
    distance = (top - camera[2]) / rays[:, :, 2]
    xy = (camera + distance[:, :, None] * rays)[:, :, :2] - center
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    local = xy @ [[c, -s], [s, c]]
    inside = np.all(abs(local) < np.asarray(size) / 2, axis=2)
    depth_m = np.where(inside, distance, (support - camera[2]) / rays[:, :, 2]).astype(np.float32)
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


def test_measured_elevated_support_moves_the_contact_plane():
    s = scene(top=0.104, support=0.072)
    (_, cap), = depth.add_contacts(s, [])
    assert cap["support_z_mm"] == 72
    assert cap["depth_contact"]["height"] == 93
    assert not cap["finger_obstacle"]
    track = depth.ContactTrack.start(s, cap["depth_contact"])
    assert not track.nearby(3, scene(top=0.104, support=0.055))
    assert not depth.add_contacts(scene(top=0.092, support=0.072), [])


def test_one_sided_or_inconsistent_new_support_is_not_a_plane():
    patch = np.zeros((16, 16), bool)
    patch[3:-3, 3:-3] = True
    z = np.full(patch.shape, 68.0)
    z[patch] = 115
    assert depth._support_height(z, patch, ~patch, 115) == 68
    z[:, :3] = 48
    assert depth._support_height(z, patch, ~patch, 115) is None
    z[::2] = 41
    assert depth._support_height(z, patch, ~patch, 115) is None


def test_follow_uses_only_selected_cap_with_consistent_recent_motion():
    initial = scene()
    _, cap = depth.add_contacts(initial, [])[0]
    point = cap["depth_contact"]
    assert depth.ContactTrack.start({}, point) is None
    assert depth.ContactTrack.start(initial, dict(point, u=point["u"] + 2)) is None
    track = depth.ContactTrack.start(initial, point)
    for tick in range(3, 24, 3):
        track.observe(tick, scene(center=(0.035, -0.03 + 0.001 * tick)))
        if tick < 12:
            assert track.motion(tick) is None
    pos, velocity = track.motion(21)
    stamp, fit, _ = track.measured_motion(26)
    assert stamp == 21
    np.testing.assert_allclose(fit, pos)
    assert track.descent_reference(23) is not None
    assert track.descent_reference(24) is None
    np.testing.assert_allclose(pos, [35, -9], atol=2)
    np.testing.assert_allclose(velocity, [0, 1], atol=0.16)
    assert track.motion(28) is None
    track.observe(24, {})
    assert track.motion(24) is None


@pytest.mark.parametrize("stop", ["missing", "two", "age", "gap", "position"])
def test_rejected_label_follows_a_measured_patch_but_cannot_cross_a_gap(monkeypatch, stop):
    s = scene()
    _, cap = depth.add_contacts(s, [])[0]
    point = cap["depth_contact"]
    original = dict(cap, id=1, grasp_hypotheses=[point])
    data = dict(
        execution=dict(label_conflict=True, target_mm=cap["xyz_mm"]),
        regions=[original],
    )
    veto = depth.ExcludedContact()
    assert veto.mark(s, data)
    assert original["grasp_hypotheses"] == []
    moved = scene(center=(0.035, -0.027))
    for _ in range(3):
        veto.advance(moved)
    _, fresh = depth.add_contacts(moved, [])[0]
    assert fresh["depth_contact"] != point
    new = dict(fresh, id=9, grasp_hypotheses=[fresh["depth_contact"]])
    assert veto.mark(moved, dict(regions=[new]))
    assert new["grasp_hypotheses"] == []
    if stop == "two":
        monkeypatch.setattr(depth, "_caps", lambda s: [((), fresh), ((), fresh)])
    if stop == "missing":
        monkeypatch.setattr(depth, "_caps", lambda s: [])
    if stop == "gap":
        moved["opening"] = 0.03
    if stop == "position":
        moved = scene(center=(0.035, 0.04))
    for _ in range(34 if stop == "age" else 3):
        veto.advance(moved)
    assert veto.track is None
    assert not veto.mark(s, dict(regions=[original]))


def test_stationary_or_ambiguous_cap_does_not_start_following(monkeypatch):
    initial = scene()
    _, cap = depth.add_contacts(initial, [])[0]
    track = depth.ContactTrack(cap)
    for tick in range(3, 24, 3):
        track.observe(tick, initial)
    assert track.motion(21) is None
    monkeypatch.setattr(depth, "_caps", lambda s: [((), cap), ((), cap)])
    track.observe(24, initial)
    assert track.lost


@pytest.mark.parametrize("yaw", [0, 90, -45])
def test_finger_strip_uses_local_jaw_axes_and_rejects_speckle(yaw):
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    points = np.array([[[u * c - 45 * s, u * s + 45 * c, 35] for u in range(-8, 9, 2)]])
    assert depth._finger_obstacle(points, (0, 0), yaw, 21, 40)
    assert not depth._finger_obstacle(points, (0, 0), yaw + 90, 21, 40)
    assert not depth._finger_obstacle(points[:, :3], (0, 0), yaw, 21, 40)
    for z in (0, 250, np.nan):
        points[:, :, 2] = z
        assert not depth._finger_obstacle(points, (0, 0), yaw, 21, 40)


def test_new_obstacle_interrupts_before_descent_and_closure(monkeypatch):
    from agent_harness.manipulation.arm import Arm

    data = scene(yaw=0)
    _, cap = depth.add_contacts(data, [])[0]
    action = dict(skill="grasp", args=cap["depth_contact"])
    data["pos"][0] = -0.14
    arm = Arm()
    motion = arm.execute(data, action, remaining=150)
    cmd = next(motion)
    monkeypatch.setattr(depth, "_caps", lambda s: [((), dict(cap, finger_obstacle=True))])
    for _ in range(1, 8):
        assert cmd[-1] < 0
        data["pos"][0] += 0.01
        try:
            cmd = motion.send(data)
        except StopIteration:
            break
    receipt = arm.receipt()
    assert receipt["finger_obstacle"] and receipt["steps"] == 6
    assert receipt["status"] == "blocked" and receipt["stage"] == "transit"
    assert "jaw" not in receipt


def test_contact_follow_reaches_updated_pose_and_still_requires_a_load():
    from agent_harness.manipulation.arm import Arm

    def sensors(tick):
        return scene(center=(0.035, -0.03 + 0.001 * tick), yaw=0)

    arm = Arm()
    s = sensors(0)
    s["pos"] = np.array([-0.14, -0.03, 0.26])
    _, cap = depth.add_contacts(s, [])[0]
    action = dict(skill="grasp", args=cap["depth_contact"])
    motion = arm.execute(s, action, remaining=150)
    cmd = next(motion)
    for t in range(1, 151):
        p = s["pos"] + np.clip(0.05 * cmd[:3], -0.010, 0.010)
        s = sensors(t)
        s["pos"] = p
        if cmd[-1] == 1:
            s["opening"] = 0
        try:
            cmd = motion.send(s)
        except StopIteration:
            break
    report = arm.receipt()
    assert report["stage"] == "close" and report["status"] == "empty_closure"
    assert 12 <= report["track_start_tick"] < report["stage_steps"]["transit"]
    assert report["track_samples"] >= 5 and report["correction_mm"][1] > 30
    assert abs(report["actual_mm"][1] - (-30 + t - 13)) <= 6
    assert report["steps"] == t


@pytest.mark.parametrize("occluded,refresh", [(True, False), (False, False), (False, True)])
def test_follow_stop_distinguishes_age_and_total_displacement(occluded, refresh, monkeypatch):
    from agent_harness.manipulation.arm import Arm

    arm = Arm()
    if not refresh:
        # Exercise both original stops when a new reference is unavailable.
        monkeypatch.setattr(depth.ContactTrack, "descent_reference", lambda *_: None)
    s = scene(center=(0.035, -0.03), yaw=0)
    s["pos"] = np.array([-0.14, -0.03, 0.26])
    _, cap = depth.add_contacts(s, [])[0]
    motion = arm.execute(s, dict(skill="grasp", args=cap["depth_contact"]), remaining=150)
    cmd = next(motion)
    for tick in range(1, 151):
        p = s["pos"] + np.clip(0.05 * cmd[:3], -0.006, 0.006)
        s = scene(center=(0.035, -0.03 + 0.00165 * tick), yaw=0)
        if occluded and tick >= 16:
            s["depth_m"] = np.zeros_like(s["depth_m"])
        s["pos"] = p
        try:
            cmd = motion.send(s)
        except StopIteration:
            break
    report = arm.receipt()
    if refresh:
        assert report["track_handoff_tick"] == report["stage_steps"]["transit"]
        assert report["track_handoff_age"] <= 2 and report["track_handoff_mm"] <= 95
        assert report["correction_mm"][1] > 95 and "track_expired" not in report
        assert report["status"] == "close_unconfirmed"
        return
    assert report["status"] == "blocked" and report["track_expired"]
    if occluded:
        assert report["steps"] == 15 + 19
    assert report["track_stale"] is occluded
    assert report["track_shift_exceeded"] is not occluded
    assert (report["track_age_ticks"] > 18) is occluded
    assert (report["rejected_shift_um"] > 95000) is not occluded
    assert "close" not in report["stage_steps"]


def test_handoff_requires_consistent_unobstructed_recent_samples():
    _, cap = depth.add_contacts(scene(), [])[0]
    track = depth.ContactTrack(cap)
    track.samples = [(t, 0, t) for t in range(0, 24, 3)]
    np.testing.assert_allclose(track.descent_reference(21), [0, 21])
    track.obstructed = 1
    assert track.descent_reference(21) is None
    track.obstructed = 0
    track.samples.pop(2)
    assert track.descent_reference(21) is None
    track.samples = [(t, 0, 1.5 * t if t < 12 else 12 + 0.5 * t) for t in range(0, 24, 3)]
    assert track.descent_reference(21) is None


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
