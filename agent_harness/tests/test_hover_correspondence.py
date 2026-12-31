"""Two public optical views of analytic boxes. No simulator or inference server."""

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from agent_harness.manipulation import rgb, rig, stereo, vision


@pytest.fixture(autouse=True)
def restore_camera():
    token = rig._active.set(rig._active.get())
    try:
        yield
    finally:
        rig._active.reset(token)


def _render(camera, axes, span, blocks):
    # Independent ray / box intersection at physical pixel centers.
    x, y = np.meshgrid((127.5 - np.arange(256)) * span / 256, (127.5 - np.arange(256)) * span / 256)
    ray = np.stack((x, y, -np.ones_like(x)), axis=2) @ axes.T
    img = np.full(ray.shape, 216, dtype=np.uint8)
    hit = np.full(ray.shape[:2], np.inf)
    for center, size, seed in blocks:
        bottom = np.array([*center, size[2] / 2]) - np.array(size) / 2
        near, far = (bottom - camera) / ray, (bottom + size - camera) / ray
        t = np.minimum(near, far).max(axis=2)
        chosen = (t > 0) & (t < hit) & (t <= np.maximum(near, far).min(axis=2))
        hit[chosen] = t[chosen]
        p = camera + ray[chosen] * t[chosen, None]
        a, b = (p[:, :2] - center).T
        pattern = np.stack(
            [np.sin(226 * a + 131 * b + seed), np.cos(286 * b - 31 * a), np.cos(157 * a + 249 * b)],
            axis=1,
        )
        img[chosen] = [190, 64, 40] + 39 * pattern
    return img


def make_pair(size=(0.062, 0.048, 0.082), center=(0.015, 0.0), yaw=0, profile="table", extra=()):
    rig.configure(profile)
    blocks = [(center, size, 0), *extra]
    front = _render(np.array(rig.CAM), np.array(rig.ROT), rig.SPAN, blocks)
    grid = rgb._grid(front)
    box = max(rgb.boxes(grid), key=lambda b: b[2] * b[3])
    r = rgb.geometry(grid, box)
    h = max(21, r["z_hint_mm"])
    prior = vision.locate(r["u"], r["v"], h)
    ee = (
        Rotation.from_euler("z", yaw, degrees=True) * Rotation.from_quat([1, 0, 0, 0])
    ).as_matrix()
    tcp = np.r_[prior[:2], 0.230]
    eye = tcp + ee @ [0.05, 0, -0.097]
    rot = ee @ np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    wrist = _render(eye, rot, 2 * math.tan(math.radians(37.5)), blocks)
    hover = dict(
        pos=tcp, quat=Rotation.from_matrix(ee).as_quat(), opening=0.08, images=[front, wrist]
    )
    source = dict(images=[front, np.zeros_like(front)])
    return source, hover, prior, r


@pytest.mark.parametrize("profile", ["table", "floor", "suite_table"])
@pytest.mark.parametrize("size", [(0.062, 0.048, 0.082), (0.040, 0.060, 0.080)])
def test_center_error_decreases_from_independent_calibrated_rgb_views(profile, size):
    src, hover, prior, region = make_pair(size, profile=profile)
    target = np.array([0.015, 0])
    assert np.linalg.norm(prior[:2] - target) > 0.005
    # Deliberately remove the front camera at hover. The first view is the
    # one *before* the hand occluded the selected object.
    hover["images"][0] = np.zeros_like(hover["images"][0])
    corrected = rgb.refine(hover, tuple(prior), source=src)
    assert np.linalg.norm(corrected[:2] - target) < 0.003
    assert prior[2] <= corrected[2] <= prior[2] + 0.010
    assert region["kind"] in {"compact", "elongated"}


@pytest.mark.parametrize("yaw", [24, 90, -10, -90])
def test_rotation_uses_measured_camera_pose(yaw):
    src, hover, prior, _ = make_pair(yaw=yaw)
    corrected = rgb.refine(hover, prior, source=src)
    assert np.linalg.norm(corrected[:2] - [0.015, 0]) < 0.003


@pytest.mark.parametrize(
    "defect",
    ["white", "occlusion", "wrong_texture", "offset", "gap", "depth", "stale", "wrong_pose"],
)
def test_unconfirmed_correspondence_preserves_the_original_point(defect):
    src, hover, prior, _ = make_pair()
    if defect == "white":
        hover["images"][1].fill(225)
    elif defect == "occlusion":
        hover["images"][1].fill(0)
    elif defect == "wrong_texture":
        hover["images"][1] = np.random.default_rng(123).integers(
            0, 256, (256, 256, 3), dtype=np.uint8
        )
    elif defect == "offset":
        prior[1] += 0.012
    elif defect == "gap":
        hover["opening"] = 0.05
    elif defect == "depth":
        src["depth_m"] = np.ones((256, 256))
    elif defect == "stale":
        hover["images"][1] = np.roll(hover["images"][1], 40, axis=1)
    elif defect == "wrong_pose":
        hover["quat"] = np.array([0, 1, 0, 0])
    original = prior.copy()
    assert np.array_equal(rgb.refine(hover, prior, source=src), original)
    assert np.array_equal(prior, original)


def test_neighbour_in_finger_sweep_vetoes_an_otherwise_supported_center():
    src, hover, prior, _ = make_pair(extra=[((0.015, 0.047), (0.032, 0.020, 0.065), 1)])
    assert len(rgb.boxes(rgb._grid(src["images"][0]))) == 2
    assert abs(prior[1]) < 0.002
    assert np.array_equal(rgb.refine(hover, prior, source=src), prior)


def test_only_the_selected_round_center_can_invoke_the_existing_cap_matcher(monkeypatch):
    src, hover, prior, _ = make_pair()
    geometry = rgb.geometry
    monkeypatch.setattr(rgb, "geometry", lambda *args: dict(geometry(*args), kind="round_top"))
    calls = []
    monkeypatch.setattr(stereo, "refine_cap", lambda *args: calls.append(True))
    for xy_offset in (0.0, 0.012):
        requested = prior + [0, xy_offset, 0]
        assert np.array_equal(rgb.refine(hover, requested, source=src), requested)
    hover["depth_m"] = np.ones((256, 256))
    assert np.array_equal(rgb.refine(hover, prior, source=src), prior)
    assert len(calls) == 1


def test_rotated_silhouette_must_fit_the_measured_gap_with_margin():
    src, hover, prior, _ = make_pair(yaw=-24)
    # With a rotated wrist one corner of the same part extends more than
    # 35 mm from the new axis. Keep the 5 mm pad margin even with a good fit.
    hover["opening"] = 0.074
    assert np.array_equal(rgb.refine(hover, prior, source=src), prior)


def test_weak_or_disagreeing_height_peaks_do_not_trigger_a_wrist_only_fallback(monkeypatch):
    src, hover, prior, _ = make_pair()
    for peaks in (
        [(80, 100, 95), (80, 100, 50), (80, 45, 90)],
        [(80, 100, 95), (80, 100, 95), (100, 100, 95)],
    ):
        outcomes = iter(peaks)
        monkeypatch.setattr(stereo, "_surface", lambda *_, results=outcomes: next(results))
        assert np.array_equal(rgb.refine(hover, prior, source=src), prior)
