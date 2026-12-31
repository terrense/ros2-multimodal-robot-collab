"""Sensor-only silhouettes, no robot models or object classes."""

import numpy as np
import pytest

from agent_harness.manipulation import affordances, geometry3d, rgb, rig


@pytest.fixture(autouse=True)
def calibrated_view():
    token = rig._active.set(rig._active.get())
    try:
        rig.configure("floor")
        yield
    finally:
        rig._active.reset(token)


def image(background=(186, 140, 88), x=116):
    front = np.full((256, 256, 3), background, np.uint8)
    front[103:133, x : x + 14] = [154, 154, 154]
    front[103:111, x : x + 14] = [220, 222, 220]
    front[111:133, x + 10 : x + 14] = [80, 80, 81]
    return front


def candidates(front, existing=()):
    return list(affordances._neutral_bodies(front, rgb._grid(front), rgb.geometry, existing))


@pytest.mark.parametrize(
    "color, x", [((186, 140, 88), 93), ((72, 150, 190), 137), ((87, 148, 75), 111)]
)
def test_neutral_body_on_contrasting_surface_has_measured_width(color, x):
    front = image(color, x)
    # A one-pixel connection to a broad unsaturated area is not a solid support.
    front[:100] = 180
    front[100:104, x + 4] = 180
    ((box, region),) = candidates(front)
    assert box[:4] == (3 * x, 309, 42, 90)
    span = [rig.locate_mm(p * 999 / 256, region["v"], region["z_hint_mm"]) for p in (x, x + 14)]
    assert abs(np.linalg.norm(np.subtract(*span)) - region["width_mm"]) < 2
    assert not candidates(front, [(box, region)])
    assert not candidates(front, [((box[0] - 9, 280, 120, 145, False), {"surface": {}})])


@pytest.mark.parametrize("case", ["dark", "neutral", "arm", "border", "glare", "rim", "wide"])
def test_reject_unsupported_reflections_arm_and_container_fragments(case):
    front = image()
    if case == "dark":
        front = image((45, 28, 15))
    elif case == "neutral":
        front = image((210, 210, 210))
    elif case == "arm":
        front[:105, 119:128] = 179
    elif case == "border":
        front = image(x=1)
    elif case == "glare":
        front[103:133, 116:130] = 240
    elif case == "rim":
        front[107:130, 118:128] = [186, 140, 88]
    elif case == "wide":
        front[95:145, 110:150] = 170
        front[95:111, 110:150] = 220
    assert candidates(front) == []


def test_ordinary_edge_and_new_silhouette_cannot_duplicate_one_object():
    front = image()
    s = dict(
        pos=np.array([0.0, 0.0, 0.23]),
        quat=np.array([1.0, 0.0, 0.0, 0.0]),
        images=(front, np.full_like(front, 224)),
    )
    regions = rgb.observe(s)[0]["regions"]
    assert len(regions) == 1
    geometry3d.augment(s, regions)
    assert regions[0]["grasp_hypotheses"]
