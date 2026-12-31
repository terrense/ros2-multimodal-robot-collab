"""Synthetic public poses and calibrated ray returns only."""

import json

import numpy as np
import pytest

from agent_harness.manipulation import load_evidence, rig


@pytest.fixture(autouse=True)
def calibrated():
    old = rig._active.get()
    rig.configure("suite_table")
    yield
    rig._active.set(old)


def sensors(n, gap=80, load=False, stationary=False, rise=False):
    """Two visible pads and an optional block moving with the hand."""
    pos = np.array([0, 0 if stationary else (n - 2.5) * 0.004, 0.190 + (0.003 * n if rise else 0)])
    i, j = np.meshgrid(np.arange(256) + 0.5, np.arange(256) + 0.5)
    rays = np.stack([128 - i, 128 - j, np.full_like(i, -256 / rig.SPAN)], axis=-1)
    rays = rays @ np.asarray(rig.ROT).T * rig.SPAN / 256
    cam = np.asarray(rig.CAM)
    depth = -cam[2] / rays[:, :, 2]

    def block(center, half):
        start = center - np.array(half) - cam
        end = center + np.array(half) - cam
        a = start / rays
        b = end / rays
        enter = np.minimum(a, b).max(axis=2)
        exit_ = np.maximum(a, b).min(axis=2)
        valid = (enter > 0) & (enter < exit_) & (depth > enter)
        depth[valid] = enter[valid]

    for step in (-1, 1):
        block(pos + [0, step * (gap / 2000 + 0.005), 0], [0.010, 0.005, 0.010])
    if load:
        block(pos, [0.012, gap / 2000, 0.017])
    return dict(
        pos=pos,
        quat=[1, 0, 0, 0],
        opening=gap / 1000,
        opening_source="measured_gap",
        depth_m=depth.astype(np.float32),
    )


def view(s, tick, **changes):
    data = dict(
        control_tick=tick,
        xyz_mm=np.rint(1000 * s["pos"]).astype(int).tolist(),
        opening_mm=None if s["opening"] is None else round(1000 * s["opening"]),
        opening_source=s["opening_source"],
        carried=False,
    )
    return dict(data, **changes)


def sequence(*, step=1, frames=6, override=None, **fixture):
    obs = load_evidence.LoadObserver()
    for n in range(frames):
        s = sensors(n, **fixture)
        if override is not None:
            override(s, n)
        obs.advance(s, n * step)
    return obs, view(s, n * step)


def test_clear_aperture_requires_fresh_measurement_and_parallax():
    obs, d = sequence()
    result = obs.describe(d)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["status"] == "empty" and result["depth"] == "clear"
    assert result["visible_fingers"] == 2 and result["samples"] == 6
    assert result["shift_mm"] == 20
    for override in (
        dict(carried=True),
        dict(identity=dict(status="uncertain")),
        dict(identity=dict(status="supported")),
        dict(execution=dict(contact_only=True)),
        dict(execution=dict(skill="grasp", status="reached")),
        dict(execution=dict(contact_lost=True)),
    ):
        outcome = obs.describe(dict(d, **override))
        assert outcome["status"] == "conflict" and outcome["conflict"]
        assert outcome["next_check"] == "verify_load_from_new_view"


def test_midgap_depth_moves_with_hand_without_asserting_identity():
    obs, d = sequence(gap=40, load=True, rise=True)
    result = obs.describe(d)
    assert result["status"] == "supported"
    assert result["depth"] == "occupied"
    assert result["next_check"] == "verify_object_identity"
    assert obs.describe(dict(d, identity={"status": "mismatch"}))["status"] == "conflict"
    assert obs.describe(dict(d, execution={"contact_only": True}))["status"] == "unknown"
    assert obs.describe(dict(d, execution={"transport_gap_lost": True}))["status"] == "conflict"


@pytest.mark.parametrize(
    "settings",
    [
        dict(step=10),
        dict(frames=1),
        dict(stationary=True),
        dict(gap=40),
        dict(override=lambda s, n: s.update(opening_source="unspecified")),
        dict(override=lambda s, n: s.update(opening_source="two_view_rgb_estimate")),
        dict(override=lambda s, n: s.update(opening_source="wrist_rgb_estimate")),
        dict(override=lambda s, n: s.pop("depth_m")),
        dict(override=lambda s, n: s["depth_m"].fill(0)),
        dict(override=lambda s, n: s["depth_m"].fill(np.nan)),
        dict(override=lambda s, n: s["depth_m"].fill(np.inf)),
        dict(override=lambda s, n: s.update(opening=0.08 - n * 0.001)),
        dict(override=lambda s, n: s.update(opening=None) if n == 2 else None),
    ],
)
def test_ambiguous_and_sparse_observations_never_clear_hand(settings):
    obs, d = sequence(**settings)
    assert obs.describe(d)["status"] == "unknown"


def test_repeated_and_stale_frames_do_not_count_as_motion():
    obs = load_evidence.LoadObserver()
    s = sensors(0)
    for _ in range(8):
        obs.advance(s, 0)
    data = view(s, 0)
    assert obs.describe(data)["samples"] == 1
    assert obs.describe(dict(data, carried=True))["status"] == "conflict"
    obs, data = sequence()
    for fields in (
        {"opening_mm": 79},
        {"control_tick": 6},
        {"xyz_mm": [7, 8, 9]},
        {"opening_source": "unspecified"},
    ):
        assert obs.describe(dict(data, **fields))["reason"] == "stale_observation"
    rig.configure("table")
    assert obs.describe(data)["reason"] == "stale_observation"
    obs.advance(s, 6)
    assert obs.describe(view(s, 6))["samples"] == 1
    with pytest.raises(ValueError):
        obs.advance(s, 4)


def test_missing_gap_and_unmeasured_gap_cannot_assert_empty_hand():
    obs = load_evidence.LoadObserver()
    assert obs.describe({})["status"] == "unknown"
    s = dict(sensors(0), opening=None, opening_source="occluded")
    obs.advance(s, 0)
    assert obs.describe(view(s, 0))["reason"] == "gap_unavailable"
    s = sensors(1)
    del s["opening_source"]
    obs.advance(s, 1)
    d = dict(s, opening_source="unspecified")
    assert obs.describe(view(d, 1))["reason"] == "indirect_or_unspecified_gap"


def test_sideways_repeat_needs_a_second_motion_cue():
    obs, d = sequence(gap=40, load=True)
    assert obs.describe(d)["status"] == "unknown"
    for witness, expected in [
        ("patch_stays", "conflict"),
        ("conflicting", "conflict"),
        ("patch_follows", "supported"),
    ]:
        d["execution"] = {"motion_evidence": {"co_motion": witness}}
        assert obs.describe(d)["status"] == expected


def test_single_large_jump_does_not_provide_motion_evidence():
    obs = load_evidence.LoadObserver()
    for tick in range(6):
        s = sensors(0 if tick < 5 else tick)
        obs.advance(s, tick)
    result = obs.describe(view(s, tick))
    assert result["status"] == "unknown" and result["reason"] == "discontinuous_motion"
