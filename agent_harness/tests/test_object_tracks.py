"""World-frame association, deliberately independent of functional labels."""

import copy
import json

import pytest

from agent_harness.manipulation import rig
from agent_harness.manipulation.object_tracks import ObjectTracks


def patch(x, rid=1, z=70):
    return dict(
        id=rid, xyz_mm=[700, 800, 900], width_mm=25,
        measurement=dict(status="measured", xyz_mm=[x, 0, z], pixel=[128, 128], in_workspace=True),
    )


def part(x, *, read_only=False):
    item = patch(x)
    shape = dict(depth_width_mm=22, length_mm=90, support_z_mm=36, depth_top_mm=72)
    if not read_only:
        shape["depth_contact"] = dict(height=60)
    item["raised_geometry"] = shape
    return item


def observe(tracker, tick, *entries, parts_only=False, extras=()):
    d = dict(control_tick=tick, regions=list(entries), observed_parts=list(extras))
    stats = tracker.update(d, parts_only=parts_only)
    assert json.loads(json.dumps(d, allow_nan=False)) == d
    assert d["object_tracks"] == stats
    return stats


def test_geometry_survives_changed_region_ids_language_and_action_availability():
    tracker = ObjectTracks()
    a, b = patch(35), patch(-30, 2)
    observe(tracker, 0, a, b)
    c, d = patch(-33), patch(37, 2)
    d.update(grasp_hypotheses=[], label_conflict=True, finger_obstacle=True, kind="other")
    d["measurement"]["in_workspace"] = False
    stats = observe(tracker, 3, c, d)
    assert stats["continuous"] == 2
    assert a["track"]["track_id"] == d["track"]["track_id"]
    assert b["track"]["track_id"] == c["track"]["track_id"]
    assert not d["grasp_hypotheses"] and d["label_conflict"] and d["finger_obstacle"]


def test_rejected_contact_and_extra_part_are_observations_not_permits():
    tracker = ObjectTracks()
    first = part(10)
    ordinary = patch(100)
    observe(tracker, 0, first, ordinary)
    expected = first["track"]["track_id"]
    for tick in (5, 10, 15, 20):
        extra = part(10 + tick, read_only=True)
        observe(tracker, tick, extras=[extra], parts_only=True)
        assert extra["track"]["track_id"] == expected
        assert "depth_contact" not in extra["raised_geometry"]
    last, other = part(30), patch(100)
    observe(tracker, 20, last, other)
    assert other["track"]["track_id"] == ordinary["track"]["track_id"]
    assert last["track"] == dict(
        track_id=expected, status="continuous", age_ticks=20, samples=5, missed=0, tick=20,
        velocity_um_per_tick=[1000, 0],
    )
    last["track"]["velocity_um_per_tick"][0] = 11111
    replay = part(30)
    observe(tracker, 20, replay)
    assert replay["track"]["samples"] == 5
    assert replay["track"]["velocity_um_per_tick"][0] == 1000


def test_same_part_in_two_views_is_counted_once():
    tracker = ObjectTracks()
    a, b = part(30), part(30, read_only=True)
    stats = observe(tracker, 0, a, extras=[b])
    assert stats["active"] == 1
    assert a["track"] == b["track"] and a["track"]["samples"] == 1
    assert a["track"] is not b["track"]


def test_intermediate_reacquisition_is_reported_to_the_next_planner_view():
    tracker = ObjectTracks()
    first = part(5)
    observe(tracker, 0, first)
    observe(tracker, 5, parts_only=True)
    for t in (10, 15, 20):
        observe(tracker, t, parts_only=True, extras=[part(5, read_only=True)])
    for _ in range(2):
        resumed = part(5)
        summary = observe(tracker, 20, resumed)
        assert summary["reidentified"] == 1
        assert resumed["track"]["status"] == "reidentified"
        assert resumed["track"]["missed"] == 1
        assert first["track"]["track_id"] == resumed["track"]["track_id"]
    assert observe(tracker, 25, part(5))["continuous"] == 1


def test_disappearance_does_not_create_a_ghost_or_velocity():
    tracker = ObjectTracks()
    for t in (0, 4, 7, 12):
        last = patch(t)
        observe(tracker, t, last)
    assert last["track"]["velocity_um_per_tick"] == [1000, 0]
    for tick in (16, 22):
        stats = observe(tracker, tick)
        assert stats["lost"] == 1 and stats["active"] == 0
    back = patch(25)
    s = observe(tracker, 25, back)
    assert s["reidentified"] == 1
    assert back["track"]["missed"] == 2 and back["track"]["status"] == "reidentified"
    assert back["track"]["track_id"] == last["track"]["track_id"]
    assert "velocity_um_per_tick" not in back["track"]
    observe(tracker, 26)
    observe(tracker, 27)
    assert observe(tracker, 28)["expired"] == 1
    new = patch(25)
    observe(tracker, 29, new)
    assert new["track"]["status"] == "new"
    assert new["track"]["track_id"] != back["track"]["track_id"]


def test_long_unsampled_gap_precludes_continuous_motion_and_clock_rewind():
    tracker = ObjectTracks()
    start, proximal, stale = patch(0), patch(2), patch(3)
    observe(tracker, 0, start)
    observe(tracker, 70, proximal)
    assert proximal["track"]["status"] == "reidentified"
    assert observe(tracker, 167, stale)["expired"] == 1
    assert stale["track"]["status"] == "new"
    with pytest.raises(ValueError):
        observe(tracker, 166, start)


@pytest.mark.parametrize("positions", [(0,), (-2, 2), (3, -3)])
def test_similar_parts_merging_or_crossing_retire_both_lineages(positions):
    tracker = ObjectTracks()
    start = (part(-13), part(13))
    observe(tracker, 0, *start)
    previous = {r["track"]["track_id"] for r in start}
    now = [part(x) for x in positions]
    observe(tracker, 9, *now)
    assert all(r["track"]["status"] == "ambiguous" and r["track"]["track_id"] is None for r in now)
    after = (part(18), part(-18))
    observe(tracker, 20, *after)
    assert all(r["track"]["track_id"] not in previous for r in after)


def test_split_or_duplicate_region_cannot_silently_win():
    tracker = ObjectTracks()
    a = patch(0)
    observe(tracker, 0, a)
    for tick, points in ((8, (-11, 11)), (12, (18, 18))):
        rr = [patch(x) for x in points]
        observe(tracker, tick, *rr)
        assert all(r["track"]["status"] == "ambiguous" for r in rr)


def test_jump_or_different_support_invalidates_identity_even_when_region_id_matches():
    tracker = ObjectTracks()
    a, b, c = part(0), part(95), part(95)
    c["raised_geometry"]["support_z_mm"] += 8
    for tick, item in enumerate([a, b, c]):
        observe(tracker, tick, item)
        assert item["track"]["status"] == "new"
    assert len({p["track"]["track_id"] for p in (a, b, c)}) == 3


def test_no_transfer_between_patch_and_part_and_no_reuse_after_camera_change():
    previous = rig._active.get()
    try:
        tracker = ObjectTracks()
        rig.configure("floor")
        a = part(0)
        observe(tracker, 0, a)
        b = patch(0)
        observe(tracker, 1, b)
        rig.configure("table")
        c = patch(0)
        observe(tracker, 2, c)
        assert len({p["track"]["track_id"] for p in (a, b, c)}) == 3
    finally:
        rig._active.set(previous)


@pytest.mark.parametrize("bad", [None, {"status": "unknown"}, {"status": "measured", "xyz_mm": [1, 2, True]}])
def test_no_estimate_or_stale_tags_can_replace_a_measurement(bad):
    tracker = ObjectTracks()
    old = patch(2)
    observe(tracker, 3, old)
    new = copy.deepcopy(old)
    new["measurement"] = bad
    assert observe(tracker, 5, new)["unmeasured"] == 1
    assert new["track"]["track_id"] is None
