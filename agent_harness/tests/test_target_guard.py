"""Semantic roles must follow registered measurements, independent of UI IDs."""

import pytest

from agent_harness.manipulation import compact
from agent_harness.manipulation.object_tracks import ObjectTracks
from agent_harness.manipulation.target_guard import TargetGuard, action_veto, contact_veto


def frame(tick, x, *, rid=1, phrase="round part", track_id=7, status="continuous"):
    r = dict(
        id=rid,
        width_mm=30,
        measurement=dict(status="measured", xyz_mm=[x, 10, 90]),
        track=dict(track_id=track_id, tick=tick, status=status),
    )
    return dict(
        control_tick=tick,
        opening_mm=80,
        carried=False,
        regions=[r],
        language={"subject": phrase},
        matches={"subject": {"status": "candidate", "best_id": rid}},
    )


def test_region_number_can_change_without_changing_target():
    tracks, guard = ObjectTracks(), TargetGuard()
    for tick, rid, x, expected in [
        (0, 4, 0, "first_association"),
        (10, 8, 6, "continuous"),
        (20, 8, 234, "unexplained_displacement"),
        (30, 8, 233, "unexplained_displacement"),
        (40, 2, 7, "verify_reappearance"),
        (50, 5, 10, "continuous"),
    ]:
        d = frame(tick, x, rid=rid)
        tracks.update(d)
        decision = guard.update(d)
        assert decision["status"] == expected
        assert decision["block_new_contact"] == (tick in (20, 30, 40))
        assert guard.update(d) == decision
    with pytest.raises(ValueError):
        guard.update(frame(10, 0))


def test_prior_target_present_only_as_observation_blocks_new_match():
    g = TargetGuard()
    g.update(frame(0, 0))
    for tick in (10, 20):
        d = frame(tick, 20, track_id=3)
        d["observed_parts"] = frame(tick, 0)["regions"]
        answer = g.update(d)
        assert answer["status"] == "different_visible_object"
        assert answer["expected_visible"] and answer["block_new_contact"]


def test_missing_or_ambiguous_cannot_transfer_then_nearby_track_requires_confirmation():
    g = TargetGuard()
    assert g.update(frame(0, 0, track_id=None, status="ambiguous"))["block_new_contact"]
    g.update(frame(1, 1))
    missing = frame(2, 1)
    missing["regions"] = []
    assert g.update(missing)["status"] == "reacquire_target"
    assert g.update(frame(3, 16, track_id=9, status="new"))["block_new_contact"]
    assert g.update(frame(4, 16, track_id=9, status="new"))["block_new_contact"]
    assert g.update(frame(5, 16, track_id=9))["status"] == "reconfirmed"


def test_subject_change_requires_clear_hand_and_fresh_track():
    g = TargetGuard()
    g.update(frame(0, 0))
    for tick in (5, 10, 15):
        d = frame(tick, 120, track_id=9, phrase="handle")
        if tick == 10:
            d["load_evidence"] = dict(status="conflict")
        assert g.update(d)["block_new_contact"] == (tick < 15)


def test_reached_release_can_end_old_binding():
    g = TargetGuard()
    g.update(frame(0, 0))
    d = frame(10, 300, track_id=11)
    d["execution"] = dict(skill="release", status="blocked")
    assert g.update(d)["block_new_contact"]
    d = frame(20, 300, track_id=11)
    d["execution"] = dict(skill="release", status="reached")
    assert g.update(d)["status"] == "first_association"


def test_guards_cannot_promote_identity_or_release_a_possible_load():
    d = frame(10, 2)
    d["target_continuity"] = dict(tick=0, block_new_contact=False)
    assert contact_veto(d) == "reacquire_target"
    d.pop("target_continuity")
    d["load_evidence"] = dict(status="conflict")
    assert compact.hold_state(d) == "uncertain"
    assert all(action_veto(d, k) for k in ("open", "close", "press", "grasp", "release"))
    assert not any(action_veto(d, k) for k in ("move", "turn", "wait"))
    d["load_evidence"] = dict(status="supported")
    assert compact.hold_state(d) == "supported"
    assert action_veto(d, "open")
    assert not action_veto(d, "release")
    assert action_veto(d, "grasp")
    d["load_evidence"] = dict(status="empty")
    assert not action_veto(d, "grasp")
    assert not d.get("identity")
