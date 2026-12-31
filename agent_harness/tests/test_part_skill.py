"""Integration contracts for the raised-part skill. Synthetic observations only."""

import json
from copy import deepcopy

import numpy as np
import pytest

from agent_harness.manipulation import (
    action_review,
    compact,
    geometry3d,
    grounding,
    metric_policy,
    part_skill,
    reason,
    rig,
    scene_geometry,
    structured_tools,
)
from agent_harness.manipulation.arm import Arm
from agent_harness.manipulation.session import Session
from agent_harness.manipulation.tracking import MovingContactTrack
from agent_harness.tests.test_raised_contacts import sensor
from agent_harness.tests.test_structured_tools import RecordedText


@pytest.fixture(autouse=True)
def calibration():
    old = rig._active.get()
    rig.configure_public(
        origin=(0, 0, 0),
        camera=(0, 0, 0.8),
        wxyz=(1, 0, 0, 0),
        span=0.8,
        wrist_offset=(0, 0, 0),
        wrist_wxyz=(1, 0, 0, 0),
    )
    yield
    rig._active.set(old)


def sample(**kwargs):
    return dict(
        sensor(**kwargs),
        opening=0.08,
        quat=[1, 0, 0, 0],
        images=(np.zeros((256, 256, 3), np.uint8),) * 2,
    )


def fixture(s=None):
    s = sample() if s is None else s
    d = dict(
        control_tick=0,
        regions=[],
        depth_available=True,
        remaining=400,
        xyz_mm=[0, 0, 240],
        opening_mm=80,
        hand_pixels=0,
        carried=False,
        instruction="pull the protrusion",
        language=dict(subject="protrusion", intent="pull"),
        matches={"subject": {"status": "candidate", "best_id": 1}},
    )
    part_skill.scan(s, d)
    geometry3d.augment(s, d["regions"])
    return reason.public([], dict(seq=0, data=d), True)


def test_measured_protrusion_is_only_a_pinch_and_not_a_release_or_rgb_grasp():
    req = fixture()
    d = req["view"]["data"]
    (r,) = d["regions"]
    assert not r["grasp_hypotheses"]
    assert all(a["skill"] != "grasp" for a in compact.catalog(d).values())
    actions = grounding.actions(req)
    assert "part_1" in actions and "release_1" not in actions
    anchors, _ = metric_policy._anchors(req)
    assert "pick_1" not in anchors and "pinch_1" in anchors
    act = actions["part_1"]
    assert part_skill.binding(d, act) == r["raised_geometry"]
    assert act["args"]["lift"] == 0
    (report,) = action_review.evidence(d)["parts"]
    assert report["top_z_mm"] == 105 and report["closing_xyz_mm"][2] == 95
    assert report["support_z_mm"] == 55 and report["rise_mm"] == 50
    assert json.loads(json.dumps(d, allow_nan=False)) == d
    assert structured_tools.inspect(d, 1)["surface"]["support"]["z0_mm"] == 55
    altered = deepcopy(act)
    del altered["args"]["lift"]
    with pytest.raises(ValueError, match="unbound"):
        part_skill.binding(d, altered)


@pytest.mark.parametrize(
    "change",
    [
        "stale",
        "unknown",
        "destination",
        "closure",
        "held",
        "label",
        "blind",
        "pose",
        "press",
    ],
)
def test_bad_association_cannot_offer_contact(change):
    req = fixture()
    d = req["view"]["data"]
    (r,) = d["regions"]
    if change == "stale":
        d["control_tick"] += 1
    elif change == "unknown":
        d["matches"] = {}
    elif change == "destination":
        d["matches"]["destination"] = d["matches"]["subject"]
    elif change == "closure":
        d["opening_mm"] = 50
    elif change == "held":
        d["carried"] = True
    elif change == "label":
        r["label_conflict"] = True
    elif change == "blind":
        r["measurement"]["corridors_observed"] = False
    elif change == "pose":
        r["raised_geometry"]["xyz_mm"][0] += 10
    elif change == "press":
        d["language"]["intent"] = "press"
    assert part_skill.refusal(d, r)
    assert not any(a["skill"] == "grasp" for a in grounding.actions(req).values())


def test_session_binds_a_visible_part_without_rgb_boxes(tmp_path, monkeypatch):
    class Matcher:
        def rank(self, sensors, regions, phrase):
            return dict(
                status="candidate", best_id=1, margin_milli=8, ranking=[dict(id=1, score_milli=252)]
            )

    def choose(body):
        return {"choice": next(k for k, v in body["choices"].items() if v.get("constrained_part"))}

    monkeypatch.setattr(
        "agent_harness.manipulation.rgb.observe",
        lambda s: (dict(carried=False, regions=[], hand_pixels=0), []),
    )
    model = RecordedText({"tool": "pinch_1"}, choose).client()
    instance = Session(
        "pull the protrusion", 300, engine=Matcher(), model=model, directory=tmp_path
    )
    instance.observer = grounding.Observer(
        instance.engine, dict(subject="protrusion", destination="", intent="pull")
    )
    try:
        s = sample()
        d = instance._sense(s)
        frame = dict(seq=0, data=d)
        payload = reason.public([], frame, True)
        act, _ = reason.deliberate(payload, [], frame, model.transact)
        assert act["args"]["lift"] == 0 and part_skill.binding(d, act)
        point = model.point_reader.read(frame, 500, 500)
        assert point["surface"]["support"]["height_mm"] == 50 and not point["measured_contact"]
    finally:
        instance.close()


def test_part_track_rechecks_real_geometry_and_never_reuses_a_missing_frame():
    s = sample()
    d = fixture(s)["view"]["data"]
    (r,) = d["regions"]
    a = part_skill.pinch(d, r)
    part = part_skill.binding(d, a)
    track = MovingContactTrack.start(s, a["args"], part=part)
    goal = np.asarray(part["xyz_mm"]) / 1000
    assert not track.confirmed(0, goal)
    track.observe(1, sample())
    assert track.confirmed(1, goal)
    track.observe(2, sample(gap=True))
    assert track.ambiguous and track.lost and not track.confirmed(2, goal)
    track.observe(3, sample())
    assert not track.confirmed(3, goal)
    stale = MovingContactTrack.start(s, a["args"], part=part)
    stale.observe(10, sample())
    assert stale.lost
    assert MovingContactTrack.start(sample(shift=3), a["args"], part=part) is None


@pytest.mark.parametrize("invalid", ["unknown_depth", "unlisted_lift", "obstructed"])
def test_failed_dispatch_recheck_never_falls_back_to_rgb(invalid):
    d = fixture()["view"]["data"]
    (r,) = d["regions"]
    a = part_skill.pinch(d, r)
    part = part_skill.binding(d, a)
    s = sample(obstruct=invalid == "obstructed")
    if invalid == "unknown_depth":
        s.pop("depth_m")
    if invalid == "unlisted_lift":
        del a["args"]["lift"]
    arm = Arm()
    motion = arm.execute(s, a, remaining=300, part=part)
    command = next(motion)
    assert np.all(command == 0)
    with pytest.raises(StopIteration):
        motion.send(s)
    assert arm.receipt()["relief_unconfirmed"] and arm.receipt()["status"] == "blocked"


def test_signed_surface_query_never_moves_the_tcp_floor():
    s = sample(base=-45, rise=45)
    d = fixture(s)["view"]["data"]
    assert not d["regions"]
    planes = part_skill.scan(s, d)
    point = scene_geometry.PointReader(s, 0, 0, planes=planes).read(dict(seq=0, data=d), 500, 500)
    assert point["surface"]["xyz_mm"][2] == 0
    assert point["surface"]["support"]["height_mm"] == 45
    assert not point["surface"]["in_workspace"] and not point["measured_contact"]
    assert rig.LIMITS[2][0] == 15


@pytest.mark.parametrize(
    "offset,angle,expected",
    [
        ([0, 0, 0], 0, "verified"),
        ([0, 0, 5], 0, "pad_misalignment"),
        ([6, 0, 0], 0, "pad_misalignment"),
        ([0, 0, 0], 5, "pad_misalignment"),
        ([0, 0, 0], None, "missing_wrist_observation"),
    ],
)
def test_actual_contact_pose_residuals_control_the_pad_gate(offset, angle, expected):
    s = sample()
    part = fixture(s)["view"]["data"]["regions"][0]["raised_geometry"]
    s["pos"] = (np.array(part["xyz_mm"]) + offset) / 1000
    verdict = part_skill.wrist_check(s, part, angle, closing=True)
    assert verdict["reason"] == expected


def test_wrist_check_needs_both_visible_lanes_again_at_contact():
    s = sample()
    part = fixture(s)["view"]["data"]["regions"][0]["raised_geometry"]
    for damaged in (sample(gap=True), sample(obstruct=True)):
        damaged["pos"] = np.asarray(part["xyz_mm"]) / 1000
        assert part_skill.wrist_check(damaged, part, 0, closing=True)["reason"] != "verified"


def test_conflicted_open_hand_is_not_an_invitation_to_grasp_the_background():
    req = fixture()
    d = req["view"]["data"]
    other = dict(
        id=2,
        u=501,
        v=505,
        width_px=40,
        height_px=30,
        width_mm=44,
        z_hint_mm=45,
        xyz_mm=rig.locate_mm(501, 505, 45),
        grasp_hypotheses=[dict(u=501, v=505, height=45, yaw=0)],
    )
    d["regions"].append(other)
    d["carried"] = True
    assert part_skill.refusal(d, d["regions"][0]) == "verify_load"
    assert all(a["skill"] != "grasp" for a in grounding.actions(req).values())
