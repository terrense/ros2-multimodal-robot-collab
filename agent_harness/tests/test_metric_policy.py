"""Continuous parameter proposals, stale frames and load-aware timeouts."""

import json

import numpy as np
import pytest

from agent_harness.manipulation import grounding, reason, rig
from agent_harness.manipulation import metric_policy as mp
from agent_harness.manipulation.arm import Arm, _Stop
from agent_harness.manipulation.model_transport import LocalModel
from agent_harness.manipulation.vision import project


def scene():
    rig.configure("floor")
    u, v = project((0, 0, 0.05), 999)
    region = dict(
        id=7,
        u=u,
        v=v,
        kind="compact",
        grasp_mode="center",
        xyz_mm=rig.locate_mm(u, v, 50),
        width_mm=56,
        width_px=48,
        height_px=50,
        z_hint_mm=50,
        grasp_hypotheses=[dict(u=u, v=v, height=50, yaw=0)],
    )
    data = dict(
        instruction="pick a visible object",
        xyz_mm=[0, 0, 185],
        opening_mm=79,
        remaining=300,
        hand_pixels=0,
        carried=False,
        regions=[region],
        matches=dict(
            subject=dict(
                status="candidate",
                best_id=7,
                margin_milli=10,
                ranking=[dict(id=7, score_milli=250)],
            )
        ),
    )
    return reason.public([], dict(seq=0, data=data), True)


def answer(**options):
    return json.dumps(dict(dict(tool="pick_7", dx=11, dy=-7, dz=3, dyaw=17), **options))


def blocked_request():
    req = scene()
    data = req["view"]["data"]
    data["xyz_mm"] = [0, -140, 185]
    data["execution"] = dict(
        skill="grasp", stage="transit", status="blocked", target_mm=[0, 0, 185],
        grip_changed=False,
    )
    args = data["regions"][0]["grasp_hypotheses"][0]
    data["regions"][0]["grasp_hypotheses"].append(dict(args, yaw=25))
    req["history"] = [dict(before=dict(xyz_mm=[1, -141, 185]),
                           action=dict(skill="grasp", args=args))]
    return req


@pytest.mark.parametrize("overlap", [False, True])
def test_stalled_transit_needs_new_approach_not_another_grasp_angle(overlap):
    req = blocked_request()
    req["view"]["data"].update(carried=overlap, opening_mm=89, hand_pixels=300)
    if overlap:
        req["view"]["data"]["identity"] = {"status": "uncertain"}
    rejected = {}
    options = grounding.actions(req, rejected=rejected)
    assert rejected["grasp_7"] == rejected["angle1_7"] == "stationary_transit"
    assert any(a["skill"] == "move" for a in options.values())
    anchors, _ = mp._anchors(req)
    assert "pick_7" not in anchors
    assert mp.context(req, anchors)["stalled_hover_xy_mm"] == [0, 0]
    _, move = mp.compile_tool(req, anchors, answer(tool="translate", dx=30, dy=0, dz=0, dyaw=0))
    assert move["skill"] == "move"


def test_midgap_remains_guarded_separately_from_a_stalled_open_approach():
    req = blocked_request()
    req["view"]["data"].update(carried=True, opening_mm=38, hand_pixels=300)
    rejected = {}
    grounding.actions(req, rejected=rejected)
    assert rejected["grasp_7"] == "possible_load"


def test_metric_offset_cannot_reenter_recent_stalled_hover():
    req = blocked_request()
    data = req["view"]["data"]
    data["execution"]["target_mm"] = [18, 0, 185]
    anchors, _ = mp._anchors(req)
    with pytest.raises(ValueError, match="same stalled approach"):
        mp.compile_tool(req, anchors, answer(dx=18, dy=0, dz=0))
    assert mp.compile_tool(req, anchors, answer(dx=-16, dy=0, dz=0))[1]["skill"] == "grasp"


@pytest.mark.parametrize("change", ["progress", "tracking", "fresh", "descend"])
def test_stall_does_not_blacklist_contacts_after_a_different_observation(change):
    req = blocked_request()
    d = req["view"]["data"]
    if change == "progress":
        req["history"][0]["before"]["xyz_mm"][1] -= 30
    elif change == "tracking":
        d["execution"]["track_start_tick"] = 0
    elif change == "fresh":
        d.pop("execution")
    else:
        d["execution"]["stage"] = "descend"
    assert "grasp_7" in grounding.actions(req)


def test_non_menu_contact_can_win_without_exposing_the_menu(monkeypatch):
    req = scene()
    model = LocalModel(lambda *a, **kw: None, interface="metric")

    def call(stage, system, payload, schema):
        if stage == "proposal":
            return answer()
        assert stage == "selection"
        for label, item in payload["choices"].items():
            assert "anchor" not in item and "source" not in item
            if item.get("yaw") == 17:
                return json.dumps(dict(choice=label))
        pytest.fail("missing metric alternative")

    monkeypatch.setattr(model, "call", call)
    act, options = reason.deliberate(req, [], req["view"], model.transact)
    assert act not in grounding.actions(req).values()
    assert act["args"]["height"] == 53 and 2 <= len(options) <= 3
    assert model.contact_region(0, act) == 7 and model.contact_region(1, act) is None


@pytest.mark.parametrize("depth", [True, False])
def test_contact_without_lift_survives_comparison(monkeypatch, depth):
    req = scene()
    d = req["view"]["data"]
    d.update(instruction="pull the attached part", depth_available=depth)
    if depth:
        region = d["regions"][0]
        region["depth_contact"] = region["grasp_hypotheses"][0]
    model = LocalModel(lambda *a, **kw: None, interface="metric")

    def call(stage, system, payload, schema):
        if stage == "proposal":
            assert payload["anchors"]["pick_7"]["auto_lift"]
            assert not payload["anchors"]["pinch_7"]["auto_lift"]
            offsets = dict(dx=0, dy=0, dz=0, dyaw=0) if depth else {}
            return answer(tool="pinch_7", **offsets)
        assert stage == "selection"
        for label, item in payload["choices"].items():
            if item.get("auto_lift") is False:
                assert item["depth_measured"] == depth
                return json.dumps(dict(choice=label))
        pytest.fail("missing in-place contact")

    monkeypatch.setattr(model, "call", call)
    act, _ = reason.deliberate(req, [], req["view"], model.transact)
    assert act["args"]["lift"] == 0 and act["args"]["height"] == (50 if depth else 53)
    assert model.contact_region(0, act) == 7
    assert "lift" not in d["regions"][0]["grasp_hypotheses"][0]


def test_in_place_next_turn_filters_automatic_lift_and_bounds_motion():
    req = scene()
    d = req["view"]["data"]
    d.update(opening_mm=30, wrist_yaw=0, carried=True,
             execution=dict(skill="grasp", stage="close", status="reached", contact_only=True))
    anchors, ordered = mp._anchors(req)
    assert {"open", "turn", "translate"} <= set(anchors)
    assert all(a["skill"] in {"move", "open", "wait"} for _, a in ordered)
    assert mp.context(req, anchors)["execution"]["contact_only"]
    assert not any(name.startswith(("place_", "pinch_", "pick_")) for name in anchors)
    move = dict(tool="translate", dx=60, dy=0, dz=0, dyaw=0)
    assert mp.compile_tool(req, anchors, answer(**move))[1]["args"]["x"] == 60
    with pytest.raises(ValueError, match="60 mm"):
        mp.compile_tool(req, anchors, answer(**dict(move, dy=1)))


def test_independent_intent_keeps_a_contact_alternative_without_overriding_selection(monkeypatch):
    req = scene()
    d = req["view"]["data"]
    model = LocalModel(lambda *a, **kw: None, interface="metric")

    def call(stage, system, payload, schema):
        if stage == "language":
            assert "operation" in schema["required"]
            return json.dumps(dict(subject="handle", destination="", operation="pull"))
        if stage == "proposal":
            return answer(tool="pick_7", dx=0, dy=0, dz=0, dyaw=0)
        assert stage == "selection"
        choices = payload["choices"]
        assert choices["A"]["auto_lift"] is False
        return json.dumps(dict(choice=next(k for k, v in choices.items() if v.get("auto_lift"))))

    monkeypatch.setattr(model, "call", call)
    d["language"] = model.phrases("pull the handle")
    act, options = reason.deliberate(req, [], req["view"], model.transact)
    assert act["skill"] == "grasp" and "lift" not in act["args"]
    assert any(a["args"] == dict(act["args"], lift=0) for a in options)


def test_contact_intent_cannot_inject_tools(monkeypatch):
    model = LocalModel(lambda *a, **kw: None, interface="metric")
    malformed = json.dumps(dict(subject="part", destination="", operation="force_open"))
    monkeypatch.setattr(model, "call", lambda *a: malformed)
    with pytest.raises(ValueError, match="intent"):
        model.phrases("move the part")


def descent_history():
    from copy import deepcopy
    req = scene()
    frames = [dict(deepcopy(req["view"]), seq=i) for i in range(4)]
    pose = frames[0]["data"]["regions"][0]["grasp_hypotheses"][0]
    rows = []
    for i, yaw in enumerate((0, 60, 24)):
        end = [2 + i, 0, 92 + i] if i != 1 else [-35, -50, 216]
        data = frames[i+1]["data"]
        data.update(xyz_mm=end, execution=dict(
            skill="grasp", stage="descend" if i != 1 else "transit", status="blocked",
            target_mm=[0, 0, 50], actual_mm=end, opening_mm=79,
            orientation_error_mrad=25, grip_changed=False,
        ))
        action = dict(skill="grasp", args=dict(pose, yaw=yaw))
        rows.append(dict(frame=frames[i], action=action, options=[action]))
    return rows, frames[-1]


def test_aligned_stops_survive_interleaved_attempt_but_leave_new_approach():
    from agent_harness.manipulation import feedback

    rows, frame = descent_history()
    req = reason.public(rows, frame, True)
    region = frame["data"]["regions"][0]
    pose = region["grasp_hypotheses"][0]
    region["grasp_hypotheses"].append(dict(pose, yaw=80))
    assert len(req["memory"]["vertical_stops"]) == 2
    rejected = {}
    choices = grounding.actions(req, rejected=rejected)
    assert rejected["grasp_7"] == "repeated_descent" and "angle1_7" in choices
    assert feedback.repeats_descent(req, dict(skill="grasp", args=dict(pose, lift=0, yaw=179)))
    assert not feedback.repeats_descent(req, dict(skill="grasp", args=dict(pose, height=90)))
    anchors, _ = mp._anchors(req)
    assert mp.context(req, anchors)["vertical_stops"]
    with pytest.raises(ValueError, match="vertical stop"):
        mp.compile_tool(req, anchors, answer(tool="pinch_7", dx=9, dy=0, dz=0, dyaw=-80))


@pytest.mark.parametrize("change", [
    dict(track_start_tick=0), dict(grip_changed=True), dict(orientation_error_mrad=200),
    dict(status="reached"), dict(target_mm=[0, 0, 89]), dict(target_mm=[-80, 0, 50]),
    dict(opening_mm=30), dict(actual_mm=[3, 0, 73]), dict(orientation_error_mrad=None),
])
def test_one_stop_or_uncertain_alignment_does_not_hide_contact(change):
    from agent_harness.manipulation import feedback

    rows, frame = descent_history()
    assert not feedback.repeated_descents(rows[-1:], frame)
    frame["data"]["execution"].update(change)
    assert not feedback.repeated_descents(rows, frame)


@pytest.mark.parametrize(
    "change",
    [
        dict(dx=True),
        dict(tool="invalid"),
        dict(dx=29),
        dict(dyaw=91),
        dict(dz=-13),
        dict(dx=101),
        dict(unknown=1),
    ],
)
def test_bad_or_outside_offsets(change):
    req = scene()
    with pytest.raises(ValueError):
        mp.compile_tool(req, mp._anchors(req)[0], answer(**change))


@pytest.mark.parametrize(
    "guard", ["finger_obstacle", "label_conflict", "depth_available", "carried"]
)
def test_metric_contact_cannot_override_a_guard(guard):
    req = scene()
    d = req["view"]["data"]
    anchors = mp._anchors(req)[0]
    (d if guard in {"carried", "depth_available"} else d["regions"][0])[guard] = True
    with pytest.raises(ValueError):
        mp.compile_tool(req, anchors, answer())


def test_partial_opening_at_start_is_not_permission_to_place():
    req = scene()
    req["require_pick_evidence"] = True
    data = req["view"]["data"]
    data["opening_mm"] = 41
    rejected = {}
    allowed = grounding.actions(req, rejected=rejected)
    assert rejected["release_7"] == "no_pick_or_visual_load"
    assert "grasp_7" in allowed
    assert "place_7" not in mp._anchors(req)[0]
    data.update(carried=True, hand_pixels=360, identity={"status": "supported"})
    req["history"].append({"action": allowed["grasp_7"], "before": {"carried": False}})
    assert "place_7" in mp._anchors(req)[0]


def test_free_translation_and_replay_protection():
    req = scene()
    anchors = mp._anchors(req)[0]
    _, delta = mp.compile_tool(req, anchors, answer(tool="translate", dyaw=0))
    assert delta["args"] == dict(x=11, y=-7, z=3)
    plan = mp.Plan(req["view"], [delta], [None], "metric")
    with pytest.raises(ValueError, match="stale"):
        mp.select(None, dict(req, view=dict(req["view"]), proposed=[delta]), plan)
    with pytest.raises(ValueError, match="substituted"):
        mp.select(None, dict(req, proposed=[]), plan)


@pytest.mark.parametrize("loss,budget", [(0, 100), (4, 100), (0, 36)])
def test_transit_needs_sustained_progress_reserve_and_load(loss, budget):
    arm = Arm()
    arm._report = dict(skill="release", steps=0, stage_steps={}, grip_changed=False)
    arm._budget = budget

    def sample(n):
        return dict(
            opening=(32 - loss * min(n, 20) / 20) / 1000,
            quat=[1, 0, 0, 0],
            pos=np.array([max(0, 132 - n * 4) / 1000, 0, 0.2]),
        )

    seq = arm.target(sample(0), [0, 0, 0.2], limit=20, stage="transit", reserve=10, grip=1)
    next(seq)
    if loss or budget < 40:
        with pytest.raises(_Stop, match="timeout"):
            for i in range(1, 21):
                seq.send(sample(i))
    else:
        with pytest.raises(StopIteration):
            for i in range(1, 37):
                seq.send(sample(i))
        assert 17 <= arm.receipt()["transit_eta_steps"] <= 20
        assert arm.receipt()["steps"] <= 40
