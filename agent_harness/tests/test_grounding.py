"""Policy I/O checks with no world, model, credentials or task fixtures."""

import json

import pytest

from agent_harness.manipulation import grounding as g
from agent_harness.manipulation import reason, recovery, rig


def frame():
    rig.configure("floor")
    choices = [dict(u=404, v=525, height=54, yaw=i) for i in (0, 65)]
    return dict(
        seq=0,
        data=dict(
            instruction="move the amber cog to the shelf",
            xyz_mm=[0, 0, 223],
            remaining=200,
            carried=False,
            hand_pixels=0,
            opening_mm=78,
            regions=[
                dict(
                    id=7,
                    u=404,
                    v=525,
                    xyz_mm=[0, 0, 51],
                    width_mm=42,
                    z_hint_mm=49,
                    kind="compact",
                    grasp_hypotheses=choices,
                )
            ],
        ),
    )


def test_high_start_uses_a_bounded_vertical_choice_before_a_horizontal_pick():
    request = reason.public([], frame(), True)
    data = request["view"]["data"]
    data.update(xyz_mm=[0, 10, 555], execution={"skill": "open", "status": "reached"})
    choices = g.actions(request)
    assert choices["enter_workspace"]["args"] == dict(x=0, y=0, z=-165)
    assert "open" not in choices and "grasp_7" not in choices
    data["opening_mm"] = 28
    assert "enter_workspace" not in g.actions(request)
    data.update(opening_mm=80, xyz_mm=[0, 10, 701])
    assert "enter_workspace" not in g.actions(request)
    data["xyz_mm"] = [0, 10, 385]
    assert "grasp_7" in g.actions(request)
    assert "enter_workspace" not in g.actions(request)


def test_free_mentions_require_visible_text():
    text = frame()["data"]["instruction"]
    assert g.queries(text, '{"subject":"the amber cog","destination":"shelf"}') == {
        "subject": "amber cog",
        "destination": "shelf",
    }
    assert g.queries(text, '{"subject":"other","destination":"shelf"}')["subject"] == ""
    with pytest.raises(ValueError):
        g.queries(text, '{"subject":"cog","destination":"shelf","pose":1}')


def test_coincident_roles_need_support_only_when_depth_is_available():
    request = reason.public([], frame(), True)
    data = request["view"]["data"]
    region = data["regions"][0]
    data["language"] = {"subject": "gear", "destination": "shelf"}
    data["matches"] = {
        role: dict(status="candidate", best_id=region["id"]) for role in data["language"]
    }
    assert "grasp_7" in g.actions(request)
    data["depth_available"] = True
    rejected = {}
    assert "grasp_7" not in g.actions(request, rejected=rejected)
    assert rejected["grasp_7"] == "destination_conflict"
    region["stereo_confidence"] = 45
    assert "grasp_7" in g.actions(request)
    region["stereo_confidence"] = 0
    contact = region["grasp_hypotheses"][0]
    data["regions"].append(dict(region, id=3, depth_contact=contact, grasp_hypotheses=[contact]))
    assert "grasp_7" in g.actions(request)
    assert "angle1_7" not in g.actions(request)
    data["language"]["destination"] = "gear"
    assert "angle1_7" in g.actions(request)


def test_distinct_receiving_region_does_not_become_the_only_pick():
    request = reason.public([], frame(), True)
    data = request["view"]["data"]
    receiver = data["regions"][0]
    subject = dict(receiver, id=3, grasp_hypotheses=[])
    data["regions"].append(subject)
    data["language"] = {"subject": "amber cog", "destination": "shelf"}
    data["matches"] = {
        "subject": dict(status="candidate", best_id=3),
        "destination": dict(status="candidate", best_id=7),
    }
    refused = {}
    menu = g.actions(request, rejected=refused)
    assert len(menu) >= 2 and not any(a["skill"] == "grasp" for a in menu.values())
    assert refused["angle1_7"] == refused["grasp_7"] == "destination_conflict"
    data["opening_mm"] = 31
    assert "release_7" in g.actions(request)
    data["opening_mm"] = 78
    subject["grasp_hypotheses"] = receiver["grasp_hypotheses"][:1]
    assert "grasp_7" in g.actions(request)
    assert "angle1_7" not in g.actions(request)
    data["matches"]["subject"]["status"] = "uncertain"
    assert "angle1_7" in g.actions(request)
    data["depth_available"] = True
    receiver["depth_contact"] = receiver["grasp_hypotheses"][0]
    assert "angle1_7" not in g.actions(request)
    assert "grasp_7" in g.actions(request)
    data["matches"]["subject"] = dict(status="candidate", best_id=7)
    assert "angle1_7" in g.actions(request)


@pytest.mark.parametrize("phase, cause", [("close", "empty_closure"), ("lift", "lift_gap_lost")])
def test_ambiguous_gap_is_resolved_by_execution_phase(phase, cause):
    start, end = frame(), frame()
    act = g.actions(reason.public([], start, True))["grasp_7"]
    end["seq"] = 1
    end["data"].update(
        opening_mm=4,
        execution=dict(skill="grasp", stage=phase, status="empty_closure",
                       transport_gap_lost=phase == "lift", lift_z_gap_mm=[[31, 34], [86, 4]]),
        xyz_mm=[0, 0, 86],
    )
    prefix = [dict(frame=start, action=act, options=[act])]
    memory = recovery.prepare(prefix, end)
    assert memory["failures"][-1]["suspect"] == cause
    assert not memory["accepted"]
    request = reason.public(prefix, end, True)
    assert "grasp_7" not in g.actions(request)
    report = g.feedback.explain(request)
    if phase == "lift":
        assert report["initial_lift_gap_mm"] == 34
        assert report["rise_before_gap_loss_mm"] == 55
    else:
        assert "rise_before_gap_loss_mm" not in report


@pytest.mark.parametrize("gap", [1, 5])
def test_narrow_guarded_move_does_not_certify_a_drop(gap):
    start, end = frame(), frame()
    start["data"].update(opening_mm=8, hand_pixels=350, carried=True)
    act = g.actions(reason.public([], start, True))["move_x+"]
    end["seq"] = 1
    end["data"].update(
        opening_mm=gap, carried=True, hand_pixels=350,
        execution=dict(skill="move", stage="move", status="empty_closure",
                       guarded_move=True, transport_gap_lost=True, opening_mm=gap),
    )
    prefix = [dict(frame=start, action=act, options=[act])]
    request = reason.public(prefix, end, True)
    assert request["memory"]["failures"][-1]["suspect"] == "transport_gap_unverified"
    assert not request["memory"]["accepted"]
    assert g.compact.hold_state(end["data"]) == "uncertain"
    assert g.feedback.explain(request)["retention"] == "uncertain"
    assert set(g.actions(request)) == {"observe", "wait"}
    end["data"]["execution"]["guarded_move"] = False
    assert not g.feedback.narrow_stop(end["data"])


def test_blocked_depth_does_not_redirect_unresolved_pick_to_an_unrelated_outline():
    req = reason.public([], frame(), True)
    d = req["view"]["data"]
    d.update(depth_available=True, language={"subject": "part", "destination": "shelf"},
             matches={"subject": dict(status="uncertain")})
    region = d["regions"][0]
    blocked = dict(region, id=3, finger_obstacle=True,
                   depth_contact=dict(u=500, v=400, height=25, yaw=0), grasp_hypotheses=[])
    d["regions"].append(blocked)
    rejected = {}
    menu = g.actions(req, rejected=rejected)
    assert rejected["grasp_7"] == "unverified_substitute"
    assert "wait" in menu and "move_x+" in menu
    region["depth_contact"] = region["grasp_hypotheses"][0]
    assert "grasp_7" in g.actions(req) and "angle1_7" not in g.actions(req)
    region["stereo_confidence"] = 45
    assert "angle1_7" in g.actions(req)
    region["stereo_confidence"] = 0
    blocked["finger_obstacle"] = False
    assert "angle1_7" in g.actions(req)
    blocked["finger_obstacle"] = True
    d["matches"]["subject"] = dict(status="candidate", best_id=7)
    assert "angle1_7" in g.actions(req)
    d["matches"]["subject"] = dict(status="uncertain")
    d["depth_available"] = False
    assert "angle1_7" in g.actions(req)


def test_two_empty_probes_do_not_require_a_viable_pick_to_break_a_loop():
    req = reason.public([], frame(), True)
    d = req["view"]["data"]
    d.update(depth_available=True, execution=dict(skill="move", status="reached"))
    d["regions"][0]["grasp_hypotheses"] = []
    move = g.actions(req)["move_x+"]
    req["history"] = [
        dict(before=dict(opening_mm=78, xyz_mm=[x, 0, 223]), action=move) for x in (-120, -60)
    ]
    menu = g.actions(req)
    assert "move_x+" not in menu and "move_y+" in menu
    assert menu["wait_for_view"]["args"]["steps"] == 20
    d["remaining"] = 19
    assert "wait_for_view" not in g.actions(req)


def test_initial_silhouette_cannot_trigger_immediate_release():
    first = frame()
    first["data"].update(opening_mm=38, carried=True, hand_pixels=370)
    req = reason.public([], first, True)
    assert {a["skill"] for a in g.actions(req).values()} == {"wait", "move"}
    req["view"]["data"]["execution"] = dict(skill="wait", status="reached")
    assert "release_7" in g.actions(req)


def test_edge_choice_checks_both_fingers_if_an_alternative_exists(monkeypatch):
    req = reason.public([], frame(), True)
    req["view"]["data"]["regions"][0]["grasp_mode"] = "edge"
    monkeypatch.setattr(g.feedback.rig, "locate_mm", lambda *_: [0, 365, 32])
    rejected = {}
    menu = g.actions(req, rejected=rejected)
    assert rejected["rim_7"] == "finger_margin"
    assert "rim_alt1_7" in menu


def test_disjoint_proposals_and_model_final_say():
    request = reason.public([], frame(), True)
    actions = g.actions(request)
    assert actions["angle1_7"]["args"]["yaw"] == 65
    assert "release_7" not in actions
    assert "release_7" in g.actions(reason.public([], frame(), False))
    raw = g.expand("proposal", request, '{"first":"grasp_7","second":"angle1_7"}')
    request["proposed"] = json.loads(raw)["options"]
    request["comparison"] = recovery.compare([], frame(), request["proposed"])
    assert json.loads(g.expand("selection", request, '{"first":"angle1_7"}'))["selected"] == 1
    for stage, reply in [
        ("proposal", '{"first":"grasp_7","second":"grasp_7"}'),
        ("selection", '{"first":"close"}'),
        ("direct", '{"first":"grasp_99"}'),
    ]:
        with pytest.raises(ValueError):
            g.expand(stage, request, reply)


def test_repeated_loaded_translation_requires_a_fresh_choice_on_stable_or_shrinking_gap():
    request = reason.public([], frame(), True)
    data = request["view"]["data"]
    data.update(opening_mm=8, identity={"status": "supported"},
                execution={"skill": "move", "status": "reached"},
                language={"destination": "shelf"})
    move = g.actions(request)["move_x+"]
    request["history"] = [
        dict(before=dict(opening_mm=10, xyz_mm=[-120, 0, 223]), action=move),
        dict(before=dict(opening_mm=9, xyz_mm=[-60, 0, 223]), action=move),
    ]
    rejected = {}
    choices = g.actions(request, rejected=rejected)
    assert rejected["move_x+"] == "shrinking_load_gap"
    assert "release_7" in choices and "wait" in choices
    data["opening_mm"] = 10
    assert "move_x+" in g.actions(request)
    request["history"][-1]["before"]["opening_mm"] = 10
    assert "move_x+" not in g.actions(request, rejected=rejected)
    assert rejected["move_x+"] == "repeated_loaded_move"


@pytest.mark.parametrize("status", ["mismatch", "uncertain"])
def test_unconfirmed_identity_never_enters_positive_memory(status):
    x = frame()
    act = g.actions(reason.public([], x, True))["grasp_7"]
    y = frame()
    y["seq"] = 1
    pos = rig.locate_mm(404, 525, 54)
    y["data"].update(
        identity=dict(status=status),
        carried=True,
        hand_pixels=399,
        xyz_mm=[*pos[:2], 224],
        opening_mm=38,
        stroke=dict(low_xyz_mm=pos, lift_mm=170),
    )
    e = recovery.prepare([dict(frame=x, action=act, options=[act])], y)
    assert e["suspect"] and not e["evidence"][0]["hold_supported"]
    assert not e["accepted"]


def test_comparison_needs_agreement_of_two_independent_signals():
    from agent_harness.manipulation.grounding import pick_contrast

    data = {"matches": {"subject": {"best_id": 2, "status": "candidate"}}}
    names = ["grasp_12", "move_x+", "rim_alt1_2"]
    branches = [
        {"action": {"skill": skill}, "score": score}
        for skill, score in [("grasp", -2), ("move", 0), ("grasp", 0)]
    ]
    assert pick_contrast(data, names, branches) == dict(
        subject_region=2, plausible_picks=["rim_alt1_2"], weak_alternatives=["grasp_12"]
    )
    names[2] = "contact_refined"
    assert pick_contrast(data, names, branches)["plausible_picks"] == ["contact_refined"]
    branches[0]["score"] = -1
    assert pick_contrast(data, names, branches) is None
    branches[0]["score"] = -2
    data["matches"]["subject"]["status"] = "uncertain"
    assert pick_contrast(data, names, branches) is None
    data["matches"]["subject"]["status"] = "candidate"
    data["matches"]["destination"] = {"best_id": 2}
    assert pick_contrast(data, names, branches) is None
