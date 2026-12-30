"""Only current visible contact evidence can extend the model's grammar."""

import json

import pytest

from agent_harness.manipulation import contact_proposal, grounding, reason, rig
from agent_harness.manipulation.model_transport import LocalModel


def request():
    rig.configure("floor")
    region = dict(
        id=7,
        u=404,
        v=525,
        xyz_mm=rig.locate_mm(404, 525, 49),
        width_mm=110,
        width_px=90,
        height_px=90,
        z_hint_mm=49,
        kind="compact",
        grasp_mode="edge",
        grasp_hypotheses=[],
    )
    data = dict(
        instruction="put the cup on the mat",
        xyz_mm=[0, 0, 223],
        remaining=200,
        carried=False,
        hand_pixels=0,
        opening_mm=78,
        regions=[region],
        matches={
            "subject": dict(
                status="candidate",
                best_id=7,
                margin_milli=10,
                ranking=[dict(id=7, score_milli=235)],
            )
        },
    )
    return reason.public([], dict(seq=0, data=data), True)


def ask(**kwargs):
    return json.dumps(dict({"bearing": 45, "radius_percent": 40, "yaw_delta": 0}, **kwargs))


def test_new_contact_competes_even_if_every_grasp_slot_was_empty(monkeypatch):
    monkeypatch.setenv("RUA_CONTACT_REFINEMENT", "1")
    r = request()
    assert all(a["skill"] != "grasp" for a in grounding.actions(r).values())
    calls, log = [], []
    model = LocalModel(lambda event, **kw: log.append((event, kw)))

    def call(stage, system, context, schema):
        calls.append(stage)
        if stage == "proposal":
            return '{"first":"move_x+","second":"wait"}'
        if stage == "contact":
            return ask()
        assert context["actions"] == ["move_x+", "wait", "contact_refined"]
        return '{"first":"contact_refined"}'

    monkeypatch.setattr(model, "call", call)
    action, options = reason.deliberate(r, [], r["view"], model.transact)
    assert calls == ["proposal", "contact", "selection"]
    assert action == options[2] and action["skill"] == "grasp"
    assert action["args"]["yaw"] == -45
    assert model.contact_region(0, action) == 7
    assert model.contact_region(1, action) is None
    assert ("contact_proposal", {"accepted": True, "region": 7}) in log


@pytest.mark.parametrize(
    "bad",
    [
        dict(bearing=181),
        dict(radius_percent=True),
        dict(yaw_delta=16),
        dict(world_pose=0),
        dict(radius_percent=30),
    ],
)
def test_reject_untrusted_physical_parameters(bad):
    with pytest.raises(ValueError):
        contact_proposal.resolve(request(), ask(**bad), {})


def test_no_bypass_for_ambiguous_destination_obstacle_depth_or_load():
    for change in ("roles", "blocked", "depth", "carried", "small_gap", "uncertain"):
        r = request()
        data = r["view"]["data"]
        if change == "roles":
            data["matches"]["destination"] = dict(status="candidate", best_id=7)
        elif change == "blocked":
            data["regions"][0]["finger_obstacle"] = True
        elif change == "depth":
            data["depth_available"] = True
        elif change == "carried":
            data["carried"] = True
        elif change == "small_gap":
            data["opening_mm"] = 13
        else:
            data["matches"]["subject"]["status"] = "uncertain"
        assert contact_proposal.opportunity(r) is None
        with pytest.raises(ValueError):
            contact_proposal.resolve(r, ask(), {})


def test_invalid_refinement_keeps_original_options(monkeypatch):
    model = LocalModel(lambda *a, **kw: None)
    monkeypatch.setattr(model, "call", lambda *a: ask(radius_percent=500))
    r = request()
    options = grounding.expand("proposal", r, '{"first":"move_x+","second":"wait"}')
    assert model._refine(r, options) == options
    assert model._contact is None


def test_retry_matches_empty_grasp_and_never_reopens_an_ambiguous_load():
    r = request()
    data = r["view"]["data"]
    data["opening_mm"] = 3
    assert contact_proposal.opportunity(r) is None
    last = dict(skill="grasp", stage="close", status="empty_closure", opening_mm=3)
    data["execution"] = last
    assert contact_proposal.opportunity(r) is data["regions"][0]
    last["opening_mm"] = 4
    assert contact_proposal.opportunity(r) is None
    last["opening_mm"] = 3
    data["identity"] = {"status": "supported"}
    assert contact_proposal.opportunity(r) is None


def test_corrected_endpoint_and_new_physical_pick_compared_in_same_plane():
    r = request()
    data = r["view"]["data"]
    region = data["regions"][0]
    region.update(grasp_mode="center", kind="round_top", width_mm=83)
    assert contact_proposal.describe(r, region)[2]["properties"]["radius_percent"]["minimum"] == 34
    pick = contact_proposal.resolve(r, ask(), {})["args"]
    site = rig.locate_mm(pick["u"], pick["v"], pick["height"])
    data["execution"] = dict(skill="grasp", stage="descend", status="blocked", target_mm=site)
    r["history"] = [dict(action=dict(skill="grasp", args=dict(pick, u=pick["u"] - 30)))]
    with pytest.raises(ValueError, match="same site"):
        contact_proposal.resolve(r, ask(), {})
    data["regions"].append(dict(region, id=8))
    with pytest.raises(ValueError, match="unique image"):
        contact_proposal.resolve(r, ask(), {})


def test_rejected_geometry_can_be_revised_once(monkeypatch):
    r = request()
    log, contexts = [], []
    model = LocalModel(lambda event, **kw: log.append(event))
    region = r["view"]["data"]["regions"][0]
    region["grasp_hypotheses"] = [contact_proposal.resolve(r, ask(), {})["args"]]
    r["view"]["data"]["execution"] = dict(skill="grasp", stage="descend", status="blocked")

    def call(stage, system, context, schema):
        contexts.append(context)
        return ask() if len(contexts) == 1 else ask(bearing=-45)

    monkeypatch.setattr(model, "call", call)
    options = grounding.expand("proposal", r, '{"first":"move_x+","second":"wait"}')
    answer = json.loads(model._refine(r, options))
    assert len(contexts) == 2 and contexts[1]["reason"] == "duplicate pinch"
    assert log == ["contact_retry", "contact_proposal"]
    assert answer["options"][-1]["args"]["yaw"] == 45
