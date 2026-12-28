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


def test_free_mentions_require_visible_text():
    text = frame()["data"]["instruction"]
    assert g.queries(text, '{"subject":"the amber cog","destination":"shelf"}') == {
        "subject": "amber cog",
        "destination": "shelf",
    }
    assert g.queries(text, '{"subject":"other","destination":"shelf"}')["subject"] == ""
    with pytest.raises(ValueError):
        g.queries(text, '{"subject":"cog","destination":"shelf","pose":1}')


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
