"""Synthetic, sensor-only checks. There is no benchmark import or object list."""

import json

import numpy as np
import pytest

from agent_harness.agent.policies import HostedModelPolicy
from agent_harness.manipulation import feedback, grounding, reason, rig, stereo
from agent_harness.manipulation.arm import Arm


def test_local_transport_no_provider_fallback():
    with pytest.raises(ValueError, match="explicit"):
        HostedModelPolicy([], provider="broker")
    seen = []

    def local(prompt, **kwargs):
        seen.append(kwargs["provider"])
        return dict(finish=True, claimed_success=False)

    HostedModelPolicy([], provider="broker", transport=local).decide({})
    assert seen == [None]


def test_cross_rays_and_abstention():
    o = np.array([0.0, 0.0, 0.0])
    x, y, z = np.eye(3)
    assert stereo.intersect(o, x, y, x) is None
    assert stereo.intersect(o, x, y + z, x - y) is None
    assert stereo.intersect(o, x, y, y - x) is None
    hit = stereo.intersect(o, x, y, x - y)
    assert hit is not None and np.allclose(hit[0], x)


def test_cap_positive_and_inconsistent_size():
    rig.configure("floor")
    point = np.array(rig.locate(525, 510, 100))
    eye = point + np.array([0, 0, 0.2])
    at = (*[np.array([525, 510]), 50, point - [0.03, 0, 0.05], eye, np.eye(3)],)
    depth = np.dot(np.array(rig.CAM) - point, np.asarray(rig.ROT)[:, 2])
    r = depth * rig.SPAN * 50 / 768 * (128 / np.tan(np.radians(37.5))) / 0.4
    answer = stereo.match_cap(*at, [(127.5, 127.5, r)])
    assert np.allclose(answer, point - [0, 0, 0.05])
    assert stereo.match_cap(*at, [(127.5, 127.5, 2 * r)]) is None
    assert stereo.match_cap(*at, []) is None


def test_id_reuse_is_not_correspondence():
    def obj(i, x):
        return dict(id=i, xyz_mm=[x, 22, 60], width_mm=42, kind="round")

    now = [obj(1, 180), obj(7, 2)]
    feedback.link([obj(1, 3)], now)
    assert now[0].get("unmatched_number") and now[1]["prior_region"] == 1
    now = [obj(1, 101)]
    feedback.link([obj(1, 100), obj(3, 106)], now)
    assert "prior_region" not in now[0]


def _request():
    rig.configure("floor")
    r = dict(
        id=8,
        kind="round_top",
        width_mm=45,
        z_hint_mm=45,
        u=500,
        v=499,
        xyz_mm=[0, 0, 45],
        grasp_hypotheses=[dict(u=500, v=499, height=45, yaw=a) for a in (0, 35)],
    )
    d = dict(
        opening_mm=79,
        instruction="lift a short cylinder",
        remaining=200,
        xyz_mm=[0, 0, 205],
        hand_pixels=0,
        carried=False,
        regions=[r],
    )
    return reason.public([], dict(seq=0, data=d), True)


def test_budget_and_reobserve():
    req = _request()
    d = req["view"]["data"]
    choice = grounding.actions(req)["grasp_8"]
    bound = feedback.lower_bound(d, choice)
    d["remaining"] = bound - 1
    excluded = {}
    assert "grasp_8" not in grounding.actions(req, rejected=excluded)
    assert excluded["grasp_8"] == "below_controller_minimum"
    d["remaining"] = bound
    assert "grasp_8" in grounding.actions(req)
    offered = json.loads(
        grounding.expand("proposal", req, '{"first":"grasp_8","second":"angle1_8"}')
    )["options"]
    assert len(offered) == 3 and offered[-1]["skill"] == "wait"


def test_previous_site_requires_fresh_readings():
    req = _request()
    d = req["view"]["data"]
    choice = grounding.actions(req)["grasp_8"]
    req["history"] = [dict(before=dict(xyz_mm=[38, 49, 247], opening_mm=78), action=choice)]
    d.update(
        xyz_mm=[15, 35, 43],
        execution=dict(
            skill="grasp",
            stage="close",
            status="close_unconfirmed",
            target_mm=[11, 30, 42],
            error_mm=[-4, -5, -1],
            steps=45,
        ),
    )
    a = feedback.footprint(req)
    assert a and a["skill"] == "grasp"
    assert (
        np.linalg.norm(np.array(rig.locate_mm(a["args"]["u"], a["args"]["v"], 43)) - [15, 35, 43])
        < 2
    )
    report = grounding.prepare("proposal", req)[1]["last_motion"]
    assert report["phase"] == "close" and report["jaw_delta_mm"] == 1
    assert report["residual_mm"] == [-4, -5, -1]
    assert a["args"]["height"] == 43
    d["xyz_mm"][1] += 34
    assert feedback.footprint(req) is None


def test_budget_never_exceeds_controller_preflight():
    rig.configure("floor")
    random = np.random.default_rng(83)
    for skill in ["grasp", "release"]:
        for _ in range(80):
            start = random.uniform([-0.17, -0.19, 0.05], [0.2, 0.2, 0.29])
            args = dict(
                u=int(random.integers(380, 660)),
                v=int(random.integers(450, 610)),
                height=int(random.integers(23, 99)),
            )
            args.update(dict(yaw=0) if skill == "grasp" else dict(clearance=100))
            command = dict(skill=skill, args=args)
            arm = Arm()
            next(
                arm.execute(
                    dict(pos=start, quat=[1, 0, 0, 0], opening=0.04), command, remaining=300
                )
            )
            d = dict(xyz_mm=np.rint(start * 1000).astype(int).tolist())
            assert feedback.lower_bound(d, command) <= arm.receipt()["estimated_steps"]


def test_grasp_acceptance_disk_stays_inside_bounds(monkeypatch):
    lower = feedback.rig.LIMITS[0][0]
    cmd = dict(skill="grasp", args=dict(u=400, v=500, height=30))
    monkeypatch.setattr(feedback.rig, "locate_mm", lambda *_: [lower + 4, 0, 30])
    assert feedback.outside({}, cmd)
    monkeypatch.setattr(feedback.rig, "locate_mm", lambda *_: [lower + 5, 0, 30])
    assert not feedback.outside({}, cmd)


def test_workspace_veto_is_a_guard_not_a_waypoint():
    req = _request()
    d = req["view"]["data"]
    d["xyz_mm"] = [-300, 0, 205]
    assert "move_x-" in grounding.actions(req)
    d["xyz_mm"][0] -= 1
    excluded = {}
    menu = grounding.actions(req, rejected=excluded)
    assert excluded["move_x-"] == "outside_workspace"
    assert "move_x-" not in menu and "move_x+" in menu
    release = dict(skill="release", args=dict(u=500, v=500, height=120, clearance=300))
    assert feedback.outside(d, release)


def test_occlusion_preserves_a_single_alternative_with_no_forced_pick():
    before = _request()["view"]
    d = before["data"]
    d["matches"] = dict(subject=dict(best_id=8, margin_milli=24, status="candidate", ranking=[]))
    act = grounding.actions(_request())["grasp_8"]
    now = _request()["view"]
    now["seq"] = 1
    state = now["data"]
    state.update(
        xyz_mm=[18, 9, 40],
        execution=dict(
            stage="close", status="close_unconfirmed", skill="grasp", target_mm=[16, 9, 40]
        ),
        matches=dict(subject=dict(best_id=8, margin_milli=14, status="candidate", ranking=[])),
    )
    req = reason.public([dict(action=act, options=[act], frame=before)], now, True)
    menu = grounding.actions(req)
    assert grounding.visual_option(req, menu) == "grasp_previous_site"
    two = '{"first":"grasp_8","second":"move_z+"}'
    opts = json.loads(grounding.expand("proposal", req, two))["options"]
    assert opts == [act, menu["move_z+"], menu["grasp_previous_site"]]
    req["proposed"] = opts
    pick = json.loads(grounding.expand("selection", req, '{"first":"move_z+"}'))
    assert pick["selected"] == 1
    state["regions"][0]["prior_region"] = 8
    assert grounding.visual_option(req, menu) == "grasp_8"
    state["regions"][0].pop("prior_region")
    state["matches"]["subject"]["margin_milli"] = 31
    assert grounding.visual_option(req, menu) == "grasp_8"


def test_pixel_match_does_not_prove_workplane_correspondence():
    from agent_harness.manipulation import recovery

    req = _request()
    d = req["view"]["data"]
    a = grounding.actions(req)["grasp_8"]["args"]
    xyz = rig.locate_mm(a["u"], a["v"], a["height"])
    r = d["regions"][0]
    r.update(xyz_mm=xyz, width_px=40, height_px=30)
    assert recovery._region(d, a) == (r, 1)
    assert recovery._fit(d, a, xyz, [])[0] > 0
    # A different depth hypothesis at the same pixel cannot establish
    # either a successful grasp or an impossible one.
    other = dict(r, u=r["u"] + 1)
    r["xyz_mm"] = [xyz[0] + 90, xyz[1], xyz[2]]
    assert recovery._region(d, a) == (None, 1)
    assert recovery._fit(d, a, xyz, [])[0] == 0
    d["regions"].append(other)
    assert recovery._region(d, a) == (None, 2)
    assert recovery._fit(d, a, xyz, [])[0] == 0
