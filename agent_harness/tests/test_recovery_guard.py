"""Only public readings and synthetic images."""

import json
import unittest

from agent_harness.manipulation import compact, reason, recovery, rig


def frame(seq):
    return dict(
        seq=seq,
        data=dict(
            instruction="inspect shape",
            xyz_mm=[-66, 0, 225],
            opening_mm=35,
            carried=True,
            hand_pixels=405,
            remaining=240,
            regions=[
                dict(
                    id=1,
                    u=500,
                    v=500,
                    width_mm=51,
                    z_hint_mm=50,
                    xyz_mm=[-66, 0, 50],
                    kind="compact",
                )
            ],
        ),
    )


class Guards(unittest.TestCase):
    def setUp(self):
        rig.configure("floor")

    def test_transport_failure_cannot_be_a_positive(self):
        a = compact.catalog(frame(0)["data"])["grasp_1"]
        before = frame(0)
        before["data"].update(opening_mm=78, carried=False)
        mid = frame(1)
        mid["data"].update(opening_mm=72, carried=False)
        after = frame(2)
        after["data"].update(
            execution=dict(status="blocked"), stroke=dict(low_xyz_mm=[-66, 0, 50], lift_mm=175)
        )
        trace = [dict(frame=x, action=a, options=[a]) for x in (before, mid)]
        self.assertEqual(recovery.export_bank(trace, after), [])
        state = recovery.prepare(trace, after)
        self.assertEqual(state["evidence"][-1]["suspect"], "blocked")
        self.assertFalse(state["evidence"][-1]["hold_supported"])

    def test_counterfactual_exposes_signed_delta(self):
        act = dict(skill="move", args=dict(x=-12, y=51, z=19))
        trial = reason.review([], frame(0), [act])["branches"][0]
        self.assertEqual(trial["delta_mm"], [-12, 51, 19])
        self.assertEqual(trial["target_mm"], [-78, 51, 244])

    def test_small_model_no_invented_actions(self):
        req = reason.public([], frame(0), True)
        a = compact.expand("proposal", req, '{"first":"move_x+","second":"release_1"}')
        req["proposed"] = json.loads(a)["options"]
        b = compact.expand("selection", req, '{"first":"release_1"}')
        self.assertEqual(reason.choose(b, req["proposed"]), 1)
        for invalid in ('{"first":"grasp_2"}', '{"first":"close"}', '{"first":"close","score":1}'):
            with self.assertRaises(ValueError):
                compact.expand("selection", req, invalid)
        with self.assertRaises(ValueError):
            compact.expand("proposal", req, '{"first":"open","second":"open"}')

    def test_negative_estimate_never_forces_final_choice(self):
        req = reason.public([], frame(0), True)
        choices = compact.available(req)
        self.assertNotIn("grasp_1", choices)
        self.assertIn("grasp_1", compact.available(reason.public([], frame(0), False)))
        req["proposed"] = [choices["move_x+"], choices["release_1"]]
        req["comparison"] = reason.review([], frame(0), req["proposed"])
        req["comparison"]["branches"][0]["score"] = -4
        _, ctx, schema = compact.compact("selection", req)
        self.assertEqual(ctx["eligible"], ["move_x+", "release_1"])
        self.assertEqual(schema["properties"]["first"]["enum"], ctx["eligible"])

    def test_local_retry_cannot_learn_a_different_grasp(self):
        prior = frame(0)
        prior["data"].update(opening_mm=77, carried=False)
        ar = compact.catalog(prior["data"])["grasp_1"]
        stray = dict(skill="grasp", args=dict(ar["args"], u=790))
        missed = frame(1)
        missed["data"].update(opening_mm=77, carried=False, xyz_mm=[-120, 80, 240])
        prefix = [
            dict(frame=prior, action=stray, options=[stray]),
            dict(frame=missed, action=ar, options=[ar]),
        ]
        self.assertFalse(recovery.export_bank(prefix, frame(2)))
        prefix[0].update(action=ar, options=[ar])
        self.assertTrue(recovery.export_bank(prefix, frame(2)))
        missed["data"]["execution"] = dict(status="insufficient_budget", stage="guard")
        report = recovery.prepare(prefix[:1], missed)
        self.assertFalse(report["suspect"])
        self.assertFalse(report["failures"])
        self.assertFalse(report["recalled"])
        self.assertFalse(recovery.export_bank(prefix, frame(2)))

    def test_uncertain_load_is_not_a_recovery(self):
        prev = frame(0)
        prev["data"].update(carried=False, hand_pixels=0, opening_mm=77)
        a = compact.catalog(prev["data"])["grasp_1"]
        f = frame(1)
        f["data"].update(
            carried=False,
            hand_pixels=200,
            opening_mm=42,
            execution=dict(status="reached", stage="lift", skill="grasp", opening_mm=42),
            stroke=dict(low_xyz_mm=[-66, 0, 50], lift_mm=175),
        )
        req = reason.public([dict(frame=prev, action=a, options=[a])], f, True)
        self.assertEqual(compact.hold_state(f["data"]), "uncertain")
        self.assertNotIn("grasp_1", compact.available(req))
        self.assertIn("open", compact.available(req))
        self.assertFalse(req["memory"]["evidence"][0]["hold_supported"])
        f["data"]["execution"]["status"] = "blocked"
        self.assertEqual(compact.hold_state(f["data"]), "unconfirmed")

    def test_cooldown_and_distinct_proposals(self):
        req = reason.public([], frame(0), True)
        req["memory"]["failures"] = [
            dict(action=compact.available(req)["move_y-"], suspect="blocked")
        ]
        _, ctx, schema = compact.compact("proposal", req)
        self.assertNotIn("move_y-", ctx["available"])
        self.assertGreater(len(ctx["available"]), 2)
        for branch in schema["oneOf"]:
            fields = branch["properties"]
            self.assertNotIn(fields["first"]["enum"][0], fields["second"]["enum"])

    def test_dark_plane_proposals(self):
        import numpy as np

        from agent_harness.manipulation import rgb

        img = np.full((256, 256, 3), [68, 46, 33], np.uint8)
        img[115:156, 98:120] = [226, 55, 19]
        obs = dict(pos=np.array([0, 0, 0.2]), quat=[1, 0, 0, 0], opening=0.08, images=[img, img])
        info, _ = rgb.observe(obs)
        self.assertTrue(any(abs(r["u"] - 425) < 30 for r in info["regions"]))

    def test_wide_contour_has_no_center_grasp(self):
        d = frame(0)["data"]
        d["regions"][0].update(
            center_span_exceeds_jaw=True,
            edge_hypotheses=[dict(u=455, v=500, height=34, yaw=0)],
            surface=dict(u=495, v=470, height=90, clearance=110),
        )
        actions = compact.catalog(d)
        self.assertNotIn("grasp_1", actions)
        self.assertEqual(actions["release_1"]["args"]["u"], 495)
        self.assertEqual(actions["edge1_1"]["args"]["u"], 455)
