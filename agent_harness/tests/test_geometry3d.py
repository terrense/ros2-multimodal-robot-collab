"""Offline fixtures. Planar texture and pose are analytic, no simulator."""

import json
import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from agent_harness.manipulation import geometry3d as geom
from agent_harness.manipulation import protocol, rig, vision


def scene():
    s = dict(pos=np.array([-0.04, 0, 0.27]), quat=np.array([1.0, 0, 0, 0]), opening=0.076)
    s["images"] = [np.zeros((256, 256, 3), np.uint8) for _ in range(2)]
    return s


def region():
    u, v = vision.project([0, 0, 0.076], 999)
    return dict(
        id=4,
        u=u,
        v=v,
        z_hint_mm=34,
        width_mm=65,
        xyz_mm=rig.locate_mm(u, v, 34),
        width_px=90,
        height_px=46,
        kind="compact",
    )


def plane_views(s, height):
    # Render the same band-limited pattern using two independent pixel grids.
    ee = Rotation.from_quat(s["quat"]).as_matrix()
    world_eye = s["pos"] + ee @ np.array([0.05, 0, -0.097])
    hand_rot = ee @ np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    i, j = np.meshgrid(np.arange(256) + 0.5, np.arange(256) + 0.5)
    pair = []
    for camera, rot, fov in [(np.array(rig.CAM), np.array(rig.ROT), 45), (world_eye, hand_rot, 75)]:
        f = 128 / np.tan(np.radians(fov / 2))
        rays = np.stack([(128 - i) / f, (128 - j) / f, -np.ones_like(i)], axis=-1) @ rot.T
        xyz = camera + rays * ((height - camera[2]) / rays[:, :, 2])[:, :, None]
        x, y = xyz[:, :, 0], xyz[:, :, 1]
        texture = np.stack(
            [np.sin(255 * x + 88 * y), np.cos(184 * y - 44 * x), np.cos(152 * x + 211 * y)], axis=-1
        )
        pair.append((125 + 95 * texture).astype(np.uint8))
    return pair


class TwoViewGeometry(unittest.TestCase):
    def setUp(self):
        previous = rig.PROFILE
        self.addCleanup(rig.configure, previous)
        rig.configure("floor")

    def test_locate_two_different_surface_heights(self):
        # Vary height without varying the monocular prior.
        for z in (0.052, 0.076):
            s, r = scene(), region()
            s["images"] = plane_views(s, z)
            before = dict(r)
            result = geom.augment(s, [r])
            self.assertIs(result[0], r)
            self.assertGreater(r["stereo_matches"], 40)
            self.assertGreater(r["stereo_confidence"], 0)
            self.assertAlmostEqual(r["stereo_top_mm"], 1000 * z, delta=4)
            self.assertEqual(before, {key: r[key] for key in before})
            json.dumps(r, allow_nan=False)

    def test_occluded_view_falls_back(self):
        s, r = scene(), region()
        s["images"] = plane_views(s, 0.076)
        s["images"][1].fill(0)
        geom.augment(s, [r])
        self.assertEqual(
            (r["stereo_top_mm"], r["stereo_matches"], r["stereo_confidence"]), (0, 0, 0)
        )
        self.assertEqual(r["grasp_hypotheses"][0]["height"], r["z_hint_mm"])
        self.assertEqual(r["grasp_xyz_mm"], r["xyz_mm"])

    def test_wrong_view_rejected(self):
        s, r = scene(), region()
        s["images"] = plane_views(s, 0.076)
        s["images"][1] = np.random.default_rng(11).integers(0, 256, (256, 256, 3), np.uint8)
        geom.augment(s, [r])
        self.assertEqual(r["stereo_confidence"], 0)

    def test_wide_objects_use_opposing_edge_pinches(self):
        r = dict(region(), width_mm=108, width_px=100)
        geom.augment(scene(), [r])
        self.assertEqual(r["grasp_mode"], "edge")
        a, b, c = r["grasp_hypotheses"]
        self.assertLess(a["u"], r["u"])
        self.assertLess(r["u"], b["u"])
        self.assertEqual(c["yaw"], 90)
        for p in (a, b, c):
            protocol.interpret(json.dumps(dict(skill="grasp", args=p)))

    def test_slender_object_selects_short_jaw_span(self):
        r = dict(region(), width_px=88, height_px=17, width_mm=64)
        s = scene()
        x, y = np.rint(np.array([r["u"], r["v"]]) * 256 / 999).astype(int)
        cv2.rectangle(s["images"][0], (x - 14, y - 2), (x + 14, y + 2), (255, 255, 255), -1)
        geom.augment(s, [r])
        self.assertEqual(r["grasp_mode"], "slender")
        self.assertGreaterEqual(abs(r["grasp_hypotheses"][0]["yaw"]), 75)

    def test_outside_workspace_no_clipping(self):
        r = dict(region(), u=0, v=0)
        geom.augment(scene(), [r])
        self.assertEqual(r["grasp_hypotheses"], [])
        self.assertEqual(r["grasp_xyz_mm"], [])
