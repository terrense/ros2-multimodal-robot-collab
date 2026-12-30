"""Offline RGB proposal tests using generic silhouettes and public calibration."""

import unittest

import cv2
import numpy as np

from agent_harness.manipulation import compact, geometry3d, rgb, rig


def canvas():
    return np.full((256, 256, 3), 220, dtype=np.uint8)


def scene(image):
    return dict(
        pos=np.array([0.0, 0.0, 0.22]),
        quat=np.array([1.0, 0.0, 0.0, 0.0]),
        images=(image, canvas()),
    )


def calibrate(span):
    _, camera, quat = rig.PROFILES["floor"]
    rig.configure_public(
        origin=(0, 0, 0),
        camera=camera,
        wxyz=quat,
        span=span,
        wrist_offset=(0, 0, 0),
        wrist_wxyz=(1, 0, 0, 0),
    )


class WideFallback(unittest.TestCase):
    def setUp(self):
        self.addCleanup(rig.configure, rig.PROFILE)
        calibrate(0.5)

    def test_wide_silhouettes_are_not_center_grasps(self):
        for color in [(190, 40, 70), (35, 55, 175), (40, 40, 40)]:
            with self.subTest(color=color):
                image = canvas()
                cv2.ellipse(image, (125, 131), (65, 22), 0, 0, 360, color, -1)
                s = scene(image)
                data, _ = rgb.observe(s)
                (region,) = data["regions"]
                self.assertTrue(region["wide_rgb_fallback"])
                self.assertTrue(region["center_span_exceeds_jaw"])
                self.assertGreaterEqual(region["width_mm"], 89)
                self.assertNotIn("edge_hypotheses", region)
                self.assertFalse(any(x["skill"] == "grasp" for x in compact.catalog(data).values()))
                geometry3d.augment(s, data["regions"])
                self.assertEqual(region["grasp_mode"], "edge")

    def test_dark_occluder_joined_to_border(self):
        image = canvas()
        image[105:150, 52:205] = [170, 90, 60]
        image[90:166, :80] = 10
        regions = rgb.observe(scene(image))[0]["regions"]
        self.assertEqual(len(regions), 1)
        self.assertTrue(regions[0]["wide_rgb_fallback"])
        self.assertTrue(regions[0]["center_span_exceeds_jaw"])

    def test_preserve_existing_regions(self):
        image = canvas()
        image[132:165, 83:115] = [180, 20, 30]
        ordinary = rgb.observe(scene(image))[0]["regions"]
        self.assertTrue(ordinary)
        image[54:96, 64:193] = [45, 116, 200]
        self.assertEqual(rgb.observe(scene(image))[0]["regions"], ordinary)

    def test_reject_background_and_incomplete_shapes(self):
        fixtures = [canvas()]
        for y0, y1, x0, x1 in [
            (50, 95, 0, 165),
            (108, 115, 50, 214),
            (100, 180, 21, 242),
            (40, 180, 45, 191),
        ]:
            image = canvas()
            image[y0:y1, x0:x1] = [30, 30, 30]
            fixtures.append(image)
        outline = canvas()
        cv2.rectangle(outline, (55, 102), (189, 159), (30, 20, 10), 2)
        fixtures.append(outline)
        fixtures.append(np.random.default_rng(17).integers(0, 256, (256, 256, 3), np.uint8))
        for index, image in enumerate(fixtures):
            with self.subTest(index=index):
                self.assertEqual(rgb._wide_regions(image, rgb._grid(image)), [])

    def test_metric_span_depends_on_calibration(self):
        image = canvas()
        image[100:150, 55:195] = [40, 20, 120]
        self.assertEqual(len(rgb._wide_regions(image, rgb._grid(image))), 1)
        for span in (0.08, 1.1):
            calibrate(span)
            self.assertEqual(rgb._wide_regions(image, rgb._grid(image)), [])

    def test_smooth_shadows_have_no_sharp_boundary(self):
        y, x = np.mgrid[:256, :256]
        for width in (50, 60, 70):
            shape = ((x - 128) / width) ** 2 + ((y - 128) / 18) ** 2
            patch = (235 - 135 * np.exp(-0.5 * shape)).astype("uint8")
            image = np.repeat(patch[:, :, None], 3, axis=2)
            self.assertEqual(rgb._wide_regions(image, rgb._grid(image)), [])
