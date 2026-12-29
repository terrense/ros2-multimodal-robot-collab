import unittest

import numpy as np

from agent_harness.manipulation.plane_rgb import measure_color


class OcclusionTests(unittest.TestCase):
    def test_occluder_interval_and_mirroring(self):
        rgb = np.zeros((120, 120, 3), np.uint8)
        target, blue = (230, 110, 35), (45, 145, 235)
        rgb[42:78, 47:75] = target
        rgb[42:78, 27:47] = blue
        k = [[500, 0, 60], [0, 500, 60], [0, 0, 1]]
        t = np.diag([1., -1., -1., 1.])
        t[2, 3] = 1.
        for image, sign in [(rgb, -1), (rgb[:, ::-1].copy(), 1)]:
            a = measure_color(image, k, t, 0., target)
            b = measure_color(image, k, t, 0., target, occluder_rgb=blue)
            self.assertAlmostEqual(b["center_m"][0] - a["center_m"][0], sign*.01)
            self.assertAlmostEqual(b["occlusion_radius_m"], .01)
            self.assertEqual(b["size_m"], a["size_m"])
        rgb[:, :47] = 0
        plain = measure_color(rgb, k, t, 0., target, occluder_rgb=blue)
        self.assertNotIn("occlusion_radius_m", plain)

    def test_conservative_full_edge(self):
        target, blue = (230, 110, 35), (45, 145, 235)
        k = [[500, 0, 60], [0, 500, 60], [0, 0, 1]]
        t = np.diag([1., -1., -1., 1.])
        t[2, 3] = 1.

        def locate(image, limit):
            return measure_color(
                image, k, t, 0., target, occluder_rgb=blue,
                full_edge_shift_limit_m=limit,
            )

        for gap in (0, 1, 2):
            rgb = np.zeros((120, 120, 3), np.uint8)
            rgb[42:78, 47:75] = target
            rgb[37:83, 27-gap:47-gap] = blue
            for image, sign in [(rgb, -1), (rgb[:, ::-1].copy(), 1)]:
                visible = measure_color(image, k, t, 0., target)
                result = locate(image, .004)
                if gap:
                    self.assertEqual(result, visible)
                else:
                    shift = result["center_m"][0] - visible["center_m"][0]
                    self.assertAlmostEqual(shift, sign * .004)
                    self.assertAlmostEqual(result["occlusion_radius_m"], .016)
                    self.assertEqual(locate(image, .03), locate(image, None))
                    no_shift = locate(image, 0.)
                    self.assertEqual(no_shift["center_m"], visible["center_m"])
                    self.assertAlmostEqual(no_shift["occlusion_radius_m"], .02)
                    self.assertEqual(result["size_m"], visible["size_m"])
                    self.assertEqual(result["yaw_rad"], visible["yaw_rad"])
            # A partial side preserves the existing estimate.
            rgb[:60, :47] = 0
            self.assertIn("occlusion_radius_m", locate(rgb, .004))
            self.assertEqual(locate(rgb, .004), locate(rgb, None))
        for invalid in (-.1, float("inf"), float("nan"), True, "0"):
            with self.assertRaisesRegex(ValueError, "full-edge shift limit"):
                locate(rgb, invalid)
