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
