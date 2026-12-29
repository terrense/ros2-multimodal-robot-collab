import unittest

import cv2
import numpy as np

from agent_harness.manipulation.plane_rgb import measure_color


class CircleTests(unittest.TestCase):
    def measure(self, mask, enabled=True):
        rgb = np.zeros((*mask.shape, 3), np.uint8)
        rgb[mask.astype(bool)] = (230, 110, 35)
        return measure_color(
            rgb,
            [[500, 0, 60], [0, 500, 60], [0, 0, 1]],
            [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 1], [0, 0, 0, 1]],
            0.0,
            (230, 110, 35),
            allow_circular_arc=enabled,
        )

    def test_partial_disk(self):
        m = np.zeros((120, 120), np.uint8)
        cv2.circle(m, (66, 58), 23, 1, -1)
        m[:, :65] = 0
        self.assertIsNotNone(self.measure(m, False)["yaw_rad"])
        part = self.measure(m)
        self.assertIsNone(part["yaw_rad"])
        np.testing.assert_allclose(part["center_m"], [0.012, 0.004, 0], atol=0.002)
        np.testing.assert_allclose(part["size_m"], [0.092, 0.092], atol=0.003)
        self.assertGreaterEqual(part["arc_support_deg"], 180)

    def test_non_circles_preserve_original_measurement(self):
        masks = [np.zeros((120, 120), np.uint8) for _ in range(3)]
        cv2.rectangle(masks[0], (32, 47), (88, 72), 1, -1)
        cv2.ellipse(masks[1], (60, 60), (34, 19), 26, 0, 360, 1, -1)
        cv2.fillConvexPoly(masks[2], np.array([[20, 42], [92, 48], [45, 74]]), 1)
        for mask in masks:
            self.assertEqual(self.measure(mask), self.measure(mask, False))
