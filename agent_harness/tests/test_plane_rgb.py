"""Analytic projections only. This test opens no simulation files."""

import math
import unittest

import cv2
import numpy as np

from agent_harness.manipulation.plane_rgb import measure_color


class PlaneTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((480, 640, 3), 172, dtype=np.uint8)
        self.K = np.array([[610.0, 0.0, 324.0], [0.0, 595.0, 233.0], [0.0, 0.0, 1.0]])
        self.T = np.diag([1.0, -1.0, -1.0, 1.0])
        self.T[:3, 3] = [0.11, -0.22, 1.42]
        self.z = 0.55
        self.orange = (245, 112, 26)
        self.green = (24, 164, 115)

    def shape(self, xy, dims, yaw, color, *, outline=False):
        axis = np.array([math.cos(yaw), math.sin(yaw)])
        vertices = np.array(xy) + np.array(
            [
                u * axis * dims[0] + v * np.array([-axis[1], axis[0]]) * dims[1]
                for u, v in [(-0.5, -0.5), (-0.5, 0.5), (0.5, 0.5), (0.5, -0.5)]
            ]
        )
        points = np.column_stack((vertices, np.full(4, self.z)))
        camera = (points - self.T[:3, 3]) @ self.T[:3, :3]
        homogeneous = camera @ self.K.T
        xy_px = np.rint(homogeneous[:, :2] / homogeneous[:, 2:]).astype(np.int32)
        if outline:
            cv2.polylines(self.rgb, [xy_px], True, color, thickness=2)
        else:
            cv2.fillConvexPoly(self.rgb, xy_px, color)

    def measure(self, color=None, **kwargs):
        return measure_color(
            self.rgb,
            self.K,
            self.T,
            self.z,
            self.orange if color is None else color,
            **kwargs,
        )

    def test_plane_and_thin_outline(self):
        self.shape([-0.03, -0.17], [0.113, 0.061], -0.39, self.orange)
        self.shape([0.24, -0.22], [0.14, 0.11], 0.09, self.green, outline=True)
        self.shape([0.27, -0.05], [0.11, 0.071], 0.81, (40, 81, 213))
        part = self.measure()
        np.testing.assert_allclose(part["center_m"], [-0.03, -0.17, self.z], atol=0.002)
        np.testing.assert_allclose(part["size_m"], [0.113, 0.061], atol=0.005)
        self.assertAlmostEqual(part["yaw_rad"], -0.39, delta=0.025)
        self.assertGreater(part["confidence"], 0.80)
        border = self.measure(self.green, outline=True, require_yaw=False)
        np.testing.assert_allclose(
            border["center_m"], [0.24, -0.22, self.z], atol=0.002
        )
        self.assertAlmostEqual(border["yaw_rad"], 0.09, delta=0.025)
        with self.assertRaisesRegex(ValueError, "no supported"):
            self.measure(self.green)

    def test_tilt_and_unequal_focal_lengths(self):
        c, s = math.cos(0.17), math.sin(0.17)
        self.T[:3, :3] = self.T[:3, :3] @ np.array(
            [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
        )
        self.K[1, 1] = 420.0
        self.shape([0.18, -0.24], [0.13, 0.063], 0.52, self.orange)
        p = self.measure()
        np.testing.assert_allclose(p["center_m"], [0.18, -0.24, self.z], atol=0.003)
        self.assertAlmostEqual(p["yaw_rad"], 0.52, delta=0.035)

    def test_hue_wrap_and_noise(self):
        self.rgb[10, 11] = self.orange
        self.shape([0.12, -0.21], [0.12, 0.053], 0.04, (230, 1, 12))
        p = self.measure((230, 12, 1), hue_tolerance_deg=12)
        self.assertLess(p["hue_error_deg"], 12)

    def test_no_match_and_two_matches(self):
        with self.assertRaisesRegex(ValueError, "no supported"):
            self.measure()
        for x in (-0.10, 0.14):
            self.shape([x, -0.20], [0.105, 0.06], 0.12, self.orange)
        with self.assertRaisesRegex(ValueError, "ambiguous color"):
            self.measure()

    def test_square_has_no_reliable_major_axis(self):
        self.shape([0.13, -0.26], [0.071, 0.071], 0.29, self.orange)
        with self.assertRaisesRegex(ValueError, "ambiguous major axis"):
            self.measure()
        self.assertIsNone(self.measure(require_yaw=False)["yaw_rad"])

    def test_clipped(self):
        self.shape([0.55, -0.22], [0.14, 0.06], 0.0, self.orange)
        with self.assertRaisesRegex(ValueError, "clipped"):
            self.measure()

    def test_invalid_input(self):
        for t in (
            np.eye(4),
            np.ones((3, 3)),
            np.diag([1.0, 1.0, -1.0, 1.0]),
            self.T * np.nan,
        ):
            with self.assertRaises(ValueError):
                measure_color(self.rgb, self.K, t, self.z, self.orange)
        with self.assertRaises(ValueError):
            self.measure((120, 120, 120))
        with self.assertRaises(ValueError):
            self.measure((300, 150, 0))
        with self.assertRaises(ValueError):
            measure_color(self.rgb.astype(float), self.K, self.T, self.z, self.orange)
        self.K[0, 0] = 0.0
        with self.assertRaisesRegex(ValueError, "intrinsics"):
            self.measure()
