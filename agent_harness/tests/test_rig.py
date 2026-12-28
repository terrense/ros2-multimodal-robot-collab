"""Pure-sensor regression tests: no simulator and no model calls."""

import json
import unittest
from io import BytesIO

from agent_harness.manipulation import rig

try:
    import cv2 as cv2
    import numpy as np
    from PIL import Image
    from scipy.spatial.transform import Rotation
except ImportError:
    HAS_VISION = False
else:
    HAS_VISION = True
    from agent_harness.manipulation import rgb, vision
    from agent_harness.manipulation.arm import Arm


class CalibrationTests(unittest.TestCase):
    def tearDown(self):
        rig.configure("floor")

    def test_public_offsets_only(self):
        for profile, origin in (
            ("floor", (0, 0, 0)),
            ("living", (0, 0, 0.43676)),
            ("study", (-0.20, 0, 0.88513)),
            ("table", (0, 0, 0.90)),
        ):
            rig.configure(profile)
            pos = [origin[0] + 0.03, -0.04, origin[2] + 0.12]
            original = pos.copy()
            norm = rig.normalize(
                dict(
                    pos=pos, quat=[1, 0, 0, 0], opening=0.06, images=[], secret="not a measurement"
                )
            )
            self.assertNotIn("secret", norm)
            self.assertEqual([round(v * 1000) for v in norm["pos"]], [30, -40, 120])
            self.assertEqual(pos, original)
            self.assertIsNot(norm["pos"], pos)
            self.assertTrue(all(type(n) is int for n in rig.locate_mm(333, 222, 44)))
        with self.assertRaises(ValueError):
            rig.configure("unknown")

    def test_reconfiguration_changes_projections(self):
        points = []
        for profile in ("floor", "living", "table", "study"):
            rig.configure(profile)
            points.append(tuple(rig.locate_mm(555, 321, 60)))
        self.assertEqual(len(set(points)), 4)
        rig.configure("floor")
        self.assertEqual(points[0], tuple(rig.locate_mm(555, 321, 60)))


@unittest.skipUnless(HAS_VISION, "optional vision dependencies unavailable")
class SensorTests(unittest.TestCase):
    def tearDown(self):
        rig.configure("floor")

    @staticmethod
    def example():
        scene = np.full((256, 256, 3), 204, dtype=np.uint8)
        scene[118:149, 110:127] = [180, 46, 70]
        wrist = np.full_like(scene, 196)
        return rig.normalize(
            dict(
                images=(scene, wrist),
                pos=np.array(rig.OFFSET) + [0, 0, 0.225],
                quat=[1, 0, 0, 0],
                opening=0.062,
            )
        )

    def test_projection_matches_camera_pose(self):
        for profile, (offset, cam, quaternion) in rig.PROFILES.items():
            rig.configure(profile)
            converted = Rotation.from_quat(np.roll(quaternion, -1)).as_matrix()
            for u, v in ((300, 600), (800, 400), (500, 500)):
                d = converted @ [(0.5 - u / 999) * rig.SPAN, (0.5 - v / 999) * rig.SPAN, -1]
                c = np.subtract(cam, offset)
                expected = c + d * ((0.08 - c[2]) / d[2])
                np.testing.assert_allclose(vision.locate(u, v, 80), expected, atol=1e-10)
                self.assertEqual(vision.project(expected, 999), (u, v))
                self.assertEqual(rig.locate_mm(u, v, 80), np.rint(expected * 1000).tolist())

    def test_native_shape_and_recovery_parity(self):
        for profile in rig.PROFILES:
            rig.configure(profile)
            s = self.example()
            aux, blobs = rgb.observe(s)
            json.dumps(aux, allow_nan=False)
            self.assertEqual(len(blobs), 3)
            main, wrist, sheet = [Image.open(BytesIO(b)) for b in blobs]
            self.assertEqual(main.size, (256, 256))
            np.testing.assert_array_equal(np.asarray(wrist), s["images"][1])
            self.assertLessEqual(max(sheet.size), 600)
            self.assertTrue(aux["regions"])
            for r in aux["regions"]:
                self.assertEqual(rig.locate_mm(r["u"], r["v"], r["z_hint_mm"]), r["xyz_mm"])

    def test_release_opens_with_bounded_descent(self):
        for profile in rig.PROFILES:
            rig.configure(profile)
            s = self.example()
            arm = Arm()
            arm.grip = 1
            u, v = vision.project([0.0, 0.0, 0.05], 999)
            action = dict(skill="release", args=dict(u=u, v=v, height=50, clearance=60))
            stream = arm.execute(s, action)
            cmd = next(stream)
            for _ in range(25):
                self.assertEqual(len(cmd), 7)
                self.assertTrue(np.isfinite(cmd).all())
                self.assertLessEqual(np.max(abs(cmd)), 1)
                if cmd[-1] < 0:
                    break
                s = dict(s, pos=s["pos"] + cmd[:3] * 0.012)
                cmd = stream.send(s)
            self.assertEqual(cmd[-1], -1)
