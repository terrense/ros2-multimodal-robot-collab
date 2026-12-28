"""Pure sensor tests; no network, checkpoint, simulator, or task text required."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from agent_harness.manipulation import rig
from agent_harness.manipulation.semantic import FILES, Semantic


def obs(gap=0.08):
    a = np.zeros((256, 256, 3), np.uint8)
    a[:, :128] = [230, 10, 10]
    a[:, 128:] = [10, 10, 220]
    return {"images": (a, a.copy()), "pos": np.array([-0.15, 0.0, 0.23]), "opening": gap}


REGIONS = [
    dict(id=i, u=u, v=500, width_px=65, height_px=83, z_hint_mm=41) for i, u in [(6, 243), (3, 714)]
]


class MockModel(Semantic):
    def _load(self):
        pass

    def _encode(self, images):
        return np.array([[1.0, 0.0] if im[..., 0].mean() > 120 else [0.0, 1.0] for im in images])

    def _text(self, phrase):
        return np.array([1.0, 0.0]) if phrase == "crimson" else np.array([0.0, 1.0])


class TestVision(unittest.TestCase):
    def setUp(self):
        rig.configure("floor")

    def test_no_vision_weights_does_not_fabricate_an_answer(self):
        self.assertIsNone(Semantic(None).rank(obs(), REGIONS, "anything")["best_id"])
        self.assertEqual(Semantic(None).verify(obs(), obs(0.04), REGIONS[0])["status"], "uncertain")

    def test_local_digest_required(self):
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / next(iter(FILES))).write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "verification failed"):
                Semantic(root).rank(obs(), REGIONS, "placeholder")

    def test_relative_query_and_changed_crop(self):
        model = MockModel("dummy")
        sample = obs()
        got = model.rank(sample, REGIONS, "crimson")
        self.assertEqual(got["best_id"], 6)
        self.assertEqual(model.rank(sample, REGIONS, "other")["best_id"], 3)
        sample["images"][0][:, :128] = [0, 0, 210]
        self.assertIsNone(model.rank(sample, REGIONS, "crimson")["best_id"])
        json.dumps(got, allow_nan=False)

    def test_rejects_empty_closure_or_open_jaw(self):
        model = MockModel("dummy")
        for gap in (0.075, 0.001):
            self.assertEqual(model.verify(obs(), obs(gap), REGIONS[1])["status"], "uncertain")

    def test_appearance_evidence_and_abstention(self):
        model = MockModel("dummy")
        before, after = obs(), obs(0.041)
        self.assertEqual(model.verify(before, after, REGIONS[0])["status"], "uncertain")
        before["images"][1][:] = [15, 255, 15]
        after["images"][0][:] = [10, 10, 220]
        after["images"][1][:] = [10, 10, 220]
        self.assertEqual(model.verify(before, after, REGIONS[0])["status"], "mismatch")
        after["images"][0][:] = [230, 10, 10]
        after["images"][0][:, :90] = [10, 10, 220]
        after["images"][1][:] = [230, 10, 10]
        out = model.verify(before, after, REGIONS[0])
        self.assertEqual(out["status"], "supported")
        json.dumps(out, allow_nan=False)
