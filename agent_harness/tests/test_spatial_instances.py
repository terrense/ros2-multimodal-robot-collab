"""Instance/landmark evidence on public-style regions, independent of a simulator."""

import json

import numpy as np
import pytest

from agent_harness.manipulation import spatial
from agent_harness.manipulation.semantic import Semantic


def rank(scores):
    return dict(
        status="uncertain",
        ranking=[dict(id=k, score_milli=v) for k, v in scores.items()],
        margin_milli=0,
        best_id=None,
    )


def observation(description, keys=(1, 2, 3, 4)):
    regions = [
        dict(
            id=key, xyz_mm=[x, 0, 25], u=u, v=420, width_px=44, height_px=42,
            width_mm=width, grasp_hypotheses=[dict(u=u, v=420, height=25, yaw=0)]
        )
        for key, x, u, width in zip(
            keys, (-180, 0, -100, 80), (200, 550, 370, 740), (70, 71, 100, 90), strict=True
        )
    ]
    return dict(
        instruction=f"take the cap {description} and move it away",
        language={"subject": "cap", "destination": ""},
        matches={"subject": rank(dict(zip(keys, (250, 248, 215, 254), strict=True)))},
        regions=regions,
    )


class Visible(Semantic):
    """Fake current-frame CLIP vectors. An isolated object leads the text scores."""

    def __init__(self, data):
        super().__init__(None)
        self._region_ids = tuple(r["id"] for r in data["regions"])
        features = {-180: [1, 0, 0], 0: [1, 0, 0], -100: [0, 1, 0], 80: [0, 0, 1]}
        self._embeddings = np.array([features[r["xyz_mm"][0]] for r in data["regions"]])

    def rank(self, sensors, regions, phrase):
        at = {"lamp": 80, "book": -100}.get(phrase)
        return rank({r["id"]: 258 if r["xyz_mm"][0] == at else 160 for r in regions})


@pytest.mark.parametrize("description", ["in the middle", "near the lamp", "between the book and the lamp"])
@pytest.mark.parametrize("keys", [(1, 2, 3, 4), (51, 13, 27, 4)])
def test_pick_independent_of_receiver_and_numbering(description, keys):
    d = observation(description, keys)
    d["regions"].reverse()
    raw = d["matches"]["subject"]["ranking"]
    spatial.resolve(Visible(d), {}, d)
    assert d["matches"]["subject"]["best_id"] == keys[1]
    assert d["matches"]["subject"]["ranking"] == raw
    evidence = d["spatial_evidence"]
    assert evidence["status"] == "candidate"
    assert evidence["options"][0]["id"] == keys[1]
    assert evidence["options"][0]["appearance_gap"] == 6
    json.dumps(evidence, allow_nan=False)


def test_relocating_landmark_changes_pick_and_tie_abstains():
    # Use unmodified public image appearance while varying the metric position.
    for x, expected in [(-150, 1), (-90, None), (-20, 2)]:
        d = observation("next to the book")
        engine = Visible(d)
        engine.rank = lambda *args: rank({3: 270})
        d["regions"][2]["xyz_mm"][0] = x
        spatial.resolve(engine, {}, d)
        assert d["matches"]["subject"]["best_id"] == expected
        if expected is None:
            assert d["spatial_evidence"]["reason"] == "ambiguous_instances"
            assert "relation" not in d


def test_missing_or_contradictory_anchor_never_becomes_a_fix():
    d = observation("next to the invisible landmark")
    d["matches"]["subject"].update(status="candidate", best_id=4)
    spatial.resolve(Visible(d), {}, d)
    assert d["spatial_evidence"]["reason"] == "missing_anchor"
    assert d["matches"]["subject"]["best_id"] is None
    d = observation("on the book")
    engine = Visible(d)
    engine.rank = lambda *args: rank({3: 261})
    d["regions"][2].update(xyz_mm=[0, 0, 55], stereo_confidence=80, stereo_top_mm=110)
    d["regions"][1].update(stereo_confidence=75, stereo_top_mm=40)
    spatial.resolve(engine, {}, d)
    assert d["spatial_evidence"]["reason"] == "no_geometric_support"
    assert "relation" not in d


def test_isolated_subject_hypotheses_need_a_distinct_landmark_and_metric_support():
    for distance, expected in [(20, 2), (320, None)]:
        d = observation("next to the book")
        engine = Visible(d)
        # No visually repeated instances. Two candidates still fit the noun.
        engine._embeddings = np.eye(4)
        engine.rank = lambda *args: rank({3: 275, 4: 210})
        d["regions"][2]["xyz_mm"][0] = distance
        spatial.resolve(engine, {}, d)
        assert d["matches"]["subject"]["best_id"] == expected
        if expected is None:
            assert d["spatial_evidence"]["reason"] == "distant_anchor"


def test_destination_preposition_is_not_evidence_against_a_pick():
    d = observation("in the box")
    d["language"]["destination"] = "box"
    d["matches"]["subject"].update(status="candidate", best_id=1)
    spatial.resolve(Visible(d), {}, d)
    assert d["matches"]["subject"]["best_id"] == 1
    assert d["spatial_evidence"]["reason"] == "ambiguous_role"


def test_duplicate_outline_cannot_vote_for_itself_or_reuse_old_region_ids():
    d = observation("near the lamp")
    engine = Visible(d)
    regions = d["regions"]
    regions[0]["xyz_mm"] = regions[1]["xyz_mm"]
    scores = spatial._scores(d["matches"]["subject"])
    assert not engine.instance_family(regions, regions, scores)
    regions[0]["xyz_mm"] = [-180, 0, 25]
    assert not engine.instance_family(regions[::-1], regions, scores)
    assert not engine.lookalikes(regions[::-1], 2)
    assert spatial.relation("pick the cap in the holder", "cap") == ("in", ["holder"])
