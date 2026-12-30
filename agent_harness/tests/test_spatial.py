"""Spatial choices use public crops, copied language and metric projections only."""

import pytest

from agent_harness.manipulation import rig, spatial


def ranking(*scores):
    return dict(
        status="uncertain",
        best_id=None,
        margin_milli=0,
        ranking=[dict(id=i + 1, score_milli=x) for i, x in enumerate(scores)],
    )


class Visual:
    def lookalikes(self, regions, exemplar):
        assert exemplar == 1
        return {1, 2}

    def rank(self, sensors, regions, phrase):
        assert phrase == "lamp"
        return ranking(200, 201, 215, 278)


def frame(relation):
    rig.configure("table")
    regions = []
    for i, x in enumerate((-200, 0, -110, 100), 1):
        regions.append(dict(
            id=i, xyz_mm=[x, 0, 30], width_mm=90, width_px=50, height_px=50,
            grasp_hypotheses=[dict(u=500, v=400, height=30, yaw=0)],
            u=470, v=500 + x,
        ))
    regions[2]["surface"] = dict(u=480, v=510, height=30, clearance=105)
    return dict(
        regions=regions, instruction=f"Set the cup {relation} onto the mat",
        language=dict(subject="cup", destination="mat"),
        matches=dict(subject=ranking(270, 265, 210, 200), destination=ranking(220, 222, 270, 214)),
    )


@pytest.mark.parametrize("cue", ["between the lamp and the mat, please", "beside the lamp, please"])
def test_repeated_appearances_use_spatial_evidence(cue):
    data = frame(cue)
    spatial.resolve(Visual(), {}, data)
    assert data["matches"]["subject"]["best_id"] == 2
    assert data["matches"]["destination"]["best_id"] == 3


def test_ambiguous_instance_preserves_initial_ranking():
    data = frame("near the lamp, please")
    data["regions"][0]["xyz_mm"] = [200, 0, 30]
    spatial.resolve(Visual(), {}, data)
    assert "relation" not in data
    assert spatial.relation("return the tool to its box", "tool") is None
    assert spatial.relation("grasp the disc between points", "disc") is None


def test_receiver_does_not_depend_on_a_parsed_relation_or_multiple_picks():
    data = frame("")
    data["regions"][0]["grasp_hypotheses"] = []
    spatial.resolve(Visual(), {}, data)
    assert data["matches"]["destination"]["best_id"] == 3
    assert data["matches"]["subject"]["status"] == "uncertain"


def test_central_qualifier_and_support_need_independent_evidence():
    data = frame("at the centre")
    spatial.resolve(Visual(), {}, data)
    assert data["matches"]["subject"]["best_id"] == 2
    assert spatial.relation("pick a cog from the left drawer", "cog") is None
    data = frame("on the lamp")
    spatial.resolve(Visual(), {}, data)
    assert "relation" not in data


def test_central_subject_does_not_require_a_visible_receiver():
    data = frame("from the table center")
    del data["regions"][2]["surface"]
    data["regions"].reverse()
    spatial.resolve(Visual(), {}, data)
    assert data["matches"]["subject"]["best_id"] == 2
    assert data["matches"]["destination"]["status"] == "uncertain"
    data = frame("at the centre")
    data["regions"][0]["xyz_mm"] = [5, 0, 30]
    spatial.resolve(Visual(), {}, data)
    assert "relation" not in data


def test_offset_comes_from_grasp_and_requires_a_new_matching_surface():
    data = frame("near the lamp, please")
    ref = dict(data["regions"][2])
    goal = ref["surface"]
    base = rig.locate_mm(goal["u"], goal["v"], goal["height"])
    spatial.reassociate(data, dict(ref, xyz_mm=[80, 40, 20]), [3, 35])
    assert "aligned_destination" not in data
    spatial.reassociate(data, ref, [3, 35])
    target = data["regions"][2]["centered_release"]
    shifted = rig.locate_mm(target["u"], target["v"], target["height"])
    assert shifted == pytest.approx([base[0]+3, base[1]+35, base[2]], abs=2)
    assert goal["u"] == 480 and target["clearance"] == goal["clearance"]


def test_reacquisition_requires_fresh_surface_and_rejects_multiple_neighbours():
    data = frame("near the lamp")
    previous = dict(data["regions"][2], id=99)
    assert spatial.current_surface(data, previous)["id"] == 3
    data["regions"][3].update(surface=previous["surface"], xyz_mm=[-90, 0, 30])
    assert spatial.current_surface(data, previous) is None
    data["regions"][3].pop("surface")
    data["regions"][2]["surface"] = dict(previous["surface"], height=75)
    assert spatial.current_surface(data, previous) is None
