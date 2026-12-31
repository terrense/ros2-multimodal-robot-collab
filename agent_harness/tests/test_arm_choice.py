from unittest.mock import Mock

import numpy as np
import pytest

from agent_harness.manipulation import arm_choice, grounding, rgb, spatial
from agent_harness.manipulation.session import Session


def sample():
    options = {
        side: dict(
            reach_m=0.82, tcp_offset_m=0.145, base_m=[0.40, y, 0],
            sensors={"opening": 0.088, "pos": [0, y, 0.215]},
        )
        for side, y in (("left", -0.30), ("right", 0.30))
    }
    return dict(
        **options["left"]["sensors"], active_arm="left", arm_options=options,
        select_arm=Mock(side_effect=lambda side: options[side]["sensors"]),
    )


def view(pick=170, drop=230):
    return dict(
        regions=[dict(id=1, xyz_mm=[120, pick, 25]), dict(id=2, xyz_mm=[135, drop, 40])],
        matches=dict(subject=dict(status="candidate", best_id=1), destination=dict(status="candidate", best_id=2)),
    )


def test_reach_includes_delivery_and_starting_height():
    s = sample()
    assert arm_choice.choose(s, view(0, 239))["selected"] == "right"
    assert arm_choice.choose(s, view(190, -240))["selected"] == "left"
    assert arm_choice.choose(s, view(-25, 25))["selected"] == "left"
    s["arm_options"]["left"]["reach_m"] = 0.71
    s["arm_options"]["right"]["reach_m"] = 0.59
    s["arm_options"]["right"]["sensors"]["pos"] = [0, 0.3, 0.4]
    assert arm_choice.choose(s, view())["reason"] == "low_margin"


@pytest.mark.parametrize("gap", [0, 0.052, -1, None, np.nan, np.inf])
@pytest.mark.parametrize("side", ["right", "left"])
def test_no_switch_on_partial_or_invalid_opening(side, gap):
    s = sample()
    s["arm_options"][side]["sensors"]["opening"] = gap
    assert arm_choice.choose(s, view())["selected"] == "left"


def test_missing_subject_and_uncertain_destination():
    d = view(0, 239)
    d["matches"]["destination"]["status"] = "uncertain"
    assert arm_choice.choose(sample(), d)["selected"] == "left"
    d["matches"]["subject"]["status"] = "uncertain"
    assert arm_choice.choose(sample(), d)["reason"] == "unresolved_subject"
    assert arm_choice.choose(sample(), dict(view(), carried=True))["reason"] == "possible_load"


def test_first_view_switches_before_dispatch_only(monkeypatch, tmp_path):
    s = sample()
    monkeypatch.setattr(rgb, "observe", lambda s: (view(), []))
    monkeypatch.setattr(grounding.Observer, "enrich", lambda *args: None)
    agent = Session("move it", 80, engine=object(), model=object(), directory=tmp_path)
    try:
        sample2 = agent._initial_arm(s, {})
        s["select_arm"].assert_called_once_with("right")
        assert sample2 is s["arm_options"]["right"]["sensors"]
        assert agent.remaining == 80
        agent.seq = 1
        with pytest.raises(RuntimeError):
            agent._initial_arm(s, {})
    finally:
        agent.close()


@pytest.mark.parametrize(("instruction", "subject"), [
    ("Put the plate in its matching holder.", "plate"),
    ("Place each of the six toys on its matching shelf.", "toys"),
    ("Set a towel next to the door.", "towel"),
    ("Insert the card inside the slot.", "card"),
])
def test_final_destination_does_not_filter_the_source(instruction, subject):
    assert spatial.relation(instruction, subject) is None


def test_source_with_second_goal_is_preserved():
    assert spatial.relation("Set a cup on the stand onto a tray", "cup") == ("on", ["stand"])
    assert spatial.relation("Lift a toy in its box", "toy") == ("in", ["its box"])


@pytest.mark.parametrize(("text", "side"), [
    ("Use the LEFT robot arm to move the tray on the right.", "left"),
    ("Push with your right gripper", "right"),
    ("Keep the block on the left hand side.", None),
    ("Rotate to the left and squeeze.", None),
    ("Move from the right arm to the left arm.", None),
    ("Do not use the left arm.", None),
])
def test_unambiguous_effector_only(text, side):
    assert arm_choice.instruction_arm(text) == side


def test_explicit_effector_precedes_geometric_preference():
    assert arm_choice.choose(sample(), dict(view(), instruction="Use the left arm"))["selected"] == "left"
