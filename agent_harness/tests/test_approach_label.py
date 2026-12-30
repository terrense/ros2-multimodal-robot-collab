"""A wrist observation may interrupt a grasp but never authorizes one."""

import numpy as np
import pytest

from agent_harness.manipulation import printed_label
from agent_harness.manipulation.arm import Arm, _Stop
from agent_harness.manipulation.session import requested_digit


def test_label_must_be_literal_and_identify_the_subject():
    assert requested_digit("Bring box #8 to tray 4", "box #8") == "8"
    for phrase in ("box 3", "box 12", "2 cups", "shelf 1 row 2", "cup", ""):
        assert requested_digit("Collect 2 cups on shelf 1 row 2 near box 12", phrase) is None
    assert requested_digit("Collect box 12", "box 1") is None


def test_aligned_consecutive_disagreement_stops_before_closing(monkeypatch):
    samples = iter(["1", None, "2", "3", "3"])
    monkeypatch.setattr(printed_label, "read_digit", lambda image: next(samples))
    arm = Arm()
    arm._requested_label = "2"
    arm._report = dict(error_mm=[20, 0, 42], steps=9)
    frame = {"images": [None, np.zeros((256, 256, 3), np.uint8)]}
    arm._check_label(frame)
    arm._report["error_mm"][0] = 1
    for _ in range(4):
        arm._check_label(frame)
        arm._report["steps"] += 1
    with pytest.raises(_Stop, match="blocked"):
        arm._check_label(frame)
    assert arm.receipt()["label_conflict"] is True
    assert arm.receipt()["label_read_tick"] == 13
    assert arm.grip == -1
