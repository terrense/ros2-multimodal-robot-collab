import pytest

from agent_harness.manipulation import metric_policy as policy


@pytest.mark.parametrize(("side", "index"), [("left", 2), ("right", 1)])
def test_reach_prefers_active_workspace_without_hiding_a_named_target(monkeypatch, side, index):
    monkeypatch.setattr(policy, "_site", lambda a: [45, a["args"]["y"], 21])
    monkeypatch.setattr(policy.feedback, "finger_margin", lambda args: 20)
    data = dict(
        regions=[dict(id=1), dict(id=2)], opening_mm=89, carried=False,
        arm_layout=dict(active=side, bases_mm=dict(left=[400, -300, 0], right=[400, 300, 0])),
    )
    options = {
        1: {"skill": "grasp", "args": {"y": 299}},
        2: {"skill": "grasp", "args": {"y": -299}},
    }

    def rank(i):
        return policy._rank(data, f"grasp_{i}", options[i])

    assert rank(index) > rank(3 - index)
    data["matches"] = {"subject": {"status": "candidate", "best_id": 3 - index}}
    assert rank(index) < rank(3 - index)
    data.pop("matches")
    data.pop("arm_layout")
    assert rank(1) == rank(2)
