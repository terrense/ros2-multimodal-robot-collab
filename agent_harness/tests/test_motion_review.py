"""A compound request may contribute a legal comparison, never a dispatch."""

import pytest

from agent_harness.manipulation import metric_policy as mp
from agent_harness.tests.test_contact_revision import Scripted, fixed
from agent_harness.tests.test_metric_policy import answer, scene


def test_rejected_translate_can_offer_its_unmodified_safe_linear_component():
    model = Scripted(answer(tool="translate", dx=39, dy=8, dz=0, dyaw=9), fixed("wait"))
    plan = mp.propose(model, scene())
    assert plan.options[0]["skill"] == "wait"
    assert plan.options[1] == dict(skill="move", args=dict(x=39, y=8, z=0))
    assert len(plan.options) == len(plan.ids) == 3
    assert any(name == "motion_component" for name, _ in model.logs)


@pytest.mark.parametrize("value", [True, 0, -201, 5.5])
def test_unsafe_or_incomplete_components_never_enter_the_shortlist(value):
    request = scene()
    anchors, _ = mp._anchors(request)
    bad = dict(tool="translate", dx=value, dy=0, dz=0, dyaw=10)
    assert mp._separate_motion(request, anchors, bad) is None
    assert mp._separate_motion(request, anchors, dict(bad, dx=26, extra=True)) is None
    assert mp._separate_motion(request, anchors, dict(bad, dx=100, dy=100)) is None
    request["view"]["data"]["remaining"] = 1
    assert mp._separate_motion(request, anchors, dict(bad, dx=80)) is None
