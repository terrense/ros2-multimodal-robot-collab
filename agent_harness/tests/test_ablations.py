"""No simulator or model. Verify the module boundaries with the same sensor prefix."""

import json

import pytest

from agent_harness.manipulation import bank, grounding, reason, recovery, rig


def frame(seq, held=False):
    return dict(
        seq=seq,
        data=dict(
            instruction="inspect a part",
            xyz_mm=[-66, 0, 225 if held else 145],
            opening_mm=39 if held else 78,
            carried=held,
            hand_pixels=410 if held else 0,
            remaining=195,
            regions=[
                dict(
                    id=1,
                    width_mm=52,
                    kind="compact",
                    xyz_mm=[-66, 0, 50],
                    z_hint_mm=50,
                    u=500,
                    v=500,
                    grasp_hypotheses=[dict(u=500, v=500, height=50, yaw=0)],
                )
            ],
        ),
    )


@pytest.mark.parametrize("variant", ["rua", "nomem", "nocf"])
def test_verified_memory_and_comparison_separation(variant, monkeypatch):
    rig.configure("floor")
    a = dict(skill="grasp", args=dict(u=500, v=500, height=50, yaw=0))
    history = [dict(frame=frame(i), action=a, options=[a]) for i in range(2)]

    def forbidden(*args):
        raise AssertionError("disabled module called")

    if variant == "nomem":
        monkeypatch.setattr(bank, "learn", forbidden)
        monkeypatch.setattr(recovery, "_recall", forbidden)
    if variant == "nocf":
        monkeypatch.setattr(recovery, "_trials", forbidden)
    memory = recovery.prepare(history, frame(2, True), variant)
    assert memory["bank_size"] == int(variant == "rua")
    audit = recovery.trace(history, frame(2, True), variant)
    assert audit["last"]["measured_hold"]
    assert audit["last"]["written"] == (variant == "rua")
    payload = reason.public(history[:1], frame(1), True, variant=variant)
    assert "failures" in payload["memory"]
    called = []

    def respond(stage, payload):
        called.append(stage)
        _, ctx, _ = grounding.prepare(stage, payload)
        assert "last_motion" not in ctx  # no actuator receipt in this synthetic example
        assert "failures" in ctx and "recalled" in ctx
        if stage == "proposal":
            return grounding.expand(
                stage, payload, json.dumps(dict(first="grasp_1", second="wait"))
            )
        assert ("estimates" in ctx) == (variant != "nocf")
        assert ctx["actions"][:2] == ["grasp_1", "wait"]
        return grounding.expand(stage, payload, json.dumps(dict(first="wait")))

    action, _ = reason.deliberate(payload, history[:1], frame(1), respond, variant=variant)
    assert action["skill"] == "wait"
    assert called == ["proposal", "selection"]


def test_unknown_variant_is_rejected():
    with pytest.raises(ValueError):
        recovery.prepare([], frame(0), "wrong")
