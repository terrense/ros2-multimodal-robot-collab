"""Decision binding, queue-time validation and public-view regression tests."""

import threading
from pathlib import Path

import pytest

from agent_harness.agent import ClosedLoop, Decide, ScriptedPolicy
from agent_harness.contracts import ActionRequest, CapabilityRegistry, ExecutionStatus, FailureCode
from agent_harness.runtime import ExecutionLedger, FakeBackend, SnapshotBuilder, ToolClient
from agent_harness.runtime.snapshots import model_view

REGISTRY = CapabilityRegistry.load(Path(__file__).resolve().parents[2])
ARM = "manipulation.publish_arm_control"
ARGS = {"command": "arm_start"}


def snapshot(version, payload=None):
    return SnapshotBuilder(sensor_id="cam", calibration_version="v1", frame_id="map").build(
        payload or {}, state_version=version
    )


def request(name, version=5):
    return ActionRequest("episode", name, ARM, ARGS, state_version=version)


@pytest.mark.parametrize("advance", [False, True])
def test_bound_before_decide_and_never_observe_twice(advance):
    backend = FakeBackend()
    client = ToolClient(backend, REGISTRY)
    observations = iter([snapshot(0), snapshot(1)])
    client.observe_state(0)

    class Policy(ScriptedPolicy):
        def decide(self, view):
            if self._index == 0:
                if advance:
                    client.observe_state(1)
                    client.observe_state(0)  # late packet cannot roll the clock back
                view["state_version"] = 99
            return super().decide(view)

    policy = Policy([Decide(ARM, ARGS)])
    try:
        loop = ClosedLoop(
            policy=policy, client=client, registry=REGISTRY,
            observe=lambda: next(observations), episode_id="episode",
        )
        result = loop.run()
        assert result.turns == 1
        if advance:
            assert result.receipts[0]["failure_code"] == "stale_state"
            assert not backend.calls
        else:
            assert len(backend.calls) == 1
            assert client.jobs[backend.calls[0].command_id].state_version == 0
        assert next(observations, None) is None
    finally:
        client.shutdown(1.0)


def test_state_changed_while_waiting_for_resource_is_refused_and_journaled():
    gate = threading.Event()
    backend = FakeBackend()
    backend.gate = gate
    ledger = ExecutionLedger(":memory:")
    client = ToolClient(backend, REGISTRY, ledger=ledger, max_workers=1)
    try:
        client.observe_state(5)
        client.submit(request("active"))
        assert backend.gate_entered.wait(3.0)
        assert client.submit(request("waiting")).execution_status is ExecutionStatus.QUEUED
        client.observe_state(6)
        gate.set()
        receipt = client.wait("waiting", timeout=3)
        assert receipt.failure_code is FailureCode.STALE_STATE
        assert receipt.execution_status is ExecutionStatus.REJECTED
        assert receipt.physical_effect_verified is False
        assert backend.command_ids() == ["active"]
        assert ledger.get("waiting").status is ExecutionStatus.REJECTED
        assert ledger.get("waiting").receipt["started_at"] is None
    finally:
        gate.set()
        client.shutdown(3.0)
        ledger.close()


@pytest.mark.parametrize("revision", [6, 4, None, True, "offline"])
def test_version_reader_mismatch_or_loss_before_dispatch(revision):
    versions = iter([5, revision])

    def read_counter():
        v = next(versions)
        if v == "offline":
            raise OSError("private adapter message")
        return v

    backend = FakeBackend()
    client = ToolClient(backend, REGISTRY, state_version_source=read_counter)
    try:
        assert client.submit(request("unbound", None)).failure_code is FailureCode.INVALID_ARGUMENTS
        assert client.submit(request("checked")).execution_status is ExecutionStatus.QUEUED
        refused = client.wait("checked", timeout=3)
        expected = FailureCode.STALE_STATE if type(revision) is int else FailureCode.UNSAFE_REQUEST
        assert refused.failure_code is expected
        assert "private" not in refused.detail
        assert not backend.calls
    finally:
        client.shutdown(3.0)


def test_read_only_does_not_require_live_counter():
    backend = FakeBackend()
    client = ToolClient(backend, REGISTRY, state_version_source=lambda: None)
    try:
        query = ActionRequest(
            "episode", "read", "system-state.query_state", {"requester": "test"}, state_version=5
        )
        assert client.submit(query).execution_status is ExecutionStatus.QUEUED
        assert client.wait("read", timeout=3).execution_status is ExecutionStatus.COMPLETED
    finally:
        client.shutdown(3.0)


def test_nested_private_keys_do_not_escape_or_mutate_the_source():
    raw = {"_score": 1, "objects": [{"id": 1, "_private": 7, "scale": ({"_id": 1}, 2)}]}
    snap = snapshot(7, raw)
    visible = model_view(snap)
    assert visible["payload"] == {"objects": [{"id": 1, "scale": ({}, 2)}]}
    assert snap.payload == raw and raw["objects"][0]["_private"] == 7
