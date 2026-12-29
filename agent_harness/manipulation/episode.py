"""One disposable, sensor-only episode over newline JSON. No API credentials."""

import json
import sys
import time
import uuid
from pathlib import Path

MAX_LINE = 262144


def _canonical(obj):
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def send(obj):
    print(_canonical(obj), flush=True)


class End(Exception):
    """Normal termination from the broker, without an outcome or success flag."""


def receive():
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate key")
        return obj

    def refused(_):
        raise ValueError("invalid numeric type")

    line = sys.stdin.buffer.readline(MAX_LINE + 1)
    if not line.endswith(b"\n") or len(line) > MAX_LINE:
        raise ValueError("invalid frame")
    msg = json.loads(line, object_pairs_hook=unique, parse_constant=refused, parse_float=refused)
    if not isinstance(msg, dict):
        raise ValueError("object required")
    if set(msg) == {"end"} and msg["end"] is True:
        raise End
    return msg


def next_frame(seq, budget):
    msg = receive()
    if (
        seq >= budget
        or set(msg) != {"seq", "data"}
        or type(msg["seq"]) is not int
        or msg["seq"] != seq
        or type(msg["data"]) is not dict
    ):
        raise ValueError("unexpected observation")
    return msg


def ask(payload):
    from .protocol import interpret

    send(dict(op="ask", **payload))
    reply = receive()
    if set(reply) != {"raw"} or type(reply["raw"]) is not str:
        raise ValueError("unexpected model reply")
    return interpret(reply["raw"])


def bare(budget):
    history = []
    for seq in range(budget + 1):
        frame = next_frame(seq, budget)
        from .reason import public

        action = ask(public(history, frame, False))
        send(dict(op="act", action=action))
        history = (history + [dict(frame=frame, action=action)])[-2:]


class BrokerBackend:
    """An action receipt confirms the local send only. No privileged feedback."""

    def __init__(self, budget, variant="rua"):
        from agent_harness.runtime import SnapshotBuilder

        self.builder = SnapshotBuilder(
            sensor_id="public", calibration_version="1", frame_id="map", clock=time.monotonic
        )
        self.budget = budget
        self.variant = variant
        self.history = []
        self.current = None
        self.pending = None

    def payload(self):
        from .reason import public

        return public(self.history, self.current, True, variant=self.variant)

    def observe(self):
        if self.pending is not None:
            raise RuntimeError("uncommitted decision")
        seq = len(self.history)
        self.current = self.read_frame(seq)
        return self.builder.build(self.payload(), state_version=seq)

    def read_frame(self, seq):
        return next_frame(seq, self.budget)

    def transact(self, stage, data):
        send(dict(op=stage, **data))
        reply = receive()
        if set(reply) != {"raw"} or type(reply["raw"]) is not str:
            raise ValueError("invalid answer")
        return reply["raw"]

    def emit(self, action):
        send(dict(op="act", action=action))

    def chat(self, prompt, **kwargs):
        payload = json.loads(prompt)["view"]["payload"]
        # Internal receipt, command IDs, local timestamps and harness state stay local.
        payload.pop("receipt", None)
        if _canonical(payload) != _canonical(self.payload()):
            raise ValueError("invalid policy view")
        from .reason import deliberate

        self.pending, self.options = deliberate(
            payload, self.history, self.current, self.transact, variant=self.variant
        )
        return dict(capability="robot." + self.pending["skill"], arguments=self.pending["args"])

    def execute(self, request):
        from agent_harness.contracts import ExecutionReceipt, ExecutionStatus

        action = dict(skill=request.capability.removeprefix("robot."), args=request.arguments)
        if _canonical(action) != _canonical(self.pending):
            raise ValueError("action mismatch")
        self.emit(action)
        entry = dict(frame=self.current, action=action)
        if self.options is not None:
            entry["options"] = self.options
        self.history.append(entry)
        self.pending = None
        return ExecutionReceipt(
            episode_id=request.episode_id,
            command_id=request.command_id,
            execution_status=ExecutionStatus.COMPLETED,
            call_ok=True,
            physical_effect_verified=None,
            result={"sent": True},
            resource_key=request.resource_key,
        )

    def close(self):
        pass


def run_closed_loop(backend, ledger_path, ready):
    """The same System 2, tool registry and receipt loop for both sensor transports."""
    from agent_harness.agent import Budgets, ClosedLoop
    from agent_harness.agent.conditions import LOOP_RECEIPTS_RECOVERY
    from agent_harness.agent.policies import HostedModelPolicy
    from agent_harness.contracts import CapabilityDescriptor, CapabilityRegistry
    from agent_harness.runtime import ExecutionLedger, ToolClient

    from .protocol import SKILLS

    # Only the transport is redirected. HostedModelPolicy still parses the
    # normalized answer and validates it against the registered capabilities.
    capabilities = ["robot." + name for name in SKILLS]
    registry = CapabilityRegistry(
        CapabilityDescriptor(
            name=name,
            resource_key="robot",
            available_in=frozenset({"l1"}),
            risk="simulation",
            mutates_world=True,
            timeout_s=30.0,
        )
        for name in capabilities
    )
    ledger = ExecutionLedger(ledger_path)
    client = ToolClient(
        backend,
        registry,
        platform="l1",
        max_workers=1,
        ledger=ledger,
        state_version_source=lambda: backend.current["seq"],
    )
    try:
        policy = HostedModelPolicy(
            capabilities,
            provider="broker",
            transport=backend.chat,
            system_prompt="Use the public observation broker.",
        )
        loop = ClosedLoop(
            policy=policy,
            registry=registry,
            client=client,
            observe=backend.observe,
            episode_id=uuid.uuid4().hex,
            platform="l1",
            condition=LOOP_RECEIPTS_RECOVERY,
            budgets=Budgets(max_turns=backend.budget),
            now=time.monotonic,
            wait_poll_s=0.001,
        )
        ready()
        return loop.run()
    finally:
        client.shutdown()
        ledger.close()


def rua(budget, variant="rua"):
    run_closed_loop(
        BrokerBackend(budget, variant), Path("/tmp/local.sqlite"), lambda: send({"listening": True})
    )
    raise RuntimeError("RUA terminated before broker")


def main():
    try:
        hello = receive()
        if (
            set(hello) != {"policy", "budget"}
            or hello["policy"] not in ("bare", "rua", "nomem", "nocf")
            or type(hello["budget"]) is not int
            or hello["budget"] <= 0
        ):
            raise ValueError("invalid policy config")
        if hello["policy"] == "bare":
            send({"listening": True})
            bare(hello["budget"])
        else:
            rua(hello["budget"], hello["policy"])
    except End:
        return
