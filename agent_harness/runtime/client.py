"""The model-neutral client every caller uses to submit work.

``ToolClient`` is the only place that knows how a submission becomes a receipt.
It does not know what a prompt is, what a tool schema looks like on the wire, or
which model produced the call 鈥?that is the point.

Rules encoded here:

- an unsupported capability is refused before it reaches a backend;
- a submission returns immediately with a ``queued`` receipt;
- waiting past the deadline while the command is running returns ``unknown``,
  never ``failed`` 鈥?the effect is not established, and a failure would invite
  a retry of something that may already have moved the robot;
- nothing is retried, ever.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Protocol

from agent_harness.contracts import (
    ActionRequest,
    CapabilityRegistry,
    ExecutionReceipt,
    ExecutionStatus,
    FailureCode,
    UnsupportedCapability,
)

from .ledger import DuplicateCommand, ExecutionLedger
from .policy import ExecutionPolicy, policy_for
from .scheduler import CANCELLED, DONE, RUNNING, Job, ResourceScheduler


class ToolBackend(Protocol):
    """Anything that can turn one request into one receipt."""

    def execute(self, request: ActionRequest) -> ExecutionReceipt: ...

    def close(self) -> None: ...


def _effective_timeout(request: ActionRequest, policy: ExecutionPolicy) -> float | None:
    """The deadline a command actually runs under.

    The capability's own timeout is a *limit*: a caller may ask for less (a
    probe that needs a quick timeout) but never for more. Before this, the
    limit was computed and then never used, so a schema's `timeout_sec` was
    documentation rather than behaviour.
    """
    requested = request.timeout_s
    limit = policy.timeout_s
    if requested is None:
        return limit
    if limit is None:
        return requested
    return min(requested, limit)


class ToolClient:
    def __init__(
        self,
        backend: ToolBackend,
        registry: CapabilityRegistry,
        *,
        default_timeout_s: float | None = 60.0,
        max_workers: int = 4,
        ledger: ExecutionLedger | None = None,
        platform: str = "ros2",
        state_version_source: Callable[[], int] | None = None,
    ) -> None:
        self._backend = backend
        self._registry = registry
        self._default_timeout_s = default_timeout_s
        self._scheduler = ResourceScheduler(max_workers=max_workers)
        self._lock = threading.Lock()
        self._requests: dict[str, ActionRequest] = {}
        self._policies: dict[str, ExecutionPolicy] = {}
        self._receipts: dict[str, ExecutionReceipt] = {}
        self._ledger = ledger
        self._fail_closed_reason: str | None = None
        # An optional adapter-owned, non-consuming revision counter. When
        # absent we can only detect revisions pushed through observe_state().
        self._state_version_source = state_version_source
        self._state_version: int | None = None
        #: Which platform's capabilities this client may dispatch. It was
        #: hard-coded to "ros2", which quietly made every L1-only capability
        #: unusable: the client rejected them and the caller never found out
        #: why. The Phase 6 plan wants L1 and L2 under the same semantics, so
        #: the platform is a property of the client.
        self._platform = platform

    # ------------------------------------------------------------------ submit

    def submit(self, request: ActionRequest) -> ExecutionReceipt:
        try:
            descriptor = self._registry.require(request.capability, self._platform)
        except UnsupportedCapability as error:
            return self._rejected(
                request,
                FailureCode.UNKNOWN_CAPABILITY,
                str(error),
            )

        missing = set(descriptor.required_args) - set(request.arguments)
        if missing:
            return self._rejected(
                request,
                FailureCode.INVALID_ARGUMENTS,
                f"missing arguments: {sorted(missing)}",
            )

        if descriptor.mutates_world:
            blocked = self._blocked_reason(request)
            if blocked is not None:
                return blocked

        policy = policy_for(descriptor, default_timeout_s=self._default_timeout_s)
        if request.resource_key != policy.resource_key:
            # The descriptor owns the resource, not the caller: an arm command
            # must not be able to declare itself non-exclusive.
            request = replace(request, resource_key=policy.resource_key)
        request = replace(request, timeout_s=_effective_timeout(request, policy))
        with self._lock:
            self._requests[request.command_id] = request
            self._policies[request.command_id] = policy

        job = Job(
            command_id=request.command_id,
            resource_key=policy.resource_key,
            fn=lambda: self._execute(request, mutates_world=descriptor.mutates_world),
        )
        queued = self._receipt(
            request,
            ExecutionStatus.QUEUED,
            resource_key=policy.resource_key,
            detail=f"queued on resource {policy.resource_key}",
        )
        if self._ledger is not None:
            try:
                # Durable before dispatch: a crash here leaves a trace of a
                # command that may or may not have moved the robot.
                self._ledger.record_submitted(request, queued)
            except DuplicateCommand as error:
                return self._rejected(request, FailureCode.DUPLICATE_COMMAND, str(error))
        self._scheduler.submit(job)
        return queued

    def _blocked_reason(self, request: ActionRequest) -> ExecutionReceipt | None:
        """Refusals that apply before a side-effecting command is even queued."""
        if self._fail_closed_reason:
            return self._rejected(
                request,
                FailureCode.UNSAFE_REQUEST,
                f"fail-closed: {self._fail_closed_reason}",
            )
        if self._ledger is not None:
            orphans = self._ledger.unresolved()
            if orphans:
                ids = ", ".join(record.command_id for record in orphans[:3])
                return self._rejected(
                    request,
                    FailureCode.NOT_RECONCILED,
                    f"unresolved commands block side effects: {ids}",
                )
        return self._version_refusal(request)

    def _version_refusal(self, request: ActionRequest) -> ExecutionReceipt | None:
        """Validate against a live counter or the latest explicit adapter update.

        No independent feed means only a bound decision version. Strict atomic
        acceptance still requires the physical backend to check the same
        version when applying the command.
        """
        expected = request.state_version
        source = self._state_version_source
        if expected is None:
            if source is None:
                return None  # Legacy, unversioned callers.
            return self._rejected(request, FailureCode.INVALID_ARGUMENTS, "state_version required")
        if source is not None:
            try:
                current = source()
                self.observe_state(current)
            except Exception:  # A configured source must never silently become optional.
                return self._rejected(
                    request, FailureCode.UNSAFE_REQUEST, "current state version unavailable"
                )
            if current != expected:
                return self._rejected(
                    request, FailureCode.STALE_STATE,
                    f"request state_version {expected} differs from current {current}",
                )
        with self._lock:
            latest = self._state_version
        if latest is not None and expected < latest:
            return self._rejected(
                request, FailureCode.STALE_STATE,
                f"request state_version {expected} is older than current {latest}",
            )
        return None

    def _execute(self, request: ActionRequest, *, mutates_world: bool) -> ExecutionReceipt:
        # Time waiting for a busy resource can invalidate a fresh submission.
        if mutates_world:
            refused = self._version_refusal(request)
            if refused is not None:
                refused = replace(refused, resource_key=request.resource_key)
                with self._lock:
                    self._receipts[request.command_id] = refused
                if self._ledger is not None:
                    self._ledger.record_finished(refused)
                return refused
        started = time.time()
        if self._ledger is not None:
            self._ledger.record_started(request.command_id)
        receipt = self._backend.execute(request)
        # Stamp the receipt with when the command actually ran.
        #
        # The contract has carried `started_at` and `finished_at` since the
        # beginning, and nothing ever filled them in -- which is why the
        # receipt metrics could never report a latency on any path. The
        # backend knows how long the call took, not when it started and
        # ended; the client knows both.
        if receipt.started_at is None or receipt.finished_at is None:
            receipt = replace(
                receipt,
                started_at=receipt.started_at if receipt.started_at is not None else started,
                finished_at=time.time(),
            )
        with self._lock:
            self._receipts[request.command_id] = receipt
        if self._ledger is not None:
            self._ledger.record_finished(receipt)
        return receipt

    # -------------------------------------------------------------------- wait

    def wait(self, command_id: str, timeout: float | None = None) -> ExecutionReceipt:
        job = self._scheduler.wait(command_id, timeout)
        if job is None:
            raise KeyError(command_id)
        return self._receipt_for_job(job)

    def poll(self, command_id: str) -> ExecutionReceipt:
        job = self._scheduler.job(command_id)
        if job is None:
            raise KeyError(command_id)
        return self._receipt_for_job(job)

    def _receipt_for_job(self, job: Job) -> ExecutionReceipt:
        request = self._request(job.command_id)
        with self._lock:
            finished = self._receipts.get(job.command_id)
        if job.status == DONE:
            if finished is not None:
                return finished
            return self._receipt(
                request,
                ExecutionStatus.FAILED,
                failure=FailureCode.INTERNAL_ERROR,
                detail=job.error or "backend returned no receipt",
                resource_key=job.resource_key,
            )
        if job.status == CANCELLED:
            return self._receipt(
                request,
                ExecutionStatus.REJECTED,
                failure=FailureCode.CANCELLED,
                physical_effect_verified=False,
                detail="cancelled before execution",
                resource_key=job.resource_key,
            )
        if job.status == RUNNING:
            return self._receipt(
                request,
                ExecutionStatus.UNKNOWN,
                failure=FailureCode.EXECUTION_UNCERTAIN,
                detail="wait deadline expired while the command was running",
                resource_key=job.resource_key,
            )
        return self._receipt(
            request,
            ExecutionStatus.QUEUED,
            detail=f"still queued on resource {job.resource_key}",
            resource_key=job.resource_key,
        )

    # ------------------------------------------------------------------ cancel

    def cancel(self, command_id: str) -> bool:
        cancelled = self._scheduler.cancel(command_id)
        if cancelled:
            request = self._request(command_id)
            with self._lock:
                policy = self._policies[command_id]
            receipt = self._receipt(
                request,
                ExecutionStatus.REJECTED,
                failure=FailureCode.CANCELLED,
                physical_effect_verified=False,
                detail="cancelled before execution",
                resource_key=policy.resource_key,
            )
            with self._lock:
                self._receipts[command_id] = receipt
            if self._ledger is not None:
                self._ledger.record_finished(receipt)
        return cancelled

    # ------------------------------------------------------- safety / state

    def observe_state(self, state_version: int) -> None:
        """Push a monotonic revision. One client belongs to one counter epoch."""
        if type(state_version) is not int or state_version < 0:
            raise ValueError("state_version must be a non-negative integer")
        with self._lock:
            if self._state_version is None or state_version > self._state_version:
                self._state_version = state_version

    def set_fail_closed(self, reason: str) -> None:
        """Block new side-effecting submissions until an operator clears this."""
        if not reason:
            raise ValueError("fail-closed requires a reason")
        self._fail_closed_reason = reason
        if self._ledger is not None:
            self._ledger.record_event("__system__", "fail_closed", {"reason": reason})

    def clear_fail_closed(self, *, operator: str, note: str) -> None:
        if not operator or not note:
            raise ValueError("clearing fail-closed requires an operator and a note")
        self._fail_closed_reason = None
        if self._ledger is not None:
            self._ledger.record_event(
                "__system__", "fail_closed_cleared", {"operator": operator, "note": note}
            )

    @property
    def fail_closed_reason(self) -> str | None:
        return self._fail_closed_reason

    # ---------------------------------------------------------------- shutdown

    def shutdown(self, drain_timeout: float = 30.0) -> list[str]:
        """Drain the scheduler and close the backend only if nothing survived."""
        unfinished = self._scheduler.drain(drain_timeout)
        if not unfinished:
            self._backend.close()
        return unfinished

    # ---------------------------------------------------------------- helpers

    def _request(self, command_id: str) -> ActionRequest:
        with self._lock:
            return self._requests[command_id]

    def _receipt(
        self,
        request: ActionRequest,
        status: ExecutionStatus,
        *,
        failure: FailureCode | None = None,
        physical_effect_verified: bool | None = None,
        detail: str = "",
        resource_key: str = "episode",
    ) -> ExecutionReceipt:
        return ExecutionReceipt(
            episode_id=request.episode_id,
            command_id=request.command_id,
            execution_status=status,
            call_ok=status is ExecutionStatus.COMPLETED,
            physical_effect_verified=physical_effect_verified,
            failure_code=failure,
            detail=detail,
            resource_key=resource_key,
        )

    def _rejected(
        self,
        request: ActionRequest,
        failure: FailureCode,
        detail: str,
    ) -> ExecutionReceipt:
        return self._receipt(
            request,
            ExecutionStatus.REJECTED,
            failure=failure,
            physical_effect_verified=False,
            detail=detail,
            resource_key="episode",
        )

    @property
    def queue_depth(self) -> dict[str, int]:
        return {
            resource: self._scheduler.queue_depth(resource)
            for resource in ("arm", "base", "episode")
        }

    def is_running(self, resource_key: str) -> bool:
        return self._scheduler.is_running(resource_key)

    @property
    def jobs(self) -> dict[str, ActionRequest]:
        with self._lock:
            return dict(self._requests)

    def job_status(self, command_id: str) -> str | None:
        """The scheduler's state of one command: queued, running, done, cancelled.

        An interruption must leave running work alone, and that is only
        checkable if the state of a command can be read.
        """
        job = self._scheduler.job(command_id)
        return job.status if job is not None else None

    def running_count(self) -> int:
        """How many commands are executing right now.

        An interruption of the decision source leaves the physical work in
        flight, so the count has to be reportable: "the model died" and "the
        model died and the arm is still moving" are different findings.
        """
        return self._scheduler.running_count()
