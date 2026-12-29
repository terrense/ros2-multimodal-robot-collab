"""The closed loop: observe one snapshot, decide one action, read the receipt.

Phase 5 composes the earlier phases. The rules below are not stylistic; each
one closes a failure mode found in the audit:

- one action per decision (a plan is a macro, not a list of actions);
- ``unknown`` stops the episode and is never resubmitted;
- a policy's success claim never becomes the episode verdict;
- finishing with a non-terminal receipt is ``premature_finish``;
- ``cancel`` requests policy cancellation and leaves physical work alone.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

from agent_harness.contracts import (
    ActionRequest,
    CapabilityRegistry,
    ExecutionReceipt,
    ExecutionStatus,
    ObservationSnapshot,
    StaleSnapshot,
    TaskOutcome,
    UnsupportedCapability,
    new_command_id,
)
from agent_harness.runtime.client import ToolClient
from agent_harness.runtime.snapshots import model_view

from .budgets import Budgets
from .conditions import DEFAULT_CONDITION, LoopCondition
from .policy import Decide, EpisodeResult, Finish, Interrupted, Policy, wall_clock

#: The scheduler's job states, as strings.
DONE = "done"
CANCELLED = "cancelled"

_TERMINAL = frozenset(
    {ExecutionStatus.COMPLETED, ExecutionStatus.FAILED, ExecutionStatus.REJECTED}
)


def _receipt_summary(receipt: ExecutionReceipt) -> dict[str, Any]:
    """What the policy is told about the last command.

    The essentials, not the whole receipt: what happened, why, and whether the
    physical effect was verified. `physical_effect_verified` is included
    because `None` and `False` mean different things -- "nobody checked" and
    "checked, and it did not happen" -- and a policy that cannot tell them
    apart will treat a refusal as a success.
    """
    failure = receipt.failure_code
    return {
        "execution_status": receipt.execution_status.value,
        "call_ok": receipt.call_ok,
        "physical_effect_verified": receipt.physical_effect_verified,
        "failure_code": failure.value if failure is not None else None,
        "detail": receipt.detail,
    }


class ClosedLoop:
    def __init__(
        self,
        *,
        policy: Policy,
        client: ToolClient,
        registry: CapabilityRegistry,
        observe: Callable[[], ObservationSnapshot | None],
        episode_id: str,
        max_snapshot_age_s: float = 1.0,
        budgets: Budgets | None = None,
        now: Callable[[], float] = wall_clock,
        outcome_source: Callable[[], TaskOutcome] | None = None,
        max_observe_wait_s: float = 2.0,
        observe_interval_s: float = 0.05,
        condition: LoopCondition | None = None,
        platform: str = "ros2",
        wait_poll_s: float = 0.02,
    ) -> None:
        self._policy = policy
        self._client = client
        self._registry = registry
        self._observe = observe
        self._episode_id = episode_id
        self._max_age = max_snapshot_age_s
        self._budgets = budgets or Budgets()
        self._now = now
        self._outcome_source = outcome_source
        self._max_observe_wait = max_observe_wait_s
        self._observe_interval = observe_interval_s
        #: The named evaluation condition. See `agent_harness/agent/conditions.py`.
        self._condition = condition or DEFAULT_CONDITION
        self._platform = platform
        self._cancelled = threading.Event()
        self._cancel_reason: str | None = None
        self._interrupt_event = threading.Event()
        self._interrupt_reason: str | None = None
        self._wait_poll_s = wait_poll_s
        self._last_receipt: ExecutionReceipt | None = None

    # ------------------------------------------------------------------ run

    def run(self, task: str = "") -> EpisodeResult:
        del task  # the task text belongs to the prompt, not to execution
        self._policy.reset()
        self._cancelled.clear()
        self._cancel_reason = None
        started = self._now()
        receipts: list[ExecutionReceipt] = []
        turns = 0
        view = self._view()

        while True:
            if self._cancelled.is_set():
                return self._result(
                    TaskOutcome(success=False, accepted=True, failure_category="cancelled"),
                    receipts=receipts,
                    turns=turns,
                    started=started,
                    failure="cancelled",
                )

            if self._interrupt_event.is_set():
                # Somebody interrupted the decision source from outside. The
                # physical work in flight is left alone.
                return self._interrupted_outcome(receipts, turns, started)

            reason = self._budgets.exceeded(
                turns=turns,
                tokens=self._policy.tokens_used(),
                elapsed_s=self._now() - started,
            )
            if reason is not None:
                return self._result(
                    TaskOutcome(success=None, accepted=True, failure_category=reason),
                    receipts=receipts,
                    turns=turns,
                    started=started,
                    failure=reason,
                )

            if view is None:
                view = self._await_view()
                if view is None:
                    return self._result(
                        TaskOutcome(success=None, accepted=True, failure_category="no_observation"),
                        receipts=receipts,
                        turns=turns,
                        started=started,
                        failure="no_observation",
                    )
                continue

            # Capture before handing the mutable model view to policy code.
            # A second observe() here would consume the next sensor frame.
            decision_version = view["state_version"]
            try:
                decision = self._policy.decide(view)
            except Interrupted as error:
                # The decision source died. Whatever is physically in flight
                # keeps running -- the loop does not stop it -- and the
                # episode's outcome is unknown rather than failed.
                return self._interrupted_result(receipts, turns, started, str(error))
            if isinstance(decision, Finish):
                return self._finish(decision, receipts, turns, started)
            if not isinstance(decision, Decide):
                # P5-R1: one action per decision; a list is a policy bug.
                return self._result(
                    TaskOutcome(success=False, accepted=True, failure_category="invalid_decision"),
                    receipts=receipts,
                    turns=turns,
                    started=started,
                    failure="invalid_decision",
                )

            if self._cancelled.is_set():
                # Cancellation between deciding and submitting stops the action
                # before it reaches the robot.
                return self._result(
                    TaskOutcome(success=False, accepted=True, failure_category="cancelled"),
                    receipts=receipts,
                    turns=turns,
                    started=started,
                    failure="cancelled",
                )

            if self._interrupt_event.is_set():
                # The decision source died between deciding and submitting. The
                # action is not dispatched: nobody is left to authorise it.
                return self._interrupted_result(
                    receipts, turns, started, self._interrupt_reason or "interrupted"
                )

            receipt = self._execute(decision, decision_version)
            if receipt is None:
                if self._interrupt_event.is_set():
                    # The command is still running; the episode ends without it.
                    return self._interrupted_result(
                        receipts, turns, started, self._interrupt_reason or "interrupted"
                    )
                if self._cancelled.is_set():
                    return self._result(
                        TaskOutcome(success=False, accepted=True, failure_category="cancelled"),
                        receipts=receipts,
                        turns=turns,
                        started=started,
                        failure="cancelled",
                    )
                return self._result(
                    TaskOutcome(success=False, accepted=True, failure_category="invalid_capability"),
                    receipts=receipts,
                    turns=turns,
                    started=started,
                    failure="invalid_capability",
                )

            receipts.append(receipt)
            turns += 1
            self._last_receipt = receipt
            self._policy.consume(receipt.to_dict())

            if receipt.execution_status is ExecutionStatus.UNKNOWN:
                # P5-R2: an unknown physical effect is never resubmitted.
                return self._result(
                    TaskOutcome(success=None, accepted=True, failure_category="execution_uncertain"),
                    receipts=receipts,
                    turns=turns,
                    started=started,
                    failure="unknown_outcome",
                )
            view = self._view()

    # ------------------------------------------------------------- helpers

    def cancel(self, reason: str = "cancelled") -> None:
        """Request policy cancellation. Running commands are not touched."""
        self._cancel_reason = reason
        self._cancelled.set()

    def interrupt(self, reason: str = "interrupted") -> None:
        """Record that the decision source died.

        Distinct from `cancel`: a cancellation is a decision somebody asked
        for, an interruption is the absence of one. Neither touches physical
        work that is already running.
        """
        self._interrupt_reason = reason
        self._interrupt_event.set()

    def _interrupted_result(
        self,
        receipts: list[ExecutionReceipt],
        turns: int,
        started: float,
        detail: str,
    ) -> EpisodeResult:
        """The episode ended because the decision source stopped deciding.

        Success is `None` (unknown), not `False`: the episode never finished,
        and a command that was in flight may still complete. The detail says
        so, because "the model died" and "the task failed" are different
        findings and must not be reported as one.
        """
        note = f"interrupted: {detail}" if detail else "interrupted"
        in_flight = self._in_flight()
        if in_flight:
            note += f"; {in_flight} command(s) may still be running"
        return self._result(
            TaskOutcome(
                success=None,
                accepted=True,
                failure_category="interrupted",
                detail=note,
            ),
            receipts=receipts,
            turns=turns,
            started=started,
            failure="interrupted",
        )

    def _interrupted_outcome(
        self,
        receipts: list[ExecutionReceipt],
        turns: int,
        started: float,
    ) -> EpisodeResult:
        return self._interrupted_result(receipts, turns, started, self._interrupt_reason or "interrupted")

    def _in_flight(self) -> int:
        """How many commands may still be running.

        The count matters: an interruption leaves physical work in flight, and
        saying so is the difference between "the model died" and "the model
        died and the arm is still moving".
        """
        counter = getattr(self._client, "running_count", None)
        if counter is None:
            return 0
        try:
            return int(counter())
        except Exception:  # noqa: BLE001 - a client without the view is not a failure
            return 0

    def _execute(self, decision: Decide, state_version: int) -> ExecutionReceipt | None:
        try:
            self._registry.require(decision.capability, self._platform)
        except UnsupportedCapability:
            return None
        request = ActionRequest(
            episode_id=self._episode_id,
            command_id=new_command_id(),
            capability=decision.capability,
            arguments=dict(decision.arguments),
            state_version=state_version,
        )
        submitted = self._client.submit(request)
        if submitted.execution_status is ExecutionStatus.QUEUED:
            return self._wait_for_receipt(request.command_id)
        return submitted

    def _wait_for_receipt(self, command_id: str) -> ExecutionReceipt | None:
        """Wait for a receipt without holding an interrupted episode hostage.

        A command that takes thirty seconds must not keep the episode alive for
        thirty seconds after the decision source died. The wait checks the
        interruption between short polls, so the episode can end while the
        physical work is still in flight -- and the report can then say how
        much of it there was.

        Returns None when the episode was interrupted or cancelled while
        waiting: the command keeps running, and the episode says so.
        """
        while True:
            status = self._client.job_status(command_id)
            if status in (DONE, CANCELLED):
                return self._client.poll(command_id)
            if self._interrupt_event.is_set() or self._cancelled.is_set():
                return None
            self._cancelled.wait(self._wait_poll_s)

    def _view(self) -> dict | None:
        """The view the policy decides from, shaped by the condition.

        Three things are conditional, and each one is a single switch:

        * the freshness gate refuses a snapshot that has gone stale;
        * the receipt tells the policy what the last command did;
        * the recovery block lists the operations it may choose from.

        Hiding the outcome has to hide the environment's own report as well as
        the injected receipt. On L1 the observation carries `last_result`, so
        hiding only the receipt would leave the answer visible and the
        ablation would measure nothing.
        """
        snapshot = self._observe()
        if snapshot is None:
            return None
        try:
            if self._condition.freshness_gate:
                view = model_view(snapshot, now_s=self._now(), max_age_s=self._max_age)
            else:
                # The gate is off: an old snapshot is still usable, which is
                # what this condition is meant to measure.
                view = model_view(snapshot)
        except StaleSnapshot:
            return None

        payload = view.get("payload")
        if isinstance(payload, dict):
            if not self._condition.receipts_visible:
                payload.pop("last_result", None)
            else:
                payload.pop("receipt", None)
        if self._condition.receipts_visible and self._last_receipt is not None:
            if isinstance(payload, dict):
                payload["receipt"] = _receipt_summary(self._last_receipt)
        if self._condition.recovery_visible:
            view["capabilities"] = self._registry.describe_for(self._platform)
        return view

    def _await_view(self) -> dict | None:
        """Wait for a usable view, bounded by *real* time.

        The deadline is measured against the monotonic clock, not the injected
        one. With `use_sim_time` the simulation clock stops when Gazebo is
        paused or the simulation is not running, and a deadline measured
        against it would never be reached -- the loop would spin forever
        instead of reporting that there is no observation.
        """
        deadline = time.monotonic() + self._max_observe_wait
        while time.monotonic() < deadline:
            self._cancelled.wait(self._observe_interval)
            view = self._view()
            if view is not None:
                return view
        return None

    def _finish(
        self,
        finish: Finish,
        receipts: list[ExecutionReceipt],
        turns: int,
        started: float,
    ) -> EpisodeResult:
        outcome = (
            self._outcome_source()
            if self._outcome_source is not None
            else TaskOutcome(success=None, accepted=True)
        )
        failure: str | None = None
        last = receipts[-1] if receipts else None

        if finish.claimed_success:
            if last is None or last.execution_status not in _TERMINAL:
                failure = "premature_finish"
                outcome = TaskOutcome(
                    success=False, accepted=True, failure_category=failure
                )
            elif outcome.success is not True:
                # The environment did not confirm; the claim is not a verdict.
                failure = "false_success"
                outcome = TaskOutcome(
                    success=False, accepted=True, failure_category=failure
                )

        result = self._result(
            outcome, receipts=receipts, turns=turns, started=started, failure=failure
        )
        result.finish = finish
        result.claimed_success = finish.claimed_success
        return result

    def _result(
        self,
        outcome: TaskOutcome,
        *,
        receipts: list[ExecutionReceipt],
        turns: int,
        started: float,
        failure: str | None,
    ) -> EpisodeResult:
        return EpisodeResult(
            outcome=outcome,
            turns=turns,
            receipts=[receipt.to_dict() for receipt in receipts],
            failure=failure,
            budgets={
                **self._budgets.as_dict(),
                "turns_used": turns,
                "tokens_used": self._policy.tokens_used(),
                "elapsed_s": round(self._now() - started, 3),
            },
        )
