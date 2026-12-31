"""Persistent RUA over a synchronous RGB/arm sensor stream. No benchmark imports."""

import contextvars
import copy
import json
import os
import queue
import re
import threading
import uuid
from pathlib import Path

import numpy as np

from agent_harness.agent.budgets import TURNS
from agent_harness.manipulation import action_review, episode, focus, grounding, part_skill, rgb
from agent_harness.manipulation.arm import Arm
from agent_harness.manipulation.depth import ExcludedContact
from agent_harness.manipulation.semantic import Semantic

from .empty_view import EmptyViewHold
from .load_evidence import LoadObserver
from .model_transport import LocalModel
from .object_tracks import ObjectTracks
from .scene_geometry import SurfaceObserver, comparable_contact
from .target_guard import TargetGuard, action_veto
from .visibility import CameraRecovery, VisibilityProbe


class _StreamClosed(episode.End):
    """Only the owner ending the sensor stream is a normal early exit."""


class Stream(episode.BrokerBackend):
    def __init__(self, turns, model):
        super().__init__(turns)
        self.model = model
        self.frames = queue.Queue()
        self.out = queue.Queue()

    def read_frame(self, seq):
        data = self.frames.get()
        if data is None:
            raise _StreamClosed
        return dict(seq=seq, data=data)

    def transact(self, stage, data):
        return self.model.transact(stage, data)

    def emit(self, action):
        self.out.put(action)


def mm(s):
    return np.rint(1000 * np.asarray(s["pos"])).astype(int).tolist()


def requested_digit(instruction, subject):
    """Only a literal, single trailing identifier in a grounded noun phrase."""
    if not subject or len(re.findall(r"\d", subject)) != 1:
        return None
    if not re.search(r"(?<!\w)" + re.escape(subject) + r"(?!\w)", instruction, re.I):
        return None
    suffix = re.fullmatch(r".*[^\W\d_]\s+#?([0-9])", subject)
    return suffix[1] if suffix else None


class Session:
    """One isolated history, ledger and measured actuator loop per episode."""

    def __init__(
        self,
        instruction,
        horizon,
        *,
        model=None,
        engine=None,
        usage=None,
        directory=None,
        turns=None,
        ramped_lift=False,
        allow_visibility_probe=False,
        allow_camera_recovery=False,
    ):
        self.instruction = instruction
        self.horizon = horizon
        self.surfaces = SurfaceObserver()
        self.object_tracks = ObjectTracks()
        self.load_observer = LoadObserver()
        self.target_guard = TargetGuard()
        self.remaining = horizon
        self.turns = int(turns if turns is not None else os.getenv("RUA_MAX_TURNS", "6"))
        if not instruction or self.turns < 1 or self.remaining < 1:
            raise ValueError("a public instruction and positive budgets are required")
        self.empty_view = EmptyViewHold.configured(horizon)
        self.path = Path(directory or os.environ["RUA_RUN_DIR"]) / uuid.uuid4().hex
        self.path.mkdir(parents=True)
        self._log_lock = threading.Lock()
        self.model = model or LocalModel(
            self.log, usage, interface=os.getenv("RUA_CONTROL_INTERFACE", "metric")
        )
        self.engine = engine if engine is not None else Semantic(os.environ["RUA_CLIP_DIR"])
        self.backend = Stream(self.turns, self.model)
        self.observer = None
        self.focus = focus.TransferFocus(instruction)
        self.probe = VisibilityProbe() if allow_visibility_probe else None
        self.camera = CameraRecovery() if allow_camera_recovery else None
        self.sim_press = os.getenv("RUA_SIM_PRESS") == "1"
        self.arm = Arm(ramped_lift=ramped_lift, allow_press=self.sim_press)
        self.arm_layout = None
        self.excluded = ExcludedContact()
        self.motion = None
        self.low = None
        self.seq = 0
        self.closed = False
        self.failed = False
        self.thread = None
        self.log("begin", instruction=instruction, horizon=horizon, turns=self.turns)

    def log(self, event, **data):
        # Serialize open through close across the planner and sensor threads.
        with self._log_lock, (self.path / "events.jsonl").open("a", encoding="utf8") as stream:
            print(json.dumps(dict(event=event, seq=self.seq, **data), allow_nan=False), file=stream)

    def _run(self):
        try:
            result = episode.run_closed_loop(
                self.backend, self.path / "ledger.sqlite", lambda: None
            )
            self.log("loop_end", reason=result.failure, receipts=len(result.receipts))
            if result.failure != TURNS or len(result.receipts) != self.turns:
                raise RuntimeError(f"unexpected planner termination: {result.failure}")
        except _StreamClosed:
            self.log("stream_closed", dispatched=len(self.backend.history))
        except Exception as exc:
            self.backend.out.put(exc)
        finally:
            self.backend.out.put(None)

    def _sense(self, s):
        data, _ = rgb.observe(s)
        tick = self.horizon - self.remaining
        surfaces = self.surfaces.observe(s, data["regions"], tick)
        if self.surfaces.motion_evidence:
            data["surface_motion"] = self.surfaces.motion_evidence
        data.update(
            instruction=self.instruction,
            control_tick=tick,
            opening_source=s.get("opening_source", "unspecified"),
            depth_available=s.get("depth_m") is not None,
            xyz_mm=mm(s),
            wrist_yaw=Arm.measured_yaw(s),
            remaining=self.remaining,
            opening_mm=round(float(s["opening"]) * 1000),
        )
        planes = part_skill.scan(s, data) if data["depth_available"] else []
        self.object_tracks.update(data)
        if isinstance(self.model, LocalModel) and self.model.structured_tools:
            from .scene_geometry import PointReader

            self.model.point_reader = None
            if data["depth_available"]:
                self.model.point_reader = PointReader(s, self.seq, tick, planes=planes)
                data["landmarks"] = self.surfaces.landmarks(s["images"][0])
        if self.sim_press:
            data["sim_press"] = True
        if self.low is not None:
            data.update(
                execution=self.arm.receipt(),
                stroke=dict(low_xyz_mm=self.low, lift_mm=data["xyz_mm"][2] - self.low[2]),
            )
        can_review = (
            self.seq < self.turns and self.remaining > 1
            and isinstance(self.model, LocalModel) and self.model.interface == "metric"
        )
        # First verify the OLD referent on the new image. A different query
        # cannot erase the last low, occluded approach or its load evidence.
        raw = copy.deepcopy(data) if can_review else None
        self.observer.enrich(s, data)
        data["load_evidence"] = self.load_observer.describe(data)
        if can_review:
            revised = self.focus.update(data, self.observer.phrases, self.model)
            if revised:
                # Rebuild visual references on the current frame. Keep the
                # sensor history, decoder, controller and original task.
                self.observer = grounding.Observer(self.engine, revised)
                data = raw
                self.observer.enrich(s, data)
                data["load_evidence"] = self.load_observer.describe(data)
                self.log("refocus", attempts=len(self.focus.attempts), phrases=revised)
            if self.focus.attempts:
                data["attempted_subjects"] = list(self.focus.attempts)
        # Independent depth measurement does not license an arbitrary RGB
        # offset. Bind a checked alternative to the subject in this frame.
        if data["depth_available"]:
            match = data.get("matches", {}).get("subject", {})
            destination = data.get("matches", {}).get("destination", {})
            for region in data["regions"]:
                m = region.get("measurement") or {}
                if m.get("finger_obstacle"):
                    region["finger_obstacle"] = True
                    region["grasp_hypotheses"] = []
                    continue
                a = m.get("alternative")
                if (
                    a and not region.get("depth_contact") and match.get("status") == "candidate"
                    and match.get("best_id") == region["id"]
                    and destination.get("best_id") != region["id"]
                    and comparable_contact(region, a)
                ):
                    prior = region.get("grasp_hypotheses", [])
                    region["grasp_hypotheses"] = [a, *(p for p in prior if p != a)][:3]
        if self.arm_layout is not None:
            data["arm_layout"] = self.arm_layout
        if getattr(self.model, "skill_backend", None) is not None:
            from .skill_backend import capture

            self.model.skill_frame = capture(data, s.get("images", ()), self.seq)
        excluded = self.excluded.mark(s, data)
        data["target_continuity"] = self.target_guard.update(data)
        avoided = grounding._destination_contacts(data)
        self.log(
            "observe",
            capabilities=action_review.evidence(data),
            surface_summary=surfaces,
            spatial_evidence=data.get("spatial_evidence"),
            regions=len(data["regions"]),
            depth_available=s.get("depth_m") is not None,
            depth_contacts=sum("depth_contact" in r for r in data["regions"]),
            obstructed_regions=sum(bool(r.get("finger_obstacle")) for r in data["regions"]),
            graspable_regions=sum(bool(r.get("grasp_hypotheses")) for r in data["regions"]),
            destination_conflicts=len(avoided),
            label_excluded=excluded,
            opening_mm=data["opening_mm"],
            matches={
                k: (v["status"], v.get("best_id")) for k, v in data.get("matches", {}).items()
            },
            identity=data.get("identity"),
            carried=data["carried"],
        )
        return data

    def _initial_arm(self, s, phrases):
        """Inspect the common view without priming the selected wrist's history."""
        from .arm_choice import choose

        if self.seq or self.low is not None or self.motion is not None:
            raise RuntimeError("arm selection is restricted to the initial observation")
        preview, _ = rgb.observe(s)
        preview.update(instruction=self.instruction, opening_mm=round(1000 * s["opening"]))
        grounding.Observer(self.engine, phrases).enrich(s, preview)
        decision = choose(s, preview)
        self.arm_layout = {
            "active": decision["selected"],
            "bases_mm": {
                side: np.rint(np.asarray(option["base_m"]) * 1000).astype(int).tolist()
                for side, option in s["arm_options"].items()
            },
        }
        if decision["selected"] != decision["initial"]:
            s = s["select_arm"](decision["selected"])
            self.load_observer = LoadObserver()
            if "pos" in s and "quat" in s and "opening" in s:
                self.load_observer.advance(s, self.horizon - self.remaining)
        self.log("arm_selection", **decision)
        return s

    def _decide(self, s):
        if self.observer is None:
            phrases = self.model.phrases(self.instruction)
            self.log("queries", phrases=phrases)
            if "arm_options" in s:
                s = self._initial_arm(s, phrases)
            self.observer = grounding.Observer(self.engine, phrases)
            context = contextvars.copy_context()
            self.thread = threading.Thread(target=context.run, args=(self._run,), daemon=True)
            self.thread.start()
        data = self._sense(s)
        if not self.seq and data["carried"] and 5 < data["opening_mm"] < 70:
            # A startup silhouette can be background. A view change must
            # not implicitly send the default opening command.
            self.arm.grip = 0
        self.backend.frames.put(data)
        action = self.backend.out.get(timeout=650)
        if isinstance(action, Exception):
            raise action
        if action is None:
            raise RuntimeError("RUA terminated without an action")
        if blocked := action_veto(data, action["skill"]):
            raise ValueError(f"unverified manipulation command: {blocked}")
        region = self.model.contact_region(self.seq, action) if isinstance(self.model, LocalModel) else None
        part = part_skill.binding(data, action)
        if part is not None:
            self.log("part_contact", control_tick=data["control_tick"], geometry=part)
        self.observer.remember(s, data, action, refined_region=region)
        self.focus.remember(action, data)
        self.log("dispatch", action=action)
        self.log("effect_requested", control_tick=data["control_tick"], **vars(action_review.effect(action)))
        self.seq += 1
        self.low = mm(s)
        label = requested_digit(self.instruction, self.observer.phrases.get("subject"))
        options = {"part": part} if part is not None else {}
        return self.arm.execute(s, action, remaining=self.remaining, requested_label=label, **options)

    def step(self, s):
        if self.failed:
            raise RuntimeError("cannot resume a failed session")
        if self.closed:
            return None
        try:
            command = self._step(s)
            if self.camera is not None and command is not None and self.motion is not None:
                self.camera.remember(s, command, drive=self.arm.grip)
            return command
        except Exception as error:
            self.failed = True
            self.log("session_error", kind=type(error).__name__)
            raise

    def _step(self, s):
        tick = self.horizon - self.remaining
        if "pos" in s and "opening" in s and "quat" in s:
            self.load_observer.advance(s, tick)
        if self.motion is not None:
            self.surfaces.advance(s, self.horizon - self.remaining)
        if self.probe is not None and not self.probe.finished:
            if self.remaining <= 0:
                self.close()
                return None
            if s["opening"] is None:
                command = self.probe.step(s)
                self.remaining -= 1
                self.log(
                    "visibility_probe", tick=self.probe.steps, remaining=self.remaining,
                    actual_mm=mm(s), delta_y_mm=round(50 * float(command[1]), 2),
                )
                return command
            self.probe.confirm(s)
            if self.probe.steps:
                self.log("visibility_acquired", steps=self.probe.steps, source=s["opening_source"])
        elif self.camera is not None and (
            s["opening"] is None or self.camera.ticks or self.camera.conflict(s, self.arm.receipt())
        ):
            if self.motion is None:
                raise ValueError("no active controller during occlusion")
            if self.remaining <= 0:
                self.close()
                return None
            try:
                command = self.camera.step(s, self.arm.receipt())
            except ValueError:
                self.log("visibility_aborted", evidence=self.camera.evidence())
                raise
            if command is not None:
                self.arm.visibility_tick()
                self.remaining -= 1
                self.log(
                    "visibility_recovery", remaining=self.remaining, tick=self.camera.ticks,
                    source=s["opening_source"], actual_mm=mm(s), retracing=bool(np.any(command)),
                    unexpected_closure=self.camera.unexpected_closure,
                    osc=command.tolist(),
                )
                return command
            self.log("visibility_restored", ticks=self.camera.ticks, retreated=self.camera.retreated,
                     evidence=self.camera.evidence())
            if self.camera.retreated:
                self.motion.close()
                self.motion = None
                self.arm.interrupt_for_visibility(s, self.camera.evidence())
                self.log("motion", receipt=self.arm.receipt(), low_xyz_mm=self.low)
            self.camera.clear()
        elif self.probe is not None and s["opening"] is None:
            raise ValueError("opening lost after initialization")
        if self.motion is not None:
            self.excluded.advance(s)
            here = mm(s)
            if here[2] < self.low[2]:
                self.low = here
            try:
                osc = self.motion.send(s)
            except StopIteration:
                self.log("motion", receipt=self.arm.receipt(), low_xyz_mm=self.low)
                self.motion = None
            else:
                if tick % 5 == 0 and s.get("depth_m") is not None:
                    partial = dict(control_tick=tick, regions=[])
                    part_skill.scan(s, partial, observe_only=True)
                    self.object_tracks.update(partial, parts_only=True)
                self.remaining -= 1
                return osc
        if self.remaining <= 1 or self.seq >= self.turns:
            # The unchanged loop reads a post-action snapshot before deciding
            # that it has exhausted its turn budget. Never issue an extra call.
            if self.remaining == 1 and self.seq < self.turns:
                # Only a single wait(1) is possible. It cannot form a valid
                # comparison. Leave the unused control tick in the ledger.
                self.log("budget_tail", remaining=1)
            final = self._sense(s) if self.observer is not None else None
            if self.seq >= self.turns:
                self.backend.frames.put(final)
            self.close()
            return None
        if self.empty_view is not None and not self.seq and self.probe is None:
            dwell = self.empty_view
            command = dwell.step(s, self.remaining)
            if command is not None:
                self.remaining -= 1
                self.log("empty_view_hold", tick=dwell.steps, remaining=self.remaining)
                return command
            self.empty_view = None
            self.log("empty_view_exit", steps=dwell.steps, reason=dwell.reason, remaining=self.remaining)
        self.motion = self._decide(s)
        self.remaining -= 1
        return next(self.motion)

    def close(self):
        if not self.closed:
            self.closed = True
            self.backend.frames.put(None)
            if self.thread:
                self.thread.join(timeout=4)
                if self.thread.is_alive():
                    raise TimeoutError("RUA did not close its tool client")
            # Native termination may leave a control without a subsequent
            # sensor frame. Do not advance the generator or infer its effect.
            if self.motion is not None:
                self.log(
                    "motion_unverified",
                    stage=self.arm.receipt().get("stage"),
                    reason="no_terminal_observation",
                )
            pending_error = None
            while not self.backend.out.empty():
                failure = self.backend.out.get_nowait()
                if isinstance(failure, Exception):
                    pending_error = failure
                    self.failed = True
                    break
            self.log("end", remaining=self.remaining, failed=self.failed)
            if pending_error is not None:
                raise pending_error
