"""Small, episode-local plans. Only sensor receipts can change execution evidence.

The planner supplies text spans and a proposed test, never a score or a success
flag. The original instruction accompanies every plan. It remains authoritative
when a short plan omits a clause or the visual query changes.
"""

import re
from dataclasses import dataclass, field, replace

from .arm_choice import instruction_arm

CHECKS = ("identity", "contact", "motion", "relative_pose", "state_change", "count", "unknown")
FIELDS = ("part", "effect", "verify", "constraints", "pending")
MAX_REVISIONS = 2
MAX_SPANS = 3
MAX_SPAN = 80

PROMPT = (
    " Keep the whole goal. Separate the acting arm from objects and locations. "
    "Subject is the manipulated object, part is the immediate control/contact surface, "
    "destination is a receiver or place, never an effector. Effect is the first desired "
    "change. Pick the public observation needed to verify it. Preserve quantities, order, "
    "conditions and prohibitions in constraints. List later effects in pending, in order. "
    "Use short EXACT quotes from the instruction for part, effect, constraints and pending. "
    "Use empty strings and arrays if absent. No completion claims."
)

GUIDANCE = (
    " Use task_plan as a hypothesis. Respect ordering and constraints in the original "
    "instruction. Address the challenge before retrying. Arrival, release and prior "
    "attempts do not establish the requested effect."
)

# Generic grammatical evidence, not a task vocabulary. Preserve quantities even
# when a small language model returns an empty list of constraints.
_QUANTITY = re.compile(
    r"(?<!\w)(?:\d+(?:[./]\d+)?%?|both|all|each|one|two|three|four|five|six|seven|"
    r"eight|nine|ten|half|quarter)(?:-[a-z]+)?(?!\w)", re.I
)
_EFFECTOR = re.compile(
    r"\b(?:left|right)[ -]+(?:robot(?:ic)?[ -]+)?(?:arm|hand(?![ -]+side)|gripper)\b",
    re.I,
)


def extend(schema):
    """Augment the existing single language call, without a second planning pass."""
    span = {"type": "string", "maxLength": MAX_SPAN}
    spans = {"type": "array", "maxItems": MAX_SPANS, "items": span}
    schema["properties"].update(
        part=span, effect=span, verify={"type": "string", "enum": list(CHECKS)},
        constraints=spans, pending=spans,
    )
    schema["required"].extend(FIELDS)


def _quote(instruction, value):
    if not isinstance(value, str) or len(value) > MAX_SPAN:
        raise ValueError("invalid plan span")
    value = value.strip().lower()
    if not value:
        return ""
    match = re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", instruction.lower())
    return value if match else ""


def _spans(instruction, values):
    if not isinstance(values, list) or len(values) > MAX_SPANS:
        raise ValueError("invalid plan list")
    return tuple(dict.fromkeys(q for v in values if (q := _quote(instruction, v))))


def _entity(instruction, value):
    span = _quote(instruction, value)
    if _EFFECTOR.search(span) or (
        span in ("arm", "hand", "gripper") and instruction_arm(instruction)
    ):
        return ""
    return span


def _actor_hint(instruction):
    """A language annotation only. Arm selection still uses the full instruction."""
    # A quantity or a prohibition in a later clause need not describe the
    # effector. Do not infer a side if multiple effectors are mentioned.
    if len(_EFFECTOR.findall(instruction)) != 1:
        return None
    clause = next(t for t in re.split(r"[,.;]", instruction) if _EFFECTOR.search(t))
    return instruction_arm(clause)


@dataclass(frozen=True)
class PlanStep:
    subject: str
    destination: str
    intent: str
    part: str = ""
    effect: str = ""
    verify: str = "unknown"
    constraints: tuple = ()
    pending: tuple = ()

    @classmethod
    def extract(cls, instruction, query, extras):
        if extras and set(extras) != set(FIELDS):
            raise ValueError("incomplete task plan")
        verify = extras.get("verify", "unknown")
        if verify not in CHECKS:
            raise ValueError("unknown verification test")
        return cls(
            subject=_entity(instruction, query["subject"]),
            destination=_entity(instruction, query["destination"]),
            intent=query["intent"],
            part=_entity(instruction, extras.get("part", "")),
            effect=_quote(instruction, extras.get("effect", "")),
            verify=verify,
            constraints=_spans(instruction, extras.get("constraints", [])),
            pending=_spans(instruction, extras.get("pending", [])),
        )

    def query(self):
        # Operate on a visible control, while retaining the affected object in
        # the plan. A free object's grasp point does not redefine its identity.
        at_part = self.part and self.intent in ("push", "pull", "press", "rotate")
        return dict(subject=self.part if at_part else self.subject,
                    destination=self.destination, intent=self.intent)


@dataclass
class TaskPlan:
    instruction: str
    step: PlanStep
    revision: int = 0
    progress: str = "unverified"
    challenge: str = "inspect_target"
    attempts: list = field(default_factory=list)
    evidence: dict = field(default_factory=dict)
    _remaining: int | None = None
    _failures: int = 0
    _requests: int = 0

    def context(self):
        return dict(
            revision=self.revision,
            active=self.step.query(),
            actor=_actor_hint(self.instruction),
            object=self.step.subject,
            part=self.step.part,
            effect=self.step.effect,
            verify=self.step.verify,
            constraints=list(self.step.constraints),
            quantities=[m.group() for m in _QUANTITY.finditer(self.instruction)][:6],
            pending=list(self.step.pending),
            progress=self.progress,
            challenge=self.challenge,
            attempts_unverified=list(self.attempts),
            evidence=dict(self.evidence),
        )

    def observe(self, data):
        """Bind evidence only after current-frame visual association.

        A match identifies a candidate. The status of an attempted interaction
        is independent of which object the camera currently sees.
        """
        m = data.get("execution") or {}
        measured = m.get("motion_evidence") or {}
        self.evidence = {
            "tick": data.get("control_tick"),
            "target_continuity": (data.get("target_continuity") or {}).get("status"),
            "load_check": (data.get("load_evidence") or {}).get("next_check"),
            "match": (data.get("matches", {}).get("subject") or {}).get("status", "unknown"),
            "identity": (data.get("identity") or {}).get("status", "unknown"),
            **{k: measured[k] for k in ("load", "co_motion", "fault", "next_check") if k in measured},
        }

    def review(self, data, *, released=False):
        """Consume one post-action frame and return a bounded request for revision.

        A high-level attempt can include multiple sensor ticks. A repeated read
        of the same frame must not register a second failure. A free move leaves
        earlier contact failures in force until new physical evidence arrives.
        """
        m = data.get("execution") or {}
        remaining = data.get("remaining")
        if (
            type(remaining) is not int or remaining <= 0
            or self._remaining is not None and remaining >= self._remaining
            or type(m.get("steps")) is not int or m["steps"] <= 0
        ):
            return None
        self._remaining = remaining
        if released:
            self.progress, self.challenge = "transfer_unverified", "verify_effect"
            subject = self.step.query()["subject"]
            if subject and subject not in self.attempts and len(self.attempts) < 4:
                self.attempts.append(subject)
            self._failures = 0
            return None

        skill, status = m.get("skill"), m.get("status")
        measured = m.get("motion_evidence") or {}
        if m.get("transport_gap_lost") or m.get("contact_lost") or measured.get("load") == "gap_lost":
            self.progress, self.challenge = "interrupted", "reacquire"
            self._failures = 0
            return None
        if status == "reached":
            if skill == "grasp":
                self.progress, self.challenge = "contact_only", "verify_effect"
                self._failures = 0
            elif skill in ("release", "press", "close") or m.get("contact_only"):
                self.progress, self.challenge = "effect_unverified", "verify_effect"
                self._failures = 0
            return None
        self.progress = "interrupted"
        if (
            m.get("stage") == "descend" and m.get("status") == "blocked"
            and (data.get("identity") or {}).get("status") == "uncertain"
            and m.get("actual_mm") and m["actual_mm"][2] < 180
        ):
            # Keep the same visual referent while the hand can occlude the target.
            self.challenge = "reacquire"
            return None
        if any(m.get(k) for k in (
            "visibility_retreat", "finger_obstacle", "track_expired", "track_ambiguous",
        )):
            self.challenge = "reacquire"
            return None
        if skill not in ("grasp", "press") or status not in ("blocked", "timeout", "empty_closure"):
            self.challenge = "inspect_target"
            return None
        self.challenge = "change_contact" if status == "empty_closure" else "change_approach"
        self._failures += 1
        # Never erase a potentially loaded observer or a contact constraint.
        gap = data.get("opening_mm")
        if (
            self._requests >= MAX_REVISIONS or self._failures < 2
            or m.get("contact_only") or m.get("opening_mm") != gap
            or type(gap) is not int or data.get("carried") is not False
            or (data.get("identity") or {}).get("status") in ("supported", "mismatch")
            or not (gap >= 70 and m.get("grip_changed") is False
                    or status == "empty_closure" and m.get("stage") == "close" and 0 <= gap <= 5)
        ):
            return None
        self._requests += 1
        self._failures = 0
        self.observe(data)
        previous = self.context()
        return {
            "previous": previous,
            "last_motion": {
                k: m[k] for k in ("skill", "stage", "status", "target_mm", "actual_mm", "opening_mm")
                if k in m
            },
            "check": measured.get("next_check"),
        }

    def revise(self, step):
        # A replan may change the proposed means, never silently erase earlier
        # obligations or mark them fulfilled. Original words stay in every call.
        self.step = replace(
            step,
            constraints=tuple(dict.fromkeys((*self.step.constraints, *step.constraints)))[:MAX_SPANS],
            pending=tuple(dict.fromkeys((*self.step.pending, *step.pending)))[:MAX_SPANS],
        )
        self.revision += 1
        self.evidence.clear()
        self._failures = 0
