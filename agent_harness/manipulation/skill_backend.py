"""Optional C lane: an external skill can suggest one checked action per observation.

Only a provider explicitly supplied by the embedding application is visible. No
remote service, raw actuator channel or success callback is created here.
"""

from dataclasses import dataclass
from typing import Protocol
from uuid import uuid4


@dataclass(frozen=True)
class SkillSpec:
    name: str
    accepts_subgoal: bool
    skills: tuple[str, ...]


@dataclass(frozen=True)
class PublicFrame:
    token: str
    tick: int
    seq: int
    instruction: str
    arm: str | None
    xyz_mm: tuple[int, int, int]
    gap_mm: int
    opening_source: str
    remaining: int
    rgb: tuple[tuple[tuple[int, int, int], bytes], ...]


@dataclass(frozen=True)
class SkillOffer:
    token: str
    tool: str
    dx: int = 0
    dy: int = 0
    dz: int = 0
    dyaw: int = 0


class SkillBackend(Protocol):
    spec: SkillSpec

    def suggest(self, frame: PublicFrame, *, subgoal: str | None, tools: tuple[str, ...]) -> SkillOffer:
        """Return one public tool proposal, never an uninterruptible actuator sequence."""
        ...


def capture(data, images, seq):
    # Detached bytes, not a live image or simulator handle.
    rgb = []
    for im in images:
        if im.ndim != 3 or im.shape[2] != 3 or str(im.dtype) != "uint8":
            raise ValueError("expected uint8 RGB")
        rgb.append((tuple(im.shape), im.tobytes()))
    return PublicFrame(
        uuid4().hex, data["control_tick"], seq, data["instruction"],
        (data.get("arm_layout") or {}).get("active"), tuple(data["xyz_mm"]),
        data["opening_mm"], data["opening_source"], data["remaining"], tuple(rgb),
    )


def offered(model, request, anchors):
    provider = getattr(model, "skill_backend", None)
    frame = getattr(model, "skill_frame", None)
    if provider is None or frame is None:
        return ()
    data = request["view"]["data"]
    if (
        frame.seq != request["view"]["seq"] or frame.tick != data.get("control_tick")
        or frame.instruction != data["instruction"] or frame.remaining != data["remaining"]
        or frame.xyz_mm != tuple(data["xyz_mm"]) or frame.gap_mm != data["opening_mm"]
        or frame.arm != (data.get("arm_layout") or {}).get("active")
    ):
        return ()
    return tuple(k for k, (_, action) in anchors.items() if action["skill"] in provider.spec.skills)


def consult(model, request, anchors):
    available = offered(model, request, anchors)
    if not available:
        raise ValueError("no current skill frame")
    provider = model.skill_backend
    frame = model.skill_frame
    model.skill_frame = None
    goal = (request.get("task_plan") or {}).get("effect") if provider.spec.accepts_subgoal else None
    result = provider.suggest(frame, subgoal=goal, tools=available)
    if (
        not isinstance(result, SkillOffer) or result.token != frame.token
        or result.tool not in available or not isinstance(result.tool, str)
        or any(type(n) is not int for n in (result.dx, result.dy, result.dz, result.dyaw))
    ):
        raise ValueError("invalid or stale skill result")
    model.log("skill_offer", backend=provider.spec.name, tool=result.tool, tick=frame.tick)
    return {k: getattr(result, k) for k in ("tool", "dx", "dy", "dz", "dyaw")}
