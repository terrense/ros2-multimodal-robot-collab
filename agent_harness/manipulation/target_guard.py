"""Keep semantic choices and geometric continuity independent within one session."""

import math

from . import compact
from .object_tracks import MAX_LINK_MM


class TargetGuard:
    """Prevent a one-frame switch to a lookalike at another location.

    IDs come from registered measurements. Never carry a pixel or the index
    of a proposal across frames. This check can veto, never promote a match.
    """

    def __init__(self):
        self._locked = None
        self._last_xyz = None
        self._phrase = ""
        self._pending = None
        self._last_update = -1
        self._decision = None

    def update(self, data):
        tick = data["control_tick"]
        if tick < self._last_update:
            raise ValueError("out-of-order target observation")
        if tick == self._last_update:
            return dict(self._decision)
        self._last_update = tick
        role = data.get("matches", {}).get("subject") or {}
        subject = (data.get("language") or {}).get("subject", "")
        selected = next(
            (r for r in data["regions"] if r["id"] == role.get("best_id") and role.get("status") == "candidate"),
            None,
        )
        track = (selected or {}).get("track") or {}
        fresh = track.get("tick") == tick
        candidate = track.get("track_id") if fresh else None
        motion = data.get("execution") or {}
        if (
            motion.get("skill") == "release" and motion.get("status") == "reached"
            and data["opening_mm"] >= 70 and not data.get("carried")
        ):
            # A completed withdrawal ends this binding. It does not score the transfer.
            self._locked = self._pending = None
            self._last_xyz = None
            self._phrase = ""
        visible = set()
        for region in [*data["regions"], *data.get("observed_parts", [])]:
            ref = region.get("track") or {}
            if ref.get("tick") == tick and ref.get("track_id") is not None:
                visible.add(ref["track_id"])
                if ref["track_id"] == self._locked:
                    self._last_xyz = tuple(region["measurement"]["xyz_mm"])

        def record(status, block=False):
            self._decision = dict(
                status=status, tick=tick, expected_id=self._locked, observed_id=candidate,
                expected_visible=self._locked in visible, block_new_contact=block,
            )
            if not block:
                self._pending = None
            return dict(self._decision)

        if self._locked is None:
            if track.get("status") == "ambiguous":
                return record("ambiguous_target", True)
            if not fresh or candidate is None or not subject:
                return record("no_registered_target")
            self._locked, self._phrase = candidate, subject
            self._last_xyz = tuple(selected["measurement"]["xyz_mm"])
            return record("first_association")
        if compact.hold_state(data) == "supported" or motion.get("contact_only"):
            return record("verify_current_load", True)
        if not fresh or candidate is None or not subject or track.get("status") == "ambiguous":
            self._pending = None
            return record("reacquire_target", True)
        same = candidate == self._locked and self._phrase == subject
        if same and track.get("status") == "continuous":
            return record("continuous")
        if not same and self._locked in visible and self._phrase == subject:
            self._pending = None
            return record("different_visible_object", True)
        xyz = tuple(selected["measurement"]["xyz_mm"])
        # A new track cannot prove identity by merely staying still at a
        # distant site. Apply the same maximum link length as ObjectTracks.
        if not same and self._phrase == subject and math.dist(self._last_xyz, xyz) > MAX_LINK_MM:
            self._pending = None
            return record("unexplained_displacement", True)
        if (
            self._pending == (candidate, subject) and track.get("status") == "continuous"
            and data["opening_mm"] >= 70 and not data.get("carried")
            and compact.hold_state(data) == "unconfirmed"
            and (data.get("load_evidence") or {}).get("status") not in ("conflict", "supported")
        ):
            self._locked, self._phrase = candidate, subject
            self._last_xyz = xyz
            return record("reconfirmed")
        self._pending = (candidate, subject)
        return record("verify_reappearance" if same else "confirm_changed_target", True)


def contact_veto(data):
    guard = data.get("target_continuity") or {}
    if guard.get("block_new_contact") or guard and guard.get("tick") != data.get("control_tick"):
        return "reacquire_target"
    evidence = data.get("load_evidence") or {}
    if evidence.get("status") in ("supported", "conflict"):
        return "verify_load"
    role = (data.get("matches") or {}).get("subject") or {}
    if role.get("status") == "candidate" and any(
        r["id"] == role.get("best_id") and r.get("contact_rejected") for r in data.get("regions", ())
    ):
        return "reacquire_geometry"
    return None


def action_veto(data, skill):
    if skill in {"grasp", "press", "close"}:
        return contact_veto(data)
    evidence = (data.get("load_evidence") or {}).get("status")
    if skill in {"open", "release"} and evidence == "conflict":
        return "verify_load"
    if skill == "open" and evidence == "supported":
        return "use_checked_release"
    return None
