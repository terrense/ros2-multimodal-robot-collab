"""Public evidence about the aperture, independent of target identity.

A clear projected gap is not proof of an empty hand. Require a continuous
measured aperture, two visible pads and parallax. A plausible load requires
the interior depth returns to travel with the hand. Never clear hold guards
or infer task success in this observer.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from . import rig

_WINDOW = 6
_DIRECT = "measured_gap"


@dataclass(frozen=True)
class _Sample:
    tick: int
    source: str
    gap: int | None
    xyz: np.ndarray
    rotation: np.ndarray
    depth: str = "unavailable"
    fingers: int = 0
    rays: int = 0
    patch: np.ndarray | None = None


def _project(world):
    """Same pixel-centre convention as depth._points. Positions are in mm."""
    cam = (world - np.asarray(rig.CAM) * 1000) @ np.asarray(rig.ROT)
    if (cam[:, 2] >= -1).any():
        return None
    pixel = (0.5 + cam[:, :2] / cam[:, 2:] / rig.SPAN) * 256 - 0.5
    if (pixel < 4).any() or (pixel > 251).any():
        return None
    return np.rint(pixel).astype(int), -cam[:, 2]


def _returns(depth, pixel):
    uv = (0.5 - (pixel + 0.5) / 256) * rig.SPAN
    rays = np.column_stack((uv, -np.ones(len(pixel)))) @ np.asarray(rig.ROT).T
    distance = depth[pixel[:, 1], pixel[:, 0]].astype(float) * 1000
    valid = np.isfinite(distance) & (distance > 0) & (distance < 20000) & (rays[:, 2] < -0.01)
    cloud = np.asarray(rig.CAM) * 1000 + rays * np.where(valid, distance, 0)[:, None]
    return cloud, distance, valid


def _aperture(depth, xyz, rotation, gap):
    """Inspect only observed rays between the pads and two small pad patches."""
    if depth is None or depth.shape != (256, 256) or depth.dtype != np.float32 or gap < 24:
        return ()
    eye = np.asarray(rig.CAM) * 1000 - xyz
    # An end-on view cannot distinguish a pad face from the aperture.
    if abs(eye @ rotation[:, 1]) > 0.45 * np.linalg.norm(eye):
        return ("occluded",)
    edge = gap / 2 - 10
    targets = (
        xyz
        + np.array([[0, y, z] for y in np.linspace(-edge, edge, 5) for z in (-8, 0, 8)])
        @ rotation.T
    )
    pads = xyz + np.array([[-1], [1]]) * gap / 2 * rotation[:, 1]
    projection = _project(np.vstack((pads, targets)))
    if projection is None:
        return ("occluded",)
    pixel, expected = projection
    offsets = np.mgrid[-4:5, -4:5].reshape(2, -1).T
    fingers = 0
    for center, uv in zip(pads, pixel[:2], strict=True):
        patch, _, ok = _returns(depth, uv + offsets)
        fingers += int((np.linalg.norm(patch[ok] - center, axis=1) <= 16).sum() >= 3)
    interior = pixel[2:]
    cloud, distance, valid = _returns(depth, interior)
    unique = len(np.unique(interior[valid], axis=0))
    if fingers != 2 or not valid.all() or unique < 6:
        return "occluded", fingers, unique
    # All test rays must reach behind the gap. No return or an obstructed
    # foreground pixel is never interpreted as free space.
    if (distance - expected[2:] >= 30).all():
        return "clear", fingers, unique
    local = (cloud - xyz) @ rotation
    inside = np.all(abs(local) <= [30, gap / 2 - 7, 15], axis=1)
    hits = np.unique(local[inside], axis=0)
    if len(hits) >= 4:
        return "occupied", fingers, unique, np.median(hits, axis=0)
    return "occluded", fingers, unique


class LoadObserver:
    """One observer per episode. Never interpolate across a missing control tick."""

    def __init__(self):
        self._history = deque(maxlen=_WINDOW)
        self._camera = None

    def advance(self, sensors, tick):
        if type(tick) is not int or tick < 0 or self._history and tick < self._history[-1].tick:
            raise ValueError("expected nondecreasing control ticks")
        camera = (rig.CAM, rig.ROT, rig.SPAN, rig.OFFSET)
        source = sensors.get("opening_source", "unspecified")
        opening = sensors.get("opening")
        gap = None
        if opening is not None and np.isfinite(opening) and 0 <= opening <= 0.1:
            gap = round(1000 * float(opening))
        xyz = 1000 * np.asarray(sensors["pos"], dtype=float)
        rotation = Rotation.from_quat(sensors["quat"]).as_matrix()
        if not np.isfinite(xyz).all() or xyz.shape != (3,) or rotation.shape != (3, 3):
            raise ValueError("invalid public hand pose")
        if self._history:
            last = self._history[-1]
            if (
                camera == self._camera
                and tick == last.tick
                and source == last.source
                and gap == last.gap
                and np.array_equal(xyz, last.xyz)
                and np.array_equal(rotation, last.rotation)
            ):
                return
            if (
                camera != self._camera
                or tick != last.tick + 1
                or source != last.source
                or gap is None
                or last.gap is None
                or abs(gap - last.gap) > 2
            ):
                self._history.clear()
        self._camera = camera
        geometry = _aperture(sensors.get("depth_m"), xyz, rotation, gap) if gap else ()
        self._history.append(_Sample(tick, source, gap, xyz, rotation, *geometry))

    def describe(self, data):
        """Summarize a fresh snapshot. A conflict always requests inspection."""
        rows = tuple(self._history)
        details = dict(control_tick=data.get("control_tick"), samples=len(rows))

        def result(status, reason, check):
            return dict(
                **details,
                status=status,
                conflict=status == "conflict",
                reason=reason,
                next_check=check,
            )

        if not rows:
            return result("unknown", "no_observations", "refresh_load_observation")
        first, last = rows[0], rows[-1]
        gap = last.gap
        displacement = last.xyz - first.xyz
        details.update(
            source=last.source,
            opening_mm=gap,
            span_ticks=last.tick - first.tick,
            shift_mm=round(float(np.linalg.norm(displacement))),
            depth=last.depth,
            visible_fingers=last.fingers,
            aperture_rays=last.rays,
        )
        if (
            last.tick != data.get("control_tick")
            or gap != data.get("opening_mm")
            or last.source != data.get("opening_source", "unspecified")
            or np.rint(last.xyz).astype(int).tolist() != data.get("xyz_mm")
            or self._camera != (rig.CAM, rig.ROT, rig.SPAN, rig.OFFSET)
        ):
            return result("unknown", "stale_observation", "refresh_load_observation")
        if gap is None:
            return result("unknown", "gap_unavailable", "verify_finger_gap")
        identity = (data.get("identity") or {}).get("status")
        receipt = data.get("execution") or {}
        grip = receipt.get("motion_evidence") or {}
        open_hand = gap >= 70
        visual = bool(data.get("carried")) or identity in ("supported", "mismatch")
        if open_hand and (visual or last.depth == "occupied" or receipt.get("contact_only")):
            return result("conflict", "open_with_load_cue", "verify_load_from_new_view")
        if gap <= 5 and visual:
            return result("conflict", "closed_with_load_cue", "verify_load_from_new_view")
        if (
            receipt.get("transport_gap_lost")
            or receipt.get("contact_lost")
            or grip.get("load") == "gap_lost"
        ):
            return result("conflict", "lost_contact", "verify_load_from_new_view")
        if last.source != _DIRECT:
            return result("unknown", "indirect_or_unspecified_gap", "confirm_opening_source")
        if len(rows) != _WINDOW:
            return result("unknown", "short_observation", "observe_continuous_motion")
        gaps = [r.gap for r in rows]
        if max(gaps) - min(gaps) > 2 or any((g >= 70) != open_hand for g in gaps):
            return result("unknown", "changing_gap", "verify_finger_gap")
        if any(r.depth in ("occluded", "unavailable") for r in rows):
            return result("unknown", "unseen_aperture", "verify_finger_gap")
        if any(np.linalg.norm(r.rotation - first.rotation) > 0.18 for r in rows):
            return result("unknown", "turning_hand", "observe_continuous_motion")
        steps = np.linalg.norm(np.diff([r.xyz for r in rows], axis=0), axis=1)
        if np.max(steps) > 16 or np.count_nonzero(steps >= 1) < 3:
            return result("unknown", "discontinuous_motion", "observe_continuous_motion")
        ray = np.asarray(rig.CAM) * 1000 - first.xyz
        view_shift = np.linalg.norm(np.cross(ray, displacement)) / max(1, np.linalg.norm(ray))
        if view_shift < 16:
            return result("unknown", "insufficient_parallax", "observe_continuous_motion")
        if open_hand and all(r.depth == "clear" for r in rows):
            if (
                identity is not None
                or data.get("carried") is not False
                or receipt.get("opening_mm", gap) != gap
                or grip.get("load") in ("gap_stable_unverified", "gap_changed_unverified")
                or grip.get("co_motion") in ("patch_follows", "conflicting")
                or receipt.get("skill") == "grasp"
                and receipt.get("status") == "reached"
            ):
                return result("conflict", "unresolved_prior_load", "verify_load_from_new_view")
            return result("empty", "clear_aperture_with_parallax", "verify_before_contact")
        if not open_hand and all(r.depth == "occupied" for r in rows):
            if receipt.get("contact_only"):
                return result("unknown", "constrained_contact", "verify_object_identity")
            if (
                grip.get("co_motion") in ("patch_stays", "conflicting")
                or receipt.get("opening_mm", gap) != gap
            ):
                return result("conflict", "inconsistent_load_cues", "verify_load_from_new_view")
            # A sideways sweep past a broad static surface can produce repeated
            # depth at the same hand-local location. Require a rise or a second
            # moving visual cue to support a load.
            if displacement[2] < 10 and grip.get("co_motion") != "patch_follows":
                return result("unknown", "unverified_depth_motion", "verify_object_identity")
            if all(np.linalg.norm(r.patch - first.patch) <= 5 for r in rows):
                if identity == "mismatch":
                    return result("conflict", "identity_mismatch", "verify_object_identity")
                return result("supported", "interior_depth_follows_hand", "verify_object_identity")
        return result("unknown", "inconclusive_depth", "verify_load_from_new_view")
