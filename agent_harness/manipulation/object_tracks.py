"""Session-local continuity of observed 3-D patches and supported parts.

A track is a geometric hypothesis only. It does not identify a task object,
retain a grasp pose, or authorize a command. Timestamps count control ticks.
"""

import math
from collections import Counter
from dataclasses import dataclass, field
from itertools import count

from . import rig


def _valid(value):
    return type(value) in (float, int) and math.isfinite(value)


@dataclass(frozen=True)
class _Point:
    xyz: tuple
    width: float
    length: float | None
    support: float | None
    top: float | None

    def compatible(self, other):
        if abs(self.xyz[2] - other.xyz[2]) > 8:
            return False
        for a, b in ((self.width, other.width), (self.length, other.length)):
            if a is not None and abs(a - b) > max(6, min(a, b) * 0.25):
                return False
        return self.support is None or (
            abs(self.support - other.support) <= 4 and abs(self.top - other.top) <= 5
        )


def _point(region):
    m = region.get("measurement") or {}
    xyz = m.get("xyz_mm")
    if (m.get("status") != "measured" or not isinstance(xyz, (list, tuple))
            or len(xyz) != 3 or not all(_valid(v) for v in xyz)):
        return None
    part = region.get("raised_geometry")
    if part is not None:
        w, h, z, top = (part.get(k) for k in ("depth_width_mm", "length_mm", "support_z_mm", "depth_top_mm"))
        if all(_valid(v) for v in (w, h, z, top)) and 0 < w <= h and z < top:
            return _Point(tuple(xyz), w, h, z, top)
        return None
    w = region.get("width_mm")
    if _valid(w) and w > 0:
        return _Point(tuple(xyz), w, None, None, None)
    return None


MAX_LINK_MM = 36


def _trend(samples):
    """Least-squares velocity from contiguous observations at their actual ticks."""
    if len(samples) < 4 or samples[-1][0] - samples[0][0] < 6:
        return None
    mean = [sum(row[k] for row in samples) / len(samples) for k in range(3)]
    delta = [t - mean[0] for t, _, _ in samples]
    scale = sum(d * d for d in delta)
    v = [
        sum(d * (p[k] - mean[k]) for d, p in zip(delta, samples, strict=True)) / scale
        for k in (1, 2)
    ]
    if not 0.2 <= math.hypot(*v) <= 2:
        return None
    for d, p in zip(delta, samples, strict=True):
        if math.dist(p[1:], [mean[k + 1] + d * v[k] for k in (0, 1)]) > 3:
            return None
    return [round(a * 1000) for a in v]


@dataclass
class _Track:
    uid: int
    first: int
    anchor: _Point
    last: _Point
    tick: int
    missed: int = 0
    samples: int = 0
    path: list = field(default_factory=list)

    def nearby(self, p, tick):
        # Compare shape to the first observation too. A chain of small changes
        # must not turn an old surface into a geometrically different one.
        dt = tick - self.tick
        limit = min(MAX_LINK_MM, 5 + 2 * dt) if dt <= 20 else 12
        return (
            p.compatible(self.last) and p.compatible(self.anchor)
            and math.dist(p.xyz, self.last.xyz) <= limit
        )

    def observe(self, p, tick):
        status = "continuous" if self.samples else "new"
        if self.missed or tick - self.tick > 20:
            status = "reidentified"
            self.path.clear()
        self.last, self.tick = p, tick
        self.samples += 1
        self.path.append((tick, *p.xyz[:2]))
        self.path = self.path[-8:]
        result = dict(status=status, track_id=self.uid, tick=tick,
                      age_ticks=tick - self.first, samples=self.samples, missed=self.missed)
        if v := _trend(self.path):
            result["velocity_um_per_tick"] = v
        self.missed = 0
        return result


def _unknown(tick, status):
    return dict(status=status, track_id=None, tick=tick, age_ticks=0, samples=0, missed=0)


class _Bank:
    """Require unambiguous association in both directions. No nearest-ID tie break."""

    def __init__(self, max_gap):
        self.max_gap = max_gap
        self.tracks = []
        self.previous = {}
        self.interruptions = {}
        self.tick = None

    def update(self, tick, entries, ids, *, partial=False):
        counts = Counter()
        groups = {}
        for region in entries:
            p = _point(region)
            if p is None:
                region["track"] = _unknown(tick, "unmeasured")
                counts["unmeasured"] += 1
                continue
            groups.setdefault(p, []).append(region)
        if self.tick != tick:
            self._advance(tick, groups, ids, counts)
        # The geometry observer runs more often than the language planner.
        # A reacquisition between two decisions must reach the next decision
        # even when several good intermediate observations followed it.
        pending = self.interruptions
        self.interruptions = {t.uid: pending[t.uid] for t in self.tracks if t.uid in pending}
        for p, regions in groups.items():
            # The part-only pass can be followed by a planner read on the very
            # same tick. Never manufacture a second observation on re-read.
            item = self.previous.get(p) or _unknown(tick, "ambiguous")
            uid = item["track_id"]
            if partial and item["status"] == "reidentified":
                self.interruptions[uid] = item["missed"]
            elif not partial and uid in self.interruptions:
                missed = self.interruptions.pop(uid)
                item.update(status="reidentified", missed=max(missed, item["missed"]))
            counts[item["status"]] += 1
            for region in regions:
                record = dict(item)
                if "velocity_um_per_tick" in item:
                    record["velocity_um_per_tick"] = list(item["velocity_um_per_tick"])
                region["track"] = record
        counts["lost"] = sum(t.missed > 0 for t in self.tracks)
        return counts

    def _advance(self, tick, groups, ids, counts):
        self.tick, self.previous = tick, {}
        active = [t for t in self.tracks if tick - t.tick <= self.max_gap]
        counts["expired"] += len(self.tracks) - len(active)
        edges = {p: [t for t in active if t.nearby(p, tick)] for p in groups}
        degree = Counter(t.uid for targets in edges.values() for t in targets)
        self.tracks = []
        for p, targets in edges.items():
            # Distinguish exactly duplicated read-only/executable views of a
            # single measured part from two independent, conflicting regions.
            shared = len(groups[p]) > 1 and not (
                len(groups[p]) == 2 and p.support is not None
                and sum("depth_contact" in r["raised_geometry"] for r in groups[p]) == 1
                and groups[p][0]["measurement"].get("pixel") == groups[p][1]["measurement"].get("pixel")
            )
            close = any(q != p and p.compatible(q) and math.dist(p.xyz, q.xyz) <= 10 for q in groups)
            if shared or close or len(targets) > 1 or any(degree[t.uid] > 1 for t in targets):
                # Retire every contested lineage. Once indistinguishable parts
                # split again there is no evidence which one has the old ID.
                self.previous[p] = _unknown(tick, "ambiguous")
                continue
            t = targets[0] if targets else _Track(next(ids), tick, p, p, tick)
            self.previous[p] = t.observe(p, tick)
            self.tracks.append(t)
        for t in active:
            if degree[t.uid]:
                continue
            t.missed += 1
            if t.missed > 2:
                counts["expired"] += 1
            else:
                self.tracks.append(t)


class ObjectTracks:
    """One instance per session; call after geometry and before semantic association."""

    def __init__(self):
        self._ids = count(1)
        self._patches = _Bank(96)
        self._parts = _Bank(32)
        self._calibration = None
        self._tick = None

    def update(self, data, *, parts_only=False):
        """Update in place and return counts. Fast part reads never age RGB detections."""
        tick = data["control_tick"]
        if type(tick) is not int or tick < 0 or (self._tick is not None and tick < self._tick):
            raise ValueError("expected monotonic nonnegative control ticks")
        self._tick = tick
        calibration = (rig.OFFSET, rig.CAM, rig.ROT, rig.SPAN)
        if self._calibration != calibration:
            self._calibration = calibration
            self._parts, self._patches = _Bank(32), _Bank(96)
        parts = list(data.get("observed_parts", ()))
        patches = []
        for r in data.get("regions", ()):
            (parts if r.get("raised_geometry") is not None else patches).append(r)
        counts = self._parts.update(tick, parts, self._ids, partial=parts_only)
        if not parts_only:
            counts.update(self._patches.update(tick, patches, self._ids))
        summary = {k: counts[k] for k in (
            "new", "continuous", "reidentified", "lost", "expired", "ambiguous", "unmeasured"
        )}
        summary["active"] = sum(counts[k] for k in ("new", "continuous", "reidentified"))
        data["object_tracks"] = summary
        return summary
