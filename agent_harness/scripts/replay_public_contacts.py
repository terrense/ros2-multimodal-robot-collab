"""Optional sparse RGB-D replay, entirely offline.

Pass a directory of public-<tick>.npz samples to this module.
Test the measurement association in isolation. The
recordings are sparse, so do not invent intermediate camera or servo ticks.
Report real observations and deliberate occlusion perturbations separately.
"""

import argparse
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np

from agent_harness.manipulation import depth, rig
from agent_harness.manipulation.tracking import MovingContactTrack


def _occlusions(sensors, track, current):
    """Occlude a thin strip on each of four sides of the measured footprint."""
    points = depth._points(sensors["depth_m"])
    radius = 0.6 * track.reference[1]
    center = current["xyz_mm"][:2]
    plane = (np.abs(points[:, :, 2] - track.primary.top) <= 3) & (
        np.linalg.norm(points[:, :, :2] - center, axis=2) < radius
    )
    if not plane.any():
        return
    vicinity = cv2.dilate(plane.astype("uint8"), np.ones((5, 5), np.uint8)) > 0
    for axis in np.indices(plane.shape):
        for sign in (-1, 1):
            distance = (sign * axis[plane]).max() - sign * axis
            for reach in (0, 3, 6):
                mask = vicinity & (distance <= reach) & (distance > reach - 5)
                obscured = dict(sensors, depth_m=sensors["depth_m"].copy())
                obscured["depth_m"][mask] -= 0.12
                yield obscured


def _stress(track, s, tick, current, counts):
    if track.reference is None or track.measured_motion(track.samples[-1][0]) is None:
        return
    for obscured in _occlusions(s, track, current):
        counts["perturbations"] += 1
        if track.primary.nearby(tick, obscured):
            continue
        counts["perturbed_misses"] += 1
        alt = deepcopy(track)
        alt._recover(tick, obscured)
        if alt.samples[-1][0] == tick:
            counts["perturbed_recoveries"] += 1
            error = np.linalg.norm(np.subtract(alt.samples[-1][1:], current["xyz_mm"][:2]))
            counts["max_difference_um"] = max(counts["max_difference_um"], round(1000 * error))
            assert error <= 5


def _replay(folder, counts):
    track = None
    for path in sorted(folder.glob("public-*.npz"), key=lambda f: int(f.stem.split("-")[-1])):
        current = int(path.stem.split("-")[-1])
        with np.load(path, allow_pickle=False) as archive:
            if "depth_m" not in archive:
                continue
            sensors = dict(archive)
        rig.configure_public(**json.loads(str(sensors.pop("calibration"))))
        if track is None:
            caps = list(depth._caps(sensors))
            if len(caps) != 1 or caps[0][1]["finger_obstacle"]:
                continue
            track = MovingContactTrack.start(sensors, caps[0][1]["depth_contact"])
            start = current
            counts["segments"] += 1
            continue
        tick = current - start
        if not 0 < tick - track.samples[-1][0] <= 12:
            break
        nearby = track.primary.nearby(tick, sensors)
        if len(nearby) > 1:
            counts["original_ambiguous"] += 1
            break
        if not nearby:
            counts["original_misses"] += 1
            track._recover(tick, sensors)
            counts["original_recoveries"] += track.recovered
            counts["original_obstacle_rejections"] += track.rejected_obstacle
            break
        counts["original_measurements"] += 1
        cap = nearby[0]
        if not cap["finger_obstacle"]:
            _stress(track, sensors, tick, cap, counts)
        track.samples.append((tick, *cap["xyz_mm"][:2]))
        track.last_full = tick
        track.primary.obstructed = track.obstructed + 1 if cap["finger_obstacle"] else 0
        if track.obstructed >= 2:
            break


def replay(root):
    counts = Counter()
    prior = rig.PROFILE
    try:
        for folder in sorted({p.parent for p in root.rglob("public-*.npz")}):
            _replay(folder, counts)
    finally:
        rig.configure(prior)
    if not counts["original_measurements"]:
        raise ValueError("no usable public captures")
    if counts["perturbed_recoveries"] > counts["perturbed_misses"]:
        raise RuntimeError("inconsistent association counts")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(replay(parser.parse_args().directory), sort_keys=True))
