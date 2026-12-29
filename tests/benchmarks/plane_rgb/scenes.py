# SPDX-License-Identifier: MIT
"""Generate calibrated RGB observations and separate labels for the frozen XY experiment."""

import base64
import json

import cv2
import numpy as np

TARGET = (246, 122, 23)
STRIP = (45, 83, 198)


def _draw_strip_case(rng, group, rgb, x, y, sign):
    rx, ry = map(int, rng.integers([18, 12], [36, 21]))
    width = int(rng.integers(12, 26))
    margin = int(rng.integers(0, 9))
    if group == "majority_disk":
        cv2.circle(rgb, (x, y), rx, TARGET, -1)
        edge = x + sign * int(rng.integers(2, rx * 2 // 3))
        far = x + sign * (rx + 4)
        ry = rx
    else:
        cv2.rectangle(rgb, (x - rx, y - ry), (x + rx, y + ry), TARGET, -1)
        # Both draws are made for every box to preserve the registered RNG sequence.
        overlap = int(rng.integers(3, min(16, width)))
        separation = int(rng.integers(1, 3))
        hidden = {"occluded_box": overlap, "adjacent_strip": 0, "separated_strip": -separation}
        edge = x + sign * (rx + 1 - hidden[group])
        far = edge + sign * (width - 1)
    cv2.rectangle(rgb, (edge, y - ry - margin), (far, y + ry + margin), STRIP, -1)


def _draw_shape_case(rng, group, rgb, x, y, sign):
    rx, ry = map(int, rng.integers([20, 13], [33, 19]))
    if group == "occluded_disk":
        cv2.circle(rgb, (x, y), rx, TARGET, -1)
        edge = x + sign * int(rng.integers(0, rx // 2))
        far = x - sign * (rx + 6)
        cv2.rectangle(rgb, (edge, y - rx - 3), (far, y + rx + 3), STRIP, -1)
    elif group == "ellipse":
        angle = float(rng.uniform(-85, 85))
        cv2.ellipse(rgb, (x, y), (rx, ry - 3), angle, 0, 360, TARGET, -1)
    elif group == "ambiguous_pair":
        for cx in (x - 44, x + 44):
            cv2.rectangle(rgb, (cx - rx, y - ry), (cx + rx, y + ry), TARGET, -1)
    elif group == "clean_box":
        angle = float(rng.uniform(-80, 80))
        box = cv2.boxPoints(((x, y), (2 * rx + 8, 2 * ry), angle))
        cv2.fillConvexPoly(rgb, np.rint(box).astype(np.int32), TARGET)
    else:
        raise ValueError(group)


def _scene(rng, group):
    wide = group in {"occluded_box", "adjacent_strip", "separated_strip", "majority_disk"}
    if wide:
        height, width = 188, 258
        xy, z, plane_range, focal = 0.12, (0.94, 1.38), (0.22, 0.43), (390, 655)
        low, high, gain, sigma = [78, 52], [170, 136], 0.67, 2.5
    else:
        height, width = 176, 252
        xy, z, plane_range, focal = 0.08, (0.95, 1.3), (0.25, 0.39), (410, 600)
        low, high, gain, sigma = [91, 55], [161, 121], 0.75, 2

    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[:3, 3] = [*rng.uniform(-xy, xy, 2), rng.uniform(*z)]
    plane = float(rng.uniform(*plane_range))
    f = float(rng.uniform(*focal))
    k = [[f, 0.0, (width - 1) / 2], [0.0, f, (height - 1) / 2], [0.0, 0.0, 1.0]]
    x, y = map(int, rng.integers(low, high))
    depth = pose[2, 3] - plane
    center = [pose[0, 3] + (x - k[0][2]) * depth / f, pose[1, 3] - (y - k[1][2]) * depth / f]
    label = None if group == "ambiguous_pair" else center

    gray = int(rng.integers(118, 210)) if wide else 158
    rgb = np.full((height, width, 3), gray, np.uint8)
    sign = int(rng.choice([-1, 1]))
    draw = _draw_strip_case if wide else _draw_shape_case
    draw(rng, group, rgb, x, y, sign)
    noisy = rgb.astype(float) * rng.uniform(gain, 1.0) + rng.normal(0, sigma, rgb.shape)
    image = np.rint(np.clip(noisy, 0, 255)).astype(np.uint8)
    ok, png = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("PNG encoding failed")
    packet = dict(
        image=base64.b64encode(png).decode("ascii"),
        K=k,
        world_T_camera=pose.tolist(),
        plane_z_m=plane,
    )
    return packet, (group, label)


def generate(protocol):
    """Return the input byte stream, then labels in matching order."""
    rng = np.random.Generator(np.random.PCG64(protocol["seed"]))
    scenes = [_scene(rng, g) for g in protocol["groups"] for _ in range(protocol["per_group"])]
    rng.shuffle(scenes)
    payload = b"".join((json.dumps(img, sort_keys=True) + "\n").encode() for img, _ in scenes)
    return payload, [label for _, label in scenes]
