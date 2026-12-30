"""Object-agnostic extra RGB proposals. All outputs are estimates, never truth."""

import cv2
import numpy as np

from . import rig
from .vision import locate, project


def edge_rects(rgb):
    """Recover silhouettes where saturation or dark-background thresholding fails."""
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(y, (3, 3), 0)
    for low, high in ((116, 215), (65, 135), (27, 65)):
        mask = cv2.morphologyEx(
            cv2.Canny(gray, low, high), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
        )
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            i, j, w, h = cv2.boundingRect(c)
            if min(w, h) < 10 or max(w, h) > 98 or min(i, j) < 2 or i + w >= 254 or j + h >= 254:
                continue
            if not (0.26 <= w / h <= 2.25) or cv2.contourArea(c) < 0.32 * w * h:
                continue
            if w >= 40 and h >= 0.78 * w and cv2.contourArea(c) < 0.52 * w * h:
                continue
            yield (i * 3, j * 3, w * 3, h * 3, False)


def opening(rgb, rect):
    """Project a potential receiving surface, using full contour and support plane.

    The contact line lies on the support plane. Offset it inward by the
    foreshortened half-width. Estimate rim elevation along the corresponding
    vertical. A visible outer face is not a safe release point.
    """
    x, y, w, h, _ = rect
    u = (x + w / 2) * 999 / 768
    ray = np.array(rig.ray(u, (y + h / 2) * 999 / 768))
    vertical = abs(ray[2]) / np.linalg.norm(ray)
    depth = w * vertical
    if not 0.4 * w <= h <= 1.65 * w or w < 75:
        return
    bottom = locate(u, (y + h - min(0.46 * h, 0.46 * depth)) * 999 / 768, 0)
    span = round(w * rig.SPAN * np.linalg.norm(np.asarray(rig.CAM) - bottom) * 1000 / 768)
    if span < 90 or span > 325:
        return
    if any(abs(x) > 0.45 for x in bottom[:2]):
        return
    top_ray = np.asarray(rig.ray(u, (y + min(0.47 * h, 0.43 * depth)) * 999 / 768))
    cam = np.asarray(rig.CAM)
    z = cam[2] + top_ray[2] * (bottom[0] - cam[0]) / top_ray[0]
    z = float(np.clip(z, 0.005, 0.245))
    center = np.array([bottom[0], bottom[1], z])
    pu, pv = project(center, 999)
    if not (0 <= pu <= 999 and 0 <= pv <= 999):
        return
    return dict(u=pu, v=pv, height=round(1000 * z), clearance=110)


def _neutral_bodies(image, scaled, geometry, existing):
    """Look for solid, low-chroma bodies on a contrasting support.

    Saturated backgrounds can join the ordinary foreground mask to the
    frame border. A small opening separates thin bridges without filling
    gaps between neighbouring silhouettes. Work in native sensor pixels.
    """
    saturation = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[:, :, 1]
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    support = (saturation > 60) & (gray > 74)
    if not support.any():
        return
    mask = cv2.morphologyEx(
        (saturation < 32).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    for key, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        if (
            min(x, y, 256 - x - w, 256 - y - h) < 4
            or min(w, h) < 8
            or not 1.15 <= h / w <= 3.8
            or area < 0.58 * w * h
        ):
            continue
        # An upright part needs visible support on both sides and below.
        # Reject isolated highlights against dark glass, reflections in
        # shadow and detached pieces of a larger unsaturated arm.
        sides = (
            support[y : y + h, x - 4 : x],
            support[y : y + h, x + w : x + w + 4],
        )
        if (
            min(s.mean() for s in sides) < 0.45
            or support[y + h : y + h + 4, x : x + w].mean() < 0.65
        ):
            continue
        crop = gray[y : y + h, x : x + w]
        low, mid, high = np.percentile(crop[labels[y : y + h, x : x + w] == key], (10, 50, 90))
        if mid < 90 or high - low < 35:
            continue
        box = (3 * x, 3 * y, 3 * w, 3 * h, False)
        # Do not split a known surface or relabel an existing object.
        if any(
            i < 3 * (x + w) and i + a > 3 * x and j < 3 * (y + h) and j + b > 3 * y
            for (i, j, a, b, _), _region in existing
        ):
            continue
        try:
            with np.errstate(divide="raise", invalid="raise"):
                region = geometry(scaled, box)
                # The original foreground mask may see just the shaded
                # side of this body. Check the full observed span.
                edges = [
                    locate(px * 999 / 256, region["v"], region["z_hint_mm"])
                    for px in (x, x + w)
                ]
        except (FloatingPointError, ValueError):
            continue
        width = round(1000 * np.linalg.norm(edges[1] - edges[0]))
        if (
            20 <= width <= 74
            and region["z_hint_mm"] >= 21
            and all(lo <= p <= hi for p, (lo, hi) in zip(region["xyz_mm"], rig.LIMITS, strict=True))
        ):
            region["width_mm"] = width
            yield box, region


def proposals(rgb, base, geometry):
    """Use color and edge cues independently, without image coordinates or labels per task."""
    scaled = cv2.resize(rgb, (768, 768), interpolation=cv2.INTER_CUBIC)
    extras = []
    for box in edge_rects(rgb):
        r = geometry(scaled, box)
        if max(map(abs, r["xyz_mm"][:2])) > 440:
            continue
        x, y, w, h, _ = box
        surface = opening(scaled, box)
        if surface and w >= 120 and h >= 0.78 * w:
            # A larger closed contour can surround smaller texture fragments.
            # Do not overwrite their geometry; describe the surface separately.
            if any(
                w1 >= 0.35 * w
                and h1 >= 0.35 * h
                and x < i + w1 / 2 < x + w
                and y < j + h1 / 2 < y + h
                and abs((i + w1 / 2) - (x + w / 2)) > 0.20 * w
                for (i, j, w1, h1, _), r1 in base
            ):
                continue
            r.update(surface=surface, kind="wide")
        else:
            cx, cy = x + w // 2, y + h // 2
            if any(
                abs(cx - i - a / 2) < 0.38 * max(a, w) and abs(cy - j - b / 2) < 0.38 * max(b, h)
                for (i, j, a, b, _), _r in base + extras
            ):
                continue
        if any(
            abs(x - i) < 10 and abs(y - j) < 10 and abs(w - a) < 12 and abs(h - b) < 12
            for (i, j, a, b, _), _r in extras
        ):
            continue
        extras.append((box, r))
    extras.extend(_neutral_bodies(rgb, scaled, geometry, base + extras))
    pairs = []
    for box, r in sorted(extras, key=lambda item: -item[0][2]) + base:
        if "surface" in r and len(pairs) < 4:
            pairs.append((box, r))
    for box, r in base + extras:
        if "surface" in r or any(box == used for used, _ in pairs):
            continue
        x, y, w, h, _ = box
        if r["width_mm"] < 80 and any(
            "surface" in rr
            and i < x + w / 2 < i + a
            and j < y + h / 2 < j + b
            and w * h < 0.60 * a * b
            for (i, j, a, b, _), rr in pairs
        ):
            continue
        pairs.append((box, r))
    for box, r in pairs:
        if r["width_mm"] >= 89:
            r.setdefault("surface", opening(scaled, box))
            # A 77 mm parallel jaw cannot span this silhouette. Present two
            # local contacts to the caller, never force a centre pinch.
            opts = []
            for sign in (-1, 1):
                delta = int(round(sign * 0.4 * box[2] * 999 / 768))
                a = dict(u=r["u"] + delta, v=r["v"], height=max(30, r["z_hint_mm"]), yaw=0)
                if 0 <= a["u"] <= 999:
                    opts.append(a)
            r["edge_hypotheses"] = opts
            r["center_span_exceeds_jaw"] = True
    return sorted(pairs[:12], key=lambda e: e[1]["u"])
