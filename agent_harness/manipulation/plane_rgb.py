"""Single-view color measurements on a calibrated world-XY plane.

Use rectified RGB and the optical convention +X right, +Y down, +Z forward.
Measurements describe projected silhouettes. Unknown surface elevation produces
parallax. No depth, grasp pose, object identity or contact is inferred.
"""

from __future__ import annotations

import math

import cv2
import numpy as np


def _camera(K, transform, plane_z):
    k = np.asarray(K, dtype=float)
    t = np.asarray(transform, dtype=float)
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
        or k[1, 0] != 0
        or not np.allclose(k[2], [0, 0, 1], atol=1e-9, rtol=0)
    ):
        raise ValueError("invalid pinhole intrinsics")
    if (
        t.shape != (4, 4)
        or not np.isfinite(t).all()
        or not np.allclose(t[3], [0, 0, 0, 1], atol=1e-9, rtol=0)
        or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5, rtol=0)
        or np.linalg.det(t[:3, :3]) <= 0
    ):
        raise ValueError("world_T_camera must be a rigid transform")
    if not math.isfinite(plane_z) or t[2, 3] <= plane_z or t[2, 2] >= -1e-6:
        raise ValueError("camera must face a plane below its optical center")
    return t[:3, 3], t[:3, :3] @ np.linalg.inv(k)


def _rectangle(contour, origin, rays, plane_z):
    # Project the visible outline first. A pixel-space box is biased by tilt
    # or unequal focal lengths. Include half a pixel on either side.
    corners = np.array([[-0.5, -0.5], [-0.5, 0.5], [0.5, -0.5], [0.5, 0.5]])
    uv = (contour.reshape(-1, 1, 2) + corners).reshape(-1, 2)
    directions = np.column_stack((uv, np.ones(len(uv)))) @ rays.T
    if np.any(directions[:, 2] >= -1e-6):
        raise ValueError("silhouette intersects the camera horizon")
    scales = (plane_z - origin[2]) / directions[:, 2]
    xy = directions[:, :2] * scales[:, None]
    if not np.isfinite(xy).all():
        raise ValueError("nonfinite projection")
    # Keep the camera origin separate while OpenCV works in float32.
    center, (w, h), angle = cv2.minAreaRect(xy.astype(np.float32))
    if min(w, h) <= 0 or not np.isfinite([*center, w, h, angle]).all():
        raise ValueError("degenerate projected silhouette")
    yaw = math.radians(angle + (90 if h > w else 0))
    yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2
    return (
        [float(center[i] + origin[i]) for i in (0, 1)] + [float(plane_z)],
        max(w, h),
        min(w, h),
        yaw,
    )


def _circular_arc(contour, origin, rays, plane_z):
    """Fit a disk only when one continuous circular rim spans about half a turn.

    Equal angular sampling is meaningful here only for a perpendicular
    rectified camera with square pixels. Other rigs keep the rectangle path.
    """
    if not np.allclose(rays[2, :2], 0, atol=1e-10):
        return None
    basis = rays[:2, :2]
    scale = np.linalg.norm(basis[:, 0])
    if not np.allclose(basis.T @ basis / scale**2, np.eye(2), atol=1e-5):
        return None
    (u, v), radius = cv2.minEnclosingCircle(contour)
    if radius < 10:
        return None
    points = contour.reshape(-1, 2).astype(float)
    center = np.array([u, v])
    # Iterate only over the outer rim. Ignore the occluder's interior edge.
    for _ in range(3):
        delta = points - center
        residual = np.linalg.norm(delta, axis=1) - radius
        rim = delta[np.abs(residual) <= 1.4]
        if len(rim) < 2.4 * radius:
            return None
        matrix = np.column_stack((2 * rim, np.ones(len(rim))))
        x, y, r2 = np.linalg.lstsq(matrix, (rim**2).sum(axis=1), rcond=None)[0]
        if r2 <= 0:
            return None
        center += [x, y]
        radius = math.sqrt(r2 + x * x + y * y)
    delta = points - center
    residual = np.linalg.norm(delta, axis=1) - radius
    support = np.abs(residual) <= 1.0
    if radius < 10 or residual.max() > 1.5 or support.sum() < 2.4 * radius:
        return None
    angles = np.arctan2(delta[support, 1], delta[support, 0])
    bins = np.zeros(36, dtype=bool)
    bins[np.floor(angles * 18 / np.pi).astype(int) % 36] = True
    run = best = 0
    for present in np.tile(bins, 2):
        run = run + 1 if present else 0
        best = max(best, run)
    if best < 18 or np.sqrt(np.mean(residual[support] ** 2)) > 0.55:
        return None
    direction = rays @ np.r_[center, 1.0]
    distance = (plane_z - origin[2]) / direction[2]
    diameter = (2 * radius + 1) * scale * distance
    return (origin + distance * direction).tolist(), float(diameter), min(best, 36) * 10


def _lateral_occlusion(contour, hsv, color, rays, origin, plane_z, *, full_edge_shift_limit_m):
    """Estimate the centre offset and its maximum residual under one lateral edge.

    The hidden extent is anywhere from zero to the measured width of the
    foreground strip. A bounding-box centre shifts by half the extension.
    The interval midpoint minimizes worst-case error. A strip along a
    complete straight side may be an adjacent object. Optionally bound the
    shift in this ambiguous case by the caller's allowance for lateral bias.
    Report a radius covering both endpoints even after shrinking the shift.
    This estimates position only. It does not enlarge the visible grip span.
    """
    if not np.allclose(rays[2, :2], 0, atol=1e-10):
        return None
    ref = cv2.cvtColor(np.uint8([[color]]), cv2.COLOR_RGB2HSV)[0, 0]
    if ref[1] < 100:
        raise ValueError("occluder must have a chromatic reference")
    d = np.abs(hsv[:, :, 0].astype(np.int16) - int(ref[0]))
    foreground = (np.minimum(d, 180 - d) <= 15) & (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 40)
    x, y, w, h = cv2.boundingRect(contour)
    if min(w, h) < 10 or max(w, h) > 2 * min(w, h):
        return None
    region = np.zeros(hsv.shape[:2], np.uint8)
    cv2.drawContours(region, [contour], 0, 1, -1)
    widths = []
    for edge, side in ((x, -1), (x + w - 1, 1)):
        spans = []
        gaps = []
        for row in range(y, y + h):
            if not region[row, edge]:
                continue
            strip = foreground[row, edge + side::side]
            start = np.flatnonzero(strip[:3])
            if not start.size:
                continue
            gap = np.flatnonzero(~strip[start[0]:])
            if gap.size and 4 <= gap[0] <= 1.5 * w:
                spans.append(gap[0])
                gaps.append(start[0])
        if len(spans) >= h / 3:
            full_edge = full_edge_shift_limit_m is not None and len(spans) >= 0.9 * h
            if full_edge and np.median(gaps) >= 1:
                continue
            widths.append((side * float(np.median(spans)), full_edge))
    if len(widths) != 1:
        return None
    metres_per_pixel = (plane_z - origin[2]) / rays[2, 2] * rays[:, 0]
    width, full_edge = widths[0]
    offset = metres_per_pixel * (width / 4)
    radius = float(np.linalg.norm(offset))
    if full_edge and radius > full_edge_shift_limit_m:
        offset *= float(full_edge_shift_limit_m) / radius
        radius = 2 * radius - float(full_edge_shift_limit_m)
    return offset, radius


def measure_color(
    rgb,
    K,
    world_T_camera,
    plane_z_m,
    target_rgb,
    *,
    hue_tolerance_deg=22.0,
    min_pixels=24,
    outline=False,
    require_yaw=True,
    allow_circular_arc=False,
    occluder_rgb=None,
    full_edge_shift_limit_m=None,
):
    """Measure a unique chromatic patch or closed border. Raise ValueError on ambiguity.

    target_rgb is an 8-bit RGB triple. yaw_rad is the major-axis angle in
    world XY, modulo pi. Set require_yaw=False to allow a square with null yaw.
    allow_circular_arc accepts a supported disk with null yaw even if an
    ordinary near-square region would require yaw. Only for solid masks.
    With occluder_rgb, set full_edge_shift_limit_m to a nonnegative distance
    to cap correction for a strip touching a whole side and ignore a strip
    separated from that side. A single image cannot establish the hidden
    extent of a fully covered edge. Partial sides retain the original rule.
    confidence is a heuristic contrast/shape/support score in [0,1], unrelated
    to probability of a successful grasp or to unobserved surface height.
    """
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or rgb.dtype != np.uint8
    ):
        raise ValueError("expected uint8 RGB with three channels")
    if min(rgb.shape[:2]) < 3 or type(min_pixels) is not int or min_pixels < 4:
        raise ValueError("invalid image or support threshold")
    if not 0 < hue_tolerance_deg < 90:
        raise ValueError("invalid hue tolerance")
    if full_edge_shift_limit_m is not None and (
        isinstance(full_edge_shift_limit_m, bool)
        or not isinstance(full_edge_shift_limit_m, (int, float, np.integer, np.floating))
        or not math.isfinite(full_edge_shift_limit_m)
        or full_edge_shift_limit_m < 0
    ):
        raise ValueError("invalid full-edge shift limit")
    color = np.asarray(target_rgb)
    if (
        color.shape != (3,)
        or color.dtype.kind not in "iu"
        or np.min(color) < 0
        or np.max(color) > 255
    ):
        raise ValueError("target_rgb must contain three integer bytes")
    origin, rays = _camera(K, world_T_camera, plane_z_m)
    ref = cv2.cvtColor(color.astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_RGB2HSV)[0, 0]
    if ref[1] < 64 or ref[2] < 32:
        raise ValueError("target color must be chromatic and visible")
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    delta = np.abs(hsv[:, :, 0].astype(np.int16) - int(ref[0])) * 2
    delta = np.minimum(delta, 360 - delta)
    visible = (delta <= hue_tolerance_deg) & (hsv[:, :, 1] >= 64) & (hsv[:, :, 2] >= 32)
    mask = visible.astype(np.uint8)
    if outline:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    candidates = []
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if area < min_pixels or min(w, h) < 3:
            continue
        support = (labels == index) & visible
        pixels = int(support.sum())
        if pixels < min_pixels:
            continue
        if min(x, y) == 0 or x + w == rgb.shape[1] or y + h == rgb.shape[0]:
            raise ValueError("color region clipped by image boundary")
        contours, tree = cv2.findContours(
            (labels == index).astype(np.uint8),
            cv2.RETR_CCOMP,
            cv2.CHAIN_APPROX_NONE
            if allow_circular_arc and not outline
            else cv2.CHAIN_APPROX_SIMPLE,
        )
        outer = [i for i, record in enumerate(tree[0]) if record[3] == -1]
        if len(outer) != 1:
            raise ValueError("ambiguous color contour")
        contour = contours[outer[0]]
        enclosed = cv2.contourArea(contour)
        hole = max(
            (
                cv2.contourArea(c)
                for j, c in enumerate(contours)
                if tree[0][j][3] == outer[0]
            ),
            default=0.0,
        )
        if enclosed <= 0 or (hole > 0.3 * enclosed) != outline:
            continue
        box_w, box_h = cv2.minAreaRect(contour)[1]
        if min(box_w, box_h) < 2:
            continue
        shape = min(1.0, enclosed / (box_w * box_h))
        if shape < (0.65 if outline else 0.28):
            continue
        candidates.append((contour, shape, pixels, float(delta[support].mean())))
    if not candidates:
        raise ValueError("no supported color region")
    if len(candidates) != 1:
        raise ValueError("ambiguous color regions")
    contour, shape, pixels, hue_error = candidates[0]
    center, length, width, yaw = _rectangle(contour, origin, rays, plane_z_m)
    arc = (
        _circular_arc(contour, origin, rays, plane_z_m)
        if allow_circular_arc and not outline
        else None
    )
    if arc is not None:
        center, diameter, arc_deg = arc
        length = width = diameter
        yaw = None
        shape = min(shape, arc_deg / 360.0)
    elif length / width < 1.10:
        if require_yaw:
            raise ValueError("ambiguous major axis")
        yaw = None
    confidence = (
        shape
        * (1.0 - hue_error / hue_tolerance_deg)
        * min(1.0, pixels / (2 * min_pixels))
    )
    extra = {}
    if occluder_rgb is not None and not outline and arc is None:
        correction = _lateral_occlusion(
            contour, hsv, occluder_rgb, rays, origin, plane_z_m,
            full_edge_shift_limit_m=full_edge_shift_limit_m,
        )
        if correction is not None:
            offset, radius = correction
            center = (np.asarray(center) + offset).tolist()
            extra["occlusion_radius_m"] = radius
    return dict(
        **extra,
        center_m=center,
        size_m=[length, width],
        yaw_rad=yaw,
        pixels=pixels,
        confidence=float(confidence),
        hue_error_deg=hue_error,
        **({"arc_support_deg": arc_deg} if arc is not None else {}),
    )
