"""Observe horizontal supports in the robot's calibrated frame, in millimetres.

The mounting datum is not necessarily a table. Keep every measured height
signed. Support observations do not change tool travel limits or authorize
motion. Unknown pixels are never filled in the returned masks.
"""

from dataclasses import dataclass, field
from math import ceil

import cv2
import numpy as np

from . import rig

_BAND_MM = 3
_MIN_SAMPLES = 64


@dataclass(frozen=True, eq=False)
class Plane:
    """One visible connected patch. An extent is not an occupancy mask."""

    z0_mm: int
    error_mm: int
    extent_mm: tuple[tuple[int, int], tuple[int, int]]
    mask: np.ndarray = field(repr=False)
    xy_mm: np.ndarray = field(repr=False)

    def public(self):
        return dict(
            z0_mm=self.z0_mm,
            error_mm=self.error_mm,
            extent_mm=[list(x) for x in self.extent_mm],
            samples=len(self.xy_mm),
        )


def _component(points, mask):
    cloud = points[mask]
    xy = np.ascontiguousarray(cloud[:, :2], np.float32)
    # Reject a line or a narrow upright edge even if a grazing camera
    # happens to sample many depths from it.
    width, length = sorted(cv2.minAreaRect(xy)[1])
    if width < 48 or length < 80 or cv2.contourArea(cv2.convexHull(xy)) < 4500:
        return None
    dz = cloud[:, 2].astype(float)
    z0 = int(np.rint(np.median(dz)))
    if np.max(abs(dz - z0)) > _BAND_MM:
        return None
    spread = np.quantile(abs(dz - z0), 0.95)
    if spread > 2.5:
        return None
    # A sloped plane intersecting the band can otherwise mimic a tabletop.
    centered = xy - xy.mean(axis=0)
    slope = np.linalg.lstsq(centered, dz - dz.mean(), rcond=None)[0]
    if np.linalg.norm(slope) > 0.04:
        return None
    bounds = tuple((int(np.floor(col.min())), int(np.ceil(col.max()))) for col in xy.T)
    mask.flags.writeable = xy.flags.writeable = False
    return Plane(z0, max(1, ceil(spread)), bounds, mask, xy)


def find(points, hand_mm):
    """Detect separate observed horizontal patches, from low to high.

    points is the registered HxWx3 public depth cloud from depth._points.
    Restrict XY to the work area but keep visible support below the TCP floor.
    """
    hand = np.asarray(hand_mm, dtype=float)
    if hand.shape != (3,) or not np.isfinite(hand).all():
        raise ValueError("expected hand position in millimetres")
    if points.ndim != 3 or points.shape[-1] != 3 or not points.size:
        raise ValueError("expected a registered XYZ cloud")
    x, y, z = np.moveaxis(points, -1, 0)
    (x0, x1), (y0, y1), (_, top) = rig.LIMITS
    valid = (
        np.isfinite(points).all(axis=-1)
        & (x0 <= x)
        & (x <= x1)
        & (y0 <= y)
        & (y <= y1)
        & (z >= -top)
        & (z < top)
    )
    valid[valid] = np.linalg.norm(points[valid] - hand, axis=1) >= 55
    # Five adjacent millimetre bins suppress quantization noise. Refine each
    # location using the median, and never use a histogram peak as a mask.
    hist = np.bincount(np.rint(z[valid]).astype(int) + top, minlength=2 * top + 1)
    scores = np.convolve(hist, np.ones(5, dtype=int), mode="same")
    planes = []
    for _ in range(12):
        index = int(scores.argmax())
        if scores[index] < _MIN_SAMPLES:
            break
        height = index - top
        mask = valid & (abs(z - height) <= 2.5)
        scores[max(0, index - 6) : index + 7] = 0
        if not mask.any():
            continue
        height = int(np.rint(np.median(z[mask])))
        mask = valid & (abs(z - height) <= _BAND_MM)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=4
        )
        for label in range(1, count):
            if stats[label, cv2.CC_STAT_AREA] < _MIN_SAMPLES:
                continue
            if plane := _component(points, labels == label):
                planes.append(plane)
    return sorted(planes, key=lambda p: (p.z0_mm, -len(p.xy_mm)))


def below(planes, xyz_mm):
    """Estimate the nearest lower support by local interpolation, never extrapolation."""
    point = np.asarray(xyz_mm, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("expected a finite 3D point in millimetres")
    for plane in sorted(planes, key=lambda p: -p.z0_mm):
        if point[2] - plane.z0_mm <= _BAND_MM:
            continue
        if any(not lo <= v <= hi for (lo, hi), v in zip(plane.extent_mm, point[:2], strict=True)):
            continue
        xy = plane.xy_mm - point[:2].astype(np.float32)
        dist = np.linalg.norm(xy, axis=1)
        if dist.min() > 55:
            continue
        local = xy[dist <= 80]
        if len(local) >= 12 and cv2.pointPolygonTest(cv2.convexHull(local), (0, 0), True) >= 8:
            return plane
    return None


def relative(planes, xyz_mm):
    """Report both vertical coordinates without changing the measured point."""
    plane = below(planes, xyz_mm)
    if plane is None:
        return None
    return dict(
        z0_mm=plane.z0_mm,
        height_mm=round(float(xyz_mm[2]) - plane.z0_mm),
        support_error_mm=plane.error_mm,
    )
