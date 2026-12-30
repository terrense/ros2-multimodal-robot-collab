"""Conservative reading of an upright decimal digit on a light wrist-view label.

Only use for an expected numeric identifier. This cannot distinguish all letters
from digits (e.g. O and 0), infer orientation, or establish which body owns a
label. The caller must check alignment, timing and agreement across views.
"""

from functools import lru_cache
from string import ascii_uppercase, digits

import cv2
import numpy as np


def _normalized(mask):
    x, y, w, h = cv2.boundingRect(mask)
    ink = mask[y : y + h, x : x + w].astype(np.float32)
    return cv2.resize(ink, (18, 24), interpolation=cv2.INTER_AREA)


@lru_cache(maxsize=1)
def _templates():
    fonts = (
        cv2.FONT_HERSHEY_SIMPLEX,
        cv2.FONT_HERSHEY_DUPLEX,
        cv2.FONT_HERSHEY_PLAIN,
        cv2.FONT_HERSHEY_COMPLEX,
        cv2.FONT_HERSHEY_TRIPLEX,
    )
    samples = []
    # Letters are negative examples. A closer letter vetoes the digit.
    for glyph in digits + ascii_uppercase:
        variants = []
        for font in fonts:
            for stroke in (3, 6, 9, 12):
                canvas = np.zeros((128, 128), np.uint8)
                scale = cv2.getFontScaleFromHeight(font, 68, stroke)
                cv2.putText(canvas, glyph, (10, 99), font, scale, 255, stroke, cv2.LINE_AA)
                variants.append(_normalized((canvas >= 120).astype(np.uint8)))
        samples.append(variants)
    bank = np.asarray(samples)
    return bank, np.sum(bank**2, axis=(2, 3))


def _recognize(ink):
    # The entire light patch must contain one isolated, centred glyph.
    if cv2.connectedComponents(ink)[0] != 2:
        return None
    x, y, w, h = cv2.boundingRect(ink)
    height, width = ink.shape
    if (
        h < 14
        or not 0.35 <= h / height <= 0.82
        or not 0.23 <= w / h <= 1.0
        or min(x, y, width - x - w, height - y - h) < 2
        or abs(x + w / 2 - width / 2) > 0.17 * width
        or abs(y + h / 2 - height / 2) > 0.17 * height
    ):
        return None
    sample = _normalized(ink)
    bank, norms = _templates()
    overlap = 2 * np.sum(bank * sample, axis=(2, 3)) / (norms + np.sum(sample**2))
    scores = np.max(overlap, axis=1)
    second, first = np.argsort(scores[:10])[-2:]
    margin = scores[first] - scores[second]
    if scores[first] < 0.76 or scores[first] <= scores[10:].max() or margin < 0.02:
        return None
    if first == 0 and w / h >= 0.78:
        return None
    # Check the topology independently, never promote a runner-up.
    holes = len(cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]) - 1
    if holes != (1, 0, 0, 0, 1, 0, 1, 0, 2, 1)[first]:
        return None
    return str(first), margin


def read_digit(rgb: np.ndarray) -> str | None:
    """Return one ASCII digit or abstain for poor contrast or ambiguous evidence."""
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or min(rgb.shape[:2]) < 24
    ):
        return None
    height, width = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    light = ((rgb.min(axis=2) >= 172) & (np.ptp(rgb, axis=2) <= 12)).astype(np.uint8)
    labels = []
    for x, y, w, h, area in cv2.connectedComponentsWithStats(light)[2][1:]:
        if (
            min(w, h) < 18
            or max(w, h) > 0.6 * min(height, width)
            or not 0.7 <= w / h <= 1.45
            or area < 0.62 * w * h
            or min(x, y, width - x - w, height - y - h) < 1
        ):
            continue
        patch = gray[y : y + h, x : x + w]
        if np.count_nonzero(patch < 145) > 0.02 * w * h:
            labels.append((x + w / 2, y + h / 2, patch, rgb[y : y + h, x : x + w]))
    if len(labels) != 1:
        return None
    u, v, patch, colors = labels[0]
    if abs(u / width - 0.5) > 0.22 or abs(v / height - 0.5) > 0.22:
        return None
    if np.percentile(patch, 75) - np.percentile(patch, 2) < 135:
        return None
    if np.percentile(np.ptp(colors[patch < 145], axis=1), 90) > 24:
        return None
    edges = [np.abs(np.diff(patch.astype(np.int16), axis=i)) for i in (0, 1)]
    if max(np.percentile(edge, 98) for edge in edges) < 65:
        return None
    # A change of threshold may connect strokes, erase holes or change the winner.
    a = _recognize((patch < 120).astype(np.uint8))
    b = _recognize((patch < 145).astype(np.uint8))
    if a is None or b is None or a[0] != b[0] or (a[1] + b[1]) / 2 < 0.04:
        return None
    return a[0]
