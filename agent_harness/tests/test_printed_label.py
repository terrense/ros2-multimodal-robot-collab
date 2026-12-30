"""Synthetic camera patches only. No recorded observations or task labels."""

from string import ascii_uppercase, digits

import cv2
import numpy as np
import pytest

from agent_harness.manipulation.printed_label import read_digit


def _frame(text, *, font=cv2.FONT_HERSHEY_SIMPLEX, ink=12, size=48):
    image = np.full((256, 256, 3), 62, np.uint8)
    half = size // 2
    image[128 - half : 128 + half, 128 - half : 128 + half] = 238
    scale = cv2.getFontScaleFromHeight(font, round(size * 0.6), 3)
    (w, h), _ = cv2.getTextSize(text, font, scale, 3)
    offset = (128 - w // 2, 128 + h // 2)
    cv2.putText(image, text, offset, font, scale, (ink,) * 3, 3, cv2.LINE_AA)
    return image


@pytest.mark.parametrize("font", [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX])
def test_single_neutral_patch_with_one_upright_digit(font):
    for d in digits:
        assert read_digit(_frame(d, font=font)) == d


def test_no_vote_for_low_quality_or_non_numeric_patches():
    for s in ("", "11", "42", "!", *ascii_uppercase):
        assert read_digit(_frame(s)) is None
    image = _frame("8")
    assert read_digit(cv2.GaussianBlur(image, (0, 0), 2.0)) is None
    assert read_digit(_frame("5", ink=160)) is None
    assert read_digit(_frame("2", size=16)) is None
    colored = _frame("4")
    colored[colored[:, :, 0] < 145, 0] = 220
    assert read_digit(colored) is None
    image[:, :, 0] = 0
    assert read_digit(image) is None


def test_competing_clipped_or_off_axis_labels_are_not_identified():
    image = _frame("2")
    assert read_digit(np.roll(image, 85, axis=1)) is None
    assert read_digit(np.roll(image, 118, axis=0)) is None
    image[:, 156:204] = _frame("9")[:, 104:152]
    assert read_digit(image) is None
    assert read_digit(_frame("4")[104:152, 104:152]) is None


def test_expected_rgb_bytes_and_finite_visible_patch():
    rgb = _frame("6")
    for invalid in (None, rgb[:, :, 0], rgb.astype(float), rgb[:, :0], np.full_like(rgb, 255)):
        assert read_digit(invalid) is None
