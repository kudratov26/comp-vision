"""Unit tests for rag detection."""

import numpy as np
import pytest

from invisible_rag.detect import (
    COLOR_PRESETS,
    DetectionConfig,
    RagDetector,
    color_ranges,
)


def scene_with_rect(size=100, rect=(30, 30, 30, 30), value=255, base=127, color=None):
    """Background ``base`` gray image with a filled rectangle added."""
    bg = np.full((size, size, 3), base, dtype=np.uint8)
    frame = bg.copy()
    x, y, w, h = rect
    c = color if color is not None else (value, value, value)
    frame[y:y + h, x:x + w] = c
    return frame, bg


def auto_detector(**kw):
    kw.setdefault("min_area", 10)
    cfg = DetectionConfig(mode="auto", kernel_size=3, dilate_iterations=1, **kw)
    return RagDetector(cfg)


def test_auto_mode_detects_added_object():
    frame, bg = scene_with_rect()
    mask = auto_detector().detect(frame, bg)
    assert mask.dtype == np.uint8
    assert mask.shape == frame.shape[:2]
    assert set(np.unique(mask)).issubset({0, 255})
    assert mask[45, 45] == 255          # inside rectangle -> hidden
    assert mask[5, 5] == 0              # untouched background -> kept


def test_auto_mode_clean_frame_yields_empty_mask():
    _, bg = scene_with_rect()
    mask = auto_detector().detect(bg.copy(), bg)
    assert not mask.any()


def test_auto_mode_requires_background():
    frame, _ = scene_with_rect()
    with pytest.raises(ValueError):
        auto_detector().detect(frame, None)


def test_min_area_filters_small_blobs():
    frame, bg = scene_with_rect(rect=(10, 10, 2, 2))  # tiny 2x2 speckle
    mask = auto_detector(min_area=800).detect(frame, bg)
    assert not mask.any()


def test_background_size_mismatch_is_handled():
    frame, _ = scene_with_rect(size=100)
    small_bg = np.full((50, 50, 3), 127, dtype=np.uint8)
    mask = auto_detector().detect(frame, small_bg)
    assert mask.shape == frame.shape[:2]


def test_color_mode_detects_cloth_color():
    frame, _ = scene_with_rect(color=(0, 200, 0))  # green rag (BGR)
    detector = RagDetector(DetectionConfig(
        mode="color", min_area=10, kernel_size=3, dilate_iterations=1,
        hsv_ranges=color_ranges("green"),
    ))
    mask = detector.detect(frame, background=None)  # background not needed for detection
    assert mask[45, 45] == 255
    assert mask[5, 5] == 0


def test_color_mode_red_preset_wraps_hue():
    frame, _ = scene_with_rect(color=(0, 0, 255))  # red rag (BGR)
    detector = RagDetector(DetectionConfig(
        mode="color", min_area=10, kernel_size=3, dilate_iterations=1,
        hsv_ranges=color_ranges("red"),
    ))
    mask = detector.detect(frame)
    assert mask[45, 45] == 255


def test_color_mode_without_ranges_raises():
    frame, _ = scene_with_rect()
    detector = RagDetector(DetectionConfig(mode="color"))
    with pytest.raises(ValueError):
        detector.detect(frame)


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        RagDetector(DetectionConfig(mode="bogus"))


def test_unknown_color_preset_raises():
    with pytest.raises(ValueError):
        color_ranges("not-a-color")


def test_color_presets_are_valid_hsv():
    for name, ranges in COLOR_PRESETS.items():
        assert ranges, name
        for lower, upper in ranges:
            assert len(lower) == 3 and len(upper) == 3
            assert all(0 <= v <= 255 for v in lower + upper)
            assert 0 <= lower[0] <= 179 and 0 <= upper[0] <= 179


def test_empty_frame_raises():
    detector = auto_detector()
    with pytest.raises(ValueError):
        detector.detect(np.zeros((0, 0, 3), dtype=np.uint8), np.zeros((1, 1, 3), np.uint8))


def test_grayscale_frame_raises():
    detector = auto_detector()
    gray = np.zeros((10, 10), dtype=np.uint8)
    with pytest.raises(ValueError):
        detector.detect(gray, np.zeros((10, 10, 3), np.uint8))
