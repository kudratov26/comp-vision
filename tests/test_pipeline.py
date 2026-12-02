"""Pipeline tests: synthetic scene in -> rag restored to background out."""

import numpy as np

from invisible_rag.detect import DetectionConfig, RagDetector
from invisible_rag.pipeline import detect_mask, process_frame


def test_process_frame_restores_background_under_rag():
    size = 120
    background = np.full((size, size, 3), 127, dtype=np.uint8)
    # add a checker texture to the background so restoration is verifiable
    background[::8, ::8] = 200
    frame = background.copy()
    frame[40:80, 40:80] = 255  # a white rag dropped on the scene

    detector = RagDetector(DetectionConfig(mode="auto", min_area=50, kernel_size=3, dilate_iterations=1))
    out = process_frame(frame, background, detector, feather=0)

    assert out.shape == frame.shape
    # the rag region is restored to exactly the clean background
    assert np.array_equal(out[45:75, 45:75], background[45:75, 45:75])
    # everything matches the clean background now
    assert np.array_equal(out, background)


def test_detect_mask_returns_binary_mask():
    background = np.full((60, 60, 3), 127, dtype=np.uint8)
    frame = background.copy()
    frame[10:30, 10:30] = 255
    detector = RagDetector(DetectionConfig(mode="auto", min_area=20, kernel_size=3, dilate_iterations=0))
    mask = detect_mask(frame, background, detector)
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)).issubset({0, 255})
    assert mask[20, 20] == 255
