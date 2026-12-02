"""Unit tests for acquisition and background capture (no real camera)."""

import cv2
import numpy as np

from invisible_rag.capture import (
    capture_background,
    parse_source,
    read_frame,
    rewind,
)


class FakeCap:
    """Minimal cv2.VideoCapture stand-in returning a fixed list of frames."""

    def __init__(self, frames, fps=30.0):
        self.frames = [f.copy() for f in frames]
        self.fps = fps
        self.i = 0
        self.rewound = None

    def read(self):
        if self.i >= len(self.frames):
            return False, None
        frame = self.frames[self.i]
        self.i += 1
        return True, frame.copy()

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return self.fps
        return 0.0

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_POS_FRAMES:
            self.i = int(value)
            self.rewound = int(value)
        return True


def test_parse_source_int_vs_path():
    assert parse_source("0") == 0
    assert parse_source("1") == 1
    assert parse_source("12") == 12
    assert parse_source("clip.mp4") == "clip.mp4"
    assert parse_source("/dev/video0") == "/dev/video0"


def test_read_frame_returns_none_at_end():
    cap = FakeCap([np.zeros((4, 4, 3), np.uint8)])
    assert read_frame(cap) is not None
    assert read_frame(cap) is None


def test_capture_background_median_rejects_outlier():
    base = np.full((8, 8, 3), 100, dtype=np.uint8)
    frames = [base.copy() for _ in range(10)]
    frames[5] = np.full((8, 8, 3), 255, dtype=np.uint8)  # one bright outlier frame
    cap = FakeCap(frames, fps=10.0)
    bg = capture_background(cap, seconds=0.9, warmup_frames=0)
    assert bg.dtype == np.uint8
    assert np.all(bg == 100)  # median ignores the outlier


def test_capture_background_single_frame():
    frame = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)
    cap = FakeCap([frame], fps=30.0)
    bg = capture_background(cap, seconds=1.0, warmup_frames=0)
    assert np.array_equal(bg, frame)


def test_capture_background_uses_multiple_frames():
    frames = [np.full((4, 4, 3), i, dtype=np.uint8) for i in range(30)]
    cap = FakeCap(frames, fps=30.0)
    bg = capture_background(cap, seconds=1.0, warmup_frames=0)
    assert bg.shape == (4, 4, 3)
    assert 0 < int(bg[0, 0, 0]) < 29  # median of 0..29-ish, not first/last frame


def test_capture_background_raises_when_no_frames():
    cap = FakeCap([], fps=30.0)
    try:
        capture_background(cap, seconds=1.0, warmup_frames=0)
    except RuntimeError:
        return
    raise AssertionError("expected RuntimeError")


def test_rewind_seeks_to_start():
    cap = FakeCap([np.zeros((4, 4, 3), np.uint8)] * 3)
    read_frame(cap)
    read_frame(cap)
    rewind(cap)
    assert cap.i == 0
