"""Camera / video acquisition and clean-background reference capture."""

from __future__ import annotations

import time
from typing import Union

import cv2
import numpy as np

Source = Union[int, str]


def parse_source(raw: str) -> Source:
    """Parse a CLI source string: a bare integer is a camera index, else a path."""
    try:
        return int(raw)
    except ValueError:
        return raw


def open_capture(
    source: Source = 0,
    width: int | None = None,
    height: int | None = None,
) -> cv2.VideoCapture:
    """Open a camera index or video/image file; raise ``RuntimeError`` on failure."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"could not open video source: {source!r}")
    if width is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height is not None:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def read_frame(cap: cv2.VideoCapture) -> np.ndarray | None:
    """Read one BGR frame; return ``None`` when the stream is exhausted."""
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    return frame


def capture_background(
    cap: cv2.VideoCapture,
    seconds: float = 2.0,
    max_frames: int = 90,
    warmup_frames: int = 5,
) -> np.ndarray:
    """Capture a clean background reference as a per-pixel temporal median.

    The scene must be empty of the rag (and anything else to hide) while this
    runs. A median across several frames rejects sensor noise and small
    flicker. Frames are discarded for ``warmup_frames`` first so auto-exposure
    can settle. Works with both live cameras and video files.
    """
    if seconds < 0:
        raise ValueError("seconds must be >= 0")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps <= 1:  # NaN / 0 / garbage -> assume 30
        fps = 30.0
    target_frames = max(1, min(max_frames, int(round(seconds * fps)) or 1))

    for _ in range(max(0, warmup_frames)):
        if read_frame(cap) is None:
            break

    frames: list[np.ndarray] = []
    deadline = time.monotonic() + seconds + 1.0  # hard stop for slow sources
    while len(frames) < target_frames and time.monotonic() < deadline:
        frame = read_frame(cap)
        if frame is None:
            break
        frames.append(frame)

    if not frames:
        raise RuntimeError("could not read any frames to build the background")
    if len(frames) == 1:
        return frames[0].copy()
    return np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)


def rewind(cap: cv2.VideoCapture) -> None:
    """Rewind a seekable source (video file) to the first frame; no-op for cameras."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
