"""Rag (cloth) detection producing a binary mask of pixels to hide."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

# HSV ranges (OpenCV: H in [0,179], S/V in [0,255]) for common cloth colors.
# Each preset is a list of (lower, upper) inclusive bounds; red wraps around H=0.
COLOR_PRESETS: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    "red": [((0, 120, 70), (10, 255, 255)), ((170, 120, 70), (179, 255, 255))],
    "orange": [((10, 100, 100), (20, 255, 255))],
    "yellow": [((20, 100, 100), (35, 255, 255))],
    "green": [((35, 60, 40), (85, 255, 255))],
    "blue": [((95, 60, 40), (130, 255, 255))],
    "purple": [((130, 50, 50), (160, 255, 255))],
    "white": [((0, 0, 180), (179, 40, 255))],
    "black": [((0, 0, 0), (179, 255, 60))],
}

MODES = ("auto", "color")


@dataclass
class DetectionConfig:
    """Tunables for :class:`RagDetector`."""

    mode: str = "auto"  # one of MODES
    threshold: int = 30  # per-channel-ish absdiff threshold for "auto" mode
    min_area: float = 800.0  # discard connected components smaller than this (px)
    kernel_size: int = 5  # morphology kernel size
    dilate_iterations: int = 2  # grow the mask to cover rag edges
    blur_ksize: int = 5  # Gaussian pre-blur to suppress sensor noise
    hsv_ranges: list[tuple[tuple[int, int, int], tuple[int, int, int]]] = field(
        default_factory=list
    )  # used in "color" mode


def color_ranges(name: str) -> list[tuple[tuple[int, int, int], tuple[int, int, int]]]:
    """Return HSV ranges for a named cloth color preset."""
    key = name.strip().lower()
    if key not in COLOR_PRESETS:
        choices = ", ".join(sorted(COLOR_PRESETS))
        raise ValueError(f"unknown color {name!r}; choices: {choices}")
    return COLOR_PRESETS[key]


def _hsv_point(p: tuple[int, int, int]) -> np.ndarray:
    """Clamp an (H, S, V) triple to OpenCV HSV ranges -> uint8 array."""
    h = min(179, max(0, int(p[0])))
    s = min(255, max(0, int(p[1])))
    v = min(255, max(0, int(p[2])))
    return np.array([h, s, v], dtype=np.uint8)


class RagDetector:
    """Find the rag in a frame and return a uint8 mask (255 = hide, 0 = keep)."""

    def __init__(self, config: DetectionConfig | None = None) -> None:
        self.config = config or DetectionConfig()
        if self.config.mode not in MODES:
            raise ValueError(f"unknown mode {self.config.mode!r}; choices: {MODES}")
        k = max(1, self.config.kernel_size | 1)  # force odd
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        b = max(1, self.config.blur_ksize | 1)
        self._blur = (b, b)

    def detect(self, frame: np.ndarray, background: np.ndarray | None = None) -> np.ndarray:
        """Return an HxW uint8 mask (0/255) marking the rag pixels in ``frame``."""
        if frame is None or frame.size == 0:
            raise ValueError("empty frame")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("expected an HxWx3 BGR frame")

        cfg = self.config
        if cfg.mode == "color":
            mask = self._color_mask(frame)
        else:
            if background is None:
                raise ValueError("background is required in 'auto' mode")
            mask = self._foreground_mask(frame, background)

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)
        if cfg.dilate_iterations > 0:
            mask = cv2.dilate(mask, self._kernel, iterations=cfg.dilate_iterations)
        return self._filter_components(mask, cfg.min_area)

    # -- internals ---------------------------------------------------------
    def _color_mask(self, frame: np.ndarray) -> np.ndarray:
        ranges = self.config.hsv_ranges
        if not ranges:
            raise ValueError("color mode needs hsv_ranges (see detect.color_ranges)")
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame, self._blur, 0), cv2.COLOR_BGR2HSV)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        for lower, upper in ranges:
            lo = _hsv_point(lower)
            hi = _hsv_point(upper)
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lo, hi))
        return mask

    def _foreground_mask(self, frame: np.ndarray, background: np.ndarray) -> np.ndarray:
        if background.shape != frame.shape:
            background = cv2.resize(background, (frame.shape[1], frame.shape[0]))
        a = cv2.GaussianBlur(frame, self._blur, 0)
        b = cv2.GaussianBlur(background, self._blur, 0)
        diff = cv2.absdiff(a, b)
        gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, self.config.threshold, 255, cv2.THRESH_BINARY)
        return mask

    @staticmethod
    def _filter_components(mask: np.ndarray, min_area: float) -> np.ndarray:
        if min_area <= 0:
            return mask
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        out = np.zeros_like(mask)
        for i in range(1, n):  # skip background label 0
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                out[labels == i] = 255
        return out
