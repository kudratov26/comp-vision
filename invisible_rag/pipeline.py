"""Frame pipeline: detect the rag, then render it invisible."""

from __future__ import annotations

import numpy as np

from .detect import RagDetector
from .invisibility import apply_invisibility


def process_frame(
    frame: np.ndarray,
    background: np.ndarray,
    detector: RagDetector,
    feather: int = 11,
) -> np.ndarray:
    """Detect the rag in ``frame`` and return it composited out over ``background``."""
    mask = detector.detect(frame, background)
    return apply_invisibility(frame, background, mask, feather=feather)


def detect_mask(frame: np.ndarray, background: np.ndarray, detector: RagDetector) -> np.ndarray:
    """Return just the rag mask (uint8 0/255) for debugging / visualization."""
    return detector.detect(frame, background)
