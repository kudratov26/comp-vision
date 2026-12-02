"""Invisibility rendering: composite the clean background over the rag."""

from __future__ import annotations

import cv2
import numpy as np

Mask = np.ndarray  # HxW uint8, 255 = hide, 0 = keep


def match_size(image: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Resize ``image`` to ``(height, width)`` if it does not already match."""
    height, width = shape
    if image.shape[:2] != (height, width):
        return cv2.resize(image, (width, height))
    return image


def feather_mask(mask: Mask, ksize: int = 0) -> np.ndarray:
    """Return a float32 alpha in [0,1]; ``ksize>1`` softens edges with a blur."""
    alpha = (mask.astype(np.float32) / 255.0).clip(0.0, 1.0)
    k = int(ksize)
    if k > 1:
        k |= 1  # force odd
        alpha = cv2.GaussianBlur(alpha, (k, k), 0).clip(0.0, 1.0)
    return alpha


def apply_invisibility(
    frame: np.ndarray,
    background: np.ndarray,
    mask: Mask,
    feather: int = 0,
) -> np.ndarray:
    """Return ``frame`` with ``mask`` regions replaced by ``background``.

    ``mask`` marks pixels to hide (255) or keep (0). ``feather`` is an optional
    odd blur size on the mask edge for a seamless blend. ``background`` is
    resized to the frame if needed. Inputs are not modified.
    """
    if frame is None or frame.size == 0:
        raise ValueError("empty frame")
    if mask.shape[:2] != frame.shape[:2]:
        mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]),
                          interpolation=cv2.INTER_NEAREST)

    bg = match_size(background, frame.shape[:2])
    alpha = feather_mask(mask, feather)[..., None]  # HxWx1

    out = frame.astype(np.float32) * (1.0 - alpha) + bg.astype(np.float32) * alpha
    return out.round().clip(0, 255).astype(np.uint8)
