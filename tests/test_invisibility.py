"""Unit tests for invisibility rendering."""

import numpy as np

from invisible_rag.invisibility import apply_invisibility, feather_mask, match_size


def frame(h=8, w=8, value=100):
    return np.full((h, w, 3), value, dtype=np.uint8)


def test_empty_mask_returns_frame_unchanged():
    f = frame()
    bg = frame(value=0)
    mask = np.zeros((8, 8), dtype=np.uint8)
    out = apply_invisibility(f, bg, mask)
    assert np.array_equal(out, f)


def test_full_mask_returns_background():
    f = frame(value=100)
    bg = frame(value=7)
    mask = np.full((8, 8), 255, dtype=np.uint8)
    out = apply_invisibility(f, bg, mask)
    assert np.array_equal(out, bg)


def test_partial_mask_composites_only_masked_region():
    f = frame(value=200)
    bg = frame(value=10)
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[2:6, 2:6] = 255
    out = apply_invisibility(f, bg, mask)
    assert np.all(out[2:6, 2:6] == 10)      # hidden region -> background
    assert np.all(out[:2] == 200)           # untouched region -> frame
    assert np.all(out[6:] == 200)


def test_inputs_are_not_modified():
    f = frame(value=200)
    bg = frame(value=10)
    mask = np.full((8, 8), 255, dtype=np.uint8)
    f0, bg0, m0 = f.copy(), bg.copy(), mask.copy()
    apply_invisibility(f, bg, mask, feather=3)
    assert np.array_equal(f, f0)
    assert np.array_equal(bg, bg0)
    assert np.array_equal(mask, m0)


def test_output_dtype_and_shape():
    f = frame(value=200)
    bg = frame(value=10)
    mask = np.full((8, 8), 255, dtype=np.uint8)
    out = apply_invisibility(f, bg, mask)
    assert out.dtype == np.uint8
    assert out.shape == f.shape


def test_background_resized_to_frame():
    f = frame(h=16, w=16, value=200)
    bg_small = frame(h=4, w=4, value=10)
    mask = np.full((16, 16), 255, dtype=np.uint8)
    out = apply_invisibility(f, bg_small, mask)
    assert out.shape == f.shape
    assert np.all(out == 10)


def test_mask_resized_to_frame():
    f = frame(h=16, w=16, value=200)
    bg = frame(h=16, w=16, value=10)
    mask_small = np.full((8, 8), 255, dtype=np.uint8)
    out = apply_invisibility(f, bg, mask_small)
    assert np.all(out == 10)


def test_feather_produces_soft_edge_blend():
    # frame=200, background=0; left half hidden. With feathering, a pixel on the
    # boundary should land strictly between the two extremes.
    f = frame(value=200)
    bg = frame(value=0)
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[:, 4:] = 255
    hard = apply_invisibility(f, bg, mask, feather=0)
    soft = apply_invisibility(f, bg, mask, feather=3)
    assert hard[4, 4, 0] == 0 and hard[4, 3, 0] == 200          # hard boundary
    assert 0 < soft[4, 4, 0] < 200                              # softened boundary
    # well inside the hidden region it's fully background
    assert soft[4, 7, 0] == 0


def test_feather_mask_range_and_dtype():
    mask = np.full((8, 8), 255, dtype=np.uint8)
    mask[:, 4:] = 0
    a = feather_mask(mask, ksize=3)
    assert a.dtype == np.float32
    assert a.shape == mask.shape
    assert a.min() >= 0.0 and a.max() <= 1.0


def test_match_size_resizes_only_when_needed():
    img = frame(h=4, w=4)
    assert match_size(img, (4, 4)) is img
    assert match_size(img, (8, 8)).shape == (8, 8, 3)
