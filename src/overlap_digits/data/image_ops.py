"""Shared image operations matching the P01 notebook's image/mask semantics.

These helpers are extracted from notebooks/explore_data.ipynb so P02's generator
uses the same pixel clipping, mask thresholding, and overlap definition.
"""
from __future__ import annotations

import numpy as np


def convert_to_numpy(image):
    """Convert a MNIST tensor/array to a validated float32 2-D image."""
    if hasattr(image, "detach"):
        image = image.detach().cpu().numpy()
    elif hasattr(image, "numpy"):
        image = image.numpy()
    image = np.asarray(image, dtype=np.float32)
    if image.ndim == 3:
        image = image.squeeze(0)
    if image.ndim != 2:
        raise ValueError("source image must be 2-D")
    if not np.all(np.isfinite(image)):
        raise ValueError("source image contains non-finite values")
    if image.min() < 0 or image.max() > 1:
        raise ValueError("source image pixels must be in [0,1]")
    return image


def sample_position(rng, canvas_size, image_shape):
    """Choose a valid top-left (x,y) using a NumPy Generator."""
    height, width = image_shape
    if height > canvas_size or width > canvas_size:
        raise ValueError("source image larger than canvas")
    x = int(rng.integers(0, canvas_size - width + 1))
    y = int(rng.integers(0, canvas_size - height + 1))
    return x, y


def place_digit(canvas, image, x, y):
    """Place a digit using P01's clipped additive blend (sum_clip)."""
    height, width = image.shape
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(canvas.shape[1], x + width), min(canvas.shape[0], y + height)
    if x0 >= x1 or y0 >= y1:
        return
    sx0, sy0 = x0 - x, y0 - y
    sx1, sy1 = sx0 + (x1 - x0), sy0 + (y1 - y0)
    canvas[y0:y1, x0:x1] = np.clip(
        canvas[y0:y1, x0:x1] + image[sy0:sy1, sx0:sx1], 0.0, 1.0
    )


def place_mask(canvas, mask, x, y):
    """Place a binary source mask on a canvas with logical OR."""
    height, width = mask.shape
    canvas[y:y + height, x:x + width] |= mask


def calculate_overlap(mask1, mask2):
    """P01 overlap ratio: intersection / smaller source-mask area."""
    intersection = int(np.logical_and(mask1, mask2).sum())
    denominator = min(int(mask1.sum()), int(mask2.sum()))
    if denominator == 0:
        raise ValueError("overlap undefined for an empty source mask")
    return float(intersection / denominator), intersection


def get_overlap_bin(overlap_ratio):
    """P01/DATA.md overlap bins (boundary values belong to lower bin)."""
    if overlap_ratio is None or overlap_ratio == 0:
        return "none"
    if overlap_ratio <= 0.15:
        return "low"
    if overlap_ratio <= 0.35:
        return "medium"
    return "high"
