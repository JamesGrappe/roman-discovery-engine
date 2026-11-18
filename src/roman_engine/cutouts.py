"""Fixed-size postage stamps around detected sources, and their display stretch."""

from __future__ import annotations

import numpy as np


def inside_mask(x: np.ndarray, y: np.ndarray, shape: tuple[int, int], size: int) -> np.ndarray:
    """Sources whose ``size``-pixel stamp lies fully inside an image of ``shape`` (ny, nx)."""
    half = size // 2
    xi, yi = np.rint(x).astype(int), np.rint(y).astype(int)
    ny, nx = shape
    return (xi - half >= 0) & (yi - half >= 0) & (xi + half <= nx) & (yi + half <= ny)


def stamp(image: np.ndarray, x: float, y: float, size: int) -> np.ndarray:
    half = size // 2
    xi, yi = round(x), round(y)
    return image[yi - half : yi + half, xi - half : xi + half]


def dilate(masks: np.ndarray, r: int) -> np.ndarray:
    """Binary dilation of (n, h, w) masks with a (2r+1)-square structuring element."""
    if r == 0:
        return masks
    h, w = masks.shape[-2:]
    padded = np.pad(masks, ((0, 0), (r, r), (r, r)))
    out = masks.copy()
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            out |= padded[:, dy : dy + h, dx : dx + w]
    return out


def asinh_to_uint8(stamp_bkgsub: np.ndarray, noise: float, softening: float = 3.0) -> np.ndarray:
    """arcsinh stretch with the linear-to-log knee at ``softening`` x noise, clipped at -1 sigma
    and at the stamp maximum. Flipped vertically so the PNG matches DS9 orientation (FITS row 0
    is the bottom)."""
    z = np.arcsinh(stamp_bkgsub / (softening * noise))
    lo = np.arcsinh(-1.0 / softening)
    hi = max(float(z.max()), lo + 1e-6)
    scaled = np.clip((z - lo) / (hi - lo), 0.0, 1.0)
    return np.flipud((scaled * 255.0).round().astype(np.uint8))
