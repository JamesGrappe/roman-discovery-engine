"""Grouping detections of the same astrophysical object across exposures, by sky position.

Works identically on real data: no truth involved.
"""

from __future__ import annotations

import faiss
import numpy as np

CANDIDATES = 8


def unit_vectors(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    return np.ascontiguousarray(
        np.c_[np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], dtype=np.float64
    )


def repeat_partners(
    ra_deg: np.ndarray, dec_deg: np.ndarray, exposure: np.ndarray, radius_arcsec: float
) -> np.ndarray:
    """Index of the nearest detection from a *different* exposure within ``radius_arcsec``,
    or -1. ``exposure`` is any per-detection exposure code."""
    xyz = unit_vectors(ra_deg, dec_deg)
    index = faiss.IndexFlatL2(3)
    index.add(xyz.astype(np.float32))
    k = min(CANDIDATES, len(xyz))
    _, nn = index.search(xyz.astype(np.float32), k)
    # float32 chord lengths are too coarse at sub-arcsec scale: recompute angles in float64.
    cos_sep = np.einsum("ij,ikj->ik", xyz, xyz[np.maximum(nn, 0)])
    sep_arcsec = np.degrees(np.arccos(np.clip(cos_sep, -1.0, 1.0))) * 3600.0
    ok = (nn >= 0) & (exposure[np.maximum(nn, 0)] != exposure[:, None])
    ok &= sep_arcsec <= radius_arcsec
    sep_arcsec = np.where(ok, sep_arcsec, np.inf)
    best = sep_arcsec.argmin(axis=1)
    rows = np.arange(len(xyz))
    return np.where(ok[rows, best], nn[rows, best], -1)
