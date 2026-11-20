"""Grouping detections of the same astrophysical object across exposures, by sky position.

Works identically on real data: no truth involved. All matching is exact float64 (sky.py).
"""

from __future__ import annotations

import numpy as np

from roman_engine.sky import pairs_within

REPEAT_RADIUS_ARCSEC = 0.15
"""Detections closer than this in different exposures are the same object: 100% pure and
complete against truth on the full OpenUniverse preview store (~1.4 px)."""


def position_groups(ra_deg: np.ndarray, dec_deg: np.ndarray, radius_arcsec: float) -> np.ndarray:
    """Friends-of-friends labels: detections linked by chains of separations <= radius share a
    label (the smallest member index)."""
    i, j, _ = pairs_within(ra_deg, dec_deg, ra_deg, dec_deg, radius_arcsec)
    labels = np.arange(len(ra_deg))
    while True:
        new = labels.copy()
        np.minimum.at(new, i, labels[j])
        new = new[new]  # pointer jumping: follow labels to their own labels
        if np.array_equal(new, labels):
            return labels
        labels = new


def repeat_partners(
    ra_deg: np.ndarray, dec_deg: np.ndarray, exposure: np.ndarray, radius_arcsec: float
) -> np.ndarray:
    """Index of the nearest detection from a *different* exposure within ``radius_arcsec``,
    or -1. ``exposure`` is any per-detection exposure code."""
    i, j, sep = pairs_within(ra_deg, dec_deg, ra_deg, dec_deg, radius_arcsec)
    ok = exposure[i] != exposure[j]
    i, j, sep = i[ok], j[ok], sep[ok]
    order = np.lexsort((sep, i))  # by i, nearest first
    i, j = i[order], j[order]
    first = np.r_[True, i[1:] != i[:-1]]
    out = np.full(len(ra_deg), -1, dtype=np.int64)
    out[i[first]] = j[first]
    return out
