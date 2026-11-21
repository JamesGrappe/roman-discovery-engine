"""Grouping detections of the same astrophysical object across exposures, by sky position.

Works identically on real data: no truth involved. All matching is exact float64 (sky.py).
"""

from __future__ import annotations

import numpy as np

from roman_engine.sky import pairs_within, unit_vectors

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


def incremental_groups(
    ra_deg: np.ndarray, dec_deg: np.ndarray, exposure: np.ndarray, radius_arcsec: float
) -> np.ndarray:
    """Position groups built one exposure at a time, for surveys with hundreds of epochs.

    ``position_groups`` materialises every pair within the radius, which grows with epochs
    squared (a time-domain field with ~300 epochs per position needs ~10^9 pairs). Here each
    exposure's detections join the group whose running mean position is nearest within
    ``radius_arcsec`` and the rest start new groups, so the cost grows linearly. Labels follow
    ``position_groups``: the smallest member index. Two detections of one exposure never share a
    group unless both match it (sep deblends them as different sources).
    """
    labels = np.full(len(ra_deg), -1, dtype=np.int64)
    xyz = unit_vectors(ra_deg, dec_deg)
    sums = np.empty((0, 3))  # running sum of member unit vectors per group
    first = np.empty(0, dtype=np.int64)  # smallest member index per group
    codes, inverse = np.unique(exposure, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    bounds = np.searchsorted(inverse[order], np.arange(len(codes) + 1))
    for k in range(len(codes)):
        rows = order[bounds[k] : bounds[k + 1]]
        gid = np.full(len(rows), -1, dtype=np.int64)
        if len(sums):
            c = sums / np.linalg.norm(sums, axis=1, keepdims=True)
            c_ra = np.degrees(np.arctan2(c[:, 1], c[:, 0])) % 360.0
            c_dec = np.degrees(np.arcsin(c[:, 2]))
            i, j, sep = pairs_within(ra_deg[rows], dec_deg[rows], c_ra, c_dec, radius_arcsec)
            o = np.lexsort((sep, i))  # by detection, nearest group first
            i, j = i[o], j[o]
            nearest = np.ones(len(i), dtype=bool)
            nearest[1:] = i[1:] != i[:-1]
            gid[i[nearest]] = j[nearest]
        new = gid < 0
        gid[new] = len(sums) + np.arange(new.sum())
        sums = np.vstack([sums, np.zeros((new.sum(), 3))])
        first = np.r_[first, rows[new]]
        np.add.at(sums, gid, xyz[rows])
        np.minimum.at(first, gid, rows)
        labels[rows] = gid
    return first[labels]
