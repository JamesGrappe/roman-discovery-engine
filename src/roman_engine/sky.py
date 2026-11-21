"""Exact sub-arcsecond sky matching in float64.

FAISS is not used for sky positions: on the full catalogue its float32 L2 range search on unit
vectors returns roughly 100x too many matches at 0.15", because squared chords of ~1e-13 are
below float32 resolution once it switches to the BLAS (norm expansion) path. Small test sets
take an exact path, so the failure only appears at scale.

Here both sets are projected onto one gnomonic tangent plane (arcsec), bucketed on a grid of
cell size = radius, and candidate pairs from the 3x3 neighbouring cells are checked with float64
unit-vector chords.
"""

from __future__ import annotations

import numpy as np

MAX_FIELD_DEG = 10.0
"""Tangent-plane bucketing is only used for fields this compact; larger ones fail loudly."""


def unit_vectors(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    return np.ascontiguousarray(
        np.c_[np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], dtype=np.float64
    )


def offset_positions(
    ra_deg: np.ndarray, dec_deg: np.ndarray, east_arcsec: np.ndarray, north_arcsec: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Positions displaced from each (ra, dec) by gnomonic tangent-plane offsets (arcsec)."""
    c = unit_vectors(ra_deg, dec_deg)
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    east = np.c_[-np.sin(ra), np.cos(ra), np.zeros_like(ra)]
    north = np.c_[-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)]
    scale = np.radians(1.0 / 3600.0)
    p = c + scale * (east_arcsec[:, None] * east + north_arcsec[:, None] * north)
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    return np.degrees(np.arctan2(p[:, 1], p[:, 0])) % 360.0, np.degrees(np.arcsin(p[:, 2]))


def _tangent_plane(xyz: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """Gnomonic (xi, eta) in arcsec about the unit vector ``centre``."""
    east = np.cross([0.0, 0.0, 1.0], centre)
    if np.linalg.norm(east) < 1e-12:  # centre at a pole
        east = np.array([1.0, 0.0, 0.0])
    east /= np.linalg.norm(east)
    north = np.cross(centre, east)
    w = xyz @ centre
    if w.min() < np.cos(np.radians(MAX_FIELD_DEG)):
        raise ValueError(f"positions span more than {MAX_FIELD_DEG} deg from the field centre")
    return np.degrees(np.c_[xyz @ east, xyz @ north] / w[:, None]) * 3600.0


def tangent_arcsec(
    ra_deg: np.ndarray, dec_deg: np.ndarray, centre_ra: float, centre_dec: float
) -> np.ndarray:
    """(n, 2) gnomonic (east, north) offsets in arcsec about (centre_ra, centre_dec)."""
    centre = unit_vectors(np.array([centre_ra]), np.array([centre_dec]))[0]
    return _tangent_plane(unit_vectors(ra_deg, dec_deg), centre)


def pairs_within(
    ra_a: np.ndarray,
    dec_a: np.ndarray,
    ra_b: np.ndarray,
    dec_b: np.ndarray,
    radius_arcsec: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All (i, j, separation_arcsec) with separation(a[i], b[j]) <= radius, exactly.
    Self-pairs are included when a and b are the same set."""
    xa, xb = unit_vectors(ra_a, dec_a), unit_vectors(ra_b, dec_b)
    centre = xa.sum(axis=0) + xb.sum(axis=0)
    centre /= np.linalg.norm(centre)
    pa, pb = _tangent_plane(xa, centre), _tangent_plane(xb, centre)

    cell_a = np.floor(pa / radius_arcsec).astype(np.int64)
    cell_b = np.floor(pb / radius_arcsec).astype(np.int64)
    lo = np.minimum(cell_a.min(axis=0), cell_b.min(axis=0)) - 1
    span = int(max(cell_a.max(), cell_b.max()) - lo.min()) + 3

    def key(c: np.ndarray) -> np.ndarray:
        return (c[:, 0] - lo[0]) * span + (c[:, 1] - lo[1])

    order_b = np.argsort(key(cell_b), kind="stable")
    keys_b = key(cell_b)[order_b]

    ii, jj = [], []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            k = key(cell_a + np.array([dx, dy]))
            start = np.searchsorted(keys_b, k, side="left")
            count = np.searchsorted(keys_b, k, side="right") - start
            total = int(count.sum())
            if not total:
                continue
            first = np.cumsum(count) - count
            offset = np.arange(total) - np.repeat(first, count)
            ii.append(np.repeat(np.arange(len(xa)), count))
            jj.append(order_b[np.repeat(start, count) + offset])
    if not ii:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, np.empty(0)
    i, j = np.concatenate(ii), np.concatenate(jj)
    chord = np.linalg.norm(xa[i] - xb[j], axis=1)
    sep = np.degrees(2.0 * np.arcsin(np.minimum(chord / 2.0, 1.0))) * 3600.0
    ok = sep <= radius_arcsec
    return i[ok], j[ok], sep[ok]
