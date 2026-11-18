"""OpenUniverse2024 per-SCA truth tables, and matching detections against them.

Simulation-only: real Roman data has no truth. Nothing downstream of evaluation may depend on it.
"""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import s3fs

from roman_engine.s3 import ROMAN_PREVIEW

TRUTH_DTYPE = np.dtype(
    [
        ("object_id", "i8"),
        ("ra", "f8"),
        ("dec", "f8"),
        ("x", "f8"),
        ("y", "f8"),
        ("realized_flux", "f8"),
        ("flux", "f8"),
        ("mag", "f8"),
        ("obj_type", "U9"),
    ]
)
_MATCH_CANDIDATES = 8


def load_truth(path: Path) -> np.ndarray:
    """Truth rows with pixel coordinates converted from GalSim's 1-indexed to 0-indexed."""
    t = np.loadtxt(path, dtype=TRUTH_DTYPE, comments="#", ndmin=1)
    t["x"] -= 1.0
    t["y"] -= 1.0
    return t


def on_chip(truth: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    ny, nx = shape
    x, y = truth["x"], truth["y"]
    return (x >= -0.5) & (y >= -0.5) & (x < nx - 0.5) & (y < ny - 0.5)


def match_truth(
    x: np.ndarray, y: np.ndarray, truth: np.ndarray, radius_px: float
) -> tuple[np.ndarray, np.ndarray]:
    """Index into ``truth`` of the brightest truth object within ``radius_px`` of each detection
    (-1 if none), and the pixel separation to it (NaN if none).

    Brightest rather than nearest: faint truth objects are dense (~1 per 700 px^2), so the nearest
    one is often an undetectable neighbour of the object sep actually found.
    """
    index = faiss.IndexFlatL2(2)
    index.add(np.ascontiguousarray(np.c_[truth["x"], truth["y"]], dtype=np.float32))
    k = min(_MATCH_CANDIDATES, len(truth))
    d2, nn = index.search(np.ascontiguousarray(np.c_[x, y], dtype=np.float32), k)

    within = (nn >= 0) & (d2 <= radius_px**2)
    flux = np.where(within, truth["realized_flux"][nn], -np.inf)
    rows = np.arange(len(x))
    best = flux.argmax(axis=1)
    matched = within[rows, best]
    idx = np.where(matched, nn[rows, best], -1)
    sep_px = np.where(matched, np.sqrt(d2[rows, best]), np.nan)
    return idx, sep_px


GALAXY_CATALOG = "roman_rubin_cats_v1.1.2_faint"
MORPHOLOGY_COLUMNS = [
    "galaxy_id",
    "diskHalfLightRadiusArcsec",
    "diskEllipticity1",
    "diskEllipticity2",
    "spheroidHalfLightRadiusArcsec",
    "redshift",
]


def galaxy_morphology(fs: s3fs.S3FileSystem, healpix: int, cache_dir: Path) -> pa.Table:
    """Intrinsic (pre-PSF) galaxy shape parameters from the OpenUniverse input catalogue, for
    one healpix file. Cached locally: the remote file is ~370 MB, the needed columns far less.
    Galaxy ids equal the truth-table ``object_id``s."""
    cache = cache_dir / f"galaxy_morph_{healpix}.parquet"
    if not cache.exists():
        key = f"{ROMAN_PREVIEW}/{GALAXY_CATALOG}/galaxy_{healpix}.parquet"
        with fs.open(key) as f:
            table = pq.read_table(f, columns=MORPHOLOGY_COLUMNS)
        cache_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, cache)
    return pq.read_table(cache)
