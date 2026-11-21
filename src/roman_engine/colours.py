"""Multi-band fluxes of every reference-band object, by forced photometry at its sky position.

    roman-colours --store store --reference H158      (needs ingest --keep-raw of every band)

Bands are separate exposures with their own pointing, roll and pixel grid, so cutouts cannot
simply be stacked as channels. Instead each position group of the reference band (its repeat
detections, ``groups.position_groups``) is measured in a fixed circular aperture at the group's
mean position in every exposure of every band that covers it, the reference band included so
all bands share one aperture. Per band, the flux is the median over exposures and the error is
the median single-exposure error / sqrt(n) (x1.25 for the median).

Writes ``store/derived/colours.parquet``: det_id (reference-band rows), and per band
``flux_<band>``, ``err_<band>``, ``n_<band>`` (exposures measured; flux NaN where 0).

Aperture fluxes are not total fluxes: the PSF widens from Y106 to F184, so a point source's
colour carries a constant aperture offset. That offset is the same for every object of a given
profile, which is all a similarity search needs.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import sep

from roman_engine.concentration import derived_path
from roman_engine.groups import REPEAT_RADIUS_ARCSEC, position_groups
from roman_engine.image import load_exposure
from roman_engine.power import keep_awake
from roman_engine.s3 import parse_image_key
from roman_engine.sky import unit_vectors
from roman_engine.store import Store
from roman_engine.timedomain import EDGE_MARGIN_PX, footprint_box

APERTURE_PX = 4.0
MEDIAN_ERR_FACTOR = 1.2533


def colours_path(store: Store) -> Path:
    return derived_path(store).with_name("colours.parquet")


def read_colours(store: Store) -> pa.Table:
    return pq.read_table(colours_path(store))


_POSITIONS: tuple[np.ndarray, np.ndarray] = (np.empty(0), np.empty(0))


def _init_worker(ra: np.ndarray, dec: np.ndarray) -> None:
    """Ship the (large) position arrays to each worker once, not with every task."""
    global _POSITIONS
    _POSITIONS = (ra, dec)


def measure_exposure(
    path: Path, aperture_px: float = APERTURE_PX
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(position indices, flux, err) for the usable positions this exposure covers (positions
    from the worker initializer)."""
    ra, dec = _POSITIONS
    exp = load_exposure(path)
    mask = exp.dq != 0
    bkg = sep.Background(exp.sci, mask=mask)
    data = exp.sci - bkg.back()
    ny, nx = data.shape
    cand = np.flatnonzero(footprint_box(exp.wcs, nx, ny, ra, dec))
    x, y = exp.wcs.world_to_pixel_values(ra[cand], dec[cand])
    inside = (
        (x >= EDGE_MARGIN_PX)
        & (y >= EDGE_MARGIN_PX)
        & (x < nx - 1 - EDGE_MARGIN_PX)
        & (y < ny - 1 - EDGE_MARGIN_PX)
    )
    idx, x, y = cand[inside], x[inside], y[inside]
    # ERR holds a variance (see timedomain).
    flux, err, flag = sep.sum_circle(data, x, y, aperture_px, var=exp.err, mask=mask, subpix=5)
    good = flag == 0
    return idx[good], flux[good], err[good]


def group_centres(ra: np.ndarray, dec: np.ndarray, group: np.ndarray) -> tuple[np.ndarray, ...]:
    """(group id per row -> 0..m-1, centre ra, centre dec) from mean unit vectors."""
    uniq, inverse = np.unique(group, return_inverse=True)
    xyz = np.zeros((len(uniq), 3))
    np.add.at(xyz, inverse, unit_vectors(ra, dec))
    xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)
    c_ra = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0])) % 360.0
    c_dec = np.degrees(np.arcsin(xyz[:, 2]))
    return inverse, c_ra, c_dec


def per_band_medians(
    n_groups: int, idx: np.ndarray, flux: np.ndarray, err: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Median flux, error of that median, and count per group (NaN flux where count is 0)."""
    order = np.lexsort((flux, idx))
    idx, flux, err = idx[order], flux[order], err[order]
    uniq, start, count = np.unique(idx, return_index=True, return_counts=True)
    med_f = np.full(n_groups, np.nan)
    med_e = np.full(n_groups, np.nan)
    n = np.zeros(n_groups, dtype=np.int32)
    med_f[uniq] = [np.median(flux[s : s + c]) for s, c in zip(start, count, strict=True)]
    e = [np.median(err[s : s + c]) for s, c in zip(start, count, strict=True)]
    med_e[uniq] = MEDIAN_ERR_FACTOR * np.asarray(e) / np.sqrt(count)
    n[uniq] = count
    return med_f, med_e, n


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=Path("store"))
    p.add_argument("--reference", default="H158")
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--workers", type=int, default=4)
    return p.parse_args()


@keep_awake
def main() -> None:
    args = parse_args()
    store = Store.open(args.store)
    objs = store.band_objects(args.reference, ["ra", "dec"])
    det_id = objs["det_id"].to_numpy()
    ra, dec = objs["ra"].to_numpy(), objs["dec"].to_numpy()
    group_of_row, c_ra, c_dec = group_centres(
        ra, dec, position_groups(ra, dec, REPEAT_RADIUS_ARCSEC)
    )
    n_groups = len(c_ra)
    bands = sorted(store.manifest["bands"])
    keys = list(store.manifest["exposures"])
    print(f"{len(det_id)} {args.reference} detections in {n_groups} positions; bands {bands}")

    parts: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {b: [] for b in bands}
    t0 = time.perf_counter()
    pool = ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(c_ra, c_dec))
    with pool:
        futures = {k: pool.submit(measure_exposure, args.raw_dir / Path(k).name) for k in keys}
        for i, (k, fut) in enumerate(futures.items()):
            parts[parse_image_key(k).band].append(fut.result())
            if i % 50 == 0 or i == len(keys) - 1:
                print(f"  {i + 1}/{len(keys)} exposures  [{time.perf_counter() - t0:.0f} s]")

    columns: dict[str, np.ndarray] = {"det_id": det_id}
    for b in bands:
        idx, flux, err = (np.concatenate(c) for c in zip(*parts[b], strict=True))
        f, e, n = per_band_medians(n_groups, idx, flux, err)
        columns[f"flux_{b}"] = f[group_of_row]
        columns[f"err_{b}"] = e[group_of_row]
        columns[f"n_{b}"] = n[group_of_row]
        print(f"  {b}: measured at {np.mean(n > 0):.1%} of positions, median {np.median(n):.0f}")
    out = colours_path(store)
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns), out)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
