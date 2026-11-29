"""Light curves of every position, and the variables among them.

    roman-lightcurves --store store --band H158 [--raw-dir data/raw]

``roman-timedomain`` compares detections pairwise, which grows with epochs squared: fine for
the wide survey's ~23 epochs per position, impossible for the time-domain survey's hundreds
(~10^9 pairs). Here each position group of the band (its detections in every epoch,
``groups.position_groups``) is measured once per covering exposure, in a fixed aperture at the
group's mean position (``colours.measure_exposure``), which grows linearly with epochs.

Each exposure's flux scale is calibrated on bright groups (median ratio of its flux to the
group's median). A group's baseline is its median flux; each epoch's pull is
``(flux - baseline) / sqrt(err^2 + (eta baseline)^2)``, with the fractional floor ``eta`` fitted
so bright groups' pulls have unit robust width. A group is a candidate variable when at least
MIN_HIGH_EPOCHS epochs lie >= --thresh above its baseline (supernovae brighten; a dip-only group
is not counted). As in ``roman-timedomain``, a group is skipped when any of its detections is
elongated beyond MAX_ELONGATION (spike fragments) or lies within HALO_SCALE x the halo radius of
a bright source: diffraction spikes rotate with the telescope between visits, so at a fixed
position they come and go. Without these cuts 87% of false variables were such positions.

Writes ``store/timedomain/``:

    lc-<band>.parquet         group, exposure, mjd, flux, err, pull (one row per group x epoch)
    scales-<band>.parquet     exposure, mjd, scale (flux calibration; divide fluxes by it)
    variables-<band>.parquet  group, ra, dec, n_epochs, n_high, max_pull, peak_mjd, baseline,
                              peak_flux, confirmed (n_high >= MIN_HIGH_EPOCHS)
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from roman_engine.colours import _init_worker, group_centres, measure_exposure
from roman_engine.diffphot import fit_floor
from roman_engine.groups import REPEAT_RADIUS_ARCSEC, incremental_groups, position_groups
from roman_engine.image import exposure_header
from roman_engine.power import keep_awake
from roman_engine.s3 import parse_image_key
from roman_engine.sky import pairs_within
from roman_engine.store import Store
from roman_engine.timedomain import APERTURE_PX, HALO_SCALE, MAX_ELONGATION

MIN_HIGH_EPOCHS = 2
PIXEL_ARCSEC = 0.11
MIN_EPOCHS = 4
CALIB_MIN_SNR = 50.0
CALIB_MIN_GROUPS = 20


def group_medians(group: np.ndarray, values: np.ndarray, n_groups: int) -> np.ndarray:
    """Median of ``values`` per group id (NaN for groups without rows)."""
    order = np.lexsort((values, group))
    g, v = group[order], values[order]
    uniq, start, count = np.unique(g, return_index=True, return_counts=True)
    out = np.full(n_groups, np.nan)
    lo = v[start + (count - 1) // 2]
    hi = v[start + count // 2]
    out[uniq] = 0.5 * (lo + hi)
    return out


def wide_halo(
    store: Store, objs: pa.Table, row_group: np.ndarray, ra: np.ndarray, dec: np.ndarray
) -> np.ndarray:
    """Group centres within HALO_SCALE x the halo radius of any bright source.

    Each bright position counts once, at its brightest detection's S/N: matching every bright
    detection of a time-domain field (hundreds of epochs each) repeats the same pairs."""
    ex = store.manifest["extract"]
    b = np.flatnonzero(objs["bright_source"].to_numpy())
    out = np.zeros(len(ra), dtype=bool)
    if not len(b):
        return out
    flux_sn = objs["flux_iso"].to_numpy()[b] / objs["noise_rms"].to_numpy()[b]
    best = np.zeros(len(ra))
    np.maximum.at(best, row_group[b], flux_sn)
    src = np.flatnonzero(best > 0)
    radius = HALO_SCALE * ex["halo_r0_px"] * np.sqrt(best[src] / ex["halo_f0_sn"]) * PIXEL_ARCSEC
    i, j, sep = pairs_within(ra, dec, ra[src], dec[src], float(radius.max()))
    out[i[sep < radius[j]]] = True
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=Path("store"))
    p.add_argument("--band", default="H158")
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--thresh", type=float, default=5.0)
    p.add_argument(
        "--incremental",
        action="store_true",
        help="group detections exposure by exposure (the time-domain survey's hundreds of "
        "epochs per position make all-pairs grouping run out of memory)",
    )
    return p.parse_args()


@keep_awake
def main() -> None:
    args = parse_args()
    store = Store.open(args.store)
    objs = store.band_objects(
        args.band,
        [
            "ra",
            "dec",
            "exposure",
            "bright_source",
            "near_bright",
            "a",
            "b",
            "flux_iso",
            "noise_rms",
        ],
    )
    det_id = objs["det_id"].to_numpy()
    ra, dec = objs["ra"].to_numpy(), objs["dec"].to_numpy()
    if args.incremental:
        exposure = objs["exposure"].combine_chunks().indices.to_numpy()
        label = incremental_groups(ra, dec, exposure, REPEAT_RADIUS_ARCSEC)
    else:
        label = position_groups(ra, dec, REPEAT_RADIUS_ARCSEC)
    row_group, c_ra, c_dec = group_centres(ra, dec, label)
    n_groups = len(c_ra)
    group_det = det_id[np.unique(label)]
    halo = np.zeros(n_groups, dtype=bool)
    flagged = objs["bright_source"].to_numpy() | objs["near_bright"].to_numpy()
    flagged |= objs["a"].to_numpy() / objs["b"].to_numpy() > MAX_ELONGATION
    np.logical_or.at(halo, row_group, flagged)
    halo |= wide_halo(store, objs, row_group, c_ra, c_dec)
    keys = [k for k in store.manifest["exposures"] if parse_image_key(k).band == args.band]
    paths = [args.raw_dir / Path(k).name for k in keys]
    mjd = np.array([float(exposure_header(p)["MJD-OBS"]) for p in paths])
    print(f"{n_groups} positions, {len(keys)} {args.band} exposures")

    t0 = time.perf_counter()
    parts = []
    pool = ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(c_ra, c_dec))
    with pool:
        futures = [pool.submit(measure_exposure, p, APERTURE_PX) for p in paths]
        for i, fut in enumerate(futures):
            idx, flux, err = fut.result()
            parts.append((idx, np.full(len(idx), i, dtype=np.int32), flux, err))
            if i % 100 == 0 or i == len(futures) - 1:
                print(f"  {i + 1}/{len(keys)} exposures  [{time.perf_counter() - t0:.0f} s]")
    g, e, f, err = (np.concatenate(x) for x in zip(*parts, strict=True))

    # Per-exposure flux scale from bright groups.
    base = group_medians(g, f, n_groups)
    base_err = group_medians(g, err, n_groups)
    bright = (base / base_err >= CALIB_MIN_SNR)[g]
    scale = np.ones(len(keys))
    for k in range(len(keys)):
        sel = bright & (e == k)
        if sel.sum() >= CALIB_MIN_GROUPS:
            scale[k] = float(np.median(f[sel] / base[g[sel]]))
    f, err = f / scale[e], err / scale[e]
    print(f"flux scales: median {np.median(scale):.4f}, range {scale.min():.4f}-{scale.max():.4f}")

    base = group_medians(g, f, n_groups)
    bright = (base / group_medians(g, err, n_groups) >= CALIB_MIN_SNR)[g]
    eta = fit_floor((f - base[g])[bright], err[bright], base[g][bright])
    pull = (f - base[g]) / np.sqrt(err**2 + (eta * base[g]) ** 2)
    print(f"floor eta = {eta:.4f}")

    n_ep = np.bincount(g, minlength=n_groups)
    high = pull >= args.thresh
    n_high = np.bincount(g[high], minlength=n_groups)
    max_pull = np.full(n_groups, -np.inf)
    np.maximum.at(max_pull, g, pull)
    order = np.lexsort((-pull, g))
    first = np.unique(g[order], return_index=True)[1]
    peak_row = order[first]
    peak_mjd = np.full(n_groups, np.nan)
    peak_flux = np.full(n_groups, np.nan)
    peak_mjd[g[peak_row]] = mjd[e[peak_row]]
    peak_flux[g[peak_row]] = f[peak_row]
    keep = (n_ep >= MIN_EPOCHS) & ~halo & (n_high >= 1)

    td = store.root / "timedomain"
    td.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "group": group_det[g],
                "exposure": pa.DictionaryArray.from_arrays(e, pa.array(keys)),
                "mjd": mjd[e],
                "flux": f,
                "err": err,
                "pull": pull,
            }
        ),
        td / f"lc-{args.band}.parquet",
    )
    pq.write_table(
        pa.table({"exposure": keys, "mjd": mjd, "scale": scale}), td / f"scales-{args.band}.parquet"
    )
    sel = np.flatnonzero(keep)
    pq.write_table(
        pa.table(
            {
                "group": group_det[sel],
                "ra": c_ra[sel],
                "dec": c_dec[sel],
                "n_epochs": n_ep[sel],
                "n_high": n_high[sel],
                "max_pull": max_pull[sel],
                "peak_mjd": peak_mjd[sel],
                "baseline": base[sel],
                "peak_flux": peak_flux[sel],
                "confirmed": n_high[sel] >= MIN_HIGH_EPOCHS,
            }
        ),
        td / f"variables-{args.band}.parquet",
    )
    print(
        f"{len(f)} measurements; {len(sel)} positions with an epoch >= {args.thresh:g} sigma "
        f"above baseline, {(n_high[sel] >= MIN_HIGH_EPOCHS).sum()} confirmed "
        f"[{time.perf_counter() - t0:.0f} s]"
    )


if __name__ == "__main__":
    main()
