"""Re-measure time-domain candidates against a reference built from the other epochs' pixels.

    roman-scenediff --store store --band H158 [--raw-dir data/raw] [--candidates diff-events-H158]

``roman-diffphot`` resamples every epoch onto one grid. Roman's H158 PSF is undersampled, so the
interpolation leaves epoch-to-epoch residuals around every bright core that look like point
sources, and most of its candidates are false. Here nothing is resampled. Each epoch's pixel
value is a sample of the pixel-convolved scene at that pixel's centre, and with many dithered
epochs those samples cover the scene densely. Each pixel of each epoch is predicted from the
*other* epochs' samples near the same sky position: a weighted local quadratic in the sky
offset (Gaussian weights of width KERNEL_SIGMA_PX, within KERNEL_RADIUS_PX), fitted twice, the
second time without samples more than REJECT_SIGMA off the first fit (a transient is bright in
a minority of epochs, so it neither predicts nor survives into its own reference).

The difference of each epoch is measured in a Gaussian matched filter (PSF_SIGMA_PX) at the
candidate position. Its noise is the larger of the pixel noise and the robust spread of the
same measurement across epochs, which absorbs what the reference cannot model (the PSF and the
square pixel rotate with the telescope's roll).

Most remaining false candidates are diffraction spikes of bright stars, far beyond the halo
radius: spikes rotate with the roll, so at a fixed position they appear only in the exposures
taken at one orientation (often consecutive visits) and look like a brightening. A spike
crosses the cutout as a line, a supernova is a point source: ``concentration`` is the
difference flux within CORE_RADIUS_PX over that within WIDE_RADIUS_PX, summed over the high
epochs (wide store: median 0.55 for supernovae, 0.21 for false candidates). A candidate is
confirmed when at least MIN_HIGH_EPOCHS epochs are >= --thresh, its peak is >= MIN_PEAK_PULL and
its concentration >= MIN_CONCENTRATION. On the wide store this re-measures roman-diffphot's
candidates at 83% precision (12% without the concentration cut), and adds supernovae offset
from their hosts that light curves miss.

Writes ``store/timedomain/scene-<band>.parquet`` (candidate x epoch: mjd, flux, err (floored
at the spread across epochs), err_pix (pixel noise only), ref_flux (the matched filter on the
prediction), pull, flux_core, flux_wide) and ``scene-events-<band>.parquet`` (candidate, ra, dec, n_epochs,
n_high, max_pull, peak_mjd, concentration, confirmed). ``--inject`` adds roman-ulinject's
events to the pixels (as in roman-refdiff) and ``--tag`` suffixes both tables.

Real data (roman-mast stores): roman-align's headers replace the files' WCS, only usable
images are read, and images not in --raw-dir are streamed (downloaded, cut, deleted). Any
table of ra, dec in store/timedomain serves as --candidates, e.g. roman-forcedvar's
forced-positions-<band> (candidates and control stars).
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import sep

from astropy.io import fits
from astropy.wcs import WCS

from roman_engine.align import usable_keys
from roman_engine.diffphot import local_affine
from roman_engine.image import load_exposure
from roman_engine.power import keep_awake
from roman_engine.mast import image_header
from roman_engine.s3 import anon_fs, parse_image_key
from roman_engine.store import Store
from roman_engine.stream import map_streamed
from roman_engine.timedomain import footprint_box
from roman_engine.ulinject import inject as inject_events

HALF = 7
"""Cutout half-width in pixels (15 x 15 per epoch): covers WIDE_RADIUS_PX + KERNEL_RADIUS_PX
about a candidate up to half a pixel from the cutout centre."""
KERNEL_RADIUS_PX = 0.6
KERNEL_SIGMA_PX = 0.3
RIDGE = 1e-3
"""Relative ridge on the quadratic terms, so sparse neighbourhoods fall back towards planes."""
MIN_WEIGHT = 3.0
"""Minimum summed kernel weight (~ neighbours at zero distance) for a prediction."""
REJECT_SIGMA = 5.0
PSF_SIGMA_PX = 0.8
FILTER_RADIUS_PX = 3.0
CORE_RADIUS_PX = 1.5
WIDE_RADIUS_PX = 5.0
MAX_REF_EPOCHS = 64
"""Each prediction draws on at most this many epochs, evenly spaced through the candidate's
epoch list (time order). Time-domain fields have ~100-300 epochs per position; the cost grows
as their square, and beyond a few dozen epochs a 0.6 px kernel already holds far more samples
than a 6-term quadratic needs. Wide-survey candidates have fewer epochs, so all are used."""
MIN_EPOCHS = 4
MIN_HIGH_EPOCHS = 2
MIN_PEAK_PULL = 7.0
MIN_CONCENTRATION = 0.4
MAD_TO_SIGMA = 1.4826

_CANDS: tuple[np.ndarray, np.ndarray] = (np.empty(0), np.empty(0))


def _init_worker(ra: np.ndarray, dec: np.ndarray) -> None:
    global _CANDS
    _CANDS = (ra, dec)


def cut_exposure(
    path: Path, scale: float, mjd: float, inject: Path | None, header: fits.Header | None = None
) -> list[tuple[int, np.ndarray]]:
    """[(candidate, (n_pix, 5) array of east, north, value, sigma, good)] for every candidate
    whose cutout lies inside this exposure. Offsets are in nominal pixels from the candidate.
    ``header`` (roman-align's) replaces the file's WCS."""
    ra, dec = _CANDS
    exp = load_exposure(path)
    wcs = exp.wcs if header is None else WCS(header)
    sci = exp.sci if inject is None else inject_events(exp.sci, wcs, mjd, path.name, inject)
    bad = exp.dq != 0
    bkg = sep.Background(sci, mask=bad)
    data = (sci - bkg.back()) / scale
    sigma = np.sqrt(np.maximum(exp.err, 0.0)) / scale
    ny, nx = data.shape
    cand = np.flatnonzero(footprint_box(wcs, nx, ny, ra, dec))
    if not len(cand):
        return []
    p0, jac = local_affine(wcs, ra[cand], dec[cand])
    centre = np.rint(p0).astype(np.int64)
    inside = (
        (centre[:, 0] >= HALF)
        & (centre[:, 1] >= HALF)
        & (centre[:, 0] < nx - HALF)
        & (centre[:, 1] < ny - HALF)
    )
    grid = np.arange(-HALF, HALF + 1)
    gx, gy = np.meshgrid(grid, grid)
    out = []
    for k in np.flatnonzero(inside):
        cx, cy = centre[k]
        rows, cols = slice(cy - HALF, cy + HALF + 1), slice(cx - HALF, cx + HALF + 1)
        du = (cx + gx - p0[k, 0]).ravel()
        dv = (cy + gy - p0[k, 1]).ravel()
        east, north = np.linalg.solve(jac[k], np.stack([du, dv]))
        good = ~bad[rows, cols].ravel() & (sigma[rows, cols].ravel() > 0)
        out.append(
            (
                int(cand[k]),
                np.stack(
                    [east, north, data[rows, cols].ravel(), sigma[rows, cols].ravel(), good],
                    axis=1,
                ).astype(np.float32),
            )
        )
    return out


def planar_pairs(
    x: np.ndarray, y: np.ndarray, radius: float, query: np.ndarray, pool: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """All (i, j) with i in ``query``, j in ``pool`` (indices) and |p_i - p_j| <= radius,
    self-pairs included."""
    cx, cy = np.floor(x / radius).astype(np.int64), np.floor(y / radius).astype(np.int64)
    cx -= cx.min() - 1
    cy -= cy.min() - 1
    span = int(cy.max()) + 2
    key = cx * span + cy
    order = pool[np.argsort(key[pool], kind="stable")]
    skey = key[order]
    ii, jj = [], []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            k = key[query] + dx * span + dy
            start = np.searchsorted(skey, k, side="left")
            count = np.searchsorted(skey, k, side="right") - start
            total = int(count.sum())
            if not total:
                continue
            first = np.cumsum(count) - count
            offset = np.arange(total) - np.repeat(first, count)
            ii.append(np.repeat(query, count))
            jj.append(order[np.repeat(start, count) + offset])
    i, j = np.concatenate(ii), np.concatenate(jj)
    ok = (x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2 <= radius**2
    return i[ok], j[ok]


def loo_predict(
    x: np.ndarray,
    y: np.ndarray,
    v: np.ndarray,
    w_in: np.ndarray,
    epoch: np.ndarray,
    target: np.ndarray,
    ref: np.ndarray,
) -> np.ndarray:
    """Each ``target`` sample's value predicted by a weighted local quadratic through the ``ref``
    samples of the other epochs (NaN where they are too sparse, and for samples not in
    ``target``)."""
    i, j = planar_pairs(x, y, KERNEL_RADIUS_PX, np.flatnonzero(target), np.flatnonzero(ref))
    keep = (epoch[i] != epoch[j]) & (w_in[j] > 0)
    i, j = i[keep], j[keep]
    dx, dy = x[j] - x[i], y[j] - y[i]
    geo = np.exp(-(dx**2 + dy**2) / (2.0 * KERNEL_SIGMA_PX**2))
    w = geo * w_in[j]
    basis = [np.ones_like(dx), dx, dy, dx * dx, dx * dy, dy * dy]
    n = len(x)
    a = np.empty((n, 6, 6))
    b = np.empty((n, 6))
    vj = v[j]
    for p in range(6):
        wp = w * basis[p]
        b[:, p] = np.bincount(i, wp * vj, minlength=n)
        for q in range(p, 6):
            a[:, p, q] = a[:, q, p] = np.bincount(i, wp * basis[q], minlength=n)
    support = np.bincount(i, geo, minlength=n)
    diag = np.einsum("npp->np", a)
    for p in (3, 4, 5):
        a[:, p, p] += RIDGE * diag[:, 0] + 1e-12
    for p in (1, 2):
        a[:, p, p] += 1e-12
    ok = support >= MIN_WEIGHT
    pred = np.full(n, np.nan)
    pred[ok] = np.linalg.solve(a[ok], b[ok][..., None])[:, 0, 0]
    return pred


def measure_candidate(samples: np.ndarray, epoch: np.ndarray, n_epochs: int) -> np.ndarray:
    """(n_epochs, 5): matched-filter flux and its pixel-noise error at the candidate (NaN where
    an epoch has no usable pixels), the difference summed within CORE_RADIUS_PX and
    WIDE_RADIUS_PX (a point source is concentrated; a diffraction spike crossing is not), and
    the same matched filter on the prediction (the reference's flux there)."""
    x, y, v, s, good = samples.T.astype(np.float64)
    r2 = x**2 + y**2
    # Only samples within WIDE_RADIUS_PX are measured; the rejection pass must also judge
    # every sample they draw on, out to one kernel radius further.
    measured = r2 <= WIDE_RADIUS_PX**2
    support = r2 <= (WIDE_RADIUS_PX + KERNEL_RADIUS_PX) ** 2
    ref = np.isin(epoch, np.unique(np.linspace(0, n_epochs - 1, MAX_REF_EPOCHS).round()))
    w_in = np.where(good > 0, 1.0 / s**2, 0.0)
    pred = loo_predict(x, y, v, w_in, epoch, support & ref, ref)
    z = (v - pred) / s
    w_in = np.where(np.isfinite(z) & (np.abs(z) < REJECT_SIGMA), w_in, 0.0)
    pred = loo_predict(x, y, v, w_in, epoch, measured, ref)
    d = v - pred
    use = (good > 0) & np.isfinite(d) & (r2 <= FILTER_RADIUS_PX**2)
    psf = np.exp(-r2 / (2.0 * PSF_SIGMA_PX**2))
    ivar = np.where(use, 1.0 / s**2, 0.0)
    num = np.bincount(epoch, np.where(use, psf * d, 0.0) * ivar, minlength=n_epochs)
    den = np.bincount(epoch, psf**2 * ivar, minlength=n_epochs)
    num_ref = np.bincount(
        epoch, np.where(use, psf * np.nan_to_num(pred), 0.0) * ivar, minlength=n_epochs
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        flux = num / den
        err = 1.0 / np.sqrt(den)
        ref = num_ref / den
    ok = (good > 0) & np.isfinite(d)
    core = np.bincount(epoch, np.where(ok & (r2 <= CORE_RADIUS_PX**2), d, 0.0), minlength=n_epochs)
    wide = np.bincount(epoch, np.where(ok & (r2 <= WIDE_RADIUS_PX**2), d, 0.0), minlength=n_epochs)
    return np.stack([flux, err, core, wide, ref], axis=1)


def measure_parts(parts: list[np.ndarray]) -> np.ndarray:
    """measure_candidate on one candidate's per-epoch sample arrays."""
    local = np.repeat(np.arange(len(parts)), [len(a) for a in parts])
    return measure_candidate(np.concatenate(parts), local, len(parts))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=Path("store"))
    p.add_argument("--band", default="H158")
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    p.add_argument(
        "--candidates",
        default="diff-events-H158",
        help="table in store/timedomain with ra, dec (all rows are re-measured)",
    )
    p.add_argument("--workers", type=int, default=4, help="processes cutting images (~4 GB each)")
    p.add_argument(
        "--measure-workers",
        type=int,
        default=None,
        help="processes measuring candidates (light; default: all cores but two)",
    )
    p.add_argument("--thresh", type=float, default=5.0)
    p.add_argument("--chunk", type=int, default=4000, help="candidates held in memory at once")
    p.add_argument(
        "--min-snr",
        type=float,
        help="only candidates whose max_snr column (roman-refdiff) is at least this",
    )
    p.add_argument("--inject", type=Path, help="roman-ulinject catalogue to add to the pixels")
    p.add_argument("--tag", default="", help="suffix for the output tables")
    p.add_argument(
        "--keep-raw",
        action="store_true",
        help="keep streamed images on disk until the last chunk (one download in all, at the "
        "cost of the band's images on disk)",
    )
    return p.parse_args()


@keep_awake
def main() -> None:
    args = parse_args()
    store = Store.open(args.store)
    td = store.root / "timedomain"
    cands = pq.read_table(td / f"{args.candidates}.parquet")
    rows = np.arange(cands.num_rows)
    if args.min_snr is not None:
        rows = np.flatnonzero(cands["max_snr"].to_numpy() >= args.min_snr)
    c_ra, c_dec = cands["ra"].to_numpy()[rows], cands["dec"].to_numpy()[rows]
    scales = pq.read_table(td / f"scales-{args.band}.parquet")
    scale_of = dict(zip(scales["exposure"].to_pylist(), scales["scale"].to_pylist(), strict=True))
    mjd_of = dict(zip(scales["exposure"].to_pylist(), scales["mjd"].to_pylist(), strict=True))
    keys = [k for k in store.manifest["exposures"] if parse_image_key(k).band == args.band]
    keys = usable_keys(store.root, keys)
    fs = anon_fs()
    # Only roman-align's stores override the files' WCS (simulated stores read none up front).
    aligned = (store.root / "headers-aligned").is_dir()
    headers = [
        image_header(store.root, args.raw_dir / Path(k).name, fs, k) if aligned else None
        for k in keys
    ]
    mjd = np.array([mjd_of[k] for k in keys])
    n_chunks = -(-len(c_ra) // args.chunk)
    n_measure = args.measure_workers or max((os.cpu_count() or 4) - 2, 1)
    if n_chunks > 1 and not args.keep_raw:
        print(f"{n_chunks} chunks: exposures not on disk are downloaded once per chunk (--keep-raw)")
    print(f"{len(c_ra)} candidates, {len(keys)} {args.band} exposures")

    t0 = time.perf_counter()
    rows_c, rows_e, rows_f, rows_err, rows_core, rows_wide, rows_ref = [], [], [], [], [], [], []
    # Candidates in chunks: every candidate's pixels from every epoch are held in memory at once
    # (~0.8 MB each on the time-domain survey).
    for lo in range(0, len(c_ra), args.chunk):
        idx = np.arange(lo, min(lo + args.chunk, len(c_ra)))
        per_cand: list[list[tuple[int, np.ndarray]]] = [[] for _ in idx]
        init = (c_ra[idx], c_dec[idx])
        # Two pools: cutting holds whole images (few processes), measuring holds one
        # candidate's samples (as many processes as cores).
        with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=init) as pool:
            extra = [
                (scale_of[k], mjd_of[k], args.inject, h) for k, h in zip(keys, headers, strict=True)
            ]
            last = lo + args.chunk >= len(c_ra)
            keep = frozenset(range(len(keys))) if args.keep_raw and not last else frozenset()
            cuts = map_streamed(
                pool, cut_exposure, keys, extra, args.raw_dir, 2 * args.workers, keep=keep
            )
            for e, found in cuts:
                for c, arr in found:
                    per_cand[c].append((e, arr))
            print(f"  cut candidates {lo + 1}-{idx[-1] + 1}  [{time.perf_counter() - t0:.0f} s]")
        with ProcessPoolExecutor(n_measure) as pool:
            todo = [c for c in range(len(idx)) if len(per_cand[c]) >= MIN_EPOCHS]
            jobs = [pool.submit(measure_parts, [a for _, a in per_cand[c]]) for c in todo]
            for done, (c, job) in enumerate(zip(todo, jobs, strict=True)):
                m = job.result()
                if done % 1000 == 999:
                    print(f"    {done + 1}/{len(todo)}  [{time.perf_counter() - t0:.0f} s]")
                rows_c.append(np.full(len(m), idx[c]))
                rows_e.append(np.array([e for e, _ in per_cand[c]]))
                rows_f.append(m[:, 0])
                rows_err.append(m[:, 1])
                rows_core.append(m[:, 2])
                rows_wide.append(m[:, 3])
                rows_ref.append(m[:, 4])
                per_cand[c] = []
        print(f"  measured {idx[-1] + 1}/{len(c_ra)}  [{time.perf_counter() - t0:.0f} s]")
    cand, e = np.concatenate(rows_c), np.concatenate(rows_e)
    flux, err = np.concatenate(rows_f), np.concatenate(rows_err)
    ok = np.isfinite(flux)
    core, wide = np.concatenate(rows_core)[ok], np.concatenate(rows_wide)[ok]
    ref_flux = np.concatenate(rows_ref)[ok]
    cand, e, flux, err = cand[ok], e[ok], flux[ok], err[ok]

    # Floor each candidate's noise at the robust spread of its own measurements across epochs.
    n_c = len(c_ra)
    order = np.lexsort((flux, cand))
    uniq, start, count = np.unique(cand[order], return_index=True, return_counts=True)
    med = np.full(n_c, np.nan)
    med[uniq] = 0.5 * (flux[order][start + (count - 1) // 2] + flux[order][start + count // 2])
    dev = np.abs(flux - med[cand])
    order = np.lexsort((dev, cand))
    mad = np.full(n_c, np.nan)
    mad[uniq] = 0.5 * (dev[order][start + (count - 1) // 2] + dev[order][start + count // 2])
    sigma = np.maximum(err, MAD_TO_SIGMA * mad[cand])
    pull = (flux - med[cand]) / sigma

    pq.write_table(
        pa.table(
            {
                "candidate": rows[cand],
                "exposure": pa.DictionaryArray.from_arrays(e.astype(np.int32), pa.array(keys)),
                "mjd": mjd[e],
                "flux": flux,
                "flux_core": core,
                "flux_wide": wide,
                "err": sigma,
                "err_pix": err,
                "ref_flux": ref_flux,
                "pull": pull,
            }
        ),
        td / f"scene-{args.band}{args.tag}.parquet",
    )
    n_ep = np.bincount(cand, minlength=n_c)
    high_core = np.bincount(cand[pull >= args.thresh], core[pull >= args.thresh], minlength=n_c)
    high_wide = np.bincount(cand[pull >= args.thresh], wide[pull >= args.thresh], minlength=n_c)
    with np.errstate(invalid="ignore", divide="ignore"):
        concentration = high_core / high_wide
    high = pull >= args.thresh
    n_high = np.bincount(cand[high], minlength=n_c)
    max_pull = np.full(n_c, -np.inf)
    np.maximum.at(max_pull, cand, pull)
    order = np.lexsort((-pull, cand))
    first = order[np.unique(cand[order], return_index=True)[1]]
    peak_mjd = np.full(n_c, np.nan)
    peak_mjd[cand[first]] = mjd[e[first]]
    sel = np.flatnonzero(n_ep >= MIN_EPOCHS)
    confirmed = (
        (n_high >= MIN_HIGH_EPOCHS)
        & (max_pull >= MIN_PEAK_PULL)
        & (np.nan_to_num(concentration) >= MIN_CONCENTRATION)
    )
    pq.write_table(
        pa.table(
            {
                "candidate": rows[sel],
                "ra": c_ra[sel],
                "dec": c_dec[sel],
                "n_epochs": n_ep[sel],
                "n_high": n_high[sel],
                "max_pull": max_pull[sel],
                "peak_mjd": peak_mjd[sel],
                "concentration": concentration[sel],
                "confirmed": confirmed[sel],
            }
        ),
        td / f"scene-events-{args.band}{args.tag}.parquet",
    )
    print(
        f"{len(sel)} candidates measured, {confirmed[sel].sum()} confirmed "
        f"[{time.perf_counter() - t0:.0f} s]"
    )


if __name__ == "__main__":
    main()
