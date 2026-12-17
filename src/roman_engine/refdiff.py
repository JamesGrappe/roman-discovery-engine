"""Reference-image differencing over a whole field: transient candidates anywhere, not only at
catalogued positions.

    roman-refdiff --store store-tds --band H158 --raw-dir data/raw-tds

Built for the time-domain survey, whose hundreds of dithered epochs per position sample the
pixel-convolved scene densely. Two passes over the band's exposures:

1. Reference. The field is gridded at CELL_ARCSEC (half a pixel) on one gnomonic tangent plane.
   Every good pixel of every exposure (background-subtracted, divided by the exposure's flux
   scale from roman-lightcurves) is dropped, at its centre's sky position, into its cell; the
   reference is each cell's inverse-variance-weighted mean. A pixel value is the scene
   convolved with the PSF and the pixel, sampled at the pixel centre, so the reference is that
   same function, well sampled, without interpolating any undersampled exposure. A transient
   is bright in a few percent of a time-domain field's epochs, so it barely enters the mean.
2. Differences. Each exposure's prediction is the reference bilinearly interpolated at its own
   pixel centres. The difference is thresholded with sep (noise: the pixel variance, the
   reference's variance and a fractional floor ETA x the prediction, for the PSF rotating with
   the telescope's roll while the reference averages over rolls), and each positive detection
   is kept when its aperture S/N >= MIN_SNR and it is point-like: the difference flux within
   CORE_RADIUS_PX over that within WIDE_RADIUS_PX is >= MIN_CONCENTRATION (diffraction spikes,
   which rotate with the roll, cross as lines).

Detections within CLUSTER_ARCSEC are clustered across epochs; a cluster seen on at least
MIN_NIGHTS distinct nights (gaps > NIGHT_GAP_DAYS) is a candidate. Candidates are re-measured by
``roman-scenediff --candidates refdiff-cands-<band>``.

Writes ``store/timedomain/refdiff-det-<band>.parquet`` (one row per detection) and
``refdiff-cands-<band>.parquet``. The reference (two float32 maps of the whole field, a few GB)
lives in ``--work-dir``.

``--inject store/timedomain/ulens-inject.parquet`` adds roman-ulinject's events to every
exposure before both passes, and ``--tag`` suffixes the output tables (refdiff-det-<band><tag>);
use a separate ``--work-dir`` so the real reference is kept.

Exposures missing from ``--raw-dir`` are downloaded from the bucket as they are needed and
deleted after use (stream.map_streamed), so the raw images need not be kept on disk. Both
passes read every exposure, so a streamed run downloads each twice, unless ``--template N``:
the reference is then built from the N earliest exposures only (kept on disk until they are
differenced), and every exposure is downloaded once. That is how a survey in progress has to
work, since later epochs do not exist yet when the reference is built. Cells no template
exposure covered have no prediction, and the share of good pixels with a prediction is
printed.

Each exposure's detections are saved as soon as they are in (``<work>/detections/``), so
``--resume`` after an interruption (a dropped connection, a closed lid) reuses a finished
reference and differences only the exposures not yet done. Resume with the same options.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import sep
from astropy.io import fits
from astropy.wcs import WCS

from roman_engine.align import usable_keys
from roman_engine.colours import group_centres
from roman_engine.groups import position_groups
from roman_engine.image import load_exposure
from roman_engine.mast import image_header
from roman_engine.power import keep_awake
from roman_engine.s3 import anon_fs, parse_image_key
from roman_engine.sky import tangent_arcsec, unit_vectors
from roman_engine.store import Store
from roman_engine.stream import is_local, map_streamed

CELL_ARCSEC = 0.055
WCS_STEP_PX = 64
"""Pixel-to-sky positions are computed exactly on a grid of this step and bilinearly
interpolated in between (Roman's distortion is smooth on this scale)."""
ETA = 0.05
DETECT_SIGMA = 3.0
DETECT_MINAREA = 5
AP_RADIUS_PX = 2.0
MIN_SNR = 5.0
CORE_RADIUS_PX = 1.5
WIDE_RADIUS_PX = 5.0
MIN_CONCENTRATION = 0.3
CLUSTER_ARCSEC = 0.3
NIGHT_GAP_DAYS = 0.5
MIN_NIGHTS = 2
COMBINE_CHUNK = 50_000_000
STARE_DEFINED = 0.5
"""A reference where fewer than this fraction of filled cells have all four bilinear neighbours
filled was built from exposures at one pointing (a stare: 1055 on M13, registration jitter ~2
mas): every exposure's pixel centres fall in the same cells, a quarter of the half-pixel cells.
Its prediction falls back to the pixel's own cell (stare_reference)."""


@dataclass(frozen=True)
class Grid:
    centre_ra: float
    centre_dec: float
    x0: float  # arcsec (east) of cell column 0's left edge
    y0: float  # arcsec (north) of cell row 0's bottom edge
    nx: int
    ny: int
    cell: float = CELL_ARCSEC
    stare: bool = False  # see stare_reference

    @property
    def size(self) -> int:
        return self.nx * self.ny


def field_grid(headers: list[fits.Header]) -> Grid:
    """Smallest grid covering every exposure's corners."""
    corners = []
    for h in headers:
        nx, ny = int(h["NAXIS1"]), int(h["NAXIS2"])
        corners.append(
            np.c_[WCS(h).pixel_to_world_values([0, nx - 1, 0, nx - 1], [0, 0, ny - 1, ny - 1])]
        )
    c = np.concatenate(corners)
    v = unit_vectors(c[:, 0], c[:, 1]).sum(axis=0)
    ra0 = float(np.degrees(np.arctan2(v[1], v[0])) % 360.0)
    dec0 = float(np.degrees(np.arcsin(v[2] / np.linalg.norm(v))))
    t = tangent_arcsec(c[:, 0], c[:, 1], ra0, dec0)
    lo, hi = t.min(axis=0) - 2.0, t.max(axis=0) + 2.0
    n = np.ceil((hi - lo) / CELL_ARCSEC).astype(int)
    return Grid(ra0, dec0, float(lo[0]), float(lo[1]), int(n[0]), int(n[1]))


def sky_cells(wcs: WCS, grid: Grid, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Continuous cell coordinates (column, row) of every pixel centre, (ny, nx) each."""
    ny, nx = shape
    xs = np.unique(np.r_[np.arange(0, nx, WCS_STEP_PX), nx - 1])
    ys = np.unique(np.r_[np.arange(0, ny, WCS_STEP_PX), ny - 1])
    gx, gy = np.meshgrid(xs, ys)
    ra, dec = wcs.pixel_to_world_values(gx.ravel(), gy.ravel())
    t = tangent_arcsec(ra, dec, grid.centre_ra, grid.centre_dec)
    out = []
    for k, origin in ((0, grid.x0), (1, grid.y0)):
        node = ((t[:, k] - origin) / grid.cell).reshape(gx.shape)
        kx = np.clip(np.searchsorted(xs, np.arange(nx), side="right") - 1, 0, len(xs) - 2)
        tx = (np.arange(nx) - xs[kx]) / (xs[kx + 1] - xs[kx])
        along_x = node[:, kx] * (1.0 - tx) + node[:, kx + 1] * tx  # (len(ys), nx)
        ky = np.clip(np.searchsorted(ys, np.arange(ny), side="right") - 1, 0, len(ys) - 2)
        ty = ((np.arange(ny) - ys[ky]) / (ys[ky + 1] - ys[ky]))[:, None]
        out.append(along_x[ky] * (1.0 - ty) + along_x[ky + 1] * ty)
    return out[0], out[1]


def prepared(
    path: Path, scale: float, mjd: float, inject: Path | None, header: fits.Header | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, WCS]:
    """(data, variance, good, wcs): background-subtracted and flux-calibrated, with the
    injected events (if any) added first. ``header`` (roman-align's) replaces the file's WCS."""
    exp = load_exposure(path)
    wcs = exp.wcs if header is None else WCS(header)
    if inject is not None:  # VBMicrolensing only when injecting
        from roman_engine.ulinject import inject as inject_events
    sci = exp.sci if inject is None else inject_events(exp.sci, wcs, mjd, path.name, inject)
    bad = exp.dq != 0
    data = (sci - sep.Background(sci, mask=bad).back()) / scale
    var = exp.err.astype(np.float64) / scale**2  # the ERR extension holds a variance
    good = ~bad & (var > 0) & np.isfinite(data)
    return data, var, good, wcs


def accumulate(
    path: Path,
    scale: float,
    mjd: float,
    inject: Path | None,
    grid: Grid,
    work: Path,
    header: fits.Header | None = None,
) -> None:
    """Add this exposure's pixels into the calling worker's own accumulator file."""
    data, var, good, wcs = prepared(path, scale, mjd, inject, header)
    cx, cy = sky_cells(wcs, grid, data.shape)
    ix, iy = np.floor(cx[good]).astype(np.int64), np.floor(cy[good]).astype(np.int64)
    if ix.min() < 0 or iy.min() < 0 or ix.max() >= grid.nx or iy.max() >= grid.ny:
        raise ValueError(f"{path.name} falls outside the field grid")
    w = 1.0 / var[good]
    flat = iy * grid.nx + ix
    order = np.argsort(flat, kind="stable")
    flat, vw, w = flat[order], (data[good] * w)[order], w[order]
    uniq, start = np.unique(flat, return_index=True)
    acc = np.memmap(
        work / f"acc-{os.getpid()}.f32", dtype=np.float32, mode="r+", shape=(2, grid.size)
    )
    acc[0, uniq] += np.add.reduceat(vw, start).astype(np.float32)
    acc[1, uniq] += np.add.reduceat(w, start).astype(np.float32)
    acc.flush()


def _new_accumulator(work: Path, size: int) -> None:
    np.memmap(work / f"acc-{os.getpid()}.f32", dtype=np.float32, mode="w+", shape=(2, size)).flush()


def bilinear(
    img: np.ndarray, grid: Grid, cx: np.ndarray, cy: np.ndarray, own: bool = False
) -> np.ndarray:
    """``img`` (flat, cell values at cell centres) at continuous cell coordinates; NaN where any
    of the four cells is empty (NaN) or off the grid. ``own`` (a stare reference): there, the
    point's own cell instead (NaN if that is empty too)."""
    fx, fy = cx - 0.5, cy - 0.5
    i0, j0 = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
    tx, ty = fx - i0, fy - j0
    inside = (i0 >= 0) & (j0 >= 0) & (i0 < grid.nx - 1) & (j0 < grid.ny - 1)
    i0, j0 = np.where(inside, i0, 0), np.where(inside, j0, 0)
    base = j0 * grid.nx + i0
    out = (
        img[base] * (1 - tx) * (1 - ty)
        + img[base + 1] * tx * (1 - ty)
        + img[base + grid.nx] * (1 - tx) * ty
        + img[base + grid.nx + 1] * tx * ty
    )
    out = np.where(inside, out, np.nan)
    if own:
        ix, iy = np.floor(cx).astype(np.int64), np.floor(cy).astype(np.int64)
        on = (ix >= 0) & (iy >= 0) & (ix < grid.nx) & (iy < grid.ny)
        mine = np.where(on, img[np.where(on, iy * grid.nx + ix, 0)], np.nan)
        out = np.where(np.isfinite(out), out, mine)
    return out


def window(path: Path, grid: Grid, i0: int, i1: int, j0: int, j1: int) -> np.ndarray:
    """Cells [j0:j1, i0:i1] of a whole-field map, flattened, copied out of a short-lived map so
    the field's pages are released (standby) rather than held in this worker's working set."""
    full = np.memmap(path, dtype=np.float32, mode="r", shape=(grid.ny, grid.nx))
    out = np.array(full[j0:j1, i0:i1]).ravel()
    del full
    return out


def detect(
    path: Path,
    scale: float,
    mjd: float,
    inject: Path | None,
    grid: Grid,
    work: Path,
    header: fits.Header | None = None,
    detector: str = "sep",
    device: str = "cpu",
) -> dict[str, np.ndarray]:
    """Point-like positive detections in this exposure's difference from the reference.
    ``detector``: "sep" (sep.extract on the whole image) or "tiles" (the same on overlapping
    tiles: 99% the same objects, far faster on crowded fields); ``device``: where the
    difference is computed (fastdiff)."""
    return detections(*difference(path, scale, mjd, inject, grid, work, header, device), detector)


def detections(
    diff: np.ndarray, err: np.ndarray, ok: np.ndarray, good: np.ndarray, wcs: WCS, pred: np.ndarray,
    detector: str = "sep",
) -> dict[str, np.ndarray]:
    """detect's work on a finished difference (roman-season measures the same difference
    twice: detections and forced photometry)."""
    mask = ~ok
    sep.set_extract_pixstack(5_000_000)
    if detector == "tiles":
        from roman_engine.fastdiff import sep_tiles

        x, y = sep_tiles(diff, DETECT_SIGMA, err, mask, DETECT_MINAREA)
    else:
        obj = sep.extract(diff, DETECT_SIGMA, err=err, mask=mask, minarea=DETECT_MINAREA)
        x, y = obj["x"], obj["y"]
    flux, ferr, _ = sep.sum_circle(diff, x, y, AP_RADIUS_PX, err=err, mask=mask, subpix=5)
    core, _, _ = sep.sum_circle(diff, x, y, CORE_RADIUS_PX, mask=mask, subpix=5)
    wide, _, _ = sep.sum_circle(diff, x, y, WIDE_RADIUS_PX, mask=mask, subpix=5)
    with np.errstate(invalid="ignore", divide="ignore"):
        snr = flux / ferr
        conc = core / wide
    keep = (snr >= MIN_SNR) & (wide > 0) & (conc >= MIN_CONCENTRATION)
    ra, dec = wcs.pixel_to_world_values(x[keep], y[keep])
    return {
        "coverage": np.array([int(ok.sum()), int(good.sum())]),
        "ra": np.asarray(ra),
        "dec": np.asarray(dec),
        "flux": flux[keep],
        "snr": snr[keep],
        "concentration": conc[keep],
        "pred": pred[np.rint(y[keep]).astype(int), np.rint(x[keep]).astype(int)],
    }


def forced(
    path: Path,
    scale: float,
    mjd: float,
    inject: Path | None,
    grid: Grid,
    work: Path,
    header: fits.Header | None,
    ra: np.ndarray,
    dec: np.ndarray,
    device: str = "cpu",
) -> dict[str, np.ndarray]:
    """Difference flux (and the reference's flux) in an AP_RADIUS_PX aperture at every given
    sky position, positive or negative; NaN where the position is off this image or the
    aperture has an unpredicted or unusable pixel."""
    diff, err, ok, good, wcs, pred = difference(path, scale, mjd, inject, grid, work, header, device)
    return forced_at(diff, err, ok, wcs, pred, ra, dec)


def forced_at(
    diff: np.ndarray, err: np.ndarray, ok: np.ndarray, wcs: WCS, pred: np.ndarray, ra: np.ndarray, dec: np.ndarray
) -> dict[str, np.ndarray]:
    """forced's work on a finished difference."""
    x, y = (np.asarray(v, dtype=np.float64) for v in wcs.world_to_pixel_values(ra, dec))
    ny, nx = diff.shape
    m = WIDE_RADIUS_PX + 1
    inside = (x > m) & (y > m) & (x < nx - 1 - m) & (y < ny - 1 - m)
    xi, yi = np.where(inside, x, m + 1), np.where(inside, y, m + 1)
    mask = ~ok
    flux, ferr, flag = sep.sum_circle(diff, xi, yi, AP_RADIUS_PX, err=err, mask=mask, subpix=5)
    core, _, _ = sep.sum_circle(diff, xi, yi, CORE_RADIUS_PX, mask=mask, subpix=5)
    wide, _, _ = sep.sum_circle(diff, xi, yi, WIDE_RADIUS_PX, mask=mask, subpix=5)
    pflux, _, _ = sep.sum_circle(np.nan_to_num(pred).astype(np.float32), xi, yi, AP_RADIUS_PX, mask=mask, subpix=5)
    usable = inside & ((flag & sep.APER_HASMASKED) == 0)
    nan = np.full(len(ra), np.nan)
    pick = lambda a: np.where(usable, a, nan)  # noqa: E731
    return {
        "x": pick(x),
        "y": pick(y),
        "flux": pick(flux),
        "flux_err": pick(ferr),
        "flux_core": pick(core),
        "flux_wide": pick(wide),
        "ref_flux": pick(pflux),
    }


def difference(
    path: Path,
    scale: float,
    mjd: float,
    inject: Path | None,
    grid: Grid,
    work: Path,
    header: fits.Header | None = None,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, WCS, np.ndarray]:
    """(diff, err, ok, good, wcs, pred): this exposure minus the reference's prediction at its
    pixel centres, the difference's noise, where it is defined, the usable pixels, the WCS and
    the prediction. ``device`` "cuda": the interpolation and subtraction on the GPU
    (fastdiff.difference_t, same noise model)."""
    data, var, good, wcs = prepared(path, scale, mjd, inject, header)
    cx, cy = sky_cells(wcs, grid, data.shape)
    i0, j0 = max(int(np.floor(cx.min())) - 1, 0), max(int(np.floor(cy.min())) - 1, 0)
    i1, j1 = min(int(np.ceil(cx.max())) + 2, grid.nx), min(int(np.ceil(cy.max())) + 2, grid.ny)
    if device != "cpu":
        from roman_engine.fastdiff import difference_t

        shape = (j1 - j0, i1 - i0)
        ref2 = window(work / "ref.f32", grid, i0, i1, j0, j1).reshape(shape)
        var2 = window(work / "ref_var.f32", grid, i0, i1, j0, j1).reshape(shape)
        diff, err, ok, pred = difference_t(
            data, var, good, cx - i0, cy - j0, ref2, var2, ETA, device, own=grid.stare
        )
        return diff, err, ok, good, wcs, pred
    sub = Grid(grid.centre_ra, grid.centre_dec, 0.0, 0.0, i1 - i0, j1 - j0, grid.cell)
    wx, wy = cx.ravel() - i0, cy.ravel() - j0
    ref = window(work / "ref.f32", grid, i0, i1, j0, j1)
    pred = bilinear(ref, sub, wx, wy, grid.stare).reshape(data.shape)
    ref_var = window(work / "ref_var.f32", grid, i0, i1, j0, j1)
    pvar = bilinear(ref_var, sub, wx, wy, grid.stare).reshape(data.shape)
    ok = good & np.isfinite(pred) & np.isfinite(pvar)
    diff = np.where(ok, data - pred, 0.0)
    err = np.sqrt(np.where(ok, var + pvar + (ETA * np.maximum(pred, 0.0)) ** 2, 1.0))
    diff = np.ascontiguousarray(diff, dtype=np.float32)
    err = np.ascontiguousarray(err, dtype=np.float32)
    return diff, err, ok, good, wcs, pred


def stare_reference(work: Path, grid: Grid) -> bool:
    """Whether the reference in ``work`` is a stare's (STARE_DEFINED); prints the fractions."""
    ref = np.memmap(work / "ref.f32", dtype=np.float32, mode="r", shape=(grid.ny, grid.nx))
    f = np.isfinite(ref)
    del ref
    four = f[:-1, :-1] & f[1:, :-1] & f[:-1, 1:] & f[1:, 1:]
    filled = f.mean()
    defined = four.sum() / max(f[:-1, :-1].sum(), 1)
    stare = bool(defined < STARE_DEFINED)
    print(
        f"reference: {filled:.1%} of cells filled, {defined:.1%} of them with all four bilinear "
        f"neighbours{' -> stare: own-cell prediction where bilinear is undefined' if stare else ''}"
    )
    return stare


def combine(files: list[Path], size: int, work: Path) -> None:
    """ref.f32 and ref_var.f32 from the workers' accumulators, in chunks read with np.fromfile
    (no maps of the tens of GB of accumulators), then delete the accumulators."""
    item = np.dtype(np.float32).itemsize
    with (work / "ref.f32").open("wb") as fr, (work / "ref_var.f32").open("wb") as fv:
        for lo in range(0, size, COMBINE_CHUNK):
            n = min(COMBINE_CHUNK, size - lo)
            vw, w = np.zeros(n), np.zeros(n)
            for f in files:
                vw += np.fromfile(f, dtype=np.float32, count=n, offset=lo * item)
                w += np.fromfile(f, dtype=np.float32, count=n, offset=(size + lo) * item)
            with np.errstate(invalid="ignore", divide="ignore"):
                fr.write(np.where(w > 0, vw / w, np.nan).astype(np.float32).tobytes())
                fv.write(np.where(w > 0, 1.0 / w, np.nan).astype(np.float32).tobytes())
    for f in files:
        f.unlink()


def run_forced(
    args: argparse.Namespace,
    keys: list[str],
    scale: list[float],
    mjd: np.ndarray,
    headers: list[fits.Header],
    grid: Grid,
    work: Path,
    td: Path,
    t0: float,
) -> None:
    """--forced: one streamed pass measuring every position in every exposure."""
    pos = pq.read_table(args.forced)
    ra, dec = pos["ra"].to_numpy(), pos["dec"].to_numpy()
    device = "cpu"
    if args.device != "cpu":
        from roman_engine.fastdiff import device_for

        device = device_for(args.device)
    n_workers = min(args.workers, args.gpu_workers) if device == "cuda" else args.workers
    print(f"forced photometry of {len(ra)} positions in {len(keys)} exposures (differences on {device})")
    rows: dict[str, list[np.ndarray]] = {}
    with ProcessPoolExecutor(n_workers) as pool:
        done = map_streamed(
            pool,
            forced,
            keys,
            [(scale[i], mjd[i], args.inject, grid, work, headers[i], ra, dec, device) for i in range(len(keys))],
            args.raw_dir,
            2 * n_workers,
        )
        for n, r in done:
            rows.setdefault("position", []).append(np.arange(len(ra), dtype=np.int32))
            rows.setdefault("exposure", []).append(np.full(len(ra), n, dtype=np.int32))
            for k, v in r.items():
                rows.setdefault(k, []).append(v)
            if n % 10 == 0 or n == len(keys) - 1:
                print(f"  forced {n + 1}/{len(keys)}  [{time.perf_counter() - t0:.0f} s]")
    cols = {k: np.concatenate(v) for k, v in rows.items()}
    e, p = cols.pop("exposure"), cols.pop("position")
    extra = {c: pos[c].to_numpy()[p] for c in pos.column_names if c not in ("ra", "dec")}
    keep = np.isfinite(cols["flux"])
    table = pa.table(
        {
            "position": p,
            "ra": ra[p],
            "dec": dec[p],
            **extra,
            "exposure": pa.DictionaryArray.from_arrays(e, pa.array(keys)),
            "mjd": mjd[e],
            **cols,
        }
    ).filter(pa.array(keep))
    out = td / f"refdiff-forced-{args.band}{args.tag}.parquet"
    pq.write_table(table, out)
    print(f"{table.num_rows} measurements ({keep.mean():.0%} usable) -> {out}")


def forced_table(td: Path, band: str, tag: str) -> Path:
    """The forced-photometry table: ``refdiff-forced-<band><tag>.parquet``, or the directory of
    that name without the suffix that roman-season merge appends parts to. Either reads with
    pq.read_table / pq.ParquetDataset."""
    single = td / f"refdiff-forced-{band}{tag}.parquet"
    parts = td / f"refdiff-forced-{band}{tag}"
    if parts.is_dir() and single.exists():
        raise SystemExit(f"both {single} and {parts}/ exist: remove the one that is out of date")
    return parts if parts.is_dir() else single


def candidates(
    ra: np.ndarray,
    dec: np.ndarray,
    snr: np.ndarray,
    e: np.ndarray,
    mjd: np.ndarray,
    min_images: int | None,
    incremental: bool = False,
) -> tuple[pa.Table, int]:
    """(candidates, number of clusters): detections within CLUSTER_ARCSEC clustered across
    exposures ``e`` (indices into ``mjd``), kept when seen on MIN_NIGHTS nights or, with
    ``min_images``, in that many exposures. ``incremental``: group one exposure at a time
    (groups.incremental_groups; memory linear in the detections, for a season's millions)."""
    if incremental:
        from roman_engine.groups import incremental_groups

        label = incremental_groups(ra, dec, e, CLUSTER_ARCSEC)
    else:
        label = position_groups(ra, dec, CLUSTER_ARCSEC)
    uniq, inv = np.unique(label, return_inverse=True)
    t = mjd[e]
    order = np.lexsort((t, inv))
    gi, tt = inv[order], t[order]
    new_night = np.r_[True, (gi[1:] != gi[:-1]) | (np.diff(tt) > NIGHT_GAP_DAYS)]
    n_nights = np.bincount(gi[new_night], minlength=len(uniq))
    n_det = np.bincount(inv, minlength=len(uniq))
    max_snr = np.full(len(uniq), -np.inf)
    np.maximum.at(max_snr, inv, snr)
    _, c_ra, c_dec = group_centres(ra, dec, label)
    if min_images:
        pairs = np.unique(np.c_[inv, e], axis=0)
        n_images = np.bincount(pairs[:, 0], minlength=len(uniq))
        sel = n_images >= min_images
    else:
        n_images = None
        sel = n_nights >= MIN_NIGHTS
    table = pa.table(
        {
            "ra": c_ra[sel],
            "dec": c_dec[sel],
            "n_det": n_det[sel],
            "n_nights": n_nights[sel],
            **({"n_images": n_images[sel]} if n_images is not None else {}),
            "max_snr": max_snr[sel],
        }
    )
    return table, len(uniq)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=Path("store-tds"))
    p.add_argument("--band", default="H158")
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw-tds"))
    p.add_argument("--work-dir", type=Path, default=Path("data/work"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--reuse-reference", action="store_true", help="skip pass 1 if built")
    p.add_argument(
        "--resume",
        action="store_true",
        help="continue an interrupted run: reuse its reference and finished exposures",
    )
    p.add_argument(
        "--reuse-accumulators",
        action="store_true",
        help="skip accumulating and combine the acc-*.f32 files left by an interrupted run",
    )
    p.add_argument("--limit", type=int, help="use only the first N exposures (testing)")
    p.add_argument(
        "--detector",
        choices=("sep", "tiles"),
        default="sep",
        help="per-image detection: sep.extract on the whole image, or on overlapping tiles "
        "(fastdiff: 99%% the same objects; ~4 s instead of 27-100 s on a crowded field)",
    )
    p.add_argument("--device", default="cpu", help="where differences are computed: cpu, cuda or auto")
    p.add_argument(
        "--shard",
        help="K/N: difference only exposures whose index %% N == K and stop after saving their "
        "detections (parallel workers, e.g. Kaggle sessions); merge with --resume",
    )
    p.add_argument(
        "--gpu-workers",
        type=int,
        default=2,
        help="with a GPU: processes sharing it (each holds ~1 GB of GPU memory while differencing; "
        "on Windows an over-full GPU spills into system RAM)",
    )
    p.add_argument("--inject", type=Path, help="roman-ulinject catalogue to add to the pixels")
    p.add_argument("--tag", default="", help="suffix for the output tables")
    p.add_argument(
        "--min-images",
        type=int,
        help="candidates: seen in at least N distinct exposures (instead of MIN_NIGHTS nights; "
        "for data from a single day)",
    )
    p.add_argument(
        "--forced",
        type=Path,
        help="parquet of positions (ra, dec, any other columns are kept): measure the difference "
        "at each in every exposure against the finished reference, and write "
        "refdiff-forced-<band><tag>.parquet instead of detecting",
    )
    p.add_argument(
        "--template",
        type=int,
        help="build the reference from the N earliest exposures only (one read per exposure)",
    )
    return p.parse_args()


@keep_awake
def main() -> None:
    args = parse_args()
    store = Store.open(args.store)
    td = store.root / "timedomain"
    keys = [k for k in store.manifest["exposures"] if parse_image_key(k).band == args.band]
    keys = usable_keys(store.root, keys)
    keys = keys[: args.limit] if args.limit else keys
    paths = [args.raw_dir / Path(k).name for k in keys]
    scales = pq.read_table(td / f"scales-{args.band}.parquet")
    scale_of = dict(zip(scales["exposure"].to_pylist(), scales["scale"].to_pylist(), strict=True))
    scale = [float(scale_of[k]) for k in keys]
    fs = anon_fs()
    headers = [  # slow on .fits.gz: read once
        image_header(store.root, p, fs, k) for p, k in zip(paths, keys, strict=True)
    ]
    mjd = np.array([float(h["MJD-OBS"]) for h in headers])
    order = np.argsort(mjd, kind="stable")
    template = order[: args.template] if args.template else order
    later = order[len(template) :]
    if not all(is_local(args.raw_dir, k) for k in keys) and not args.template:
        print("exposures not on disk are downloaded twice (once per pass): see --template")
    backlog = 2 * args.workers
    work = args.work_dir / f"refdiff-{args.band}"
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    grid_file = work / "grid.json"
    if args.forced and not grid_file.exists():
        raise SystemExit(f"--forced needs a finished reference in {work}: run refdiff first")
    if (args.reuse_reference or args.resume or args.forced) and grid_file.exists():
        grid = Grid(**json.loads(grid_file.read_text()))
        print(f"reusing reference in {work}")
    else:
        grid = field_grid(headers)
        print(
            f'field grid {grid.nx} x {grid.ny} cells of {grid.cell}"; '
            f"{len(keys)} exposures  [{time.perf_counter() - t0:.0f} s]"
        )
        if not args.reuse_accumulators:
            for f in work.glob("acc-*.f32"):
                f.unlink()
            pool = ProcessPoolExecutor(
                args.workers, initializer=_new_accumulator, initargs=(work, grid.size)
            )
            with pool:
                done = map_streamed(
                    pool,
                    accumulate,
                    [keys[i] for i in template],
                    [(scale[i], mjd[i], args.inject, grid, work, headers[i]) for i in template],
                    args.raw_dir,
                    backlog,
                    keep=frozenset(range(len(template))) if args.template else frozenset(),
                )
                for n, _ in done:
                    if n % 100 == 0 or n == len(template) - 1:
                        elapsed = time.perf_counter() - t0
                        print(f"  reference {n + 1}/{len(template)}  [{elapsed:.0f} s]")
        combine(sorted(work.glob("acc-*.f32")), grid.size, work)
        grid = replace(grid, stare=stare_reference(work, grid))
        grid_file.write_text(json.dumps(asdict(grid)))
        print(f"reference written  [{time.perf_counter() - t0:.0f} s]")

    if args.forced:
        run_forced(args, keys, scale, mjd, headers, grid, work, td, t0)
        return

    parts = work / "detections"
    if parts.exists() and not args.resume:
        shutil.rmtree(parts)
    parts.mkdir(exist_ok=True)
    seq = np.r_[template, later] if args.template else order
    todo = [int(i) for i in seq if not (parts / f"{i}.npz").exists()]
    if args.shard:
        k_shard, n_shard = (int(v) for v in args.shard.split("/"))
        todo = [i for i in todo if i % n_shard == k_shard]
        print(f"shard {k_shard} of {n_shard}: exposures with index % {n_shard} == {k_shard}")
    device = "cpu"
    if args.device != "cpu":
        from roman_engine.fastdiff import device_for

        device = device_for(args.device)
    n_workers = min(args.workers, args.gpu_workers) if device == "cuda" else args.workers
    print(f"differencing {len(todo)} of {len(seq)} exposures (detector {args.detector}, "
          f"differences on {device}, {n_workers} workers)")
    with ProcessPoolExecutor(n_workers) as pool:
        done = map_streamed(
            pool,
            detect,
            [keys[i] for i in todo],
            [(scale[i], mjd[i], args.inject, grid, work, headers[i], args.detector, device) for i in todo],
            args.raw_dir,
            2 * n_workers,
        )
        for n, r in done:
            part = parts / f"{todo[n]}.part.npz"
            np.savez(part, **r)
            part.replace(parts / f"{todo[n]}.npz")
            if n % 100 == 0 or n == len(todo) - 1:
                elapsed = time.perf_counter() - t0
                print(f"  differences {n + 1}/{len(todo)}  [{elapsed:.0f} s]")
    if args.shard:
        print(f"shard done: per-exposure detections in {parts} (copy every shard's files into one "
              f"detections folder and run again with --resume to cluster)  [{time.perf_counter() - t0:.0f} s]")
        return
    det: dict[str, list[np.ndarray]] = {}
    for i in range(len(keys)):
        with np.load(parts / f"{i}.npz") as r:
            for k in r.files:
                det.setdefault(k, []).append(r[k])
            det.setdefault("exposure", []).append(np.full(len(r["ra"]), i, dtype=np.int32))
    covered, good = np.stack(det.pop("coverage")).sum(axis=0)
    print(f"good pixels with a reference prediction: {covered / good:.1%}")
    cols = {k: np.concatenate(v) for k, v in det.items()}
    e = cols.pop("exposure")
    pq.write_table(
        pa.table(
            {
                "exposure": pa.DictionaryArray.from_arrays(e, pa.array(keys)),
                "mjd": mjd[e],
                **cols,
            }
        ),
        td / f"refdiff-det-{args.band}{args.tag}.parquet",
    )

    cands, n_clusters = candidates(cols["ra"], cols["dec"], cols["snr"], e, mjd, args.min_images)
    pq.write_table(cands, td / f"refdiff-cands-{args.band}{args.tag}.parquet")
    rule = f"in >= {args.min_images} images" if args.min_images else f"on >= {MIN_NIGHTS} nights"
    print(
        f"{len(e)} detections -> {n_clusters} clusters, {cands.num_rows} seen {rule}  "
        f"[{time.perf_counter() - t0:.0f} s]"
    )


if __name__ == "__main__":
    main()
