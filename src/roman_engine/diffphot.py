"""Local image differencing: find changes anywhere within 2" of every catalogued position,
including supernovae that are never detected separately from their host galaxy.

    roman-diffphot --store store --band H158       (needs ingest --keep-raw)

``roman-timedomain`` measures flux at detection positions, so a supernova offset from its host's
centre and never deblended is diluted or missed: on the sims, 26% of detectable supernovae
0.15-0.5" from the nearest detection and none further out became confirmed events, against 82%
of those with their own detection. Here, for every position group of the band:

1. A PATCH x PATCH pixel patch is cut from every covering exposure and resampled (Lanczos-3,
   through the local affine WCS) onto one north/east grid at the native pixel scale.
2. Each exposure's flux scale is calibrated on bright groups (median ratio of its central
   aperture flux to the group's median patch).
3. Each epoch's reference is the median of the *other* epochs' patches; the difference is
   searched within SEARCH_RADIUS_PX for the strongest change in an AP_RADIUS_PX aperture.
   Its noise is the larger of (a) the robust spread of that aperture map over the patch plus
   a fractional floor ``eta`` x the reference aperture flux, with ``eta`` fitted so bright
   groups' central pulls have unit width, and (b) the robust spread of the same pixel across
   epochs. Resampling an undersampled PSF leaves epoch-to-epoch residual rings 2-4 px around
   bright cores that (a) misses; (b) measures them directly, and a supernova, bright in only a
   minority of epochs, is still an outlier against it.

Writes ``store/timedomain/diff-<band>.parquet`` (one row per group x covering exposure:
peak_sigma, flux, offset, sky position of the peak) and ``diff-events-<band>.parquet``:
brightening candidates (peak_sigma >= --thresh) outside bright-star halos (diffraction spikes
rotate with the telescope between visits) clustered within EVENT_RADIUS_ARCSEC, ``n_epochs``
distinct exposures, ``confirmed`` when n_epochs >= MIN_CONFIRM_EPOCHS.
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
from astropy.io import fits
from astropy.wcs import WCS

from roman_engine.colours import group_centres
from roman_engine.groups import REPEAT_RADIUS_ARCSEC, position_groups
from roman_engine.image import load_exposure
from roman_engine.power import keep_awake
from roman_engine.s3 import parse_image_key
from roman_engine.sky import offset_positions
from roman_engine.store import Store
from roman_engine.timedomain import footprint_box

PATCH = 41
HALF = PATCH // 2
PIXEL_ARCSEC = 0.11
LANCZOS_A = 3
EDGE_PX = int(np.ceil(HALF * np.sqrt(2.0))) + LANCZOS_A + 2
"""A rotated patch reaches sqrt(2) x HALF from its centre; the kernel needs LANCZOS_A more."""
AP_RADIUS_PX = 2.0
SEARCH_RADIUS_PX = 18.0
CALIB_MIN_SNR = 50.0
EVENT_RADIUS_ARCSEC = 0.4
MIN_CONFIRM_EPOCHS = 2
MIN_EPOCHS = 4
"""Groups covered by fewer exposures have no robust leave-one-out reference."""
CHUNK = 128

_CENTRES: tuple[np.ndarray, np.ndarray] = (np.empty(0), np.empty(0))


def _init_worker(ra: np.ndarray, dec: np.ndarray) -> None:
    global _CENTRES
    _CENTRES = (ra, dec)


def covered_groups(wcs: WCS, shape: tuple[int, int], ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    """Indices of positions whose whole resampled patch lies inside the image."""
    ny, nx = shape
    cand = np.flatnonzero(footprint_box(wcs, nx, ny, ra, dec))
    x, y = wcs.world_to_pixel_values(ra[cand], dec[cand])
    inside = (x >= EDGE_PX) & (y >= EDGE_PX) & (x < nx - 1 - EDGE_PX) & (y < ny - 1 - EDGE_PX)
    return cand[inside]


def local_affine(wcs: WCS, ra: np.ndarray, dec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(centre pixel (n, 2), Jacobian (n, 2, 2)): image pixel offset per patch pixel step
    (columns: one pixel east, one pixel north)."""
    p0 = np.c_[wcs.world_to_pixel_values(ra, dec)]
    step = np.full(len(ra), PIXEL_ARCSEC)
    zero = np.zeros(len(ra))
    pe = np.c_[wcs.world_to_pixel_values(*offset_positions(ra, dec, step, zero))]
    pn = np.c_[wcs.world_to_pixel_values(*offset_positions(ra, dec, zero, step))]
    return p0, np.stack([pe - p0, pn - p0], axis=2)


def lanczos(x: np.ndarray) -> np.ndarray:
    return np.where(np.abs(x) < LANCZOS_A, np.sinc(x) * np.sinc(x / LANCZOS_A), 0.0)


def resample(image: np.ndarray, bad: np.ndarray, p0: np.ndarray, jac: np.ndarray) -> np.ndarray:
    """(n, PATCH, PATCH) patches on the north/east grid; NaN where the kernel touches bad pixels."""
    grid = np.arange(PATCH) - HALF
    de, dn = np.meshgrid(grid, grid)  # row = north, column = east
    u = p0[:, 0, None, None] + jac[:, 0, 0, None, None] * de + jac[:, 0, 1, None, None] * dn
    v = p0[:, 1, None, None] + jac[:, 1, 0, None, None] * de + jac[:, 1, 1, None, None] * dn
    iu, iv = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    taps = np.arange(-LANCZOS_A + 1, LANCZOS_A + 1)
    wx = lanczos((u - iu)[..., None] - taps)
    wy = lanczos((v - iv)[..., None] - taps)
    wx /= wx.sum(axis=-1, keepdims=True)
    wy /= wy.sum(axis=-1, keepdims=True)
    cols = iu[..., None, None] + taps[None, :]
    rows = iv[..., None, None] + taps[:, None]
    vals = image[rows, cols]
    out = np.einsum("npqk,npql,npqlk->npq", wx, wy, vals)
    touched = bad[rows, cols].any(axis=(-1, -2))
    return np.where(touched, np.nan, out).astype(np.float32)


def cut_exposure(path: Path, groups: np.ndarray, patches: Path, first_row: int) -> None:
    """Resample this exposure's patches into rows first_row.. of the patch file."""
    ra, dec = _CENTRES
    exp = load_exposure(path)
    bad = exp.dq != 0
    bkg = sep.Background(exp.sci, mask=bad)
    data = np.where(bad, 0.0, exp.sci - bkg.back()).astype(np.float32)
    out = np.memmap(patches, dtype=np.float32, mode="r+")
    out = out.reshape(-1, PATCH, PATCH)
    for start in range(0, len(groups), CHUNK):
        g = groups[start : start + CHUNK]
        p0, jac = local_affine(exp.wcs, ra[g], dec[g])
        rows = slice(first_row + start, first_row + start + len(g))
        out[rows] = resample(data, bad, p0, jac)
    out.flush()


def disk_offsets(radius: float) -> list[tuple[int, int]]:
    r = int(np.floor(radius))
    return [
        (dy, dx)
        for dy in range(-r, r + 1)
        for dx in range(-r, r + 1)
        if dy * dy + dx * dx <= radius**2
    ]


AP_OFFSETS = disk_offsets(AP_RADIUS_PX)


def aperture_map(p: np.ndarray) -> np.ndarray:
    """(..., PATCH, PATCH) -> aperture sums centred on every pixel (NaN near edges and masks)."""
    r = int(np.floor(AP_RADIUS_PX))
    pad = np.pad(p, [(0, 0)] * (p.ndim - 2) + [(r, r), (r, r)], constant_values=np.nan)
    return sum(pad[..., r + dy : r + dy + PATCH, r + dx : r + dx + PATCH] for dy, dx in AP_OFFSETS)


def leave_one_out_median(stack: np.ndarray) -> np.ndarray:
    """Per epoch i, the pixel-wise nanmedian of all other epochs."""
    m = len(stack)
    others = np.stack([np.delete(stack, i, axis=0) for i in range(m)])
    return np.nanmedian(others, axis=1)


def group_maps(stack: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(difference aperture map, reference aperture map, robust noise of the former per epoch,
    robust spread of the difference map across epochs per pixel)."""
    ref = leave_one_out_median(stack)
    ap_diff = aperture_map(stack - ref)
    ap_ref = aperture_map(ref)
    flat = ap_diff.reshape(len(stack), -1)
    med = np.nanmedian(flat, axis=1, keepdims=True)
    noise = 1.4826 * np.nanmedian(np.abs(flat - med), axis=1)
    centre = np.nanmedian(ap_diff, axis=0)
    spread = 1.4826 * np.nanmedian(np.abs(ap_diff - centre), axis=0)
    return ap_diff, ap_ref, noise, spread


def fit_floor(centre: np.ndarray, noise: np.ndarray, ref: np.ndarray) -> float:
    """eta such that centre / sqrt(noise^2 + (eta ref)^2) has unit robust width."""

    def width(eta: float) -> float:
        pull = centre / np.sqrt(noise**2 + (eta * ref) ** 2)
        return 1.4826 * float(np.median(np.abs(pull - np.median(pull))))

    if width(0.0) <= 1.0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if width(mid) > 1.0 else (lo, mid)
    return hi


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=Path("store"))
    p.add_argument("--band", default="H158")
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--work-dir", type=Path, default=Path("data/work"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--thresh", type=float, default=6.0)
    p.add_argument("--reuse-patches", action="store_true", help="skip resampling if present")
    p.add_argument("--keep-patches", action="store_true", help="keep the resampled patch file")
    return p.parse_args()


@keep_awake
def main() -> None:
    args = parse_args()
    store = Store.open(args.store)
    objs = store.band_objects(args.band, ["ra", "dec", "bright_source", "near_bright"])
    det_id = objs["det_id"].to_numpy()
    ra, dec = objs["ra"].to_numpy(), objs["dec"].to_numpy()
    label = position_groups(ra, dec, REPEAT_RADIUS_ARCSEC)
    _, c_ra, c_dec = group_centres(ra, dec, label)
    group_det = det_id[np.unique(label)]  # a det_id naming each group, as in roman-index
    flagged = objs["bright_source"].to_numpy() | objs["near_bright"].to_numpy()
    halo = np.zeros(len(group_det), dtype=bool)
    np.logical_or.at(halo, np.searchsorted(np.unique(label), label), flagged)
    keys = [k for k in store.manifest["exposures"] if parse_image_key(k).band == args.band]
    paths = [args.raw_dir / Path(k).name for k in keys]

    t0 = time.perf_counter()
    coverage = []
    mjd = np.empty(len(keys))
    for i, path in enumerate(paths):
        header = fits.getheader(path, 1)
        mjd[i] = float(header["MJD-OBS"])
        shape = (int(header["NAXIS2"]), int(header["NAXIS1"]))
        coverage.append(covered_groups(WCS(header), shape, c_ra, c_dec))
    counts = np.array([len(c) for c in coverage])
    first = np.concatenate([[0], np.cumsum(counts)[:-1]])
    n_rows = int(counts.sum())
    row_group = np.concatenate(coverage)
    row_exp = np.repeat(np.arange(len(keys)), counts)
    print(
        f"{len(c_ra)} positions x covering exposures = {n_rows} patches  "
        f"[{time.perf_counter() - t0:.0f} s]"
    )

    args.work_dir.mkdir(parents=True, exist_ok=True)
    patch_file = args.work_dir / f"diff-patches-{args.band}.f32"
    n_bytes = n_rows * PATCH * PATCH * 4
    if args.reuse_patches and patch_file.exists() and patch_file.stat().st_size == n_bytes:
        print(f"reusing {patch_file}")
    else:
        np.memmap(patch_file, dtype=np.float32, mode="w+", shape=(n_rows, PATCH, PATCH)).flush()
        pool = ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(c_ra, c_dec))
        with pool:
            futures = [
                pool.submit(cut_exposure, p, c, patch_file, int(f))
                for p, c, f in zip(paths, coverage, first, strict=True)
            ]
            for i, fut in enumerate(futures):
                fut.result()
                if i % 25 == 0 or i == len(futures) - 1:
                    print(
                        f"  resampled {i + 1}/{len(keys)} exposures  "
                        f"[{time.perf_counter() - t0:.0f} s]"
                    )
    patches = np.memmap(patch_file, dtype=np.float32, mode="r", shape=(n_rows, PATCH, PATCH))

    order = np.argsort(row_group, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(row_group[order]) != 0])
    bounds = list(zip(starts, np.r_[starts[1:], n_rows], strict=True))
    c = HALF

    # Pass 1: per-exposure flux scale from bright groups' central apertures.
    ratios: list[np.ndarray] = []
    ratio_exp: list[np.ndarray] = []
    for s, e in bounds:
        rows = order[s:e]
        if len(rows) < MIN_EPOCHS:
            continue
        stack = patches[np.sort(rows)]
        ap = aperture_map(stack)[:, c, c]
        ref = np.nanmedian(ap)
        if not np.isfinite(ref) or ref <= 0:
            continue
        noise = np.nanstd(ap)  # crude; only used to pick bright groups
        if ref / max(noise, 1e-9) < CALIB_MIN_SNR / 5 or ref < 0:
            continue
        ratios.append(ap / ref)
        ratio_exp.append(row_exp[np.sort(rows)])
    r_all, e_all = np.concatenate(ratios), np.concatenate(ratio_exp)
    ok = np.isfinite(r_all)
    scale = np.ones(len(keys))
    for k in range(len(keys)):
        sel = ok & (e_all == k)
        if sel.sum() >= 20:
            scale[k] = float(np.median(r_all[sel]))
    print(f"flux scales: median {np.median(scale):.4f}, range {scale.min():.4f}-{scale.max():.4f}")

    # Pass 2: differences, fit the floor on bright groups' central pulls. Pass 3: search.
    # (Maps are recomputed rather than kept: all of them would need ~16 GB.)
    yy, xx = np.mgrid[:PATCH, :PATCH] - HALF
    search = np.hypot(yy, xx) <= SEARCH_RADIUS_PX
    usable = [(s, e) for s, e in bounds if e - s >= MIN_EPOCHS]

    def maps(patches: np.ndarray, s: int, e: int) -> tuple[np.ndarray, ...]:
        rows = np.sort(order[s:e])
        stack = patches[rows] / scale[row_exp[rows]][:, None, None].astype(np.float32)
        return (rows, *group_maps(stack))

    cen_d, cen_n, cen_r = [], [], []
    for s, e in usable:
        _, ap_diff, ap_ref, noise, _ = maps(patches, s, e)
        bright = ap_ref[:, c, c] / noise >= CALIB_MIN_SNR
        cen_d.append(ap_diff[bright, c, c])
        cen_n.append(noise[bright])
        cen_r.append(ap_ref[bright, c, c])
    d_all, n_all, r_all = (np.concatenate(x) for x in (cen_d, cen_n, cen_r))
    fin = np.isfinite(d_all) & np.isfinite(r_all)
    eta = fit_floor(d_all[fin], n_all[fin], r_all[fin])
    print(
        f"floor eta = {eta:.4f} from {fin.sum()} bright epochs  [{time.perf_counter() - t0:.0f} s]"
    )

    out: dict[str, list[np.ndarray]] = {
        k: [] for k in ("row", "peak_sigma", "flux", "sigma", "dx", "dy")
    }
    for s, e in usable:
        rows, ap_diff, ap_ref, noise, spread = maps(patches, s, e)
        sig = np.maximum(np.sqrt(noise[:, None, None] ** 2 + (eta * ap_ref) ** 2), spread)
        s_map = np.where(search & np.isfinite(ap_diff) & np.isfinite(sig), ap_diff / sig, 0.0)
        best = np.abs(s_map).reshape(len(rows), -1).argmax(axis=1)
        by, bx = np.divmod(best, PATCH)
        i = np.arange(len(rows))
        out["row"].append(rows)
        out["peak_sigma"].append(s_map[i, by, bx])
        out["flux"].append(ap_diff[i, by, bx])
        out["sigma"].append(sig[i, by, bx])
        out["dx"].append(bx - HALF)
        out["dy"].append(by - HALF)
    cols = {k: np.concatenate(v) for k, v in out.items()}
    rows = cols.pop("row")
    g = row_group[rows]
    pk_ra, pk_dec = offset_positions(
        c_ra[g], c_dec[g], cols["dx"] * PIXEL_ARCSEC, cols["dy"] * PIXEL_ARCSEC
    )
    table = pa.table(
        {
            "group": group_det[g],
            "exposure": pa.DictionaryArray.from_arrays(
                row_exp[rows].astype(np.int32), pa.array(keys)
            ),
            "mjd": mjd[row_exp[rows]],
            **cols,
            "ra": pk_ra,
            "dec": pk_dec,
            "halo": halo[g],
        }
    )
    td = store.root / "timedomain"
    td.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, td / f"diff-{args.band}.parquet")

    cand = (cols["peak_sigma"] >= args.thresh) & ~halo[g]
    labels = position_groups(pk_ra[cand], pk_dec[cand], EVENT_RADIUS_ARCSEC)
    ev_ids, ev_of = np.unique(labels, return_inverse=True)
    n_ev = len(ev_ids)
    cexp = row_exp[rows][cand]
    epochs = np.array([len(np.unique(cexp[ev_of == k])) for k in range(n_ev)])
    _, e_ra, e_dec = group_centres(pk_ra[cand], pk_dec[cand], labels)
    peak = np.zeros(n_ev)
    np.maximum.at(peak, ev_of, cols["peak_sigma"][cand])
    events = pa.table(
        {
            "event_id": np.arange(n_ev),
            "ra": e_ra,
            "dec": e_dec,
            "n_candidates": np.bincount(ev_of, minlength=n_ev),
            "n_epochs": epochs,
            "max_sigma": peak,
            "confirmed": epochs >= MIN_CONFIRM_EPOCHS,
        }
    )
    pq.write_table(events, td / f"diff-events-{args.band}.parquet")
    del patches  # the memory map holds the file open (Windows will not delete it)
    if not args.keep_patches:
        patch_file.unlink()
    print(
        f"{cand.sum()} candidates (peak >= {args.thresh:g} sigma) -> {n_ev} events, "
        f"{(epochs >= MIN_CONFIRM_EPOCHS).sum()} confirmed  [{time.perf_counter() - t0:.0f} s]"
    )


if __name__ == "__main__":
    main()
