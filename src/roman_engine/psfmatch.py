"""PSF-matched forced photometry of degraded images against the sharp reference.

    roman-psfmatch --store store-mast-1054-wfi01-F146 --band F146 --work-dir data/work-mast \\
        --positions forced-positions-F146-all --tag=-all

roman-align marks images unusable when their stars are smeared. In program 1054 the day-1
images were taken unguided: the first exposure of each visit is streaked (flux scale
0.55-0.67; ramp fitting broke it into blocks, beyond any kernel) and the second smeared (0.73-
0.78): ~75% of a star's light stays in a compact core, the rest spreads tens of pixels. Those
second exposures are 14 days before the usable ones, so they are worth measuring:

1. Images: registered by roman-align but not usable, with flux scale >= MIN_FLUX_SCALE.
2. Reference: roman-refdiff's reference (``--work-dir``, built from the usable images) at each
   pixel centre of the image. Pixels where it is undefined (saturated cores, uncovered) and
   the image's unusable pixels, dilated by HOLE_PX, are left out.
3. High-pass: both are reduced to ``x - smooth(x)`` (normalised Gaussian smoothing of width
   HP_SIGMA_PX, ignoring left-out pixels), which removes the smeared light of saturated
   stars (absent from the reference) while a variable star's change, point-like, survives.
4. Kernel: per TILE_PX tile, a (2 R_KERNEL + 1)^2 pixel kernel K and a constant fitted by
   weighted least squares, image_hp ~ K (x) reference_hp, with 5-sigma clipping.
5. Photometry: at every position, a matched filter with template K (x) G (G: scenediff's
   Gaussian, PSF_SIGMA_PX) on the difference, within FILTER_RADIUS_PX: the same amplitude
   units as roman-scenediff's flux, so both join in one light curve. Also on the model
   (ref_flux). Positions whose template weight is less than MIN_TEMPLATE_WEIGHT usable are
   skipped.

The match is not perfect: smeared images are not a convolution of a sharp one (a star moving
during the ramp changes each pixel's fitted slope differently), and the difference/noise rms
is ~5 against ~2 for a usable image. roman-forcedvar rescales each image's errors from its
control stars. Writes ``timedomain/psfmatch-<band><tag>.parquet`` with roman-scenediff's
columns (candidate = positions row, exposure, mjd, flux, err, err_pix, ref_flux) and the
fit's residual rms per tile.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from astropy.io import fits
from astropy.wcs import WCS
from scipy import ndimage

from roman_engine.image import load_exposure
from roman_engine.mast import image_header
from roman_engine.power import keep_awake
from roman_engine.refdiff import Grid, bilinear, sky_cells, window
from roman_engine.s3 import anon_fs, parse_image_key
from roman_engine.scenediff import FILTER_RADIUS_PX, PSF_SIGMA_PX
from roman_engine.store import Store
from roman_engine.stream import map_streamed

MIN_FLUX_SCALE = 0.7
HP_SIGMA_PX = 4.0
HOLE_PX = 6
TILE_PX = 512
R_KERNEL = 4
MIN_FIT_PIXELS = 5000
FIT_SAMPLES = 60000
MIN_TEMPLATE_WEIGHT = 0.7


def high_pass(img: np.ndarray, left_out: np.ndarray) -> np.ndarray:
    w = ndimage.gaussian_filter((~left_out).astype(np.float64), HP_SIGMA_PX)
    s = ndimage.gaussian_filter(np.where(left_out, 0.0, img), HP_SIGMA_PX)
    return np.where(left_out, 0.0, img - s / np.maximum(w, 1e-3))


def measure_image(
    path: Path, header: fits.Header, grid: Grid, work: Path, ra: np.ndarray, dec: np.ndarray
) -> dict[str, np.ndarray]:
    """Matched-filter difference and reference flux at every position in this image, and the
    fit's residual rms per tile."""
    exp = load_exposure(path)
    wcs = WCS(header)
    sci = exp.sci.astype(np.float64)
    var = exp.err.astype(np.float64)
    good = (exp.dq == 0) & np.isfinite(sci) & (var > 0)
    cx, cy = sky_cells(wcs, grid, sci.shape)
    i0, j0 = max(int(np.floor(cx.min())) - 1, 0), max(int(np.floor(cy.min())) - 1, 0)
    i1, j1 = min(int(np.ceil(cx.max())) + 2, grid.nx), min(int(np.ceil(cy.max())) + 2, grid.ny)
    sub = Grid(grid.centre_ra, grid.centre_dec, 0.0, 0.0, i1 - i0, j1 - j0, grid.cell)
    ref = window(work / "ref.f32", grid, i0, i1, j0, j1)
    pred = bilinear(ref, sub, cx.ravel() - i0, cy.ravel() - j0, grid.stare).reshape(sci.shape)
    hole = ~np.isfinite(pred)
    ref_hp = high_pass(np.where(hole, 0.0, pred), hole)
    img_hp = high_pass(np.where(good, sci, 0.0), ~good)
    usable = ~ndimage.binary_dilation(hole | ~good, iterations=HOLE_PX)
    ny, nx = sci.shape

    px, py = (np.asarray(v, dtype=np.float64) for v in wcs.world_to_pixel_values(ra, dec))
    r = int(np.ceil(FILTER_RADIUS_PX)) + R_KERNEL
    m = r + R_KERNEL + 1
    inside = (px > m) & (py > m) & (px < nx - 1 - m) & (py < ny - 1 - m)
    flux = np.full(len(ra), np.nan)
    err = np.full(len(ra), np.nan)
    ref_flux = np.full(len(ra), np.nan)
    tiles = []
    rng = np.random.default_rng(0)
    offs = [(dy, dx) for dy in range(-R_KERNEL, R_KERNEL + 1) for dx in range(-R_KERNEL, R_KERNEL + 1)]
    gy, gx = np.mgrid[-r : r + 1, -r : r + 1]
    for ty in range(0, ny, TILE_PX):
        for tx in range(0, nx, TILE_PX):
            y0, y1 = max(ty, R_KERNEL), min(ty + TILE_PX, ny - R_KERNEL)
            x0, x1 = max(tx, R_KERNEL), min(tx + TILE_PX, nx - R_KERNEL)
            ok = usable[y0:y1, x0:x1]
            if ok.sum() < MIN_FIT_PIXELS:
                continue
            sel = np.flatnonzero(ok.ravel())
            sel = rng.choice(sel, min(FIT_SAMPLES, len(sel)), replace=False)
            ys, xs = np.divmod(sel, x1 - x0)
            ys, xs = ys + y0, xs + x0
            a = np.stack([ref_hp[ys - dy, xs - dx] for dy, dx in offs] + [np.ones(len(ys))], axis=1)
            b = img_hp[ys, xs]
            w = 1.0 / np.sqrt(var[ys, xs])
            keep = np.ones(len(b), dtype=bool)
            for _ in range(3):
                sol, *_ = np.linalg.lstsq(a[keep] * w[keep, None], b[keep] * w[keep], rcond=None)
                res = (a @ sol - b) * w
                keep = np.abs(res) < 5 * 1.4826 * np.median(np.abs(res[keep]))
            rms = float(1.4826 * np.median(np.abs(res)))
            kern = sol[:-1].reshape(2 * R_KERNEL + 1, 2 * R_KERNEL + 1)
            tiles.append((ty, tx, rms, float(kern.sum())))
            # Template K (x) G on a (2r+1)^2 stamp (G centred on the position's sub-pixel offset).
            in_tile = np.flatnonzero(inside & (py >= ty) & (py < ty + TILE_PX) & (px >= tx) & (px < tx + TILE_PX))
            for i in in_tile:
                cxp, cyp = int(round(px[i])), int(round(py[i]))
                g = np.exp(-((gx - (px[i] - cxp)) ** 2 + (gy - (py[i] - cyp)) ** 2) / (2 * PSF_SIGMA_PX**2))
                g[np.hypot(gx, gy) > FILTER_RADIUS_PX] = 0.0
                t = ndimage.convolve(g, kern, mode="constant")
                rows, cols = slice(cyp - r, cyp + r + 1), slice(cxp - r, cxp + r + 1)
                rp = ref_hp[cyp - r - R_KERNEL : cyp + r + R_KERNEL + 1, cxp - r - R_KERNEL : cxp + r + R_KERNEL + 1]
                model = ndimage.correlate(rp, kern[::-1, ::-1], mode="constant")[R_KERNEL:-R_KERNEL, R_KERNEL:-R_KERNEL] + sol[-1]
                d = img_hp[rows, cols] - model
                u = usable[rows, cols]
                iv = np.where(u, 1.0 / var[rows, cols], 0.0)
                tot = np.sum(t**2 / var[rows, cols])
                den = np.sum(t**2 * iv)
                if tot <= 0 or den / tot < MIN_TEMPLATE_WEIGHT:
                    continue
                flux[i] = np.sum(t * d * iv) / den
                ref_flux[i] = np.sum(t * (model - sol[-1]) * iv) / den
                err[i] = 1.0 / np.sqrt(den)
    return {"flux": flux, "err": err, "ref_flux": ref_flux, "tiles": np.array(tiles, dtype=np.float64).reshape(-1, 4)}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--band", required=True)
    p.add_argument("--work-dir", type=Path, default=Path("data/work-mast"), help="roman-refdiff's work dir")
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw-mast"))
    p.add_argument("--positions", required=True, help="positions table in store/timedomain (ra, dec)")
    p.add_argument("--tag", default="", help="suffix for the output table")
    p.add_argument("--workers", type=int, default=2)
    return p.parse_args()


@keep_awake
def main() -> None:
    args = parse_args()
    store = Store.open(args.store)
    td = store.root / "timedomain"
    work = args.work_dir / f"refdiff-{args.band}"
    grid = Grid(**json.loads((work / "grid.json").read_text()))
    pos = pq.read_table(td / f"{args.positions}.parquet")
    ra, dec = pos["ra"].to_numpy(), pos["dec"].to_numpy()
    al = pq.read_table(store.root / "align.parquet").to_pydict()
    keys = [
        k
        for k, ok, use, s in zip(al["exposure"], al["ok"], al["usable"], al["flux_scale"], strict=True)
        if ok and not use and s >= MIN_FLUX_SCALE and parse_image_key(k).band == args.band
    ]
    print(f"{len(keys)} degraded images (registered, flux scale >= {MIN_FLUX_SCALE}), {len(ra)} positions")
    fs = anon_fs()
    headers = [image_header(store.root, args.raw_dir / Path(k).name, fs, k) for k in keys]
    mjd = np.array([float(h["MJD-OBS"]) for h in headers])
    t0 = time.perf_counter()
    cols: dict[str, list[np.ndarray]] = {}
    with ProcessPoolExecutor(args.workers) as pool:
        done = map_streamed(
            pool,
            measure_image,
            keys,
            [(h, grid, work, ra, dec) for h in headers],
            args.raw_dir,
            args.workers,
        )
        for n, r in done:
            ok = np.isfinite(r["flux"])
            t = r["tiles"]
            print(f"  {Path(keys[n]).name}: {ok.sum()} positions, {len(t)} tiles, residual/noise "
                  f"median {np.median(t[:, 2]):.2f}, core kernel sum {np.median(t[:, 3]):.2f}  "
                  f"[{time.perf_counter() - t0:.0f} s]")
            idx = np.flatnonzero(ok)
            cols.setdefault("candidate", []).append(idx)
            cols.setdefault("exposure", []).append(np.full(len(idx), n, dtype=np.int32))
            cols.setdefault("flux", []).append(r["flux"][idx])
            cols.setdefault("err_pix", []).append(r["err"][idx])
            cols.setdefault("ref_flux", []).append(r["ref_flux"][idx])
    out = {k: np.concatenate(v) for k, v in cols.items()}
    e = out.pop("exposure")
    pq.write_table(
        pa.table({
            "candidate": out["candidate"],
            "exposure": pa.DictionaryArray.from_arrays(e, pa.array(keys)),
            "mjd": mjd[e],
            "flux": out["flux"],
            "err": out["err_pix"],
            "err_pix": out["err_pix"],
            "ref_flux": out["ref_flux"],
        }),
        td / f"psfmatch-{args.band}{args.tag}.parquet",
    )
    print(f"{len(e)} measurements -> {td / f'psfmatch-{args.band}{args.tag}.parquet'}")


if __name__ == "__main__":
    main()
