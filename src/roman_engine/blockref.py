"""Between-block change from one reference per block, PSF-matched to each other.

    roman-blockref --store store-mast-1018-wfi01-F146-every4 --band F146 \\
        --raw-dir data/raw-1018 --work-dir data/work-1018 --positions forced-positions-F146-all --tag=-all

Program 1018 observed one field in two blocks 12.3 days apart, at rolls 93.6 and 106.4 deg.
Measuring the first block against a reference made mostly of the second (roman-scenediff,
roman-refdiff) leaves the PSF's difference between the rolls in every difference flux near a
star: the control stars' block change scattered 6x its noise, and 74.5% of refdiff's
candidates (picked where the blocks differed) were "slow". Here:

1. References: roman-refdiff's accumulation, once per block (exposures separated by more than
   BLOCK_GAP_DAYS), on roman-refdiff's own field grid (``--work-dir``/refdiff-<band>/grid.json),
   in ``--work-dir``/blockref-<band>/b<k>/.
2. Matching: per TILE_CELLS tile, both are high-passed (scipy Gaussian HP_SIGMA_CELLS, which
   removes the background and the smeared light around saturated cores) and a
   (2 R_KERNEL + 1)^2-cell kernel plus a constant is fitted both ways (first -> last and
   last -> first) by weighted least squares with 5-sigma clipping; the direction with the
   smaller normalised residual (blurring the sharper block) is used. The kernel's sum
   absorbs the blocks' flux scale.
3. Photometry: at every position, roman-scenediff's matched filter (Gaussian PSF_SIGMA_PX,
   within FILTER_RADIUS_PX, same amplitude units) on the difference, signed last - first.
   Error from the two references' variances (the source's convolved with K^2). Positions with
   less than MIN_TEMPLATE_WEIGHT of the template on usable cells are skipped.
4. Spikes: saturated stars' diffraction spikes turn with the telescope (12.8 deg between
   1018's blocks), which no convolution matches: around each saturated core (a compact hole
   in either reference) the change is spike pattern, not the star. ``spike_dist`` is each
   position's distance to the nearest core in units of that core's radius; within
   SPIKE_ZONE the step is not used (1018: inside it 54-99% of refdiff candidates and
   11-60% of stars flag; outside, stars 0.4-0.5% as the controls, spread ~1).
   ``edge_dist``: cells to the nearest cell outside either block's footprint (the larger,
   non-core holes): near the edge one block's coverage ends and off-field saturated stars'
   spikes reach in; within EDGE_CELLS the step is not used either.

Writes ``timedomain/blockref-<band><tag>.parquet``: position (row of the positions table),
change, err, ref_first and ref_last (the matched filter on each reference), direction, and the
tile's residual rms, spike_dist, edge_dist. roman-forcedvar ``--block-ref`` uses it for the block step.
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
from scipy import ndimage

from roman_engine.align import usable_keys
from roman_engine.forcedvar import BLOCK_GAP_DAYS
from roman_engine.mast import image_header
from roman_engine.power import keep_awake
from roman_engine.refdiff import Grid, _new_accumulator, accumulate, combine
from roman_engine.s3 import anon_fs, parse_image_key
from roman_engine.scenediff import FILTER_RADIUS_PX, PSF_SIGMA_PX
from roman_engine.sky import tangent_arcsec
from roman_engine.store import Store
from roman_engine.stream import map_streamed

PX_ARCSEC = 0.11
TILE_CELLS = 1024
HP_SIGMA_CELLS = 8.0
HOLE_CELLS = 8
R_KERNEL = 6
FIT_SAMPLES = 60000
MIN_FIT_CELLS = 20000
MIN_TEMPLATE_WEIGHT = 0.7
SPIKE_ZONE = 12.0
EDGE_CELLS = 40
MIN_CORE_CELLS = 12
MAX_CORE_CELLS = 20000
MIN_CORE_FILL = 0.5


def outside_distance(hole: np.ndarray) -> np.ndarray:
    """Cells to the nearest hole that is not a saturated core (footprint edge, gaps)."""
    lab, n = ndimage.label(hole)
    area = np.bincount(lab.ravel(), minlength=n + 1)
    outside = area[lab] >= MAX_CORE_CELLS
    outside[lab == 0] = False
    return ndimage.distance_transform_edt(~outside).astype(np.float32)


def saturated_cores(hole: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(x, y, radius) in cells of compact holes (saturated cores): connected, between
    MIN_CORE_CELLS and MAX_CORE_CELLS, filling more than MIN_CORE_FILL of their bounding box
    (the footprint's edge and gaps are neither)."""
    lab, n = ndimage.label(hole)
    area = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    boxes = ndimage.find_objects(lab)
    fill = np.array([a / ((b[0].stop - b[0].start) * (b[1].stop - b[1].start)) for a, b in zip(area, boxes, strict=True)])
    keep = (area >= MIN_CORE_CELLS) & (area < MAX_CORE_CELLS) & (fill > MIN_CORE_FILL)
    idx = np.flatnonzero(keep) + 1
    cy, cx = (np.asarray(v) for v in zip(*ndimage.center_of_mass(hole, lab, idx))) if len(idx) else (np.zeros(0), np.zeros(0))
    return cx, cy, np.sqrt(area[keep] / np.pi)


def spike_distance(px: np.ndarray, py: np.ndarray, cx: np.ndarray, cy: np.ndarray, cr: np.ndarray) -> np.ndarray:
    """Distance to the nearest saturated core, in units of that core's radius (min over cores)."""
    from scipy.spatial import cKDTree

    out = np.full(len(px), np.inf)
    if not len(cx):
        return out
    near = cKDTree(np.c_[cx, cy]).query_ball_point(np.c_[px, py], SPIKE_ZONE * float(cr.max()) * 2)
    for i, nb in enumerate(near):
        if nb:
            out[i] = np.min(np.hypot(cx[nb] - px[i], cy[nb] - py[i]) / cr[nb])
    return out


def high_pass(img: np.ndarray, hole: np.ndarray) -> np.ndarray:
    w = ndimage.gaussian_filter((~hole).astype(np.float64), HP_SIGMA_CELLS)
    s = ndimage.gaussian_filter(np.where(hole, 0.0, img), HP_SIGMA_CELLS)
    return np.where(hole, 0.0, img - s / np.maximum(w, 1e-3))


def fit_kernel(
    src: np.ndarray, tgt: np.ndarray, wt: np.ndarray, usable: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, float, float]:
    """(kernel, constant, normalised residual rms): tgt ~ K (x) src + c over usable cells."""
    m = R_KERNEL
    inner = np.zeros_like(usable)
    inner[m:-m, m:-m] = usable[m:-m, m:-m]
    sel = np.flatnonzero(inner.ravel())
    sel = rng.choice(sel, min(FIT_SAMPLES, len(sel)), replace=False)
    ys, xs = np.divmod(sel, usable.shape[1])
    offs = [(dy, dx) for dy in range(-m, m + 1) for dx in range(-m, m + 1)]
    a = np.stack([src[ys - dy, xs - dx] for dy, dx in offs] + [np.ones(len(ys))], axis=1)
    b = tgt[ys, xs]
    w = wt[ys, xs]
    keep = np.ones(len(b), dtype=bool)
    for _ in range(3):
        sol, *_ = np.linalg.lstsq(a[keep] * w[keep, None], b[keep] * w[keep], rcond=None)
        res = (a @ sol - b) * w
        keep = np.abs(res) < 5 * 1.4826 * np.median(np.abs(res[keep]))
    return sol[:-1].reshape(2 * m + 1, 2 * m + 1), float(sol[-1]), float(1.4826 * np.median(np.abs(res)))


def build_reference(
    keys: list[str], extra: list[tuple], raw_dir: Path, out: Path, size: int, workers: int
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("acc-*.f32"):
        f.unlink()
    pool = ProcessPoolExecutor(workers, initializer=_new_accumulator, initargs=(out, size))
    with pool:
        for _ in map_streamed(
            pool, accumulate, keys, extra, raw_dir, 2 * workers, keep=frozenset(range(len(keys)))
        ):
            pass
    combine(sorted(out.glob("acc-*.f32")), size, out)


def load(path: Path, grid: Grid) -> np.ndarray:
    return np.fromfile(path, dtype=np.float32).reshape(grid.ny, grid.nx)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--band", required=True)
    p.add_argument("--raw-dir", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True, help="roman-refdiff's work dir")
    p.add_argument("--positions", required=True, help="positions table in store/timedomain")
    p.add_argument("--tag", default="", help="suffix for the output table")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--reuse", action="store_true", help="reuse block references already built")
    return p.parse_args()


@keep_awake
def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    store = Store.open(args.store)
    td = store.root / "timedomain"
    grid = Grid(**json.loads((args.work_dir / f"refdiff-{args.band}" / "grid.json").read_text()))
    keys = [k for k in store.manifest["exposures"] if parse_image_key(k).band == args.band]
    keys = usable_keys(store.root, keys)
    sc = pq.read_table(td / f"scales-{args.band}.parquet").to_pydict()
    scale_of = dict(zip(sc["exposure"], sc["scale"], strict=True))
    fs = anon_fs()
    headers = [image_header(store.root, args.raw_dir / Path(k).name, fs, k) for k in keys]
    mjd = np.array([float(h["MJD-OBS"]) for h in headers])
    order = np.argsort(mjd)
    block = np.zeros(len(keys), dtype=np.int64)
    block[order] = np.r_[0, np.cumsum(np.diff(mjd[order]) > BLOCK_GAP_DAYS)]
    n_blocks = int(block.max()) + 1
    if n_blocks < 2:
        raise SystemExit("one block only: nothing to compare")
    first, last = 0, n_blocks - 1
    work = args.work_dir / f"blockref-{args.band}"
    refs, vars_ = [], []
    for k in (first, last):
        out = work / f"b{k}"
        idx = np.flatnonzero(block == k)
        if not (args.reuse and (out / "ref.f32").exists()):
            build_reference(
                [keys[i] for i in idx],
                [(scale_of[keys[i]], mjd[i], None, grid, out, headers[i]) for i in idx],
                args.raw_dir, out, grid.size, args.workers,
            )
        refs.append(load(out / "ref.f32", grid))
        vars_.append(load(out / "ref_var.f32", grid))
        print(f"block {k}: {len(idx)} images, {np.isfinite(refs[-1]).mean():.1%} of the grid's cells "
              f"filled  [{time.perf_counter() - t0:.0f} s]")

    holes = ~np.isfinite(refs[0]) | ~np.isfinite(refs[1])
    cx_, cy_, cr_ = saturated_cores(holes)
    edt = outside_distance(holes)
    del holes
    print(f"{len(cx_)} saturated cores (radius median {np.median(cr_):.1f} cells)")
    pos = pq.read_table(td / f"{args.positions}.parquet")
    ra, dec = pos["ra"].to_numpy(), pos["dec"].to_numpy()
    t = tangent_arcsec(ra, dec, grid.centre_ra, grid.centre_dec)
    fx = (t[:, 0] - grid.x0) / grid.cell - 0.5  # array index coordinates (cell centres at integers)
    fy = (t[:, 1] - grid.y0) / grid.cell - 0.5
    per_px = PX_ARCSEC / grid.cell
    sig, rad = PSF_SIGMA_PX * per_px, FILTER_RADIUS_PX * per_px
    r = int(np.ceil(rad))
    gy, gx = np.mgrid[-r : r + 1, -r : r + 1]
    n = len(ra)
    res = {k: np.full(n, np.nan) for k in ("change", "err", "ref_first", "ref_last", "tile_rms")}
    direction = np.zeros(n, dtype=np.int8)  # +1: first convolved to last, -1: last to first
    margin = int(4 * HP_SIGMA_CELLS) + R_KERNEL + r + 2
    rng = np.random.default_rng(0)
    n_dir = [0, 0]
    for ty in range(0, grid.ny, TILE_CELLS):
        for tx in range(0, grid.nx, TILE_CELLS):
            y0, y1 = max(ty - margin, 0), min(ty + TILE_CELLS + margin, grid.ny)
            x0, x1 = max(tx - margin, 0), min(tx + TILE_CELLS + margin, grid.nx)
            a = [np.asarray(R[y0:y1, x0:x1], dtype=np.float64) for R in refs]
            v = [np.asarray(V[y0:y1, x0:x1], dtype=np.float64) for V in vars_]
            hole = ~(np.isfinite(a[0]) & np.isfinite(a[1]) & (v[0] > 0) & (v[1] > 0))
            if (~hole).sum() < MIN_FIT_CELLS:
                continue
            hp = [high_pass(np.where(hole, 0.0, x), hole) for x in a]
            usable = ~ndimage.binary_dilation(hole, iterations=HOLE_CELLS)
            vs = [np.where(hole, np.inf, x) for x in v]
            wt = 1.0 / np.sqrt(vs[0] + vs[1])
            fits = []
            for s_, t_ in ((0, 1), (1, 0)):
                fits.append(fit_kernel(hp[s_], hp[t_], wt, usable, rng))
            d = 0 if fits[0][2] <= fits[1][2] else 1
            n_dir[d] += 1
            src, tgt = (0, 1) if d == 0 else (1, 0)
            kern, const, rms = fits[d]
            model = ndimage.convolve(hp[src], kern, mode="constant") + const
            diff = hp[tgt] - model
            var_d = vs[tgt] + ndimage.convolve(np.where(hole, 0.0, vs[src]), kern**2, mode="constant")
            var_d = np.where(usable, var_d, np.inf)
            sel = np.flatnonzero((fx >= max(tx, x0 + r + 1)) & (fx < min(tx + TILE_CELLS, x1 - r - 2))
                                 & (fy >= max(ty, y0 + r + 1)) & (fy < min(ty + TILE_CELLS, y1 - r - 2)))
            for i in sel:
                cx, cy = int(round(fx[i])) - x0, int(round(fy[i])) - y0
                g = np.exp(-((gx - (fx[i] - x0 - cx)) ** 2 + (gy - (fy[i] - y0 - cy)) ** 2) / (2 * sig**2))
                g[np.hypot(gx, gy) > rad] = 0.0
                rows, cols = slice(cy - r, cy + r + 1), slice(cx - r, cx + r + 1)
                iv = 1.0 / var_d[rows, cols]
                den = np.sum(g**2 * iv)
                tot = np.sum(g**2 / (vs[tgt][rows, cols] + vs[src][rows, cols]))
                if not np.isfinite(tot) or tot <= 0 or den / tot < MIN_TEMPLATE_WEIGHT:
                    continue
                f = np.sum(g * diff[rows, cols] * iv) / den
                res["change"][i] = f if d == 0 else -f
                res["err"][i] = 1.0 / np.sqrt(den)
                ok = usable[rows, cols]
                gw = np.where(ok, g, 0.0)
                norm = np.sum(gw**2)
                res["ref_first"][i] = np.sum(gw * np.nan_to_num(a[0][rows, cols])) / norm
                res["ref_last"][i] = np.sum(gw * np.nan_to_num(a[1][rows, cols])) / norm
                res["tile_rms"][i] = rms
                direction[i] = 1 if d == 0 else -1
        print(f"  tiles through row {min(ty + TILE_CELLS, grid.ny)}/{grid.ny}  [{time.perf_counter() - t0:.0f} s]")
    res["spike_dist"] = spike_distance(fx, fy, cx_, cy_, cr_)
    ix = np.clip(np.round(fx).astype(np.int64), 0, grid.nx - 1)
    iy = np.clip(np.round(fy).astype(np.int64), 0, grid.ny - 1)
    res["edge_dist"] = edt[iy, ix].astype(np.float64)
    print(f"{(np.isfinite(res['change']) & (res['edge_dist'] < EDGE_CELLS)).sum()} measured positions within "
          f"{EDGE_CELLS} cells of a footprint edge")
    ok = np.isfinite(res["change"])
    print(f"{(ok & (res['spike_dist'] < SPIKE_ZONE)).sum()} of {ok.sum()} measured positions within "
          f"{SPIKE_ZONE:.0f} core radii of a saturated star (spikes)")
    print(f"kernel direction: first -> last in {n_dir[0]} tiles, last -> first in {n_dir[1]}; "
          f"{ok.sum()} of {n} positions measured")
    out = td / f"blockref-{args.band}{args.tag}.parquet"
    pq.write_table(
        pa.table({"position": np.flatnonzero(ok), **{k: v[ok] for k, v in res.items()},
                  "direction": direction[ok]}),
        out,
    )
    print(f"-> {out}  [{time.perf_counter() - t0:.0f} s]")


if __name__ == "__main__":
    main()
