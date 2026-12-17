"""Between-block change from one reference per block, PSF-matched to each other.

    roman-blockref --store store-mast-1018-wfi01-F146-every4 --band F146 \\
        --raw-dir data/raw-1018 --work-dir data/work-1018 --positions forced-positions-F146-all --tag=-all --spike-model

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
5. Spike model (``--spike-model``): each block's reference is at one roll, so its spikes are
   one pattern in sky coordinates. ``spike_template`` stacks the SPIKE_TEMPLATE_STARS largest
   cores' stamps (SPIKE_HALF cells half-size, background from the stamp's rim) at their
   refined sub-cell centres, each divided by its amplitude, median over stars, three rounds
   of fitting amplitude and centre (template plus its gradients, 4-sigma clipped, outside
   SPIKE_INNER core radii). ``subtract_spikes`` then fits every core, brightest first, on the
   reference with the brighter ones already removed, and subtracts amplitude x template
   (spikes and halo) out to SPIKE_HALF. On 1018 the block change's robust spread among stars
   (in units of err) at 2-4 / 4-6 / 6-9 / 9-12 core radii fell from 86 / 50 / 29 / 18 to
   28 / 19 / 14.5 / 12.7 (11.7 beyond 20). What is left is put into the errors:
   ``inflate_near_spikes`` multiplies err in each SPIKE_BINS band of spike_dist by its spread
   over the spread beyond the last edge (stars that are not refdiff candidates, away from
   footprint edges), and positions are used from SPIKE_ZONE_MODELLED core radii (the table's
   metadata says which zone applies).
6. Flux scale: the kernel's sum leaves the blocks' relative scale off by a few 0.1% (1018:
   the median change over the reference flux was +0.5% for stars at ref 100-1000, +16 sigma,
   +0.7% with spikes subtracted), which reads as every bright star brightening.
   It is not quite proportional (faint stars -2 sigma, bright +7 after a proportional fix):
   ``rescale_tiles`` fits, per tile, offset + slope x ref through the median change of its
   faint (ref < SCALE_MIN_REF) and of its bright stars, away from spikes and edges, and
   subtracts it (columns ``offset``, ``scale``). A median over hundreds of stars is not
   moved by the few that change. Bright stars also scatter beyond their errors (3x at ref
   300-1000): ``flux_floor`` adds beta x ref in quadrature (beta from the stars brighter
   than SCALE_MIN_REF, to the controls' spread).
7. Locally: where the kernel fits worse, and around the brightest saturated stars, whose halo
   reaches beyond the template (1018: the largest core, r = 23 cells, raised the stars'
   spread 1.7x within 400 cells and 1.05x out to 1000), the change scatters more; 24 of 71
   slow stars sat in two such tiles. ``inflate_local`` multiplies each position's err by
   max(1, the spread of change / err over its LOCAL_STARS nearest stars / all stars' spread).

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
SPIKE_HALF = 384
SPIKE_TEMPLATE_STARS = 250
SPIKE_INNER = 2.2
SPIKE_FIT_MIN = 40
SPIKE_ZONE_MODELLED = 6.0
SPIKE_BINS = (6.0, 7.5, 9.0, 12.0, 16.0, 20.0)
SCALE_MIN_REF = 30.0
SCALE_MIN_STARS = 50
LOCAL_STARS = 200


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


def merge_cores(lists: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cores found in each reference separately, one per star (the larger where two overlap).
    Per reference, because a hole that is compact in one block can be joined to a trail or
    masked streak in the other, and their union then fails the compactness test (1018: a
    saturated star with a masked streak in block 1 went unflagged; 6 of the top 8 "slow"
    positions were 1-1.5" from it)."""
    from scipy.spatial import cKDTree

    cx, cy, cr = (np.concatenate(v) for v in zip(*lists, strict=True))
    order = np.argsort(-cr)
    cx, cy, cr = cx[order], cy[order], cr[order]
    keep = np.ones(len(cx), dtype=bool)
    if len(cx):
        tree = cKDTree(np.c_[cx, cy])
        for i in range(len(cx)):
            if keep[i]:
                for j in tree.query_ball_point((cx[i], cy[i]), cr[i] + float(cr.max())):
                    if j > i and np.hypot(cx[j] - cx[i], cy[j] - cy[i]) < cr[i] + cr[j]:
                        keep[j] = False
    return cx[keep], cy[keep], cr[keep]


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


def _crop(shape: tuple[int, int], x: float, y: float, h: int):
    """Slices of the image and of a (2h+1)^2 stamp centred on the cell nearest (x, y)."""
    ix, iy = int(round(x)), int(round(y))
    ys, xs = slice(max(iy - h, 0), min(iy + h + 1, shape[0])), slice(max(ix - h, 0), min(ix + h + 1, shape[1]))
    ts = slice(ys.start - (iy - h), ys.stop - (iy - h)), slice(xs.start - (ix - h), xs.stop - (ix - h))
    return (ys, xs), ts, x - ix, y - iy


def _fit_spike(s: np.ndarray, t: np.ndarray, gx: np.ndarray, gy: np.ndarray, use: np.ndarray):
    """(amplitude, dx, dy): s ~ a t(x - dx, y - dy) + c, linearised, 4-sigma clipped."""
    m = use & np.isfinite(s)
    if m.sum() < 200:
        return np.nan, 0.0, 0.0
    a = np.c_[t[m], gx[m], gy[m], np.ones(m.sum())]
    b = s[m]
    keep = np.ones(len(b), dtype=bool)
    for _ in range(4):
        sol, *_ = np.linalg.lstsq(a[keep], b[keep], rcond=None)
        res = b - a @ sol
        keep = np.abs(res) < 4 * 1.4826 * np.median(np.abs(res[keep]))
    if not sol[0] > 0:
        return np.nan, 0.0, 0.0
    return float(sol[0]), float(-sol[1] / sol[0]), float(-sol[2] / sol[0])


def spike_template(ref: np.ndarray, cx: np.ndarray, cy: np.ndarray, cr: np.ndarray) -> np.ndarray:
    """Median stamp of the largest saturated cores (each over its amplitude): one roll's spikes
    and halo, (2 SPIKE_HALF + 1)^2 cells, the star's centre at the middle cell."""
    import warnings

    h = SPIKE_HALF
    yy, xx = np.mgrid[-h : h + 1, -h : h + 1]
    rr = np.hypot(xx, yy)
    rim = rr > 0.85 * h
    picks, stamps = [], []
    for i in np.argsort(-cr):
        (ys, xs), _, dx, dy = _crop(ref.shape, cx[i], cy[i], h)
        if ys.stop - ys.start < 2 * h + 1 or xs.stop - xs.start < 2 * h + 1:
            continue
        st = np.asarray(ref[ys, xs], dtype=np.float64)
        stamps.append(st - np.nanmedian(st[rim]))
        picks.append((i, dx, dy))
        if len(picks) == SPIKE_TEMPLATE_STARS:
            break
    ann = (rr > 50) & (rr < 80)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # holes that are not stars
        amp = np.array([np.nanmedian(st[ann]) for st in stamps])
    shift = np.array([(dx, dy) for _, dx, dy in picks])
    for _ in range(3):
        stack = np.full((len(stamps), 2 * h + 1, 2 * h + 1), np.nan, dtype=np.float32)
        for j, (st, a, (dx, dy)) in enumerate(zip(stamps, amp, shift, strict=True)):
            if not a > 0:
                continue
            f = np.isfinite(st)
            v = ndimage.shift(np.where(f, st, 0.0), (-dy, -dx), order=1, mode="constant")
            wv = ndimage.shift(f.astype(np.float64), (-dy, -dx), order=1, mode="constant")
            stack[j] = np.where(wv > 0.99, v / a, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            t = np.nan_to_num(np.nanmedian(stack, axis=0).astype(np.float64))
        del stack
        gy, gx = np.gradient(t)
        for j, (st, (i, dx0, dy0)) in enumerate(zip(stamps, picks, strict=True)):
            a, ddx, ddy = _fit_spike(st, t, gx, gy, (rr > SPIKE_INNER * cr[i]) & (rr < h))
            amp[j] = a
            if np.isfinite(a) and abs(ddx) < 2 and abs(ddy) < 2:
                shift[j] = (dx0 + ddx, dy0 + ddy)
    return t


def subtract_spikes(ref: np.ndarray, t: np.ndarray, cx: np.ndarray, cy: np.ndarray, cr: np.ndarray) -> np.ndarray:
    """Fit and subtract amplitude x template at every core, brightest first (in place).
    Returns the amplitudes (nan where the fit failed)."""
    h = SPIKE_HALF
    yy, xx = np.mgrid[-h : h + 1, -h : h + 1]
    rr = np.hypot(xx, yy)
    amp = np.full(len(cx), np.nan)
    for i in np.argsort(-cr):
        rfit = int(min(h, max(SPIKE_FIT_MIN, SPIKE_ZONE * cr[i])))
        (ys, xs), ts, dx, dy = _crop(ref.shape, cx[i], cy[i], rfit)
        o = h - rfit
        tt = (slice(ts[0].start + o, ts[0].stop + o), slice(ts[1].start + o, ts[1].stop + o))
        st = np.asarray(ref[ys, xs], dtype=np.float64)
        tm = ndimage.shift(t, (dy, dx), order=1, mode="constant")
        gyy, gxx = np.gradient(tm)
        a, ddx, ddy = _fit_spike(st, tm[tt], gxx[tt], gyy[tt], rr[tt] > SPIKE_INNER * cr[i])
        if not np.isfinite(a):
            continue
        if abs(ddx) < 2 and abs(ddy) < 2:
            tm = ndimage.shift(t, (dy + ddy, dx + ddx), order=1, mode="constant")
        amp[i] = a
        (ys, xs), ts, _, _ = _crop(ref.shape, cx[i], cy[i], h)
        ref[ys, xs] -= (a * tm[ts]).astype(ref.dtype)
    return amp


def _line(change: np.ndarray, ref: np.ndarray, faint: np.ndarray, bright: np.ndarray) -> tuple[float, float]:
    """(offset, slope) through the medians of a faint and a bright group of stars."""
    c0, c1 = np.median(change[faint]), np.median(change[bright])
    r0, r1 = np.median(ref[faint]), np.median(ref[bright])
    b = (c1 - c0) / (r1 - r0)
    return float(c0 - b * r0), float(b)


def rescale_tiles(res: dict, tile: np.ndarray, use: np.ndarray, zone: float) -> tuple[np.ndarray, np.ndarray]:
    """Subtract each tile's offset + slope x ref from res["change"] (in place), the line
    through the median change of its faint (ref < SCALE_MIN_REF) and its bright stars (each
    group >= SCALE_MIN_STARS, else the line over all tiles). Returns (offset, slope) per
    position."""
    ref = 0.5 * (res["ref_first"] + res["ref_last"])
    good = use & np.isfinite(res["change"]) & (ref > 0) & (res["spike_dist"] >= zone)
    good &= res["edge_dist"] >= EDGE_CELLS
    faint, bright = good & (ref < SCALE_MIN_REF), good & (ref >= SCALE_MIN_REF)
    a0, b0 = _line(res["change"], ref, faint, bright) if faint.any() and bright.any() else (0.0, 0.0)
    off, slope = np.full(len(ref), a0), np.full(len(ref), b0)
    for t in np.unique(tile[good]):
        m = tile == t
        if (faint & m).sum() >= SCALE_MIN_STARS and (bright & m).sum() >= SCALE_MIN_STARS:
            off[m], slope[m] = _line(res["change"], ref, faint & m, bright & m)
    res["change"] -= np.nan_to_num(off + slope * ref)
    return off, slope


def flux_floor(res: dict, stars: np.ndarray, controls: np.ndarray) -> float:
    """Fractional error floor: beta such that the stars brighter than SCALE_MIN_REF have
    the controls' spread of change / sqrt(err^2 + (beta ref / width)^2), width being the
    controls' spread of change / err; folded into res["err"] (in place)."""
    ref = 0.5 * (res["ref_first"] + res["ref_last"])
    z = res["change"] / res["err"]
    ok = np.isfinite(z)

    def spread(v: np.ndarray) -> float:
        return float(1.4826 * np.median(np.abs(v - np.median(v))))

    if (ok & controls).sum() < 50:
        return 0.0
    width = spread(z[ok & controls])
    m = ok & stars & (ref >= SCALE_MIN_REF)
    if m.sum() < 50 or spread(z[m]) <= width:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(50):
        beta = 0.5 * (lo + hi)
        e = np.sqrt(res["err"][m] ** 2 + (beta * ref[m] / width) ** 2)
        lo, hi = (beta, hi) if spread(res["change"][m] / e) > width else (lo, beta)
    beta = 0.5 * (lo + hi)
    res["err"] = np.sqrt(res["err"] ** 2 + (beta * np.nan_to_num(ref) / width) ** 2)
    return beta


def inflate_local(res: dict, x: np.ndarray, y: np.ndarray, stars: np.ndarray) -> np.ndarray:
    """Multiply res["err"] by max(1, the spread of change / err over each position's
    LOCAL_STARS nearest ``stars`` over all their spread) (in place); returns the factors."""
    from scipy.spatial import cKDTree

    z = res["change"] / res["err"]
    ok = stars & np.isfinite(z)
    f = np.ones(len(z))
    if ok.sum() < 4 * LOCAL_STARS:
        return f
    zs = z[ok]
    whole = 1.4826 * np.median(np.abs(zs - np.median(zs)))
    has = np.isfinite(res["change"])
    tree = cKDTree(np.c_[x[ok], y[ok]])
    idx = np.flatnonzero(has)
    for chunk in np.array_split(idx, max(1, len(idx) // 20000)):
        _, nb = tree.query(np.c_[x[chunk], y[chunk]], k=LOCAL_STARS)
        v = zs[nb]
        spread = 1.4826 * np.median(np.abs(v - np.median(v, axis=1, keepdims=True)), axis=1)
        f[chunk] = np.maximum(1.0, spread / whole)
    res["err"] *= f
    return f


def inflate_near_spikes(res: dict, reference: np.ndarray) -> list[tuple[float, float, float]]:
    """Multiply res["err"] by each spike_dist band's spread of change / err over the spread
    beyond SPIKE_BINS[-1], among the ``reference`` positions (in place). Returns
    (low, high, factor) per band."""
    z = res["change"] / res["err"]
    clear = reference & np.isfinite(z) & (res["edge_dist"] >= EDGE_CELLS)

    def spread(m: np.ndarray) -> float:
        v = z[m]
        return float(1.4826 * np.median(np.abs(v - np.median(v)))) if len(v) >= 50 else np.nan

    far = spread(clear & (res["spike_dist"] >= SPIKE_BINS[-1]))
    out = []
    for lo, hi in zip(SPIKE_BINS[:-1], SPIKE_BINS[1:], strict=True):
        band = (res["spike_dist"] >= lo) & (res["spike_dist"] < hi)
        f = max(1.0, spread(clear & band) / far) if np.isfinite(far) else 1.0
        f = f if np.isfinite(f) else 1.0
        res["err"][band] *= f
        out.append((lo, hi, f))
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
    p.add_argument("--spike-model", action="store_true", help="fit and subtract saturated stars' spikes and halos first")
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
    edt = outside_distance(holes)
    del holes
    cx_, cy_, cr_ = merge_cores([saturated_cores(~np.isfinite(R)) for R in refs])
    print(f"{len(cx_)} saturated cores (radius median {np.median(cr_):.1f} cells)")
    if args.spike_model:
        for k, ref in enumerate(refs):
            t = spike_template(ref, cx_, cy_, cr_)
            np.save(work / f"spike-template-{k}.npy", t.astype(np.float32))
            amp = subtract_spikes(ref, t, cx_, cy_, cr_)
            print(f"spike model, reference {k}: {np.isfinite(amp).sum()} of {len(amp)} cores fitted  "
                  f"[{time.perf_counter() - t0:.0f} s]")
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
    zone = SPIKE_ZONE_MODELLED if args.spike_model else SPIKE_ZONE
    kind = np.asarray(pos["kind"].to_pylist()) if "kind" in pos.column_names else None
    reference = (kind != "candidate") if kind is not None else np.ones(n, dtype=bool)
    tile = (np.floor(fy / TILE_CELLS) * (grid.nx // TILE_CELLS + 1) + np.floor(fx / TILE_CELLS)).astype(np.int64)
    stars = reference & (kind != "control") if kind is not None else reference
    res["offset"], res["scale"] = rescale_tiles(res, tile, stars, zone)
    print(f"flux scale between the blocks: median {np.median(res['scale'][ok]):+.4f} of the reference flux "
          f"(tiles {np.percentile(res['scale'][ok], 5):+.4f} to {np.percentile(res['scale'][ok], 95):+.4f}), "
          f"offset {np.median(res['offset'][ok]):+.3f}, removed")
    if kind is not None:
        beta = flux_floor(res, stars & (res["spike_dist"] >= zone), kind == "control")
        print(f"error floor: {beta:.4f} x reference flux, in quadrature")
    if args.spike_model:
        for lo, hi, f in inflate_near_spikes(res, reference):
            print(f"  err x {f:.2f} at {lo:g}-{hi:g} core radii (residual spikes)")
    clear = (res["spike_dist"] >= zone) & (res["edge_dist"] >= EDGE_CELLS)
    res["local_factor"] = inflate_local(res, fx, fy, stars & clear)
    print(f"local error factors: {(res['local_factor'][ok] > 1.1).mean():.1%} of positions above 1.1, "
          f"max {res['local_factor'][ok].max():.2f}")
    print(f"{(ok & (res['spike_dist'] < zone)).sum()} of {ok.sum()} measured positions within "
          f"{zone:.0f} core radii of a saturated star (spikes), left out")
    print(f"kernel direction: first -> last in {n_dir[0]} tiles, last -> first in {n_dir[1]}; "
          f"{ok.sum()} of {n} positions measured")
    out = td / f"blockref-{args.band}{args.tag}.parquet"
    table = pa.table({"position": np.flatnonzero(ok), **{k: v[ok] for k, v in res.items()},
                      "direction": direction[ok]})
    meta = {"spike_model": str(int(args.spike_model)), "spike_zone": str(zone)}
    pq.write_table(table.replace_schema_metadata(meta), out)
    print(f"-> {out}  [{time.perf_counter() - t0:.0f} s]")


if __name__ == "__main__":
    main()
