"""Wider views of every stamp: the same detections over a ``scale``-times wider field, binned
``scale x scale`` back to the stamp size.

    roman-widestamps --store store --band H158 --scale 2      (needs ingest --keep-raw)

64-pixel stamps cut large galaxies and bright-star halos off at the edge (~2.6% of detections
have a Kron ellipse wider than the stamp), and those dominate the top anomaly lists. The wide
view shows the whole object at half resolution, as a second input channel for the CNN.

Each raw image is re-segmented with the store's extraction config, and each catalogue detection
takes its own segment from the rerun detection at the same position. The rerun cannot simply be
trusted to reproduce the catalogue row for row: sep's output depends on what the process ran
before (one image gave 1866 detections fresh, 1867 after eight others, 1866 again), so ~1 in
2000 detections differs. Unmatched ones take the segment under their centre pixel.

Pixels are background-subtracted, summed over each bin and divided by ``scale x noise_rms``, so
binned noise stays at unit variance. Neighbour masks are built at full resolution, then a bin is
masked if any of its pixels is. Pixels off the image are zero and masked (the CNN replaces
masked pixels with noise).
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.compute as pc

from roman_engine.config import ExtractConfig
from roman_engine.cutouts import stamp
from roman_engine.extract import F16_MAX, neighbour_masks, segment
from roman_engine.image import load_exposure
from roman_engine.power import keep_awake
from roman_engine.s3 import parse_image_key
from roman_engine.store import SHARD_RECORDS, Store

CHUNK = 256
MATCH_PX = 0.5


@dataclass(frozen=True, slots=True)
class WideViews:
    stamps: np.ndarray
    """(n, size, size) float16, noise units."""
    masks: np.ndarray
    """(n, size, size) bool: neighbour or off-image."""
    n_exact: int
    """Detections whose position the re-segmentation reproduced exactly."""
    n_unmatched: int
    """Detections with no rerun detection within MATCH_PX (own segment from the centre pixel)."""


def bin_sum(a: np.ndarray, scale: int) -> np.ndarray:
    """(n, h, w) -> (n, h/scale, w/scale) block sums."""
    n, h, w = a.shape
    return a.reshape(n, h // scale, scale, w // scale, scale).sum(axis=(2, 4))


def wide_views(
    image_path: Path, cfg: ExtractConfig, scale: int, x: np.ndarray, y: np.ndarray
) -> WideViews:
    exp = load_exposure(image_path)
    sg = segment(exp, cfg)
    labels, dist = own_labels(sg.objs["x"], sg.objs["y"], x, y)
    centre = sg.seg[np.rint(y).astype(int), np.rint(x).astype(int)]
    unmatched = dist > MATCH_PX
    labels = np.where(unmatched, centre, labels)

    wide = cfg.stamp * scale
    pad = wide // 2
    data = np.pad(sg.data / sg.rms, pad)
    seg = np.pad(sg.seg, pad)
    off = np.pad(np.zeros(sg.data.shape, bool), pad, constant_values=True)

    stamps = np.empty((len(x), cfg.stamp, cfg.stamp), np.float16)
    masks = np.empty((len(x), cfg.stamp, cfg.stamp), bool)
    for start in range(0, len(x), CHUNK):
        rows = range(start, min(start + CHUNK, len(x)))
        cut = [(float(x[i]) + pad, float(y[i]) + pad) for i in rows]
        d = np.stack([stamp(data, cx, cy, wide) for cx, cy in cut])
        s = np.stack([stamp(seg, cx, cy, wide) for cx, cy in cut])
        o = np.stack([stamp(off, cx, cy, wide) for cx, cy in cut])
        m = neighbour_masks(s, labels[start : start + len(d)], cfg.mask_dilate_px) | o
        binned = bin_sum(d, scale) / scale
        stamps[start : start + len(d)] = np.clip(binned, -F16_MAX, F16_MAX)
        masks[start : start + len(d)] = bin_sum(m.astype(np.uint8), scale) > 0
    return WideViews(
        stamps=stamps,
        masks=masks,
        n_exact=int((dist == 0).sum()),
        n_unmatched=int(unmatched.sum()),
    )


def own_labels(
    sx: np.ndarray, sy: np.ndarray, x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """For each catalogue position (x, y): the segment label (index + 1) of the nearest
    re-segmented detection (sx, sy), and its distance in pixels."""
    order = np.argsort(sx)
    sxs, sys_ = sx[order], sy[order]
    lo = np.searchsorted(sxs, x - MATCH_PX)
    hi = np.searchsorted(sxs, x + MATCH_PX, side="right")
    label = np.zeros(len(x), dtype=np.int64)
    dist = np.full(len(x), np.inf)
    for i in range(len(x)):
        if hi[i] > lo[i]:
            d = np.hypot(sxs[lo[i] : hi[i]] - x[i], sys_[lo[i] : hi[i]] - y[i])
            j = int(np.argmin(d))
            label[i], dist[i] = order[lo[i] + j] + 1, d[j]
    return label, dist


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=Path("store"))
    p.add_argument("--band", default="H158")
    p.add_argument("--scale", type=int, default=2)
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--workers", type=int, default=4)
    return p.parse_args()


@keep_awake
def main() -> None:
    args = parse_args()
    if args.scale < 2:
        raise ValueError("--scale must be >= 2")
    store = Store.open(args.store)
    cfg = ExtractConfig(**store.manifest["extract"])
    objs = store.objects(["band", "exposure", "x", "y", "stamp_shard", "stamp_index"])
    objs = objs.filter(pc.equal(objs["band"], args.band))
    exposure = objs["exposure"].combine_chunks().cast("string").to_numpy(False)
    loc = objs["stamp_shard"].to_numpy().astype(np.int64) * SHARD_RECORDS
    loc += objs["stamp_index"].to_numpy()
    x, y = objs["x"].to_numpy(), objs["y"].to_numpy()

    keys = [k for k in store.manifest["exposures"] if parse_image_key(k).band == args.band]
    rows = {}
    for key in keys:
        r = np.flatnonzero(exposure == key)
        if len(r) and not np.array_equal(loc[r], np.arange(loc[r[0]], loc[r[0]] + len(r))):
            raise ValueError(f"{key}: stamps are not contiguous")
        rows[key] = r
    paths = {k: args.raw_dir / Path(k).name for k in keys}
    missing = [p for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} raw images missing (e.g. {missing[0]})")
    print(f"x{args.scale} views of {len(x)} {args.band} stamps from {len(keys)} exposures")

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            k: pool.submit(wide_views, paths[k], cfg, args.scale, x[rows[k]], y[rows[k]])
            for k in keys
            if len(rows[k])
        }
        n_exact = n_unmatched = 0
        for i, (k, fut) in enumerate(futures.items()):
            v = fut.result()
            store.write_scale(args.band, args.scale, int(loc[rows[k][0]]), v.stamps, v.masks)
            n_exact += v.n_exact
            n_unmatched += v.n_unmatched
            if i % 20 == 0 or i == len(futures) - 1:
                print(f"  {i + 1}/{len(futures)} exposures  [{time.perf_counter() - t0:.0f} s]")
    print(
        f"re-segmentation: {n_exact / len(x):.3%} reproduced exactly, {n_unmatched} detections "
        f"unmatched within {MATCH_PX} px"
    )
    store.commit_scale(
        args.band,
        args.scale,
        {
            "binning": "sum / scale (unit noise)",
            "mask": "any pixel in bin; off-image masked",
            "resegment_exact_frac": n_exact / len(x),
            "resegment_unmatched": n_unmatched,
        },
    )
    print(f"committed x{args.scale} views for {args.band}")


if __name__ == "__main__":
    main()
