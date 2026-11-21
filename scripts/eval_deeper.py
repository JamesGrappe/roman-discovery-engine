"""Score find_similar_deeper: do bright look-alikes of faint galaxies share their intrinsic shape?

    uv run python scripts/eval_deeper.py --model cnn256-H158-nosnr3

Faint held-out galaxies (S/N 10-20) are queried against galaxies with S/N >= 50. Reports the
mean |difference| in log disk radius, |ellipticity| and redshift between each query and its
10 bright neighbours, divided by the same for 10 random bright galaxies (lower is better).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from eval_phase1 import morphology_columns

from roman_engine.embed import read_embeddings
from roman_engine.index import read_scores
from roman_engine.splits import holdout_mask
from roman_engine.store import Store

N_QUERIES = 2000
K = 10


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=Path("store"))
    p.add_argument("--model", required=True)
    p.add_argument("--faint", type=float, nargs=2, default=(10.0, 20.0))
    p.add_argument("--min-snr", type=float, default=50.0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    store = Store.open(args.store)
    objs = store.band_objects(
        store.manifest["models"][args.model]["band"],
        ["truth_object_id", "truth_type", "snr_auto", "dec"],
    )
    det_id, vectors = read_embeddings(store, args.model)
    if not np.array_equal(objs["det_id"].to_numpy(), det_id):
        raise ValueError("embedding rows do not match the catalogue")
    group = read_scores(store, args.model)["group"].to_numpy()
    snr = objs["snr_auto"].to_numpy()
    is_gal = np.asarray(objs["truth_type"].to_pylist()) == "galaxy"
    morph = morphology_columns(objs["truth_object_id"].to_numpy(), is_gal)
    has = ~np.isnan(morph["log r_disk"])

    rng = np.random.default_rng(0)
    lo, hi = args.faint
    faint = np.flatnonzero(has & (snr >= lo) & (snr < hi) & holdout_mask(objs["dec"].to_numpy()))
    queries = rng.choice(faint, min(N_QUERIES, len(faint)), replace=False)
    bright = np.flatnonzero(has & (snr >= args.min_snr))

    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    sim = unit[queries] @ unit[bright].T
    sim[group[bright][None, :] == group[queries][:, None]] = -np.inf
    nb = bright[np.argsort(-sim, axis=1)[:, :K]]
    rand = rng.choice(bright, (len(queries), K))

    print(
        f"{args.model}: {len(queries)} galaxies S/N {lo:g}-{hi:g} -> {len(bright)} with S/N >= "
        f"{args.min_snr:g}"
    )
    print(f"{'quantity':>12} {'kNN':>7} {'random':>7} {'ratio':>6}")
    for name, v in morph.items():
        d_nb = np.nanmean(np.abs(v[nb] - v[queries][:, None]))
        d_rand = np.nanmean(np.abs(v[rand] - v[queries][:, None]))
        print(f"{name:>12} {d_nb:7.3f} {d_rand:7.3f} {d_nb / d_rand:6.2f}")


if __name__ == "__main__":
    main()
