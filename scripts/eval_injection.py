"""Anomaly recall by injection: plant synthetic oddities into real galaxy stamps and see where
the model's anomaly scores rank them against the catalogue.

Each injected stamp is embedded exactly like a catalogue object (same preprocessing, same PCA,
host's own mask and geometry), searched against the catalogue with the host and its repeat
observations excluded, and scored with the same k-NN formulas as ``roman-index``. Detection is
bypassed: this measures embedding + scoring only.

types: control (unchanged host), cosmic_ray, trail, arc
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import faiss
import numpy as np

from roman_engine.embed import embedder, geometry, read_embeddings
from roman_engine.index import read_neighbors, read_scores
from roman_engine.splits import holdout_mask
from roman_engine.store import Store

N_PER_TYPE = 300
HOST_MIN_SNR = 20.0
EXCLUDE_EXTRA = 8
TOP_FRACTIONS = (0.01, 0.001)

Injector = Callable[[np.ndarray, np.random.Generator], np.ndarray]


def _grid(size: int) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    c = size // 2
    return xx - c, yy - c


def control(s: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return s


def cosmic_ray(s: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """2-4 adjacent hot pixels, 30-300 sigma, 4-20 px from the source."""
    out = s.copy()
    r, phi = rng.uniform(4, 20), rng.uniform(0, 2 * np.pi)
    x0, y0 = s.shape[0] // 2 + round(r * np.cos(phi)), s.shape[0] // 2 + round(r * np.sin(phi))
    step = rng.choice([(0, 1), (1, 0), (1, 1)])
    for k in range(rng.integers(2, 5)):
        out[y0 + k * step[0], x0 + k * step[1]] += rng.uniform(30, 300)
    return out


def trail(s: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Straight satellite-like trail across the stamp, 5-15 sigma, sigma_w = 0.8 px."""
    dx, dy = _grid(s.shape[0])
    phi, offset = rng.uniform(0, np.pi), rng.uniform(-20, 20)
    dist = np.abs(-np.sin(phi) * dx + np.cos(phi) * dy - offset)
    return s + rng.uniform(5, 15) * np.exp(-0.5 * (dist / 0.8) ** 2)


def arc(s: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Lens-like arc around the source: radius 8-14 px, 90-180 deg long, 3-8 sigma."""
    dx, dy = _grid(s.shape[0])
    radius, extent, start = (
        rng.uniform(8, 14),
        np.radians(rng.uniform(90, 180)),
        rng.uniform(0, 2 * np.pi),
    )
    ring = np.exp(-0.5 * ((np.hypot(dx, dy) - radius) / 0.8) ** 2)
    inside = ((np.arctan2(dy, dx) - start) % (2 * np.pi)) < extent
    return s + rng.uniform(3, 8) * ring * inside


INJECTORS: dict[str, Injector] = {
    "control": control,
    "cosmic_ray": cosmic_ray,
    "trail": trail,
    "arc": arc,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=Path("store"))
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--holdout", action="store_true", help="hosts from the held-out region only")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    store = Store.open(args.store)
    meta = store.manifest["models"][args.model]
    band, k = meta["band"], int(meta["anomaly_k"])
    embed = embedder(store, args.model)

    objs = store.objects(
        [
            "truth_object_id",
            "truth_type",
            "snr_auto",
            "truncated",
            "sep_flags",
            "stamp_shard",
            "stamp_index",
            "theta",
            "a",
            "b",
            "kron_radius",
            "dec",
        ]
    )
    det_id = objs["det_id"].to_numpy()
    tid = objs["truth_object_id"].to_numpy()
    eligible = (
        (np.asarray(objs["truth_type"].to_pylist()) == "galaxy")
        & (objs["snr_auto"].to_numpy() >= HOST_MIN_SNR)
        & ~objs["truncated"].to_numpy()
        & (objs["sep_flags"].to_numpy() == 0)
    )
    if args.holdout:
        eligible &= holdout_mask(objs["dec"].to_numpy())
    geom_all = geometry(objs)

    emb_ids, vectors = read_embeddings(store, args.model)
    if not np.array_equal(emb_ids, det_id):
        raise ValueError("embedding rows do not cover the catalogue one-to-one")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    d_k_cat = read_neighbors(store, args.model, np.arange(len(det_id)))["dist"][:, :k]
    d_k_cat = d_k_cat.astype(np.float32).mean(axis=1)
    scores = read_scores(store, args.model)
    cat = {s: np.sort(scores[s].to_numpy()) for s in ("anomaly_knn", "anomaly_rel")}

    rng = np.random.default_rng(args.seed)
    print(f"{args.model}: {N_PER_TYPE} injections per type into S/N>={HOST_MIN_SNR:g} galaxies")
    print(
        f"{'type':>11} {'score':>12} {'median pct':>11} "
        + " ".join(f"{f'top {f:.1%}':>9}" for f in TOP_FRACTIONS)
    )
    for name, inject in INJECTORS.items():
        hosts = rng.choice(np.flatnonzero(eligible), size=N_PER_TYPE, replace=False)
        stamps = store.read_stamps(
            band, objs["stamp_shard"].to_numpy()[hosts], objs["stamp_index"].to_numpy()[hosts]
        ).astype(np.float32)
        masks = store.read_masks(
            band, objs["stamp_shard"].to_numpy()[hosts], objs["stamp_index"].to_numpy()[hosts]
        )
        injected = np.stack([inject(s, rng) for s in stamps])
        geom = {key: v[hosts] for key, v in geom_all.items()}
        v = embed(injected, masks, geom, rng)

        sim, rows = index.search(v.astype(np.float32), k + EXCLUDE_EXTRA)
        own = tid[rows] == tid[hosts][:, None]
        own |= rows == hosts[:, None]
        d_k = np.empty(N_PER_TYPE, dtype=np.float32)
        ratio = np.empty(N_PER_TYPE, dtype=np.float32)
        for i in range(N_PER_TYPE):
            keep = np.flatnonzero(~own[i])[:k]
            d_k[i] = (1.0 - sim[i, keep]).mean()
            ratio[i] = d_k[i] / d_k_cat[rows[i, keep]].mean()

        for score, values in (("anomaly_knn", d_k), ("anomaly_rel", ratio)):
            pct = 1.0 - np.searchsorted(cat[score], values) / len(cat[score])
            tops = " ".join(f"{(pct <= f).mean():>9.0%}" for f in TOP_FRACTIONS)
            print(f"{name:>11} {score[8:]:>12} {np.median(pct):>11.1%} {tops}")


if __name__ == "__main__":
    main()
