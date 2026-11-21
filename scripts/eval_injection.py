"""Anomaly recall by injection: plant synthetic oddities into real galaxy stamps and see where
the model's anomaly scores rank them against the catalogue.

Each injected stamp is embedded exactly like a catalogue object (same preprocessing, same PCA,
host's own mask and geometry; for multi-scale models the injection is binned into the centre of
each wider view too), searched against the catalogue with the host and its repeat
observations excluded, and scored with the same k-NN formulas as ``roman-index``. Detection is
bypassed: this measures embedding + scoring only.

types: control (unchanged host), cosmic_ray, trail, arc

Then S/N invariance: bright galaxies degraded by a factor f (signal / f, noise topped back up
to unit variance) and re-embedded. Does the original stay close, and do neighbours shift fainter?
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import faiss
import numpy as np

from roman_engine.embed import embedder, geometry, model_scales, read_embeddings
from roman_engine.index import first_where, fit_peers, read_scores
from roman_engine.splits import holdout_mask
from roman_engine.store import Store
from roman_engine.widestamps import bin_sum

N_PER_TYPE = 300
HOST_MIN_SNR = 20.0
TOP_FRACTIONS = (0.01, 0.001)
DEGRADE_HOST_SNR = 100.0
DEGRADE_FACTORS = (2.0, 5.0)

Injector = Callable[[np.ndarray, np.random.Generator], np.ndarray]


def _grid(size: int) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    c = size // 2
    return xx - c, yy - c


def read_views(
    store: Store, band: str, scales: tuple[int, ...], shard: np.ndarray, index: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(n, channels, size, size) float32 stamps and bool masks, one channel per scale."""
    stamps = np.stack([store.read_stamps(band, shard, index, sc) for sc in scales], axis=1)
    masks = np.stack([store.read_masks(band, shard, index, sc) for sc in scales], axis=1)
    return stamps.astype(np.float32), masks


def inject_views(
    views: np.ndarray, scales: tuple[int, ...], inject: Injector, rng: np.random.Generator
) -> np.ndarray:
    """Inject into the stamp (channel 0) and add the same change, binned, to the centre of
    each wider view: the stamp covers the central size/scale bins of a scale-x view."""
    out = views.copy()
    out[:, 0] = np.stack([inject(s, rng) for s in views[:, 0]])
    delta = out[:, 0] - views[:, 0]
    size = views.shape[-1]
    for c, sc in enumerate(scales[1:], start=1):
        inner = size // sc
        lo = (size - inner) // 2
        out[:, c, lo : lo + inner, lo : lo + inner] += bin_sum(delta, sc) / sc
    return out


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
    scales = model_scales(store, args.model)

    objs = store.band_objects(
        store.manifest["models"][args.model]["band"],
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
        ],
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
    scores = read_scores(store, args.model)
    if not np.array_equal(scores["det_id"].to_numpy(), det_id):
        raise ValueError("scores rows do not cover the catalogue one-to-one")
    # Score injections exactly as the pipeline scores the catalogue: skip the host's own
    # position group (its repeat detections), average the next k.
    group = scores["group"].to_numpy()
    depth = int(np.unique(group, return_counts=True)[1].max()) + k
    d_k_cat = scores["anomaly_knn"].to_numpy()
    cat = {s: np.sort(scores[s].to_numpy()) for s in ("anomaly_knn", "anomaly_rel")}
    # Peer score: injections keep their host's S/N and size bin.
    peer, peer_cat = fit_peers(store, args.model, scores["anomaly_rel"].to_numpy())
    cat["anomaly_peer"] = np.sort(peer_cat)
    snr_all = objs["snr_auto"].to_numpy()
    size_all = np.sqrt(objs["a"].to_numpy() * objs["b"].to_numpy())

    rng = np.random.default_rng(args.seed)
    print(f"{args.model}: {N_PER_TYPE} injections per type into S/N>={HOST_MIN_SNR:g} galaxies")
    print(
        f"{'type':>11} {'score':>12} {'median pct':>11} "
        + " ".join(f"{f'top {f:.1%}':>9}" for f in TOP_FRACTIONS)
    )
    for name, inject in INJECTORS.items():
        hosts = rng.choice(np.flatnonzero(eligible), size=N_PER_TYPE, replace=False)
        stamps, masks = read_views(
            store,
            band,
            scales,
            objs["stamp_shard"].to_numpy()[hosts],
            objs["stamp_index"].to_numpy()[hosts],
        )
        injected = inject_views(stamps, scales, inject, rng)
        geom = {key: v[hosts] for key, v in geom_all.items()}
        v = embed(injected, masks, geom, rng)

        sim, rows = index.search(v.astype(np.float32), depth)
        nb, dist = first_where(rows, 1.0 - sim, group[rows] != group[hosts][:, None], k)
        d_k = dist.mean(axis=1)
        ratio = d_k / d_k_cat[nb].mean(axis=1)

        peer_z = peer.score(ratio, snr_all[hosts], size_all[hosts])
        for score, values in (
            ("anomaly_knn", d_k),
            ("anomaly_rel", ratio),
            ("anomaly_peer", peer_z),
        ):
            pct = 1.0 - np.searchsorted(cat[score], values) / len(cat[score])
            tops = " ".join(f"{(pct <= f).mean():>9.0%}" for f in TOP_FRACTIONS)
            print(f"{name:>11} {score[8:]:>12} {np.median(pct):>11.1%} {tops}")

    print(f"\n== S/N invariance: S/N>={DEGRADE_HOST_SNR:g} galaxies degraded by f, re-embedded")
    snr = objs["snr_auto"].to_numpy()
    log_snr = np.log10(np.clip(snr, 1.0, None))
    pool = np.flatnonzero(eligible & (snr >= DEGRADE_HOST_SNR))
    hosts = rng.choice(pool, size=min(N_PER_TYPE, len(pool)), replace=False)
    loc = objs["stamp_shard"].to_numpy()[hosts], objs["stamp_index"].to_numpy()[hosts]
    stamps, masks = read_views(store, band, scales, *loc)
    geom = {key: v[hosts] for key, v in geom_all.items()}
    base = embed(stamps, masks, geom, np.random.default_rng(args.seed))
    print(f"{'f':>4} {'n':>5} {'cos(orig)':>10} {'self in 10-NN':>14} {'1st-NN dlogS/N':>15}")
    for f in DEGRADE_FACTORS:
        noise = rng.standard_normal(stamps.shape).astype(np.float32)
        degraded = stamps / f + np.sqrt(1.0 - 1.0 / f**2) * noise
        v = embed(degraded, masks, geom, np.random.default_rng(args.seed))
        _, rows = index.search(v.astype(np.float32), 10)
        found = ((rows == hosts[:, None]) | (tid[rows] == tid[hosts][:, None])).any(axis=1)
        shift = np.median(log_snr[rows[:, 0]] - log_snr[hosts])
        cos = np.median((v * base).sum(axis=1))
        print(f"{f:>4g} {len(hosts):>5} {cos:>10.3f} {found.mean():>14.0%} {shift:>+15.2f}")
    print(
        f"(an object degraded by f has true dlogS/N {-np.log10(DEGRADE_FACTORS[-1]):+.2f} "
        f"at f={DEGRADE_FACTORS[-1]:g}; 0 means neighbours ignore depth)"
    )


if __name__ == "__main__":
    main()
