"""Score a built store against simulation truth.

1. catalogue: truth-match rate, flags, truncation
2. similarity: do k nearest neighbours share the query's truth type (star / galaxy / transient)?
3. S/N leakage: do neighbours merely share the query's brightness?
4. shape: do galaxy neighbours share intrinsic size / ellipticity / redshift, beyond what an
   S/N-matched random galaxy would?
5. repeats: is another observation of the same truth object among the k nearest neighbours?
6. anomalies: what are the top-ranked anomalies, relative to the catalogue base rates?

Ends with a one-line summary for comparing models.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from roman_engine.embed import read_embeddings
from roman_engine.index import read_neighbors, read_scores
from roman_engine.s3 import anon_fs
from roman_engine.sky import unit_vectors
from roman_engine.splits import holdout_mask
from roman_engine.store import Store
from roman_engine.truth import galaxy_morphology

K_EVAL = 10
OVERLAP_ARCSEC = 14.0
"""Two stamps whose centres are closer than this share sky in the 2x-wide view (128 px x 0.11")."""
TOP_ANOMALIES = (25, 100, 500)
SNR_BINS = 10
MORPH_CACHE = Path("data/truth")


def snr_matched_partners(snr: np.ndarray, eligible: np.ndarray, seed: int = 0) -> np.ndarray:
    """For each eligible object, a random eligible object from the same S/N decile (-1 if not
    eligible). The baseline that separates morphology from brightness."""
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(eligible)
    edges = np.quantile(snr[idx], np.linspace(0.0, 1.0, SNR_BINS + 1))
    which = np.clip(np.searchsorted(edges, snr[idx], side="right") - 1, 0, SNR_BINS - 1)
    partner = np.full(len(snr), -1)
    for b in range(SNR_BINS):
        members = idx[which == b]
        partner[members] = rng.permutation(members)
    return partner


def neighbour_mean_abs_diff(v: np.ndarray, q: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Per query in ``q``: mean |v[query] - v[neighbour]| over neighbours where v is defined
    (NaN if none are). ``pos`` entries of -1 are missing neighbours."""
    nb = pos[q]
    diff = np.where(nb >= 0, np.abs(v[nb] - v[q][:, None]), np.nan)
    valid = ~np.isnan(diff)
    count = valid.sum(axis=1)
    total = np.where(valid, diff, 0.0).sum(axis=1)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def morphology_columns(tid: np.ndarray, is_gal: np.ndarray) -> dict[str, np.ndarray]:
    """log10 disk half-light radius, |disk ellipticity| and redshift per object (NaN where the
    object is not a catalogued galaxy). Galaxy ids encode their healpix file as id // 1e9."""
    out = {k: np.full(len(tid), np.nan) for k in ("log r_disk", "|e_disk|", "redshift")}
    for healpix in np.unique(tid[is_gal] // 10**9):
        m = galaxy_morphology(anon_fs(), int(healpix), MORPH_CACHE)
        gid = m["galaxy_id"].to_numpy()
        order = np.argsort(gid)
        at = np.minimum(np.searchsorted(gid[order], tid), len(gid) - 1)
        hit = is_gal & (gid[order][at] == tid)
        row = order[at[hit]]
        e1, e2 = m["diskEllipticity1"].to_numpy(), m["diskEllipticity2"].to_numpy()
        out["log r_disk"][hit] = np.log10(m["diskHalfLightRadiusArcsec"].to_numpy()[row])
        out["|e_disk|"][hit] = np.hypot(e1[row], e2[row])
        out["redshift"][hit] = m["redshift"].to_numpy()[row]
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=Path("store"))
    p.add_argument("--model", required=True)
    p.add_argument(
        "--holdout", action="store_true", help="score only queries in the held-out sky region"
    )
    p.add_argument(
        "--train-region",
        action="store_true",
        help="score only queries outside the held-out region (for tuning)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    store = Store.open(args.store)
    objs = store.band_objects(
        store.manifest["models"][args.model]["band"],
        [
            "truth_object_id",
            "truth_type",
            "sep_flags",
            "truncated",
            "stamp_clipped",
            "snr_auto",
            "neighbor_mask_frac",
            "dec",
            "ra",
            "bright_source",
            "near_bright",
        ],
    )
    det_id = objs["det_id"].to_numpy()
    ttype = np.asarray(objs["truth_type"].to_pylist())
    tid = objs["truth_object_id"].to_numpy()
    flagged = objs["sep_flags"].to_numpy() != 0
    truncated = objs["truncated"].to_numpy()
    matched = tid >= 0
    snr = objs["snr_auto"].to_numpy()
    mask_frac = objs["neighbor_mask_frac"].to_numpy()
    halo = objs["bright_source"].to_numpy() | objs["near_bright"].to_numpy()
    held = holdout_mask(objs["dec"].to_numpy())
    query = held if args.holdout else ~held if args.train_region else np.ones(len(tid), bool)

    print(f"== catalogue ({len(det_id)} objects)")
    print(
        f"truth-matched {matched.mean():.1%}   sep-flagged {flagged.mean():.1%}   "
        f"truncated (>64 px) {truncated.mean():.2%}   bright/halo {halo.mean():.1%}   "
        f"clipped {objs['stamp_clipped'].to_numpy().sum()}"
    )
    types, counts = np.unique(ttype[matched], return_counts=True)
    print("truth types: " + ", ".join(f"{t} {c}" for t, c in zip(types, counts, strict=True)))
    print(
        "S/N (auto) percentiles 5/50/95: "
        + " / ".join(f"{v:.0f}" for v in np.percentile(snr, [5, 50, 95]))
    )

    emb_ids, _ = read_embeddings(store, args.model)
    if not np.array_equal(emb_ids, det_id):
        raise ValueError("embedding rows do not cover the catalogue one-to-one")
    nbr_all = read_neighbors(store, args.model, np.arange(len(det_id)))["ids"]
    pos_all = np.searchsorted(det_id, nbr_all)
    pos = pos_all[:, :K_EVAL]
    # Neighbours that are other objects: skip repeat detections of the query's own position,
    # which would otherwise count as perfect shape matches. -1 where fewer than K_EVAL remain.
    group = read_scores(store, args.model)["group"].to_numpy()
    group = np.searchsorted(det_id, group)
    other = group[pos_all] != group[:, None]
    take = other & (np.cumsum(other, axis=1) <= K_EVAL)
    pos_other = np.full((len(det_id), K_EVAL), -1)
    r, c = np.nonzero(take)
    pos_other[r, np.cumsum(take, axis=1)[r, c] - 1] = pos_all[r, c]

    region = "held-out" if args.holdout else "training" if args.train_region else "all"
    print(f"\nqueries: {query.sum()} ({region})")
    print(f"\n== similarity: fraction of {K_EVAL}-NN sharing the query's truth type")
    print(f"{'type':>10} {'n':>6} {'base rate':>10} {'kNN agree':>10} {'lift':>6}")
    nbr_type = ttype[pos]
    for t in types:
        q = matched & (ttype == t) & query
        base = (ttype[matched & query] == t).mean()
        agree = (nbr_type[q] == t).mean()
        print(f"{t:>10} {q.sum():>6} {base:>10.1%} {agree:>10.1%} {agree / base:>6.1f}x")
    hi = matched & (snr >= 20) & query
    print("restricted to S/N >= 20 queries:")
    for t in types:
        q = hi & (ttype == t)
        if q.any():
            print(f"{t:>10} {q.sum():>6} {'':>10} {(nbr_type[q] == t).mean():>10.1%}")
    summary: dict[str, float] = {
        "star_agree": float((nbr_type[matched & (ttype == "star") & query] == "star").mean())
    }

    print("\n== S/N leakage: does similarity just track brightness? (lower is better)")
    log_snr_all = np.log10(np.clip(snr, 1.0, None))
    log_snr = log_snr_all[query]
    nn1 = log_snr_all[pos[query, 0]]
    rand = log_snr_all[np.random.default_rng(0).permutation(len(snr))[: query.sum()]]
    summary["snr_corr"] = float(np.corrcoef(log_snr, nn1)[0, 1])
    d_nn, d_rand = np.median(np.abs(log_snr - nn1)), np.median(np.abs(log_snr - rand))
    print(
        f"corr(log S/N, 1st NN log S/N) {summary['snr_corr']:.2f}   "
        f"median |dlog S/N|: 1st NN {d_nn:.2f}, random {d_rand:.2f}"
    )

    print(
        f"\n== shape: galaxy {K_EVAL}-NN (other objects; repeats skipped) vs S/N-matched random "
        "galaxy (ratio < 1 is better)"
    )
    morph = morphology_columns(tid, matched & (ttype == "galaxy"))
    has_m = ~np.isnan(morph["log r_disk"])
    partner = snr_matched_partners(snr, has_m)
    print(f"{'quantity':>12} {'S/N':>6} {'n':>6} {'kNN':>7} {'random':>7} {'ratio':>6}")
    for label, v in morph.items():
        for lo in (0.0, 30.0):
            q = has_m & (snr >= lo) & query
            knn = float(np.nanmedian(neighbour_mean_abs_diff(v, q, pos_other)))
            rnd = float(np.median(np.abs(v[q] - v[partner[q]])))
            snr_label = f">={lo:g}"
            print(
                f"{label:>12} {snr_label:>6} {q.sum():>6} {knn:>7.3f} {rnd:>7.3f} {knn / rnd:>6.2f}"
            )
            summary[f"{label.strip('|').split()[-1]}_ratio_snr{lo:g}"] = knn / rnd

    print(f'\n== field leakage: other-object neighbours within {OVERLAP_ARCSEC:g}" of the query')
    xyz = unit_vectors(objs["ra"].to_numpy(), objs["dec"].to_numpy())
    q = query & (pos_other >= 0).all(axis=1)
    cos = np.einsum("qkd,qd->qk", xyz[pos_other[q]], xyz[q])
    near = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))) * 3600.0 < OVERLAP_ARCSEC
    rand = np.random.default_rng(1).choice(len(det_id), size=near.shape)
    cos_r = np.einsum("qkd,qd->qk", xyz[rand], xyz[q])
    near_r = np.degrees(np.arccos(np.clip(cos_r, -1.0, 1.0))) * 3600.0 < OVERLAP_ARCSEC
    summary["field_leak"] = float(near.mean())
    print(f"kNN {near.mean():.2%}   random {near_r.mean():.3%}   (sharing sky in the wide view)")

    print(f"\n== repeats: another detection of the same truth object within {K_EVAL}-NN")
    ids, n_obs = np.unique(tid[matched], return_counts=True)
    repeated = np.isin(tid, ids[n_obs > 1]) & matched
    if repeated.any():
        same = tid[pos] == tid[:, None]
        print(f"{'S/N':>8} {'n':>6} {'recall@1':>9} {f'recall@{K_EVAL}':>10}")
        for lo, hi_snr in ((0, np.inf), (0, 20), (20, 50), (50, np.inf)):
            q = repeated & (snr >= lo) & (snr < hi_snr) & query
            label = f"{lo}-{hi_snr:g}" if np.isfinite(hi_snr) else f">={lo}"
            r1, rk = same[q, 0].mean(), same[q].any(axis=1).mean()
            print(f"{label:>8} {q.sum():>6} {r1:>9.1%} {rk:>10.1%}")
            summary[f"repeat_r10_{label}"] = float(rk)
    else:
        print("none in this store (single visit: no overlapping exposures)")

    print("\n== anomalies vs catalogue base rates")
    scores = read_scores(store, args.model)
    srow_all = np.searchsorted(det_id, scores["det_id"].to_numpy())
    print(
        f"{'':>22} {'unmatched':>10} {'sep-flag':>9} {'truncated':>10} {'star':>6} "
        f"{'masked':>7} {'halo':>6} {'S/N med':>8}"
    )

    def row(label: str, sel: np.ndarray) -> None:
        print(
            f"{label:>22} {(~matched[sel]).mean():>10.1%} {flagged[sel].mean():>9.1%} "
            f"{truncated[sel].mean():>10.1%} {(ttype[sel] == 'star').mean():>6.1%} "
            f"{mask_frac[sel].mean():>7.1%} {halo[sel].mean():>6.1%} {np.median(snr[sel]):>8.0f}"
        )

    row("all", np.flatnonzero(query))
    for score in ("anomaly_knn", "anomaly_rel", "anomaly_peer"):
        for min_snr, drop_halo in ((0.0, False), (20.0, False), (20.0, True)):
            s = scores[score].to_numpy()
            eligible = (snr[srow_all] >= min_snr) & query[srow_all]
            if drop_halo:
                eligible &= ~halo[srow_all]
            order = np.argsort(-np.where(eligible, s, -np.inf))[: eligible.sum()]
            srow = srow_all[order]
            tag = f"{score[8:]} S/N>={min_snr:g}{' -halo' if drop_halo else ''}"
            for n in TOP_ANOMALIES:
                row(f"{tag} top {n}", srow[:n])
            if drop_halo:
                summary[f"{score[8:]}_clean_top100_unmatched"] = float(
                    (~matched[srow[:100]]).mean()
                )

    print("\n== summary")
    print("  ".join(f"{k}={v:.3f}" for k, v in summary.items()))


if __name__ == "__main__":
    main()
