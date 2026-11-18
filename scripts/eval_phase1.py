"""Score a built store against simulation truth.

1. catalogue: truth-match rate, flags, truncation
2. similarity: do k nearest neighbours share the query's truth type (star / galaxy / transient)?
3. repeats: is another observation of the same truth object among the k nearest neighbours?
4. anomalies: what are the top-ranked anomalies, relative to the catalogue base rates?
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from roman_engine.embed import read_embeddings
from roman_engine.index import read_neighbors, read_scores
from roman_engine.store import Store

K_EVAL = 10
TOP_ANOMALIES = (25, 100, 500)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=Path("store"))
    p.add_argument("--model", required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    store = Store.open(args.store)
    objs = store.objects(
        [
            "truth_object_id",
            "truth_type",
            "sep_flags",
            "truncated",
            "stamp_clipped",
            "snr_auto",
            "neighbor_mask_frac",
        ]
    )
    det_id = objs["det_id"].to_numpy()
    ttype = np.asarray(objs["truth_type"].to_pylist())
    tid = objs["truth_object_id"].to_numpy()
    flagged = objs["sep_flags"].to_numpy() != 0
    truncated = objs["truncated"].to_numpy()
    matched = tid >= 0
    snr = objs["snr_auto"].to_numpy()
    mask_frac = objs["neighbor_mask_frac"].to_numpy()

    print(f"== catalogue ({len(det_id)} objects)")
    print(
        f"truth-matched {matched.mean():.1%}   sep-flagged {flagged.mean():.1%}   "
        f"truncated (>64 px) {truncated.mean():.2%}   "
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
    nbr = read_neighbors(store, args.model, np.arange(len(det_id)))["ids"][:, :K_EVAL]
    pos = np.searchsorted(det_id, nbr)

    print(f"\n== similarity: fraction of {K_EVAL}-NN sharing the query's truth type")
    print(f"{'type':>10} {'n':>6} {'base rate':>10} {'kNN agree':>10} {'lift':>6}")
    nbr_type = ttype[pos]
    for t in types:
        q = matched & (ttype == t)
        base = (ttype[matched] == t).mean()
        agree = (nbr_type[q] == t).mean()
        print(f"{t:>10} {q.sum():>6} {base:>10.1%} {agree:>10.1%} {agree / base:>6.1f}x")
    hi = matched & (snr >= 20)
    print("restricted to S/N >= 20 queries:")
    for t in types:
        q = hi & (ttype == t)
        if q.any():
            print(f"{t:>10} {q.sum():>6} {'':>10} {(nbr_type[q] == t).mean():>10.1%}")

    print(f"\n== repeats: another detection of the same truth object within {K_EVAL}-NN")
    ids, n_obs = np.unique(tid[matched], return_counts=True)
    repeated = np.isin(tid, ids[n_obs > 1]) & matched
    if repeated.any():
        same = tid[pos] == tid[:, None]
        print(f"{'S/N':>8} {'n':>6} {'recall@1':>9} {f'recall@{K_EVAL}':>10}")
        for lo, hi_snr in ((0, np.inf), (0, 20), (20, 50), (50, np.inf)):
            q = repeated & (snr >= lo) & (snr < hi_snr)
            label = f"{lo}-{hi_snr:g}" if np.isfinite(hi_snr) else f">={lo}"
            r1, rk = same[q, 0].mean(), same[q].any(axis=1).mean()
            print(f"{label:>8} {q.sum():>6} {r1:>9.1%} {rk:>10.1%}")
    else:
        print("none in this store (single visit: no overlapping exposures)")

    print("\n== anomalies vs catalogue base rates")
    scores = read_scores(store, args.model)
    srow_all = np.searchsorted(det_id, scores["det_id"].to_numpy())
    print(
        f"{'':>22} {'unmatched':>10} {'sep-flag':>9} {'truncated':>10} {'star':>6} "
        f"{'masked':>7} {'S/N med':>8}"
    )

    def row(label: str, sel: np.ndarray) -> None:
        print(
            f"{label:>22} {(~matched[sel]).mean():>10.1%} {flagged[sel].mean():>9.1%} "
            f"{truncated[sel].mean():>10.1%} {(ttype[sel] == 'star').mean():>6.1%} "
            f"{mask_frac[sel].mean():>7.1%} {np.median(snr[sel]):>8.0f}"
        )

    row("all", np.arange(len(det_id)))
    for score in ("anomaly_knn", "anomaly_rel"):
        for min_snr in (0.0, 20.0):
            s = scores[score].to_numpy()
            eligible = snr[srow_all] >= min_snr
            order = np.argsort(-np.where(eligible, s, -np.inf))[: eligible.sum()]
            srow = srow_all[order]
            for n in TOP_ANOMALIES:
                row(f"{score[8:]} S/N>={min_snr:g} top {n}", srow[:n])


if __name__ == "__main__":
    main()
