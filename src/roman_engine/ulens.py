"""Fit and describe every event of a microlensing light-curve set.

    roman-microlensing --rmdc data/rmdc2018/microlensing-data-challenge-2018-dataset

Writes ``<out>/microlensing-features.parquet``: one row per event with the single-lens fit and
the classification features (see microlensing.features), the assigned class (microlensing.classify)
and the true class from the answer key, and prints the confusion table.

Also writes ``microlensing-vectors.parquet`` (lcembed.embed, float16) and
``microlensing-neighbours.parquet`` (each event's NEIGHBOURS nearest events), and prints how often
an event's neighbours share its true class.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from roman_engine.binarylens import REFINE_BIN_DAYS, fit_binary, window
from roman_engine.lcembed import embed, event_vector, nearest
from roman_engine.microlensing import KINDS, classify, features, fit_pspl, pspl_chi2
from roman_engine.rmdc import load_event, load_truth

NEIGHBOURS = 10
Q_PLANET = 0.01
"""With --binary, an anomalous event whose binary-lens fit is good is a planet when the fit has
q < Q_PLANET (about 10 Jupiter masses around a solar-mass host)."""
GOOD_RCHI2 = 2.0
"""A binary-lens fit is good, and its q trusted, below this chi2 per binned point. Worse fits
are mostly caustic-crossing stellar binaries whose search ended in a local minimum, often at a
planetary q; those events keep the single-lens classification."""
T0_OFFSET = 8234.0
"""The answer key's t0 is BJD - 2,458,234; light-curve times here are BJD - 2,450,000."""


def describe(root: Path, number: int) -> tuple[dict[str, float], np.ndarray]:
    bands = load_event(root, number)
    fit = fit_pspl(bands)
    return features(bands, fit), event_vector(bands, fit)


def describe_binary(root: Path, number: int) -> dict[str, float]:
    """Binary-lens fit of one event, and the single-lens chi2 on the same binned window."""
    bands = load_event(root, number)
    fit = fit_pspl(bands)
    f = features(bands, fit)
    b = fit_binary(bands, fit, f["anomaly_tau"])
    fine = window(bands, fit, REFINE_BIN_DAYS)
    n = sum(len(lc.t) for lc in fine.values())
    theta = np.array([fit.t0, np.log10(fit.u0), np.log10(fit.te)])
    return {
        "bin_s": b.s,
        "bin_q": b.q,
        "bin_u0": b.u0,
        "bin_alpha": b.alpha,
        "bin_rho": b.rho,
        "bin_te": b.te,
        "bin_t0": b.t0,
        "bin_chi2": b.chi2,
        "bin_rchi2": b.chi2 / n,
        "bin_pspl_chi2": pspl_chi2(theta, fine),
    }


def binary_kind(single_kind: str, q: float, rchi2: float) -> str:
    """Planet or binary from a good binary-lens fit; otherwise the single-lens kind."""
    if rchi2 >= GOOD_RCHI2:
        return single_kind
    return "planet" if q < Q_PLANET else "binary"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rmdc", type=Path, required=True, help="2018 data challenge directory")
    p.add_argument("--out", type=Path, default=Path("store-rmdc"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--binary",
        action="store_true",
        help="fit binary lenses to anomalous events and classify planets by q (hours)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    truth = load_truth(args.rmdc)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        done = list(pool.map(describe, [args.rmdc] * len(truth), [t.number for t in truth]))
    rows = [r for r, _ in done]
    cols: dict[str, list[object]] = {"event": [t.number for t in truth]}
    for k in rows[0]:
        cols[k] = [r[k] for r in rows]
    cols["kind"] = [classify(r) for r in rows]
    if args.binary:
        anomalous = [i for i, k in enumerate(cols["kind"]) if k in ("planet", "binary")]
        print(f"binary-lens fits for {len(anomalous)} anomalous events")
        with ProcessPoolExecutor(args.workers) as pool:
            numbers = [truth[i].number for i in anomalous]
            fits = list(pool.map(describe_binary, [args.rmdc] * len(numbers), numbers))
        for name in fits[0]:
            values = [np.nan] * len(rows)
            for i, f in zip(anomalous, fits, strict=True):
                values[i] = f[name]
            cols[name] = values
        for i, f in zip(anomalous, fits, strict=True):
            cols["kind"][i] = binary_kind(str(cols["kind"][i]), f["bin_q"], f["bin_rchi2"])
    cols["true_kind"] = [t.kind for t in truth]
    cols["true_t0"] = [t.t0 + T0_OFFSET for t in truth]
    cols["true_u0"] = [abs(t.u0) for t in truth]
    cols["true_te"] = [t.te for t in truth]
    cols["true_q"] = [t.q for t in truth]
    cols["true_s"] = [t.s for t in truth]
    args.out.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), args.out / "microlensing-features.parquet")
    print(f"{len(rows)} events fitted  [{time.perf_counter() - t0:.0f} s]")
    report(np.array(cols["kind"]), np.array(cols["true_kind"]))

    events = pa.array(cols["event"], pa.int32())
    band_features = tuple(k for k in rows[0] if k.startswith(("chromatic_", "fs_")))
    vectors = embed(np.stack([v for _, v in done]), rows, band_features)
    vec = pa.FixedSizeListArray.from_arrays(
        pa.array(vectors.ravel().astype(np.float16)), vectors.shape[1]
    )
    pq.write_table(
        pa.table({"event": events, "vector": vec}), args.out / "microlensing-vectors.parquet"
    )
    nn = nearest(vectors, NEIGHBOURS)
    ids = np.array(cols["event"])[nn]
    pq.write_table(
        pa.table(
            {
                "event": events,
                "neighbours": pa.FixedSizeListArray.from_arrays(
                    pa.array(ids.ravel().astype(np.int32)), NEIGHBOURS
                ),
            }
        ),
        args.out / "microlensing-neighbours.parquet",
    )
    similarity_report(nn, np.array(cols["true_kind"]))


TRUE_KINDS = ("single", "ffp", "planet", "binary", "cv")


def report(kind: np.ndarray, true: np.ndarray) -> None:
    """Confusion table (rows: assigned kind, columns: true kind) with precision and recall."""
    print(f"{'assigned':>10} " + " ".join(f"{t:>7}" for t in TRUE_KINDS))
    for k in KINDS:
        print(
            f"{k:>10} "
            + " ".join(f"{int(((kind == k) & (true == t)).sum()):7d}" for t in TRUE_KINDS)
        )
    for k in ("planet", "ffp"):
        tp = int(((kind == k) & (true == k)).sum())
        precision, recall = tp / max(int((kind == k).sum()), 1), tp / int((true == k).sum())
        print(f"{k}: precision {precision:.0%}, recall {recall:.0%}")


def similarity_report(nn: np.ndarray, true: np.ndarray, k: int = 5) -> None:
    """Share of each event's k nearest neighbours with its own true class, against the share
    expected by chance (the class's frequency among the other events)."""
    same = true[nn[:, :k]] == true[:, None]
    for t in TRUE_KINDS:
        sel = true == t
        chance = (sel.sum() - 1) / (len(true) - 1)
        print(
            f"{t:>7}: {same[sel].mean():.0%} of {k} nearest share the class (chance {chance:.0%})"
        )


if __name__ == "__main__":
    main()
