"""Fit and describe every event of a microlensing light-curve set.

    roman-microlensing --rmdc data/rmdc2018/microlensing-data-challenge-2018-dataset

Writes ``<out>/microlensing-features.parquet``: one row per event with the single-lens fit and
the classification features (see microlensing.features), the assigned class (microlensing.classify)
and the true class from the answer key, and prints the confusion table.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from roman_engine.microlensing import KINDS, classify, features, fit_pspl
from roman_engine.rmdc import load_event, load_truth

T0_OFFSET = 8234.0
"""The answer key's t0 is BJD - 2,458,234; light-curve times here are BJD - 2,450,000."""


def describe(root: Path, number: int) -> dict[str, float]:
    bands = load_event(root, number)
    return features(bands, fit_pspl(bands))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rmdc", type=Path, required=True, help="2018 data challenge directory")
    p.add_argument("--out", type=Path, default=Path("store-rmdc"))
    p.add_argument("--workers", type=int, default=4)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    truth = load_truth(args.rmdc)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(describe, [args.rmdc] * len(truth), [t.number for t in truth]))
    cols: dict[str, list[object]] = {"event": [t.number for t in truth]}
    for k in rows[0]:
        cols[k] = [r[k] for r in rows]
    cols["kind"] = [classify(r) for r in rows]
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


if __name__ == "__main__":
    main()
