"""Detection purity / completeness against truth, over a grid of sep thresholds and min areas.

purity       = fraction of detections with a truth object within the match radius
completeness = fraction of on-chip truth objects recovered, binned by realized flux
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import sep

from roman_engine.config import ExtractConfig
from roman_engine.image import load_exposure
from roman_engine.s3 import anon_fs, fetch, visit_image_keys
from roman_engine.truth import load_truth, match_truth, on_chip

THRESHOLDS = (1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
MIN_AREAS = (5, 10)
FLUX_EDGES = (0.0, 100.0, 300.0, 1_000.0, 3_000.0, np.inf)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--survey", default="RomanWAS")
    p.add_argument("--band", default="H158")
    p.add_argument("--visit", type=int, required=True)
    p.add_argument("--n-sca", type=int, default=3)
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    radius = ExtractConfig().match_radius_px
    fs = anon_fs()
    images = visit_image_keys(fs, args.survey, args.band, args.visit)[: args.n_sca]

    prepared = []
    for img in images:
        exp = load_exposure(fetch(fs, img.key, args.raw_dir))
        truth = load_truth(fetch(fs, img.truth_key, args.raw_dir))
        truth = truth[on_chip(truth, exp.sci.shape)]
        mask = exp.dq != 0
        bkg = sep.Background(exp.sci, mask=mask)
        prepared.append((exp.sci - bkg.back(), float(bkg.globalrms), mask, truth))
    n_truth = sum(len(t) for *_, t in prepared)
    print(f"visit {args.visit}, SCAs {[i.sca for i in images]}: {n_truth} on-chip truth objects")

    bins = list(itertools.pairwise(FLUX_EDGES))
    head = "  ".join(f"{lo:>5.0f}-{hi:<5.0f}" for lo, hi in bins)
    print(
        f"\n{'thresh':>6} {'area':>4} {'n_det':>7} {'purity':>7}   completeness by realized flux\n"
        f"{'':>29}{head}"
    )
    for thresh, minarea in itertools.product(THRESHOLDS, MIN_AREAS):
        n_det = n_match = 0
        found = np.zeros(len(bins))
        total = np.zeros(len(bins))
        for data, rms, mask, truth in prepared:
            o = sep.extract(data, thresh, err=rms, mask=mask, minarea=minarea)
            idx, _ = match_truth(o["x"], o["y"], truth, radius)
            n_det += len(o)
            n_match += int((idx >= 0).sum())
            recovered = np.zeros(len(truth), dtype=bool)
            recovered[idx[idx >= 0]] = True
            which = np.digitize(truth["realized_flux"], FLUX_EDGES[1:-1])
            found += np.bincount(which, weights=recovered, minlength=len(bins))
            total += np.bincount(which, minlength=len(bins))
        comp = "  ".join(f"{f / t:>11.1%}" for f, t in zip(found, total, strict=True))
        print(f"{thresh:>6} {minarea:>4} {n_det:>7} {n_match / n_det:>7.1%}   {comp}")
    print(f"\ntruth objects per flux bin: {total.astype(int).tolist()}")


if __name__ == "__main__":
    main()
