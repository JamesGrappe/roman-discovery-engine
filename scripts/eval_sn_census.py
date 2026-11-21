"""Supernova recall against the full truth census, not just against detected objects.

    uv run python scripts/eval_sn_census.py [--band H158]

Every transient in the truth tables of the band's exposures is a candidate, whether or not sep
ever detected it separately (a supernova on a bright host often is never deblended). Its peak
S/N is estimated as a point source in the time-domain aperture: aperture fraction x model flux
/ (noise_rms x sqrt(aperture area)). Recall is the fraction matched by an event within
MATCH_ARCSEC, by peak S/N.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from roman_engine.s3 import parse_image_key
from roman_engine.sky import pairs_within
from roman_engine.store import Store
from roman_engine.timedomain import APERTURE_PX
from roman_engine.truth import load_truth, on_chip

MATCH_ARCSEC = 0.5
APERTURE_FRACTION = 0.6
"""Rough fraction of a point source's flux inside the 3-px aperture (H158 PSF)."""
SNR_BINS = (0.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, np.inf)
SHAPE = (4088, 4088)
DETECTABLE_SNR = 5.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=Path("store"))
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--band", default="H158")
    p.add_argument(
        "--events",
        default="events.parquet",
        help="events file in store/timedomain (diff-events-H158.parquet for roman-diffphot)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    store = Store.open(args.store)
    objs = store.band_objects(args.band, ["exposure", "noise_rms"])
    ex = objs["exposure"].combine_chunks().cast("string").to_numpy(False)
    rms = objs["noise_rms"].to_numpy()
    keys = [k for k in store.manifest["exposures"] if parse_image_key(k).band == args.band]

    peak: dict[int, float] = {}
    pos: dict[int, tuple[float, float]] = {}
    for key in keys:
        noise = float(np.median(rms[ex == key]))
        truth = load_truth(args.raw_dir / Path(parse_image_key(key).truth_key).name)
        t = truth[(truth["obj_type"] == "transient") & on_chip(truth, SHAPE)]
        sn = APERTURE_FRACTION * t["flux"] / (noise * np.sqrt(np.pi * APERTURE_PX**2))
        for oid, s, ra, dec in zip(t["object_id"], sn, t["ra"], t["dec"], strict=True):
            if s > peak.get(int(oid), -np.inf):
                peak[int(oid)] = float(s)
                pos[int(oid)] = (float(ra), float(dec))

    ids = np.array(sorted(peak))
    sn = np.array([peak[i] for i in ids])
    ra = np.array([pos[i][0] for i in ids])
    dec = np.array([pos[i][1] for i in ids])
    events = pq.read_table(store.root / "timedomain" / args.events)
    found = np.zeros(len(ids), bool)
    found_conf = np.zeros(len(ids), bool)
    conf = events["confirmed"].to_numpy()
    i, j, _ = pairs_within(ra, dec, events["ra"].to_numpy(), events["dec"].to_numpy(), MATCH_ARCSEC)
    found[i] = True
    found_conf[i[conf[j]]] = True

    print(f"{len(ids)} transients on chip in {len(keys)} {args.band} exposures")
    print(f"{'peak S/N':>10} {'n':>5} {'any event':>10} {'confirmed':>10}")
    for lo, hi in itertools.pairwise(SNR_BINS):
        s = (sn >= lo) & (sn < hi)
        label = f"{lo:g}-{hi:g}" if np.isfinite(hi) else f">={lo:g}"
        print(f"{label:>10} {s.sum():>5} {found[s].mean():>10.0%} {found_conf[s].mean():>10.0%}")
    s = sn >= DETECTABLE_SNR
    label = f">={DETECTABLE_SNR:g} all"
    print(f"{label:>10} {s.sum():>5} {found[s].mean():>10.0%} {found_conf[s].mean():>10.0%}")

    # Why are detectable ones missed? Own detection (any epoch) vs only a host detection nearby.
    det = store.band_objects(args.band, ["ra", "dec"])
    k, _, d = pairs_within(ra[s], dec[s], det["ra"].to_numpy(), det["dec"].to_numpy(), 2.0)
    nearest = np.full(s.sum(), np.inf)
    np.minimum.at(nearest, k, d)
    print(f"\nS/N >= {DETECTABLE_SNR:g}, by distance to the nearest detection (any epoch):")
    print(f"{'nearest':>12} {'n':>5} {'confirmed':>10}")
    fc = found_conf[s]
    for lo, hi in ((0.0, 0.15), (0.15, 0.5), (0.5, 2.0), (2.0, np.inf)):
        m = (nearest >= lo) & (nearest < hi)
        rate = fc[m].mean() if m.any() else np.nan
        print(f"{f'{lo:g}-{hi:g} arcsec':>12} {m.sum():>5} {rate:>10.0%}")


if __name__ == "__main__":
    main()
