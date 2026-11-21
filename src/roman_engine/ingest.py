"""Stream simulated Roman exposures from S3 into a catalogue + cutout store.

roman-ingest --visit 4908 --store store
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from roman_engine.config import ExtractConfig
from roman_engine.extract import detect
from roman_engine.image import load_exposure
from roman_engine.power import keep_awake
from roman_engine.s3 import ImageKey, anon_fs, band_visits, fetch, visit_image_keys
from roman_engine.store import Store
from roman_engine.truth import load_truth, match_truth

MAX_IN_FLIGHT_PER_WORKER = 2


@dataclass(frozen=True, slots=True)
class ExposureResult:
    image: ImageKey
    columns: dict[str, np.ndarray]
    stamps: np.ndarray
    neighbor_masks: np.ndarray
    n_edge: int


def process_exposure(
    image: ImageKey, cfg: ExtractConfig, raw_dir: Path, keep_raw: bool
) -> ExposureResult:
    fs = anon_fs()
    image_path = fetch(fs, image.key, raw_dir)
    truth_path = fetch(fs, image.truth_key, raw_dir)
    exp = load_exposure(image_path)
    if exp.band != image.band:
        raise ValueError(f"{image.key}: FILTER header {exp.band!r} != key band {image.band!r}")

    det = detect(exp, cfg)
    truth = load_truth(truth_path)
    t_idx, t_sep = match_truth(det.columns["x"], det.columns["y"], truth, cfg.match_radius_px)
    matched = t_idx >= 0
    n = len(t_idx)
    columns = {
        "visit": np.full(n, image.visit, dtype=np.int32),
        "sca": np.full(n, image.sca, dtype=np.int16),
        "noise_rms": np.full(n, det.noise_rms, dtype=np.float32),
        **det.columns,
        "truth_object_id": np.where(matched, truth["object_id"][t_idx], -1),
        "truth_type": np.where(matched, truth["obj_type"][t_idx], ""),
        "truth_flux": np.where(matched, truth["realized_flux"][t_idx], np.nan),
        "truth_sep_px": t_sep,
    }
    if not keep_raw:
        image_path.unlink()
        truth_path.unlink()
    return ExposureResult(
        image=image,
        columns=columns,
        stamps=det.stamps,
        neighbor_masks=det.neighbor_masks,
        n_edge=det.n_edge,
    )


def parse_args() -> argparse.Namespace:
    d = ExtractConfig()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--survey", default="RomanWAS", choices=["RomanWAS", "RomanTDS"])
    p.add_argument("--band", default="H158")
    visits = p.add_mutually_exclusive_group(required=True)
    visits.add_argument("--visit", type=int, action="append")
    visits.add_argument("--all-visits", action="store_true", help="every visit of --band")
    p.add_argument("--store", type=Path, default=Path("store"))
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--keep-raw", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--thresh", type=float, default=d.thresh_sigma)
    p.add_argument("--minarea", type=int, default=d.minarea)
    return p.parse_args()


@keep_awake
def main() -> None:
    args = parse_args()
    cfg = ExtractConfig(thresh_sigma=args.thresh, minarea=args.minarea)
    store = Store.create_or_open(args.store, cfg.to_dict())

    fs = anon_fs()
    todo = [
        img
        for visit in (band_visits(fs, args.survey, args.band) if args.all_visits else args.visit)
        for img in visit_image_keys(fs, args.survey, args.band, visit)
        if not store.has_exposure(img.key)
    ]
    n_done = len(store.manifest["exposures"])
    print(f"{len(todo)} exposures to ingest into {args.store} ({n_done} already done)")

    t0 = time.perf_counter()
    # Commit exposures as they finish, with a bounded number in flight. Waiting on them in
    # submission order let one slow download hold back every later result in memory (a TDS
    # ingest reached 12 GB queued behind a single stalled exposure).
    failed: list[tuple[str, BaseException]] = []
    pending: dict[Future[ExposureResult], ImageKey] = {}
    queue = iter(todo)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:

        def submit_next() -> None:
            img = next(queue, None)
            if img is not None:
                pending[pool.submit(process_exposure, img, cfg, args.raw_dir, args.keep_raw)] = img

        for _ in range(MAX_IN_FLIGHT_PER_WORKER * args.workers):
            submit_next()
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                img = pending.pop(fut)
                submit_next()
                exc = fut.exception()
                if exc is not None:
                    # One bad exposure (e.g. a dropped connection) must not discard the rest:
                    # it is not committed, so the next run retries it. The run still exits
                    # non-zero.
                    failed.append((img.key, exc))
                    print(f"  FAILED {img.key}: {type(exc).__name__}: {exc}", file=sys.stderr)
                    continue
                r = fut.result()
                store.append(r.image.key, r.image.band, r.columns, r.stamps, r.neighbor_masks)
                n_matched = int((r.columns["truth_object_id"] >= 0).sum())
                print(
                    f"  visit {r.image.visit} sca {r.image.sca:2d}: {len(r.stamps):5d} objects "
                    f"({n_matched / max(len(r.stamps), 1):.0%} truth-matched, "
                    f"{r.n_edge} at edge)  [{time.perf_counter() - t0:.0f} s]"
                )
    print(f"store: {store.manifest['n_objects']} objects, bands {store.manifest['bands']}")
    if failed:
        raise SystemExit(f"{len(failed)} exposures failed; rerun to retry them")


if __name__ == "__main__":
    main()
