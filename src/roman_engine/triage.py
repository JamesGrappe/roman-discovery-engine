"""Queries over a built store, rendered as contact sheets for visual triage.

roman-triage --model pca64-H158 similar 1234
roman-triage --model pca64-H158 anomalies --top-k 48
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from PIL import Image, ImageDraw

from roman_engine.cutouts import asinh_to_uint8
from roman_engine.embed import read_embeddings
from roman_engine.index import read_neighbors, read_scores
from roman_engine.store import Store

SHEET_COLS = 8
SHEET_SCALE = 3
LABEL_H = 14


def find_similar(
    store: Store, model: str, det_id: int, top_k: int, group_by_truth: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest neighbours of ``det_id`` from the precomputed lists: (det_ids, cosine distances).

    ``group_by_truth`` drops repeat observations of the query's own object. That uses the
    simulation's truth ids; real data will need positional grouping instead.
    """
    ids_sorted, _ = read_embeddings(store, model)
    row = int(np.searchsorted(ids_sorted, det_id))
    if row >= len(ids_sorted) or ids_sorted[row] != det_id:
        raise KeyError(f"det_id {det_id} has no {model} embedding")
    rec = read_neighbors(store, model, np.array([row]))[0]
    ids, dist = rec["ids"].astype(np.int64), rec["dist"].astype(np.float32)
    if group_by_truth:
        truth = _truth_ids(store, np.concatenate([[det_id], ids]))
        keep = (truth[1:] < 0) | (truth[1:] != truth[0])
        ids, dist = ids[keep], dist[keep]
    if top_k > len(ids):
        raise ValueError(f"top_k={top_k} exceeds the {len(ids)} stored neighbours available")
    return ids[:top_k], dist[:top_k]


def find_anomalies(
    store: Store,
    model: str,
    top_k: int,
    score: str = "anomaly_rel",
    min_snr: float = 0.0,
    include_bright: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Highest anomaly scores among objects with ``snr_auto >= min_snr``: (det_ids, scores),
    most anomalous first. Bright sources and detections in their halos are excluded unless
    ``include_bright``: they are mostly diffraction spikes and saturation structure."""
    scores = read_scores(store, model)
    rows = _rows(store, scores["det_id"].to_numpy(), ["snr_auto", "bright_source", "near_bright"])
    keep = pc.greater_equal(rows["snr_auto"], min_snr)
    if not include_bright:
        flagged = pc.or_(rows["bright_source"], rows["near_bright"])
        keep = pc.and_(keep, pc.invert(flagged))
    scores = scores.filter(keep)
    order = pc.sort_indices(scores, sort_keys=[(score, "descending")])[:top_k]
    top = scores.take(order)
    return top["det_id"].to_numpy(), top[score].to_numpy()


def _truth_ids(store: Store, det_ids: np.ndarray) -> np.ndarray:
    objs = _rows(store, det_ids, ["truth_object_id"])
    return objs["truth_object_id"].to_numpy()


def _rows(store: Store, det_ids: np.ndarray, columns: list[str]) -> pa.Table:
    """Object rows for ``det_ids``, in the given order."""
    objs = store.objects(columns)
    pos = np.searchsorted(objs["det_id"].to_numpy(), det_ids)
    return objs.take(pa.array(pos))


def contact_sheet(store: Store, det_ids: np.ndarray, labels: list[str], path: Path) -> None:
    objs = _rows(store, det_ids, ["band", "stamp_shard", "stamp_index"])
    bands = objs["band"].to_pylist()
    if len(set(bands)) != 1:
        raise ValueError("contact sheet mixes bands")
    stamps = store.read_stamps(
        bands[0], objs["stamp_shard"].to_numpy(), objs["stamp_index"].to_numpy()
    )
    s = store.stamp_size * SHEET_SCALE
    rows = -(-len(det_ids) // SHEET_COLS)
    sheet = Image.new("L", (SHEET_COLS * (s + 4), rows * (s + LABEL_H + 4)), 30)
    draw = ImageDraw.Draw(sheet)
    for i, (st, label) in enumerate(zip(stamps, labels, strict=True)):
        r, c = divmod(i, SHEET_COLS)
        x0, y0 = c * (s + 4), r * (s + LABEL_H + 4)
        tile = Image.fromarray(asinh_to_uint8(st.astype(np.float32), noise=1.0))
        sheet.paste(tile.resize((s, s), Image.Resampling.NEAREST), (x0, y0 + LABEL_H))
        draw.text((x0 + 2, y0 + 1), label, fill=235)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=Path("store"))
    p.add_argument("--model", required=True)
    p.add_argument("--out-dir", type=Path, default=Path("out/triage"))
    sub = p.add_subparsers(dest="query", required=True)
    sim = sub.add_parser("similar")
    sim.add_argument("det_id", type=int)
    sim.add_argument("--top-k", type=int, default=23)
    an = sub.add_parser("anomalies")
    an.add_argument("--top-k", type=int, default=48)
    an.add_argument("--score", choices=["anomaly_rel", "anomaly_knn"], default="anomaly_rel")
    an.add_argument("--min-snr", type=float, default=0.0)
    an.add_argument("--include-bright", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    store = Store.open(args.store)
    if args.query == "similar":
        ids, dist = find_similar(store, args.model, args.det_id, args.top_k)
        ids = np.concatenate([[args.det_id], ids])
        labels = [f"Q {args.det_id}"] + [
            f"{i} d={d:.3f}" for i, d in zip(ids[1:], dist, strict=True)
        ]
        path = args.out_dir / f"similar_{args.det_id}.png"
    else:
        ids, score = find_anomalies(
            store, args.model, args.top_k, args.score, args.min_snr, args.include_bright
        )
        labels = [f"{i} s={v:.3f}" for i, v in zip(ids, score, strict=True)]
        path = args.out_dir / f"anomalies_{args.score}_snr{args.min_snr:g}.png"
    for label in labels:
        print(f"  {label}")
    contact_sheet(store, ids, labels, path)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
