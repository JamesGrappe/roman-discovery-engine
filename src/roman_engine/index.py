"""Exact k-NN over embeddings; precomputed neighbour lists and anomaly scores as static files.

    roman-index --store store --model pca64-H158

    store/neighbors/<model>/
      shard-<n>.bin    fixed records, row r of the embedding table (sorted by det_id):
                       k x int32 neighbour det_id, then k x float16 cosine distance, ascending
      scores.parquet   det_id,
                       anomaly_knn  mean cosine distance d_k to the k_anomaly nearest neighbours
                       anomaly_rel  d_k / mean d_k of those neighbours (local-density ratio, as in
                                    LOF): ~1 inside any cluster however sparse, >1 for outliers

Search is exact (IndexFlatIP on unit vectors). Approximate indexes distort exactly the
distance tail that anomaly scores are read from.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import faiss
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from roman_engine.embed import read_embeddings
from roman_engine.store import SHARD_RECORDS, Store

QUERY_CHUNK = 16_384


def neighbor_dtype(k: int) -> np.dtype:
    return np.dtype([("ids", "<i4", (k,)), ("dist", "<f2", (k,))])


def knn_excluding_self(
    det_id: np.ndarray, vectors: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """(n, k) neighbour det_ids and cosine distances, nearest first, each row's own id removed."""
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    ids = np.empty((len(vectors), k), dtype=np.int64)
    dist = np.empty((len(vectors), k), dtype=np.float32)
    for start in range(0, len(vectors), QUERY_CHUNK):
        q = vectors[start : start + QUERY_CHUNK]
        sim, rows = index.search(q, k + 1)
        own = rows == np.arange(start, start + len(q))[:, None]
        # Drop the self match; if an exact duplicate outranked it, drop the last column instead.
        own[~own.any(axis=1), -1] = True
        keep = ~own
        ids[start : start + len(q)] = det_id[rows[keep].reshape(len(q), k)]
        dist[start : start + len(q)] = 1.0 - sim[keep].reshape(len(q), k)
    return ids, dist


def anomaly_scores(
    det_id: np.ndarray, ids: np.ndarray, dist: np.ndarray, k: int
) -> dict[str, np.ndarray]:
    """Raw k-NN distance, and the same divided by the neighbours' own k-NN distances.

    The raw score ranks low-S/N stamps highest: after normalization their vectors are mostly
    noise, so they are far from everything. The ratio compares each object with its own
    neighbourhood instead, so a sparse-but-populated region scores ~1.
    """
    d_k = dist[:, :k].mean(axis=1)
    rows = np.searchsorted(det_id, ids[:, :k])
    return {"anomaly_knn": d_k, "anomaly_rel": d_k / d_k[rows].mean(axis=1)}


def neighbors_dir(store: Store, model: str) -> Path:
    return store.root / "neighbors" / model


def write_neighbors(out: Path, ids: np.ndarray, dist: np.ndarray) -> None:
    k = ids.shape[1]
    records = np.empty(len(ids), dtype=neighbor_dtype(k))
    records["ids"] = ids
    records["dist"] = dist
    for shard, start in enumerate(range(0, len(records), SHARD_RECORDS)):
        records[start : start + SHARD_RECORDS].tofile(out / f"shard-{shard:05d}.bin")


def read_neighbors(store: Store, model: str, rows: np.ndarray) -> np.ndarray:
    k = int(store.manifest["models"][model]["neighbors_k"])
    dt = neighbor_dtype(k)
    out = np.empty(len(rows), dtype=dt)
    shard, j = np.divmod(np.asarray(rows, dtype=np.int64), SHARD_RECORDS)
    for s in np.unique(shard):
        mm = np.memmap(neighbors_dir(store, model) / f"shard-{s:05d}.bin", dtype=dt, mode="r")
        sel = shard == s
        out[sel] = mm[j[sel]]
    return out


def read_scores(store: Store, model: str) -> pa.Table:
    return pq.read_table(neighbors_dir(store, model) / "scores.parquet")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=Path("store"))
    p.add_argument("--model", required=True)
    p.add_argument("--k", type=int, default=32, help="neighbours stored per object")
    p.add_argument("--k-anomaly", type=int, default=10)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.k_anomaly > args.k:
        raise ValueError("--k-anomaly must be <= --k")
    store = Store.open(args.store)
    det_id, vectors = read_embeddings(store, args.model)
    if det_id.max() >= np.iinfo(np.int32).max:
        raise ValueError("det_id exceeds int32 neighbour record width")

    ids, dist = knn_excluding_self(det_id, vectors, args.k)
    out = neighbors_dir(store, args.model)
    out.mkdir(parents=True, exist_ok=True)
    write_neighbors(out, ids, dist)
    scores = anomaly_scores(det_id, ids, dist, args.k_anomaly)
    pq.write_table(pa.table({"det_id": det_id, **scores}), out / "scores.parquet")

    meta = store.manifest["models"][args.model] | {
        "neighbors_k": args.k,
        "anomaly_k": args.k_anomaly,
        "neighbor_record_bytes": neighbor_dtype(args.k).itemsize,
    }
    store.set_model(args.model, meta)
    print(f"{len(det_id)} objects: top-{args.k} neighbours and anomaly scores -> {out}")


if __name__ == "__main__":
    main()
