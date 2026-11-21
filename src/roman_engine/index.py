"""Exact k-NN over embeddings; precomputed neighbour lists and anomaly scores as static files.

    roman-index --store store --model pca64-H158

    store/neighbors/<model>/
      shard-<n>.bin    fixed records, row r of the embedding table (sorted by det_id):
                       k x int32 neighbour det_id, then k x float16 cosine distance, ascending
      scores.parquet   det_id,
                       anomaly_knn  mean cosine distance d_k to the k_anomaly nearest neighbours
                                    that are other objects (repeat detections of the same sky
                                    position are skipped)
                       anomaly_rel  d_k / mean d_k of those neighbours (local-density ratio, as in
                                    LOF): ~1 inside any cluster however sparse, >1 for outliers
                       anomaly_peer robust z of log anomaly_rel among objects of similar S/N and
                                    size (peers.py), so big bright galaxies don't dominate
                       group        det_id labelling this sky position's group of detections

The stored neighbour lists keep repeat detections: they are useful in their own right, and
find_similar drops them at query time.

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
from roman_engine.groups import REPEAT_RADIUS_ARCSEC, position_groups
from roman_engine.peers import PeerModel, fit, peer_inputs
from roman_engine.power import keep_awake
from roman_engine.store import SHARD_RECORDS, Store

QUERY_CHUNK = 16_384


def neighbor_dtype(k: int) -> np.dtype:
    return np.dtype([("ids", "<i4", (k,)), ("dist", "<f2", (k,))])


def knn(vectors: np.ndarray, depth: int) -> tuple[np.ndarray, np.ndarray]:
    """(n, depth) neighbour rows and cosine distances, nearest first, self included."""
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    rows = np.empty((len(vectors), depth), dtype=np.int64)
    dist = np.empty((len(vectors), depth), dtype=np.float32)
    for start in range(0, len(vectors), QUERY_CHUNK):
        sim, r = index.search(vectors[start : start + QUERY_CHUNK], depth)
        rows[start : start + len(r)] = r
        dist[start : start + len(r)] = 1.0 - sim
    return rows, dist


def first_where(
    rows: np.ndarray, dist: np.ndarray, keep: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Per row, the first ``k`` columns where ``keep`` is true. Raises if a row has fewer."""
    if (keep.sum(axis=1) < k).any():
        raise ValueError(f"search depth {rows.shape[1]} leaves some rows with < {k} neighbours")
    take = keep & (np.cumsum(keep, axis=1) <= k)
    return rows[take].reshape(len(rows), k), dist[take].reshape(len(rows), k)


def excluding_self(rows: np.ndarray, dist: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    own = rows == np.arange(len(rows))[:, None]
    # If an exact duplicate outranked the self match out of the window, drop the last column.
    own[~own[:, : k + 1].any(axis=1), k] = True
    return first_where(rows[:, : k + 1], dist[:, : k + 1], ~own[:, : k + 1], k)


def anomaly_scores(
    rows: np.ndarray, dist: np.ndarray, group: np.ndarray, k: int
) -> dict[str, np.ndarray]:
    """Raw k-NN distance to the nearest *other objects*, and the same divided by those
    neighbours' own scores.

    Other detections of the same sky position (``group``, from position_groups) are skipped:
    a galaxy seen in 30 exposures would otherwise be its own nearest neighbour and look
    ordinary purely because it was revisited often.

    The raw score ranks low-S/N stamps highest: after normalization their vectors are mostly
    noise, so they are far from everything. The ratio compares each object with its own
    neighbourhood instead, so a sparse-but-populated region scores ~1.
    """
    nb, d = first_where(rows, dist, group[rows] != group[:, None], k)
    d_k = d.mean(axis=1)
    return {"anomaly_knn": d_k, "anomaly_rel": d_k / d_k[nb].mean(axis=1)}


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


def fit_peers(store: Store, model: str, rel: np.ndarray) -> tuple[PeerModel, np.ndarray]:
    """Peer model fitted on ``rel`` (anomaly_rel in det_id order) and the catalogue's peer
    scores."""
    det_id, snr, size = peer_inputs(store, store.manifest["models"][model]["band"])
    if len(det_id) != len(rel):
        raise ValueError("anomaly scores do not cover the catalogue one-to-one")
    peer = fit(rel, snr, size)
    return peer, peer.score(rel, snr, size)


def write_peer_scores(store: Store, model: str) -> None:
    """Add (or replace) ``anomaly_peer`` in an existing scores.parquet."""
    scores = read_scores(store, model)
    _, z = fit_peers(store, model, scores["anomaly_rel"].to_numpy())
    if "anomaly_peer" in scores.column_names:
        scores = scores.drop_columns(["anomaly_peer"])
    scores = scores.add_column(3, "anomaly_peer", [z])
    pq.write_table(scores, neighbors_dir(store, model) / "scores.parquet")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=Path("store"))
    p.add_argument("--model", required=True)
    p.add_argument("--k", type=int, default=32, help="neighbours stored per object")
    p.add_argument("--k-anomaly", type=int, default=10)
    p.add_argument(
        "--peers-only",
        action="store_true",
        help="only (re)compute anomaly_peer from the existing scores",
    )
    return p.parse_args()


@keep_awake
def main() -> None:
    args = parse_args()
    if args.k_anomaly > args.k:
        raise ValueError("--k-anomaly must be <= --k")
    store = Store.open(args.store)
    if args.peers_only:
        write_peer_scores(store, args.model)
        print(f"{args.model}: anomaly_peer written")
        return
    det_id, vectors = read_embeddings(store, args.model)
    if det_id.max() >= np.iinfo(np.int32).max:
        raise ValueError("det_id exceeds int32 neighbour record width")

    pos = store.band_objects(store.manifest["models"][args.model]["band"], ["ra", "dec"])
    if not np.array_equal(pos["det_id"].to_numpy(), det_id):
        raise ValueError("embedding rows do not cover the catalogue one-to-one")
    group = position_groups(pos["ra"].to_numpy(), pos["dec"].to_numpy(), REPEAT_RADIUS_ARCSEC)
    largest = int(np.bincount(group).max())
    rows, dist = knn(vectors, max(args.k + 1, largest + args.k_anomaly))

    nb, nb_dist = excluding_self(rows, dist, args.k)
    out = neighbors_dir(store, args.model)
    out.mkdir(parents=True, exist_ok=True)
    write_neighbors(out, det_id[nb], nb_dist)
    scores = anomaly_scores(rows, dist, group, args.k_anomaly)
    _, scores["anomaly_peer"] = fit_peers(store, args.model, scores["anomaly_rel"])
    table = pa.table({"det_id": det_id, **scores, "group": det_id[group]})
    pq.write_table(table, out / "scores.parquet")

    meta = store.manifest["models"][args.model] | {
        "neighbors_k": args.k,
        "anomaly_k": args.k_anomaly,
        "anomaly_excludes_repeats_arcsec": REPEAT_RADIUS_ARCSEC,
        "neighbor_record_bytes": neighbor_dtype(args.k).itemsize,
    }
    store.set_model(args.model, meta)
    print(f"{len(det_id)} objects: top-{args.k} neighbours and anomaly scores -> {out}")


if __name__ == "__main__":
    main()
