"""Stamp embeddings. Phase 1a model: PCA on orientation-aligned, arcsinh-stretched stamps.

roman-embed --store store --band H158 --dim 64
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from PIL import Image

from roman_engine.store import Store

SOFTENING = 3.0
"""arcsinh knee, in units of the background noise: linear below ~3 sigma, logarithmic above."""
CHUNK = 8192


def aperture(size: int) -> np.ndarray:
    yy, xx = np.mgrid[:size, :size]
    c = size // 2
    return ((xx - c) ** 2 + (yy - c) ** 2 <= c**2).astype(np.float32)


def align(z: np.ndarray, theta: float) -> np.ndarray:
    """Rotate a stamp so the source's major axis lies along +x.

    ``theta`` is sep's position angle (radians, counter-clockwise from +x in array coordinates
    with row 0 at the bottom). PIL treats row 0 as the top, which mirrors the sense of rotation,
    so rotating by +theta in PIL's frame rotates by -theta in ours. The source sits on pixel
    ``size // 2``, whose centre is at ``size // 2 + 0.5`` in PIL's continuous coordinates.
    """
    c = z.shape[0] // 2 + 0.5
    return np.asarray(
        Image.fromarray(z).rotate(np.degrees(theta), Image.Resampling.BILINEAR, center=(c, c))
    )


def preprocess(
    stamps: np.ndarray, neighbor_masks: np.ndarray, theta: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """(n, s, s) stamps in noise units -> (n, s*s) unit vectors, brightness- and
    orientation-normalized.

    Pixels belonging to other detected sources are replaced with unit-variance noise, so a
    neighbour is indistinguishable from empty sky rather than leaving a hole. Pixels outside the
    inscribed circle are zeroed so that rotation never introduces corners."""
    s = stamps.astype(np.float32)
    s = np.where(neighbor_masks, rng.standard_normal(s.shape, dtype=np.float32), s)
    z = np.arcsinh(s / SOFTENING)
    rotated = np.stack([align(zi, float(t)) for zi, t in zip(z, theta, strict=True)])
    flat = (rotated * aperture(z.shape[1])).reshape(len(z), -1)
    norm = np.linalg.norm(flat, axis=1, keepdims=True)
    return flat / np.maximum(norm, 1e-12)


def chunks(store: Store, band: str, theta: np.ndarray) -> Iterator[np.ndarray]:
    """Preprocessed stamps in stamp order. The noise fill is seeded per chunk, so every pass
    over the store sees identical inputs."""
    start = 0
    for stamps, packed in zip(store.stamp_shards(band), store.mask_shards(band), strict=True):
        for i in range(0, len(stamps), CHUNK):
            block = stamps[i : i + CHUNK]
            masks = store.unpack_masks(packed[i : i + CHUNK])
            rng = np.random.default_rng(start)
            yield preprocess(block, masks, theta[start : start + len(block)], rng)
            start += len(block)


def fit_pca(blocks: Iterable[np.ndarray], dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact streaming PCA: accumulates the scatter matrix in float64 over all rows.
    Returns (mean, components (dim, features), explained variance ratio (dim,))."""
    n = 0
    total: np.ndarray | None = None
    scatter: np.ndarray | None = None
    for x in blocks:
        x64 = x.astype(np.float64)
        total = x64.sum(axis=0) if total is None else total + x64.sum(axis=0)
        scatter = x64.T @ x64 if scatter is None else scatter + x64.T @ x64
        n += len(x)
    if total is None or scatter is None:
        raise ValueError("no stamps to fit")
    mean = total / n
    cov = scatter / n - np.outer(mean, mean)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1][:dim]
    ratio = evals[order] / evals.sum()
    return mean.astype(np.float32), evecs[:, order].T.astype(np.float32), ratio


def transform(x: np.ndarray, mean: np.ndarray, components: np.ndarray) -> np.ndarray:
    v = (x - mean) @ components.T
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def embeddings_dir(store: Store, model: str) -> Path:
    return store.root / "embeddings" / model


def write_embeddings(path: Path, det_id: np.ndarray, vectors: np.ndarray) -> None:
    dim = vectors.shape[1]
    flat = pa.array(vectors.astype(np.float16).reshape(-1), type=pa.float16())
    table = pa.table({"det_id": det_id, "vector": pa.FixedSizeListArray.from_arrays(flat, dim)})
    pq.write_table(table, path)


def read_embeddings(store: Store, model: str) -> tuple[np.ndarray, np.ndarray]:
    """(det_id, float32 vectors) sorted by det_id. float16 on disk, float32 for FAISS."""
    table = pq.read_table(embeddings_dir(store, model)).sort_by("det_id")
    vec = table["vector"].combine_chunks()
    dim = vec.type.list_size
    flat = vec.flatten().to_numpy(zero_copy_only=False)
    return table["det_id"].to_numpy(), flat.reshape(-1, dim).astype(np.float32)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=Path("store"))
    p.add_argument("--band", default="H158")
    p.add_argument("--dim", type=int, default=64)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    store = Store.open(args.store)
    model = f"pca{args.dim}-{args.band}"

    objs = store.objects(["band", "theta", "stamp_shard", "stamp_index"])
    objs = objs.filter(pc.equal(objs["band"], args.band))
    loc = objs["stamp_shard"].to_numpy().astype(np.int64) * store.manifest["shard_records"]
    loc += objs["stamp_index"].to_numpy()
    if not np.array_equal(loc, np.arange(len(loc))):
        raise ValueError("objects sorted by det_id are not in stamp order for this band")
    theta = objs["theta"].to_numpy()

    mean, components, ratio = fit_pca(chunks(store, args.band, theta), args.dim)
    print(f"PCA fit on {len(theta)} stamps: {args.dim} components explain {ratio.sum():.1%}")

    vectors = np.concatenate(
        [transform(x, mean, components) for x in chunks(store, args.band, theta)]
    )
    out = embeddings_dir(store, model)
    out.mkdir(parents=True, exist_ok=True)
    write_embeddings(out / "part-00000.parquet", objs["det_id"].to_numpy(), vectors)
    np.savez(out.parent / f"{model}.model.npz", mean=mean, components=components, ratio=ratio)
    store.set_model(
        model,
        {
            "kind": "pca",
            "band": args.band,
            "dim": args.dim,
            "n": len(vectors),
            "softening": SOFTENING,
            "explained_variance": float(ratio.sum()),
        },
    )
    print(f"wrote {len(vectors)} x {args.dim} embeddings -> {out}")


if __name__ == "__main__":
    main()
