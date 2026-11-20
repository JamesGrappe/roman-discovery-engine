"""Stamp embeddings. Phase 1a model: PCA on preprocessed stamps.

roman-embed --store store --band H158 --dim 64 [--align-max-ba 0.8] [--taper]
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from PIL import Image

from roman_engine.extract import KRON_FACTOR, KRON_MIN_RADIUS
from roman_engine.power import keep_awake
from roman_engine.store import Store

SOFTENING = 3.0
"""arcsinh knee, in units of the background noise: linear below ~3 sigma, logarithmic above."""
CHUNK = 8192
TAPER_MIN_PX = 3.0
GEOMETRY_COLUMNS = ["theta", "a", "b", "kron_radius"]


@dataclass(frozen=True, slots=True)
class Preprocess:
    align_max_ba: float = 0.8
    """Rotate to the major axis only when b/a is below this. Position angles of near-round
    sources are noise, and rotating by noise scrambles them. 1.0 rotates everything; 0.8 raised
    repeat recall@10 from 14.8% to 17.7% on visits 4907+4908, other metrics roughly unchanged."""
    taper: bool = False
    """Multiply by a Gaussian window of sigma = the source's Kron radius (px), so the empty sky
    around small sources, which is pure noise, stops dominating the vector."""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def geometry(objs: pa.Table) -> dict[str, np.ndarray]:
    """Per-object quantities preprocessing needs, from catalogue columns."""
    a, b = objs["a"].to_numpy(), objs["b"].to_numpy()
    r_auto = np.maximum(KRON_FACTOR * objs["kron_radius"].to_numpy(), KRON_MIN_RADIUS)
    return {"theta": objs["theta"].to_numpy(), "ba": b / a, "r_px": r_auto * a}


def aperture(size: int) -> np.ndarray:
    yy, xx = np.mgrid[:size, :size]
    c = size // 2
    return ((xx - c) ** 2 + (yy - c) ** 2 <= c**2).astype(np.float32)


def radius2(size: int) -> np.ndarray:
    yy, xx = np.mgrid[:size, :size]
    c = size // 2
    return ((xx - c) ** 2 + (yy - c) ** 2).astype(np.float32)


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
    stamps: np.ndarray,
    neighbor_masks: np.ndarray,
    geom: dict[str, np.ndarray],
    rng: np.random.Generator,
    cfg: Preprocess,
) -> np.ndarray:
    """(n, s, s) stamps in noise units -> (n, s*s) unit vectors.

    Pixels belonging to other detected sources are replaced with unit-variance noise, so a
    neighbour is indistinguishable from empty sky rather than leaving a hole. Pixels outside the
    inscribed circle are zeroed so that rotation never introduces corners."""
    size = stamps.shape[1]
    s = stamps.astype(np.float32)
    s = np.where(neighbor_masks, rng.standard_normal(s.shape, dtype=np.float32), s)
    z = np.arcsinh(s / SOFTENING)
    rotate = geom["ba"] < cfg.align_max_ba
    z = np.stack(
        [
            align(zi, float(t)) if r else zi
            for zi, t, r in zip(z, geom["theta"], rotate, strict=True)
        ]
    )
    z *= aperture(size)
    if cfg.taper:
        sigma = np.clip(geom["r_px"], TAPER_MIN_PX, size / 2).astype(np.float32)
        z *= np.exp(-radius2(size)[None] / (2.0 * sigma[:, None, None] ** 2))
    flat = z.reshape(len(z), -1)
    return flat / np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-12)


def chunk_rng(start: int) -> np.random.Generator:
    """Noise-fill generator for the chunk starting at stamp ``start``: every pass over the store
    sees identical inputs."""
    return np.random.default_rng(start)


def chunks(
    store: Store, band: str, geom: dict[str, np.ndarray], cfg: Preprocess
) -> Iterator[np.ndarray]:
    """Preprocessed stamps, in stamp order."""
    start = 0
    for stamps, packed in zip(store.stamp_shards(band), store.mask_shards(band), strict=True):
        for i in range(0, len(stamps), CHUNK):
            block = stamps[i : i + CHUNK]
            masks = store.unpack_masks(packed[i : i + CHUNK])
            g = {k: v[start : start + len(block)] for k, v in geom.items()}
            yield preprocess(block, masks, g, chunk_rng(start), cfg)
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


def model_path(store: Store, model: str) -> Path:
    return store.root / "embeddings" / f"{model}.model.npz"


def load_pca(store: Store, model: str) -> tuple[np.ndarray, np.ndarray, Preprocess]:
    """(mean, components, preprocessing) for a fitted model, to embed new stamps the same way."""
    m = np.load(model_path(store, model))
    return m["mean"], m["components"], Preprocess(**store.manifest["models"][model]["preprocess"])


Embedder = Callable[
    [np.ndarray, np.ndarray, dict[str, np.ndarray], np.random.Generator], np.ndarray
]
"""(stamps, neighbour masks, geometry, noise-fill rng) -> unit-norm float32 vectors. Stamps and
masks are (n, channels, size, size), one channel per scale in :func:`model_scales` order."""


def model_scales(store: Store, model: str) -> tuple[int, ...]:
    """Stamp scales a model reads (1 = the stamp; 2 = the 2x-wider binned view)."""
    meta = store.manifest["models"][model]
    if meta["kind"] == "projected":
        return model_scales(store, meta["base"])
    return tuple(meta.get("train", {}).get("scales", (1,)))


def embedder(store: Store, model: str) -> Embedder:
    """Embed new stamps exactly as ``model`` embedded the catalogue."""
    kind = store.manifest["models"][model]["kind"]
    if kind == "pca":
        mean, components, cfg = load_pca(store, model)
        return lambda s, m, g, rng: transform(
            preprocess(_single(s), _single(m), g, rng, cfg), mean, components
        )
    if kind == "cnn":
        import torch  # deferred: PCA-only workflows should not pay for torch

        from roman_engine.cnn import embed_stamps, load_encoder

        device = torch.device("cuda")
        encoder = load_encoder(store, model, device)
        return lambda s, m, g, rng: embed_stamps(encoder, s, m, rng, device)
    if kind == "projected":
        from roman_engine.debias import project, projection_path

        base = embedder(store, store.manifest["models"][model]["base"])
        p = np.load(projection_path(store, model))["projection"]
        return lambda s, m, g, rng: project(base(s, m, g, rng).astype(np.float64), p)
    raise ValueError(f"unknown model kind {kind!r}")


def _single(a: np.ndarray) -> np.ndarray:
    if a.shape[1] != 1:
        raise ValueError(f"PCA models read one scale, got {a.shape[1]} channels")
    return a[:, 0]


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
    d = Preprocess()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=Path("store"))
    p.add_argument("--band", default="H158")
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--align-max-ba", type=float, default=d.align_max_ba)
    p.add_argument("--taper", action="store_true")
    p.add_argument("--name", help="model name (default pca<dim>-<band>[-variant])")
    return p.parse_args()


def default_name(dim: int, band: str, cfg: Preprocess) -> str:
    parts = [f"pca{dim}", band]
    if cfg.align_max_ba < 1.0:
        parts.append(f"ba{cfg.align_max_ba:g}")
    if cfg.taper:
        parts.append("taper")
    return "-".join(parts)


@keep_awake
def main() -> None:
    args = parse_args()
    store = Store.open(args.store)
    cfg = Preprocess(align_max_ba=args.align_max_ba, taper=args.taper)
    model = args.name or default_name(args.dim, args.band, cfg)

    objs = store.objects(["band", "stamp_shard", "stamp_index", *GEOMETRY_COLUMNS])
    objs = objs.filter(pc.equal(objs["band"], args.band))
    loc = objs["stamp_shard"].to_numpy().astype(np.int64) * store.manifest["shard_records"]
    loc += objs["stamp_index"].to_numpy()
    if not np.array_equal(loc, np.arange(len(loc))):
        raise ValueError("objects sorted by det_id are not in stamp order for this band")
    geom = geometry(objs)

    mean, components, ratio = fit_pca(chunks(store, args.band, geom, cfg), args.dim)
    print(f"{model}: PCA on {len(loc)} stamps, {args.dim} components explain {ratio.sum():.1%}")

    vectors = np.concatenate(
        [transform(x, mean, components) for x in chunks(store, args.band, geom, cfg)]
    )
    out = embeddings_dir(store, model)
    out.mkdir(parents=True, exist_ok=True)
    write_embeddings(out / "part-00000.parquet", objs["det_id"].to_numpy(), vectors)
    np.savez(model_path(store, model), mean=mean, components=components, ratio=ratio)
    store.set_model(
        model,
        {
            "kind": "pca",
            "band": args.band,
            "dim": args.dim,
            "n": len(vectors),
            "softening": SOFTENING,
            "preprocess": cfg.to_dict(),
            "explained_variance": float(ratio.sum()),
        },
    )
    print(f"wrote {len(vectors)} x {args.dim} embeddings -> {out}")


if __name__ == "__main__":
    main()
