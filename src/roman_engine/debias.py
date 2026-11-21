"""Remove linearly decodable S/N from an embedding (iterative nullspace projection).

    roman-debias --model cnn256-H158 --iterations 3

Each iteration fits a ridge regression from the (projected) embedding to log10 S/N on the
training region, then projects that direction out. The result is a derived model whose vectors
are ``normalize(v @ P)`` for the base model's ``v``; it is indexed and evaluated like any other.

S/N is partly physical (bright galaxies are larger), so removing it can cost real shape
information: check the shape metrics, not only the leakage number.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from roman_engine.embed import embeddings_dir, read_embeddings, write_embeddings
from roman_engine.power import keep_awake
from roman_engine.splits import HOLDOUT_FRACTION, holdout_mask
from roman_engine.store import Store

RIDGE = 1e-3


def _ridge_direction(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xc, yc = x - x.mean(axis=0), y - y.mean()
    w = np.linalg.solve(xc.T @ xc + RIDGE * len(x) * np.eye(x.shape[1]), xc.T @ yc)
    return w / np.linalg.norm(w)


def r_squared(x: np.ndarray, y: np.ndarray, x_fit: np.ndarray, y_fit: np.ndarray) -> float:
    """Out-of-sample R^2 of a ridge fit on (x_fit, y_fit), evaluated on (x, y)."""
    mu_x, mu_y = x_fit.mean(axis=0), y_fit.mean()
    xc = x_fit - mu_x
    beta = np.linalg.solve(
        xc.T @ xc + RIDGE * len(x_fit) * np.eye(x.shape[1]), xc.T @ (y_fit - mu_y)
    )
    pred = (x - mu_x) @ beta + mu_y
    return float(1.0 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def fit_projection(
    v_train: np.ndarray, y_train: np.ndarray, iterations: int
) -> tuple[np.ndarray, list[np.ndarray]]:
    """(d, d) projection P removing ``iterations`` successive S/N directions, and the directions."""
    d = v_train.shape[1]
    p = np.eye(d)
    directions = []
    for _ in range(iterations):
        w = _ridge_direction(v_train @ p, y_train)
        p = p @ (np.eye(d) - np.outer(w, w))
        directions.append(w)
    return p, directions


def project(v: np.ndarray, p: np.ndarray) -> np.ndarray:
    out = v @ p
    return (out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def projection_path(store: Store, model: str) -> Path:
    return store.root / "embeddings" / f"{model}.projection.npz"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=Path("store"))
    p.add_argument("--model", required=True, help="base model")
    p.add_argument("--iterations", type=int, default=3)
    return p.parse_args()


@keep_awake
def main() -> None:
    args = parse_args()
    store = Store.open(args.store)
    name = f"{args.model}-nosnr{args.iterations}"
    det_id, v = read_embeddings(store, args.model)
    objs = store.band_objects(store.manifest["models"][args.model]["band"], ["snr_auto", "dec"])
    if not np.array_equal(objs["det_id"].to_numpy(), det_id):
        raise ValueError("embedding rows do not cover the catalogue one-to-one")
    y = np.log10(np.clip(objs["snr_auto"].to_numpy(), 1.0, None))
    held = holdout_mask(objs["dec"].to_numpy())
    v64 = v.astype(np.float64)

    p, _ = fit_projection(v64[~held], y[~held], args.iterations)
    for k in range(args.iterations + 1):
        pk, _ = fit_projection(v64[~held], y[~held], k)
        xk = v64 @ pk
        r2 = r_squared(xk[held], y[held], xk[~held], y[~held])
        print(f"  {k} directions removed: held-out R^2(log S/N) = {r2:.3f}")

    out = embeddings_dir(store, name)
    out.mkdir(parents=True, exist_ok=True)
    write_embeddings(out / "part-00000.parquet", det_id, project(v64, p))
    np.savez(projection_path(store, name), projection=p)
    base = store.manifest["models"][args.model]
    store.set_model(
        name,
        {
            "kind": "projected",
            "base": args.model,
            "band": base["band"],
            "dim": base["dim"],
            "n": len(det_id),
            "removed": "log10 snr_auto",
            "iterations": args.iterations,
            "fit_region": {
                "rule": "complement of lowest-dec fraction",
                "fraction": HOLDOUT_FRACTION,
            },
        },
    )
    print(f"wrote {name}")


if __name__ == "__main__":
    main()
