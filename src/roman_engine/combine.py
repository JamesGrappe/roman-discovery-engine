"""Morphology + colour embedding: a single-band model's vectors with the object's colours
appended.

    roman-combine --model cnn256-H158-nosnr3 --alpha 1.0     (after roman-colours)

Colours are asinh magnitudes (Lupton et al. 1999; softening = the band's median flux error)
relative to the reference band, so faint and negative forced fluxes stay finite. Each colour is
shrunk toward the population mean by its own uncertainty (``spread^2 / (spread^2 + err^2)``,
the Wiener factor), so a noisy colour says little and an unmeasured one (no covering exposure)
says nothing. The shrunk colours, in units of the population spread, are scaled by
``alpha / sqrt(n_colours)`` and appended to the unit-norm morphology vector; the result is
renormalised. At alpha = 1 a 1-sigma colour difference across all colours moves an object as
far as orthogonal morphology does.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from roman_engine.colours import read_colours
from roman_engine.embed import embeddings_dir, read_embeddings, write_embeddings
from roman_engine.splits import holdout_mask
from roman_engine.store import Store

SPREAD_MAX_ERR = 0.05
"""Colours measured to better than this (mag) define the population mean and spread."""
MAG = 2.5 / np.log(10.0)


def asinh_mag(flux: np.ndarray, err: np.ndarray, soft: float) -> tuple[np.ndarray, np.ndarray]:
    """Asinh magnitude (zero point 0) and its error; ``soft`` is the softening flux b."""
    mag = -MAG * (np.arcsinh(flux / (2.0 * soft)) + np.log(soft))
    return mag, MAG * err / np.sqrt(flux**2 + 4.0 * soft**2)


def colour_features(
    fluxes: dict[str, tuple[np.ndarray, np.ndarray]], reference: str, train: np.ndarray
) -> tuple[np.ndarray, dict[str, dict[str, float]]]:
    """(n, n_colours) shrunk, standardised colours vs ``reference``; population stats per colour
    (from ``train`` rows only)."""
    mags = {}
    for band, (f, e) in fluxes.items():
        soft = float(np.nanmedian(e))
        mags[band] = asinh_mag(np.nan_to_num(f), np.where(np.isnan(f), np.inf, e), soft)
    m_ref, e_ref = mags[reference]
    out, stats = [], {}
    for band in sorted(b for b in fluxes if b != reference):
        m, e = mags[band]
        c, sigma = m - m_ref, np.hypot(e, e_ref)
        good = train & (sigma < SPREAD_MAX_ERR)
        mean = float(np.median(c[good]))
        spread = 1.4826 * float(np.median(np.abs(c[good] - mean)))
        shrink = spread**2 / (spread**2 + sigma**2)
        out.append(np.where(np.isfinite(sigma), shrink * (c - mean) / spread, 0.0))
        stats[f"{band}-{reference}"] = {"mean": mean, "spread": spread, "n_good": int(good.sum())}
    return np.stack(out, axis=1), stats


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=Path("store"))
    p.add_argument("--model", required=True)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--name", help="default <model>-col<alpha>")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    store = Store.open(args.store)
    base = store.manifest["models"][args.model]
    reference = base["band"]
    name = args.name or f"{args.model}-col{args.alpha:g}"

    det_id, v = read_embeddings(store, args.model)
    col = read_colours(store)
    if not np.array_equal(col["det_id"].to_numpy(), det_id):
        raise ValueError("colours and embeddings do not cover the same det_ids")
    dec = store.band_objects(reference, ["dec"])["dec"].to_numpy()
    bands = sorted(c.removeprefix("flux_") for c in col.column_names if c.startswith("flux_"))
    if reference not in bands:
        raise ValueError(f"colours lack the reference band {reference}")
    fluxes = {b: (col[f"flux_{b}"].to_numpy(), col[f"err_{b}"].to_numpy()) for b in bands}
    z, stats = colour_features(fluxes, reference, ~holdout_mask(dec))
    for k, s in stats.items():
        print(f"  {k}: mean {s['mean']:+.3f}  spread {s['spread']:.3f}  ({s['n_good']} precise)")

    combined = np.concatenate([v, args.alpha / np.sqrt(z.shape[1]) * z], axis=1)
    combined /= np.linalg.norm(combined, axis=1, keepdims=True)
    out = embeddings_dir(store, name)
    out.mkdir(parents=True, exist_ok=True)
    write_embeddings(out / "part-00000.parquet", det_id, combined.astype(np.float32))
    store.set_model(
        name,
        {
            "kind": "combined",
            "base": args.model,
            "band": reference,
            "dim": combined.shape[1],
            "n": len(det_id),
            "alpha": args.alpha,
            "colours": stats,
        },
    )
    print(f"wrote {len(det_id)} x {combined.shape[1]} -> {out}")


if __name__ == "__main__":
    main()
