"""Microlensing events injected into time-domain survey pixels, to test the image path.

    roman-ulinject --store store-tds --raw-dir data/raw-tds

Writes ``store/timedomain/ulens-inject.parquet``: one row per event, with the source position
and flux (electrons, as the images) and the lens parameters. ``roman-refdiff --inject`` and
``roman-scenediff --inject`` then add each event to every exposure that covers it, before
anything else touches the pixels, and ``roman-ultds`` scores what comes out.

Sources are catalogued stars (truth_type 'star' detections, not near a bright source; the event
magnifies the star itself, so (A - 1) F is added on top of it) and, for a quarter of the events,
faint sources at random positions a few arcsec from a star (an unresolved source, below the
detection limit at baseline). A third of the events are binary lenses (VBMicrolensing): half
stellar binaries, half planets.

The added flux is a pixel-integrated mixture of three circular Gaussians, fitted to the curve
of growth of 111 isolated stars in three exposures (within 0.03 of the stars' enclosed flux at
every radius from 0.5 to 10 px). It has no diffraction spikes and does not rotate with the
roll, so it is cleaner than the simulation's own point sources. Each pixel gets Gaussian
photon noise of variance equal to its added electrons, seeded by event and exposure so every
pass sees identical pixels. ERR is unchanged: in these images it holds only the sky variance,
for real stars too.

Time-domain cadence is ~5 days, so this tests detection, light-curve fidelity, tE recovery and
false positives (supernovae), not planets: a planetary anomaly lasts hours to a day.
"""

from __future__ import annotations

import argparse
import zlib
from functools import cache
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from astropy.wcs import WCS

from roman_engine import binarylens
from roman_engine.microlensing import magnification as pspl_magnification
from roman_engine.store import Store

PSF_COMPONENTS = ((0.60, 0.65), (0.25, 2.0), (0.15, 10.0))
"""(fraction, sigma in pixels) of the injected PSF."""
STAMP_HALF = 12
SUPERSAMPLE = 5
STAR_FLUX = (1e3, 1e5)
"""Truth flux range (electrons) of the stars used as sources."""
BLANK_FLUX = (200.0, 3000.0)
BLANK_OFFSET_ARCSEC = (2.0, 5.0)
BLANK_SHARE = 0.25
TE_DAYS = (5.0, 100.0)
U0_MAX = 1.0
BINARY_SHARE = 1.0 / 6.0
PLANET_SHARE = 1.0 / 6.0
BINARY_LOG_Q = (-1.0, 0.0)
PLANET_LOG_Q = (-3.5, -2.0)
BINARY_LOG_S = (-0.3, 0.3)
PLANET_LOG_S = (-0.1, 0.1)
"""Planets near the resonant separation, where the caustic is largest: the best case for a
sampled anomaly at this cadence."""
LOG_RHO = -3.0
MIN_SEPARATION_ARCSEC = 3.0


def source_stars(store: Store) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ra, dec, flux) of every catalogued star within STAR_FLUX, not near a bright source."""
    t = store.band_objects(
        "H158", ["ra", "dec", "truth_type", "truth_object_id", "truth_flux", "near_bright"]
    )
    t = t.filter(pc.and_(pc.equal(t["truth_type"], "star"), pc.invert(t["near_bright"])))
    ids, inv = np.unique(t["truth_object_id"].to_numpy(), return_inverse=True)
    n = np.bincount(inv)
    ra = np.bincount(inv, t["ra"].to_numpy()) / n
    dec = np.bincount(inv, t["dec"].to_numpy()) / n
    flux = np.bincount(inv, t["truth_flux"].to_numpy()) / n
    keep = (flux >= STAR_FLUX[0]) & (flux <= STAR_FLUX[1]) & (ids >= 0)
    return ra[keep], dec[keep], flux[keep]


def spread(ra: np.ndarray, dec: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of up to n positions, chosen in random order, at least MIN_SEPARATION_ARCSEC
    from each other (so injected events never share a candidate)."""
    chosen: list[int] = []
    cosd = np.cos(np.radians(dec))
    for i in rng.permutation(len(ra)):
        if len(chosen) == n:
            break
        c = np.array(chosen, dtype=np.int64)
        d = np.hypot((ra[c] - ra[i]) * cosd[i], dec[c] - dec[i]) * 3600.0
        if not len(c) or d.min() >= MIN_SEPARATION_ARCSEC:
            chosen.append(int(i))
    return np.array(chosen, dtype=np.int64)


def make_catalogue(store: Store, n: int, mjd: np.ndarray, seed: int) -> pa.Table:
    rng = np.random.default_rng(seed)
    s_ra, s_dec, s_flux = source_stars(store)
    pick = spread(s_ra, s_dec, n, rng)
    ra, dec, flux = s_ra[pick], s_dec[pick], s_flux[pick]
    blank = rng.random(n) < BLANK_SHARE
    r = rng.uniform(*BLANK_OFFSET_ARCSEC, n) / 3600.0
    phi = rng.uniform(0.0, 2.0 * np.pi, n)
    ra = np.where(blank, ra + r * np.cos(phi) / np.cos(np.radians(dec)), ra)
    dec = np.where(blank, dec + r * np.sin(phi), dec)
    flux = np.where(blank, np.exp(rng.uniform(*np.log(BLANK_FLUX), n)), flux)
    u = rng.random(n)
    kind = np.where(
        u < BINARY_SHARE, "binary", np.where(u < BINARY_SHARE + PLANET_SHARE, "planet", "single")
    )
    planet = kind == "planet"
    log_q = np.where(planet, rng.uniform(*PLANET_LOG_Q, n), rng.uniform(*BINARY_LOG_Q, n))
    log_s = np.where(planet, rng.uniform(*PLANET_LOG_S, n), rng.uniform(*BINARY_LOG_S, n))
    single = kind == "single"
    return pa.table(
        {
            "event": np.arange(n, dtype=np.int32),
            "ra": ra,
            "dec": dec,
            "source_flux": flux,
            "blank": blank,
            "kind": kind,
            "t0": rng.uniform(mjd.min(), mjd.max(), n),
            "u0": rng.uniform(0.0, U0_MAX, n),
            "te": np.exp(rng.uniform(*np.log(TE_DAYS), n)),
            "log_s": np.where(single, np.nan, log_s),
            "log_q": np.where(single, np.nan, log_q),
            "alpha": np.where(single, np.nan, rng.uniform(0.0, 2.0 * np.pi, n)),
        }
    )


@cache
def load_catalogue(path: Path) -> dict[str, np.ndarray]:
    t = pq.read_table(path)
    return {c: t[c].to_numpy(zero_copy_only=False) for c in t.column_names}


def magnification(cat: dict[str, np.ndarray], i: int, t: np.ndarray) -> np.ndarray:
    """Event i's magnification at times t (days, MJD)."""
    if cat["kind"][i] == "single":
        return pspl_magnification(t, cat["t0"][i], cat["u0"][i], cat["te"][i])
    theta = np.array(
        [
            cat["log_s"][i],
            cat["log_q"][i],
            cat["u0"][i],
            cat["alpha"][i],
            LOG_RHO,
            np.log10(cat["te"][i]),
            cat["t0"][i],
        ]
    )
    return binarylens.magnification(theta, t)


def psf_stamp(dx: float, dy: float) -> np.ndarray:
    """(2 STAMP_HALF + 1)^2 pixel-integrated PSF centred (dx, dy) px from the central pixel."""
    g = np.arange(-STAMP_HALF, STAMP_HALF + 1, dtype=np.float64)
    sub = (np.arange(SUPERSAMPLE) + 0.5) / SUPERSAMPLE - 0.5
    x = (g[None, :, None, None] + sub[None, None, None, :]) - dx
    y = (g[:, None, None, None] + sub[None, None, :, None]) - dy
    r2 = x * x + y * y
    img = sum(f * np.exp(-r2 / (2.0 * s * s)) / (2.0 * np.pi * s * s) for f, s in PSF_COMPONENTS)
    return np.asarray(img).mean(axis=(2, 3))


def inject(sci: np.ndarray, wcs: WCS, mjd: float, name: str, path: Path) -> np.ndarray:
    """``sci`` (electrons) with every catalogued event at ``path`` added at time ``mjd``; a new
    array, the input is unchanged."""
    cat = load_catalogue(path)
    ny, nx = sci.shape
    px, py = wcs.world_to_pixel_values(cat["ra"], cat["dec"])
    px, py = np.asarray(px), np.asarray(py)
    h = STAMP_HALF
    near = (px > -h) & (py > -h) & (px < nx - 1 + h) & (py < ny - 1 + h)
    out = sci.astype(np.float64)
    exposure_seed = zlib.crc32(name.encode())
    for i in np.flatnonzero(near):
        added = (float(magnification(cat, int(i), np.array([mjd]))[0]) - 1.0) * float(
            cat["source_flux"][i]
        )
        cx, cy = int(np.rint(px[i])), int(np.rint(py[i]))
        lam = added * psf_stamp(px[i] - cx, py[i] - cy)
        rng = np.random.default_rng([exposure_seed, int(cat["event"][i])])
        lam = lam + rng.normal(0.0, 1.0, lam.shape) * np.sqrt(np.maximum(lam, 0.0))
        y0, y1, x0, x1 = cy - h, cy + h + 1, cx - h, cx + h + 1
        cy0, cx0 = max(0, -y0), max(0, -x0)
        cy1, cx1 = lam.shape[0] - max(0, y1 - ny), lam.shape[1] - max(0, x1 - nx)
        out[max(y0, 0) : min(y1, ny), max(x0, 0) : min(x1, nx)] += lam[cy0:cy1, cx0:cx1]
    return out.astype(np.float32)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=Path("store-tds"))
    p.add_argument("--band", default="H158")
    p.add_argument("-n", type=int, default=400, help="events")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    store = Store.open(args.store)
    td = store.root / "timedomain"
    mjd = pq.read_table(td / f"scales-{args.band}.parquet")["mjd"].to_numpy()
    cat = make_catalogue(store, args.n, mjd, args.seed)
    pq.write_table(cat, td / "ulens-inject.parquet")
    kinds, counts = np.unique(cat["kind"].to_numpy(zero_copy_only=False), return_counts=True)
    summary = ", ".join(f"{c} {k}" for k, c in zip(kinds, counts, strict=True))
    print(f"{cat.num_rows} events: {summary}")


if __name__ == "__main__":
    main()
