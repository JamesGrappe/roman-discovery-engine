"""Score injected microlensing events through the time-domain pixel path.

    roman-ulinject --store store-tds
    roman-refdiff --store store-tds --inject store-tds/timedomain/ulens-inject.parquet \
        --tag=-inj --work-dir data/work-inj
    roman-scenediff --store store-tds --raw-dir data/raw-tds --candidates refdiff-cands-H158-inj \
        --min-snr 8 --inject store-tds/timedomain/ulens-inject.parquet --tag=-inj
    roman-ultds --store store-tds --raw-dir data/raw-tds

Every confirmed scenediff candidate's light curve (difference flux per epoch) is fitted and
classified exactly as the 2018 data-challenge events are (microlensing.fit_pspl, features,
classify). Injected events are matched by position. The real transients of the simulation
(supernovae, from the truth tables) are the false-positive class: they should not be called
microlensing.

An event is *detectable* when at least MIN_HIGH_EPOCHS covering epochs have an expected S/N of
at least DETECT_SNR in a PSF-weighted measurement: (A - 1) F x sqrt(sum psf^2) / SKY_SIGMA.

Writes ``store/timedomain/ulens-tds-<band>.parquet``: one row per confirmed candidate, with the
fit, features, assigned kind and what it matches (injected event and kind, or transient).
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from astropy.io import fits
from astropy.wcs import WCS

from roman_engine.image import exposure_header
from roman_engine.microlensing import LightCurve, classify, features, fit_pspl
from roman_engine.s3 import parse_image_key
from roman_engine.sky import pairs_within
from roman_engine.store import Store
from roman_engine.ulinject import load_catalogue, magnification, psf_stamp

MATCH_ARCSEC = 0.3
TRANSIENT_MATCH_ARCSEC = 0.5
SKY_SIGMA = 12.0
"""Per-pixel sky noise (electrons) of the time-domain H158 exposures (sqrt of ERR, measured)."""
DETECT_SNR = 5.0
MIN_HIGH_EPOCHS = 2
MICROLENSING = ("single", "ffp", "binary", "planet")
TE_TOLERANCE = 0.2
EDGE_PX = 8


def describe(t: np.ndarray, flux: np.ndarray, err: np.ndarray) -> dict[str, float]:
    order = np.argsort(t)
    bands = {"H158": LightCurve(t[order], flux[order], err[order])}
    fit = fit_pspl(bands)
    return features(bands, fit)


def transients(raw_dir: Path, keys: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(ra, dec) of every simulated transient in the truth tables of these exposures. Truth is
    for scoring only."""
    pos: dict[str, tuple[float, float]] = {}
    for k in keys:
        name = Path(parse_image_key(k).truth_key).name
        for line in (raw_dir / name).read_text().splitlines():
            if line.rstrip().endswith("transient"):
                f = line.split()
                pos[f[0]] = (float(f[1]), float(f[2]))
    v = np.array(list(pos.values()))
    return v[:, 0], v[:, 1]


def expected_snr(
    cat: dict[str, np.ndarray], headers: list[fits.Header], mjd: np.ndarray
) -> np.ndarray:
    """(n_events, n_exposures) expected PSF-weighted S/N of each event in each exposure that
    covers it (0 elsewhere)."""
    n = len(cat["ra"])
    snr = np.zeros((n, len(headers)))
    weight = float(np.sqrt((psf_stamp(0.0, 0.0) ** 2).sum()))
    for j, h in enumerate(headers):
        nx, ny = int(h["NAXIS1"]), int(h["NAXIS2"])
        x, y = WCS(h).world_to_pixel_values(cat["ra"], cat["dec"])
        on = (x > EDGE_PX) & (y > EDGE_PX) & (x < nx - EDGE_PX) & (y < ny - EDGE_PX)
        for i in np.flatnonzero(on):
            a = float(magnification(cat, int(i), np.array([mjd[j]]))[0])
            snr[i, j] = (a - 1.0) * cat["source_flux"][i] * weight / SKY_SIGMA
    return snr


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=Path("store-tds"))
    p.add_argument("--band", default="H158")
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw-tds"))
    p.add_argument("--tag", default="-inj")
    p.add_argument("--workers", type=int, default=4)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    store = Store.open(args.store)
    td = store.root / "timedomain"
    t0 = time.perf_counter()
    cat = load_catalogue(td / "ulens-inject.parquet")
    keys = [k for k in store.manifest["exposures"] if parse_image_key(k).band == args.band]
    scales = pq.read_table(td / f"scales-{args.band}.parquet")
    mjd_of = dict(zip(scales["exposure"].to_pylist(), scales["mjd"].to_pylist(), strict=True))
    mjd = np.array([mjd_of[k] for k in keys])
    headers = [exposure_header(args.raw_dir / Path(k).name) for k in keys]
    snr = expected_snr(cat, headers, mjd)
    detectable = (snr >= DETECT_SNR).sum(axis=1) >= MIN_HIGH_EPOCHS
    print(f"{detectable.sum()} of {len(snr)} events detectable  [{time.perf_counter() - t0:.0f} s]")

    cands = pq.read_table(td / f"refdiff-cands-{args.band}{args.tag}.parquet")
    events = pq.read_table(td / f"scene-events-{args.band}{args.tag}.parquet")
    events = events.filter(events["confirmed"])
    scene = pq.read_table(td / f"scene-{args.band}{args.tag}.parquet")
    scene = scene.filter(pc.is_in(scene["candidate"], events["candidate"]))
    c_id = scene["candidate"].to_numpy()
    order = np.argsort(c_id, kind="stable")
    c_sorted = c_id[order]
    bounds = np.searchsorted(c_sorted, events["candidate"].to_numpy(), side="left")
    ends = np.searchsorted(c_sorted, events["candidate"].to_numpy(), side="right")
    t, f, e = (scene[c].to_numpy()[order] for c in ("mjd", "flux", "err"))
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(
            pool.map(
                describe,
                [t[a:b] for a, b in zip(bounds, ends, strict=True)],
                [f[a:b] for a, b in zip(bounds, ends, strict=True)],
                [e[a:b] for a, b in zip(bounds, ends, strict=True)],
                chunksize=16,
            )
        )
    kind = np.array([classify(r) for r in rows])
    print(f"{len(rows)} confirmed candidates classified  [{time.perf_counter() - t0:.0f} s]")

    e_ra, e_dec = events["ra"].to_numpy(), events["dec"].to_numpy()
    inj = np.full(len(rows), -1)
    i, j, _ = pairs_within(e_ra, e_dec, cat["ra"], cat["dec"], MATCH_ARCSEC)
    inj[i] = j
    s_ra, s_dec = transients(args.raw_dir, keys)
    i, _, _ = pairs_within(e_ra, e_dec, s_ra, s_dec, TRANSIENT_MATCH_ARCSEC)
    is_sn = np.zeros(len(rows), dtype=bool)
    is_sn[i] = True
    is_sn &= inj < 0

    cols: dict[str, object] = {"candidate": events["candidate"], "ra": e_ra, "dec": e_dec}
    for k in rows[0]:
        cols[k] = np.array([r[k] for r in rows])
    cols["kind"] = kind
    cols["injected"] = inj
    cols["injected_kind"] = np.where(inj >= 0, cat["kind"][np.maximum(inj, 0)], "")
    cols["transient"] = is_sn
    pq.write_table(pa.table(cols), td / f"ulens-tds-{args.band}.parquet")

    in_cands = np.zeros(len(snr), dtype=bool)
    _, j, _ = pairs_within(
        cands["ra"].to_numpy(), cands["dec"].to_numpy(), cat["ra"], cat["dec"], MATCH_ARCSEC
    )
    in_cands[j] = True
    report(cat, detectable, snr, in_cands, inj, kind, is_sn, rows)


def report(
    cat: dict[str, np.ndarray],
    detectable: np.ndarray,
    snr: np.ndarray,
    in_cands: np.ndarray,
    inj: np.ndarray,
    kind: np.ndarray,
    is_sn: np.ndarray,
    rows: list[dict[str, float]],
) -> None:
    n_ev = len(detectable)
    confirmed = np.zeros(n_ev, dtype=bool)
    confirmed[inj[inj >= 0]] = True
    called = np.zeros(n_ev, dtype=bool)
    ml = np.isin(kind, MICROLENSING)
    called[inj[(inj >= 0) & ml]] = True
    peak = snr.max(axis=1)
    print("injected events (detectable only):")
    for name, sel in (
        ("all", detectable),
        *((k, detectable & (cat["kind"] == k)) for k in ("single", "binary", "planet")),
        ("star source", detectable & ~cat["blank"]),
        ("faint source", detectable & cat["blank"]),
    ):
        n = int(sel.sum())
        print(
            f"  {name:>12}: {n:3d}  refdiff {in_cands[sel].mean():.0%}  confirmed "
            f"{confirmed[sel].mean():.0%}  called microlensing {called[sel].mean():.0%}"
        )
    for lo, hi in ((5, 10), (10, 30), (30, 100), (100, np.inf)):
        sel = detectable & (peak >= lo) & (peak < hi)
        if sel.any():
            print(
                f"  peak S/N {lo}-{hi}: {int(sel.sum()):3d}  confirmed {confirmed[sel].mean():.0%}"
                f"  called microlensing {called[sel].mean():.0%}"
            )
    m = np.flatnonzero(inj >= 0)
    te_fit = np.array([rows[k]["te"] for k in m])
    t0_fit = np.array([rows[k]["t0"] for k in m])
    te_true, t0_true = cat["te"][inj[m]], cat["t0"][inj[m]]
    single = cat["kind"][inj[m]] == "single"
    good_te = np.abs(np.log(te_fit / te_true)) < np.log(1.0 + TE_TOLERANCE)
    good_t0 = np.abs(t0_fit - t0_true) < 0.1 * te_true
    print(
        f"confirmed single lenses: tE within {TE_TOLERANCE:.0%} for {good_te[single].mean():.0%},"
        f" t0 within 0.1 tE for {good_t0[single].mean():.0%} (n={int(single.sum())})"
    )
    kinds = ("none", "variable", *MICROLENSING)
    groups = (
        ("inj single", (inj >= 0) & (np.array([cat["kind"][max(i, 0)] for i in inj]) == "single")),
        ("inj binary", (inj >= 0) & (np.array([cat["kind"][max(i, 0)] for i in inj]) == "binary")),
        ("inj planet", (inj >= 0) & (np.array([cat["kind"][max(i, 0)] for i in inj]) == "planet")),
        ("transient", is_sn),
        ("other", (inj < 0) & ~is_sn),
    )
    print(f"{'confirmed':>12} " + " ".join(f"{k:>8}" for k in kinds))
    for name, sel in groups:
        print(f"{name:>12} " + " ".join(f"{int((sel & (kind == k)).sum()):8d}" for k in kinds))
    tp = int((ml & (inj >= 0)).sum())
    print(
        f"microlensing calls: {int(ml.sum())}, {tp} injected ({tp / max(int(ml.sum()), 1):.0%}),"
        f" {int((ml & is_sn).sum())} supernovae of {int(is_sn.sum())} confirmed"
    )


if __name__ == "__main__":
    main()
