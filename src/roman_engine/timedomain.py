"""Time-domain check: forced photometry of every detection in every other-visit exposure that
covers its sky position, to find objects that appeared, vanished, moved or changed brightness.

    roman-timedomain --store store

Writes ``store/timedomain/``:

    pairs.parquet       one row per (detection, covering exposure from another visit)
    candidates.parquet  usable pairs whose flux changed by >= --thresh sigma, with a ``kind``

Fluxes are measured in the same fixed circular aperture at the same sky position in both
exposures, always of the same band (a J129 image of an H158 detection measures colour, not
change), so a non-detection still gives a measurement (and an upper limit). Each exposure
pair is cross-calibrated on bright static matches, and a fractional systematic floor is fitted
so that bright matched pairs have unit-width pulls. No truth is used.

Caveats: no image differencing, so a change inside a bright galaxy is diluted by the galaxy's
own light in the aperture; and the same physical change usually appears twice, once measured
from each epoch's detection.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import faiss
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import sep
from astropy.io import fits
from astropy.wcs import WCS

from roman_engine.image import load_exposure
from roman_engine.power import keep_awake
from roman_engine.s3 import anon_fs, fetch, parse_image_key
from roman_engine.store import Store

APERTURE_PX = 3.0
EDGE_MARGIN_PX = 10.0
MATCH_RADIUS_PX = 1.5
ABSENT_SIGMA = 3.0
PRESENT_SIGMA = 5.0
CALIB_MIN_SNR = 50.0
CALIB_MIN_PAIRS = 20
FAST_DAYS = 1.0
HALO_SCALE = 1.5
MAX_ELONGATION = 4.0
"""Source detections with a/b above this are not used: on the sims every remaining false
positive above 4:1 was a diffraction-spike fragment, and no true change exceeded 2.2:1."""
"""Bright-star halo radius multiplier for time-domain pairs. Diffraction spikes rotate with the
telescope roll between visits, so a spike fragment at a fixed sky position genuinely comes and
goes; both epochs' halos are excluded, with margin."""


def halo_index(
    x: np.ndarray, y: np.ndarray, flux_sn: np.ndarray, r0_px: float, f0_sn: float
) -> tuple[np.ndarray, np.ndarray]:
    """(xy (m, 2), radius (m,)) of one exposure's bright sources."""
    return np.c_[x, y], HALO_SCALE * r0_px * np.sqrt(flux_sn / f0_sn)


def in_halo(x: np.ndarray, y: np.ndarray, halo: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Within a bright source's halo (excluding the bright source itself)."""
    xy, radius = halo
    if not len(xy):
        return np.zeros(len(x), dtype=bool)
    d = np.hypot(x[:, None] - xy[None, :, 0], y[:, None] - xy[None, :, 1])
    return ((d < radius[None]) & (d > 0.5)).any(axis=1)


def footprint_box(
    wcs: WCS, nx: int, ny: int, ra: np.ndarray, dec: np.ndarray, margin_deg: float = 0.02
) -> np.ndarray:
    """Cheap prefilter: positions inside the exposure's RA/Dec bounding box (plus margin), so
    the slow SIP inverse transform only runs on plausible candidates."""
    px = np.array([0, nx - 1, 0, nx - 1, (nx - 1) / 2, (nx - 1) / 2, 0, nx - 1])
    py = np.array([0, 0, ny - 1, ny - 1, 0, ny - 1, (ny - 1) / 2, (ny - 1) / 2])
    cra, cdec = wcs.pixel_to_world_values(px, py)
    if np.ptp(cra) > 180.0:
        raise NotImplementedError("footprint straddles RA = 0; bounding box would be wrong")
    pad_ra = margin_deg / np.cos(np.radians(np.max(np.abs(cdec))))
    return (
        (ra >= cra.min() - pad_ra)
        & (ra <= cra.max() + pad_ra)
        & (dec >= cdec.min() - margin_deg)
        & (dec <= cdec.max() + margin_deg)
    )


def forced_photometry(
    data: np.ndarray, var: np.ndarray, mask: np.ndarray, x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(flux, err, bad) in a fixed circular aperture. ``bad``: masked or truncated aperture."""
    flux, err, flag = sep.sum_circle(data, x, y, APERTURE_PX, var=var, mask=mask, subpix=5)
    return flux, err, flag != 0


def systematic_floor(
    flux: np.ndarray, err: np.ndarray, other: np.ndarray, other_err: np.ndarray
) -> float:
    """Fractional error eta, added as eta*flux in quadrature to each side, that makes the
    robust width of the pulls between two measurements of static bright objects equal to 1."""
    diff = other - flux

    def width(eta: float) -> float:
        sigma = np.sqrt(err**2 + other_err**2 + (eta * flux) ** 2 + (eta * other) ** 2)
        pull = diff / sigma
        return 1.4826 * float(np.median(np.abs(pull - np.median(pull))))

    if width(0.0) <= 1.0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if width(mid) > 1.0 else (lo, mid)
    return hi


def calib_scales(pair_key: np.ndarray, ratio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(sorted pair keys, median flux ratio) for exposure pairs with >= CALIB_MIN_PAIRS
    calibrators."""
    order = np.argsort(pair_key, kind="stable")
    k, r = pair_key[order], ratio[order]
    uniq, start, count = np.unique(k, return_index=True, return_counts=True)
    ok = count >= CALIB_MIN_PAIRS
    medians = [np.median(r[s : s + c]) for s, c in zip(start[ok], count[ok], strict=True)]
    return uniq[ok], np.asarray(medians, dtype=np.float64)


def classify(early_sn: np.ndarray, late_sn: np.ndarray, brighter_late: np.ndarray) -> np.ndarray:
    kind = np.where(brighter_late, "brightened", "faded").astype(object)
    kind[(early_sn < ABSENT_SIGMA) & (late_sn >= PRESENT_SIGMA)] = "appeared"
    kind[(late_sn < ABSENT_SIGMA) & (early_sn >= PRESENT_SIGMA)] = "vanished"
    return kind.astype(str)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=Path("store"))
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    p.add_argument(
        "--thresh",
        type=float,
        default=6.0,
        help="candidate |delta| in sigma (6: 83%% precision on sims)",
    )
    p.add_argument(
        "--band", action="append", help="process only this band (repeatable; default: all)"
    )
    return p.parse_args()


def process_band(
    store: Store, band: str, keys: list[str], raw_dir: Path
) -> tuple[pa.Table, float, np.ndarray]:
    """Pairs of one band: (pairs table, systematic floor eta, calibration scales)."""
    objs = store.band_objects(
        band,
        [
            "exposure",
            "visit",
            "ra",
            "dec",
            "x",
            "y",
            "bright_source",
            "near_bright",
            "flux_iso",
            "noise_rms",
            "a",
            "b",
        ],
    )
    det_id = objs["det_id"].to_numpy()
    # Exposures are handled as int32 codes (index into ``keys``): per-row strings for ~10^7
    # pairs cost several GB and make per-pair grouping quadratic.
    code_of = {k: i for i, k in enumerate(keys)}
    exposure = np.array(
        [code_of[e] for e in objs["exposure"].combine_chunks().cast(pa.string()).to_pylist()],
        dtype=np.int32,
    )
    visit = objs["visit"].to_numpy()
    ra, dec = objs["ra"].to_numpy(), objs["dec"].to_numpy()
    x, y = objs["x"].to_numpy(), objs["y"].to_numpy()
    bright = objs["bright_source"].to_numpy()
    elongated = objs["a"].to_numpy() / objs["b"].to_numpy() > MAX_ELONGATION
    flagged = bright | objs["near_bright"].to_numpy() | elongated
    flux_sn = objs["flux_iso"].to_numpy() / objs["noise_rms"].to_numpy()
    r0, f0 = store.manifest["extract"]["halo_r0_px"], store.manifest["extract"]["halo_f0_sn"]

    n = len(det_id)
    src_flux, src_err = np.full(n, np.nan), np.full(n, np.nan)
    src_bad = np.ones(n, dtype=bool)
    mjd = np.full(len(keys), np.nan)
    parts: list[dict[str, np.ndarray]] = []
    fs = anon_fs()

    for code, key in enumerate(keys):
        image = parse_image_key(key)
        if image.band != band:
            continue
        path = fetch(fs, key, raw_dir)
        mjd[code] = float(fits.getheader(path, 1)["MJD-OBS"])
        exp = load_exposure(path)
        mask = exp.dq != 0
        bkg = sep.Background(exp.sci, mask=mask)
        data = exp.sci - bkg.back()
        var = exp.err  # the ERR extension holds a variance (median equals the sky level)

        own = np.flatnonzero(exposure == code)
        src_flux[own], src_err[own], src_bad[own] = forced_photometry(
            data, var, mask, x[own], y[own]
        )
        b = own[bright[own]]
        halo = halo_index(x[b], y[b], flux_sn[b], r0, f0)
        src_bad[own] |= in_halo(x[own], y[own], halo)

        ny, nx = data.shape
        in_box = footprint_box(exp.wcs, nx, ny, ra, dec)
        others = np.flatnonzero((visit != image.visit) & in_box)
        xt, yt = exp.wcs.world_to_pixel_values(ra[others], dec[others])
        inside = (
            (xt >= EDGE_MARGIN_PX)
            & (yt >= EDGE_MARGIN_PX)
            & (xt < nx - 1 - EDGE_MARGIN_PX)
            & (yt < ny - 1 - EDGE_MARGIN_PX)
        )
        idx, xt, yt = others[inside], xt[inside], yt[inside]
        f_t, e_t, bad_t = forced_photometry(data, var, mask, xt, yt)
        bad_t |= in_halo(xt, yt, halo)

        counterpart = np.full(len(idx), -1, dtype=np.int64)
        if len(own) and len(idx):
            index = faiss.IndexFlatL2(2)
            index.add(np.ascontiguousarray(np.c_[x[own], y[own]], dtype=np.float32))
            d2, nn = index.search(np.ascontiguousarray(np.c_[xt, yt], dtype=np.float32), 1)
            hit = d2[:, 0] <= MATCH_RADIUS_PX**2
            counterpart[hit] = det_id[own][nn[hit, 0]]
        parts.append(
            {
                "det_id": det_id[idx],
                "target_exposure": np.full(len(idx), code, dtype=np.int32),
                "x_tgt": xt,
                "y_tgt": yt,
                "flux_tgt": f_t,
                "err_tgt": e_t,
                "bad_tgt": bad_t,
                "counterpart": counterpart,
            }
        )
        print(f"  {Path(key).name}: {len(own)} own, {len(idx)} from other visits covered")

    cols = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    src_row = np.searchsorted(det_id, cols["det_id"])
    src_exp = exposure[src_row]
    f_s, e_s = src_flux[src_row], src_err[src_row]
    f_t, e_t = cols["flux_tgt"], cols["err_tgt"]
    usable = ~src_bad[src_row] & ~cols["bad_tgt"] & ~flagged[src_row]

    # Photometric cross-calibration per (source, target) exposure pair, on bright static matches.
    tgt_exp = cols["target_exposure"]
    pair_key = src_exp.astype(np.int64) * len(keys) + tgt_exp
    calib = usable & (cols["counterpart"] >= 0) & (f_s / e_s >= CALIB_MIN_SNR) & (f_t > 0)
    scale = np.ones(len(f_t))
    calibrated, pair_scale = calib_scales(pair_key[calib], f_s[calib] / f_t[calib])
    known = np.isin(pair_key, calibrated)
    scale[known] = pair_scale[np.searchsorted(calibrated, pair_key[known])]
    f_t, e_t = f_t * scale, e_t * scale

    eta = systematic_floor(f_s[calib], e_s[calib], f_t[calib], e_t[calib])
    sigma = np.sqrt(e_s**2 + e_t**2 + (eta * f_s) ** 2 + (eta * f_t) ** 2)
    delta = (f_t - f_s) / sigma

    dt = mjd[tgt_exp] - mjd[src_exp]
    later_is_tgt = dt > 0
    early_sn = np.where(later_is_tgt, f_s / e_s, f_t / e_t)
    late_sn = np.where(later_is_tgt, f_t / e_t, f_s / e_s)
    brighter_late = np.where(later_is_tgt, delta > 0, delta < 0)

    dictionary = pa.array(keys)
    pairs = pa.table(
        {
            "det_id": cols["det_id"],
            "band": pa.DictionaryArray.from_arrays(
                np.zeros(len(f_t), dtype=np.int32), pa.array([band])
            ),
            "source_exposure": pa.DictionaryArray.from_arrays(src_exp, dictionary),
            "target_exposure": pa.DictionaryArray.from_arrays(tgt_exp, dictionary),
            "dt_days": dt,
            "x_tgt": cols["x_tgt"],
            "y_tgt": cols["y_tgt"],
            "flux_src": f_s,
            "err_src": e_s,
            "flux_tgt": f_t,
            "err_tgt": e_t,
            "calib_scale": scale,
            "delta_sigma": delta,
            "counterpart": cols["counterpart"],
            "usable": usable,
            "kind": classify(early_sn, late_sn, brighter_late),
            "fast": np.abs(dt) < FAST_DAYS,
        }
    )
    return pairs, eta, scale


@keep_awake
def main() -> None:
    args = parse_args()
    store = Store.open(args.store)
    keys: list[str] = list(store.manifest["exposures"])
    bands = args.band or sorted(store.manifest["bands"])
    out = store.root / "timedomain"
    out.mkdir(parents=True, exist_ok=True)

    # One band at a time, streamed to one file: each band holds ~10^7 pairs, so all bands at
    # once would multiply peak memory.
    writer: pq.ParquetWriter | None = None
    candidates = []
    for band in bands:
        print(f"== {band}")
        pairs, eta, scale = process_band(store, band, keys, args.raw_dir)
        if writer is None:
            writer = pq.ParquetWriter(out / "pairs.parquet", pairs.schema)
        writer.write_table(pairs)
        cand = pairs.filter(
            pc.and_(pairs["usable"], pc.greater_equal(pc.abs(pairs["delta_sigma"]), args.thresh))
        )
        candidates.append(cand)

        usable = pairs["usable"].to_numpy()
        print(
            f"\n{len(pairs)} pairs ({usable.mean():.0%} usable); systematic floor eta = {eta:.3f}"
        )
        lo, med, hi = scale.min(), np.median(scale), scale.max()
        print(f"calibration scales: median {med:.4f}, range {lo:.4f}-{hi:.4f}")
        kinds = cand["kind"].to_numpy(zero_copy_only=False)
        fast = cand["fast"].to_numpy()
        for label, sel in (("dt < 1 day", fast), ("dt >= 1 day", ~fast)):
            k, c = np.unique(kinds[sel], return_counts=True)
            summary = ", ".join(f"{a} {b}" for a, b in zip(k, c, strict=True)) or "none"
            print(f"candidates (|delta| >= {args.thresh:g}), {label}: {summary}")
        del pairs
    if writer is None:
        raise ValueError("no bands to process")
    writer.close()
    pq.write_table(
        pa.concat_tables(candidates, promote_options="permissive"), out / "candidates.parquet"
    )
    print(f"-> {out}")


if __name__ == "__main__":
    main()
