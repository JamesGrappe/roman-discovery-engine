"""Group time-domain candidates into sky-position events with multi-epoch light curves.

    roman-events --store store

A single supernova shows up as several candidate pairs: both directions of each epoch pair,
and every pair of epochs that bracket it. This clusters candidate positions within
EVENT_RADIUS_ARCSEC into events, then collects every forced measurement at that position (each
detection's own-epoch flux and its fluxes in every covering exposure) into a light curve.

Writes ``store/timedomain/``:

    events.parquet       event_id, ra, dec, n_candidates, max_abs_delta, n_epochs,
                         first_mjd, last_mjd, peak_flux, floor_flux, amplitude_sigma, kind
    lightcurves.parquet  event_id, exposure, mjd, flux, err (one row per exposure; median when
                         several detections measure the same exposure)

``kind`` compares epochs with each other, not with zero, because forced fluxes include any
host galaxy's light: "transient" (peak strictly between the first and last epochs and
>= CHANGE_SIGMA above both), "new" (last epoch >= CHANGE_SIGMA above the first), "gone" (the
reverse), else "variable".
"""

from __future__ import annotations

import argparse
from pathlib import Path

import faiss
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from roman_engine.groups import unit_vectors
from roman_engine.s3 import anon_fs, observation_dates, parse_image_key
from roman_engine.store import Store

EVENT_RADIUS_ARCSEC = 0.4
CHANGE_SIGMA = 5.0


def cluster(xyz: np.ndarray, radius_arcsec: float) -> np.ndarray:
    """Friends-of-friends labels for unit vectors linked within ``radius_arcsec``."""
    n = len(xyz)
    parent = np.arange(n)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    index = faiss.IndexFlatL2(3)
    index.add(xyz.astype(np.float32))
    chord = 2.0 * np.sin(np.radians(radius_arcsec / 3600.0) / 2.0)
    lims, _, nbrs = index.range_search(xyz.astype(np.float32), float(chord**2) * 1.0001)
    for i in range(n):
        for j in nbrs[lims[i] : lims[i + 1]]:
            ri, rj = find(i), find(int(j))
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)
    return np.array([find(i) for i in range(n)])


def classify_lightcurve(
    flux: np.ndarray, err: np.ndarray, early: np.ndarray, late: np.ndarray
) -> str:
    """Classify by *differences* between epochs, not absolute S/N: forced fluxes include any
    host galaxy's light, so "absent" means "at the host baseline", not "zero"."""
    f_early, f_late = float(np.median(flux[early])), float(np.median(flux[late]))
    e_early, e_late = float(np.median(err[early])), float(np.median(err[late]))
    peak = int(np.argmax(flux))
    above_early = (flux[peak] - f_early) / np.hypot(err[peak], e_early)
    above_late = (flux[peak] - f_late) / np.hypot(err[peak], e_late)
    rise = (f_late - f_early) / np.hypot(e_early, e_late)
    if not early[peak] and not late[peak] and min(above_early, above_late) >= CHANGE_SIGMA:
        return "transient"
    if rise >= CHANGE_SIGMA:
        return "new"
    if rise <= -CHANGE_SIGMA:
        return "gone"
    return "variable"


def exposure_mjd(store: Store, raw_dir: Path) -> dict[str, float]:
    fs = anon_fs()
    dates: dict[str, np.ndarray] = {}
    out = {}
    for key in store.manifest["exposures"]:
        img = parse_image_key(key)
        if img.survey not in dates:
            dates[img.survey] = observation_dates(fs, img.survey, raw_dir)
        out[key] = float(dates[img.survey][img.visit])
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=Path("store"))
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    store = Store.open(args.store)
    td = store.root / "timedomain"
    cand = pq.read_table(td / "candidates.parquet")
    cand = cand.filter(pc.invert(cand["fast"]))
    pairs = pq.read_table(
        td / "pairs.parquet",
        columns=[
            "det_id",
            "source_exposure",
            "target_exposure",
            "flux_src",
            "err_src",
            "flux_tgt",
            "err_tgt",
            "usable",
        ],
    )
    pairs = pairs.filter(pairs["usable"])
    objs = store.objects(["ra", "dec"])
    det_id = objs["det_id"].to_numpy()
    ra, dec = objs["ra"].to_numpy(), objs["dec"].to_numpy()

    c_rows = np.searchsorted(det_id, cand["det_id"].to_numpy())
    c_xyz = unit_vectors(ra[c_rows], dec[c_rows])
    labels = cluster(c_xyz, EVENT_RADIUS_ARCSEC)
    event_ids, event_of_cand = np.unique(labels, return_inverse=True)
    n_events = len(event_ids)
    delta = cand["delta_sigma"].to_numpy()

    centre = np.zeros((n_events, 3))
    np.add.at(centre, event_of_cand, c_xyz)
    centre /= np.linalg.norm(centre, axis=1, keepdims=True)

    # Every detection (any epoch) within the event radius of an event centre contributes its
    # pairs' measurements to that event's light curve.
    all_xyz = unit_vectors(ra, dec).astype(np.float32)
    index = faiss.IndexFlatL2(3)
    index.add(all_xyz)
    chord = 2.0 * np.sin(np.radians(EVENT_RADIUS_ARCSEC / 3600.0) / 2.0)
    lims, _, members = index.range_search(centre.astype(np.float32), float(chord**2))
    member_event = np.repeat(np.arange(n_events), np.diff(lims.astype(np.int64)))
    det_event = dict(zip(det_id[members].tolist(), member_event.tolist(), strict=False))

    p_det = pairs["det_id"].to_numpy()
    in_event = np.array([d in det_event for d in p_det.tolist()])
    sub = pairs.filter(pa.array(in_event))
    ev = np.array([det_event[d] for d in sub["det_id"].to_numpy().tolist()])
    rows = {
        "event_id": np.concatenate([ev, ev]),
        "exposure": np.concatenate(
            [
                sub["source_exposure"].combine_chunks().cast(pa.string()).to_numpy(False),
                sub["target_exposure"].combine_chunks().cast(pa.string()).to_numpy(False),
            ]
        ),
        "flux": np.concatenate([sub["flux_src"].to_numpy(), sub["flux_tgt"].to_numpy()]),
        "err": np.concatenate([sub["err_src"].to_numpy(), sub["err_tgt"].to_numpy()]),
    }
    mjd = exposure_mjd(store, args.raw_dir)
    lc = (
        pa.table(rows)
        .group_by(["event_id", "exposure"])
        .aggregate([("flux", "approximate_median"), ("err", "approximate_median")])
        .rename_columns(["event_id", "exposure", "flux", "err"])
    )
    lc = lc.append_column(
        "mjd", pa.array([mjd[e] for e in lc["exposure"].to_pylist()], pa.float64())
    ).sort_by([("event_id", "ascending"), ("mjd", "ascending")])

    out = {
        k: []
        for k in (
            "n_epochs",
            "first_mjd",
            "last_mjd",
            "peak_flux",
            "floor_flux",
            "amplitude_sigma",
            "kind",
        )
    }
    lc_ev = lc["event_id"].to_numpy()
    lc_f, lc_e, lc_t = lc["flux"].to_numpy(), lc["err"].to_numpy(), lc["mjd"].to_numpy()
    for e in range(n_events):
        sel = lc_ev == e
        f, err, t = lc_f[sel], lc_e[sel], lc_t[sel]
        hi, lo = int(np.argmax(f)), int(np.argmin(f))
        epochs = np.unique(np.round(t))
        early, late = t <= epochs.min() + 0.5, t >= epochs.max() - 0.5
        kind = classify_lightcurve(f, err, early, late)
        out["n_epochs"].append(len(epochs))
        out["first_mjd"].append(t.min())
        out["last_mjd"].append(t.max())
        out["peak_flux"].append(f[hi])
        out["floor_flux"].append(f[lo])
        out["amplitude_sigma"].append((f[hi] - f[lo]) / np.hypot(err[hi], err[lo]))
        out["kind"].append(kind)

    max_abs = np.zeros(n_events)
    np.maximum.at(max_abs, event_of_cand, np.abs(delta))
    events = pa.table(
        {
            "event_id": np.arange(n_events),
            "ra": np.degrees(np.arctan2(centre[:, 1], centre[:, 0])) % 360.0,
            "dec": np.degrees(np.arcsin(centre[:, 2])),
            "n_candidates": np.bincount(event_of_cand, minlength=n_events),
            "max_abs_delta": max_abs,
            **out,
        }
    )
    pq.write_table(events, td / "events.parquet")
    pq.write_table(lc, td / "lightcurves.parquet")
    kinds, counts = np.unique(np.asarray(out["kind"]), return_counts=True)
    print(
        f"{cand.num_rows} candidates -> {n_events} events "
        f"({', '.join(f'{k} {c}' for k, c in zip(kinds, counts, strict=True))}); "
        f"median {np.median(out['n_epochs']):.0f} epochs per light curve -> {td}"
    )


if __name__ == "__main__":
    main()
