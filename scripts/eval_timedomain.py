"""Score roman-timedomain candidates against simulation truth.

Truth: the per-exposure truth tables give each object's noiseless model flux in every exposure,
so the true change between two epochs is known. An object missing from an exposure's table
while its position is covered did not exist then (a supernova before explosion) and counts as
zero flux. A pair is truly variable if the model flux changes by more than TRUE_SIGMA of the
measurement error. (``realized_flux`` is not used: it carries photon noise in the *total* flux,
which makes bright static galaxies look variable against aperture errors.)

Reports precision by candidate kind, recall of truly variable pairs, and contact sheets of
(source epoch | target epoch) cutouts for false and true positives.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

from roman_engine.cutouts import asinh_to_uint8, stamp
from roman_engine.image import load_exposure
from roman_engine.s3 import parse_image_key
from roman_engine.sky import pairs_within, unit_vectors
from roman_engine.store import Store
from roman_engine.truth import load_truth

TRUE_SIGMA = 5.0
HOST_RADIUS_PX = 3.0
EVENT_MATCH_ARCSEC = 0.5
SHEET_STAMP = 48
SHEET_SCALE = 3
SHEET_ROWS = 12


def truth_flux_lookup(raw_dir: Path, exposures: list[str]) -> dict[str, dict[int, float]]:
    """exposure key -> {truth object_id: model flux} (on-chip and off-chip rows alike)."""
    out = {}
    for key in exposures:
        img = parse_image_key(key)
        t = load_truth(raw_dir / Path(img.truth_key).name)
        out[key] = dict(zip(t["object_id"].tolist(), t["flux"].tolist(), strict=True))
    return out


def transient_change(
    raw_dir: Path,
    src: np.ndarray,
    tgt: np.ndarray,
    xy_src: tuple[np.ndarray, np.ndarray],
    xy_tgt: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    """Per pair: largest |model flux(target) - model flux(source)| over truth transients within
    HOST_RADIUS_PX of the pair's position in either epoch (0 if none). A supernova on its host
    galaxy is matched to the brighter host, so the detection's own truth id misses it."""
    tables: dict[str, np.ndarray] = {}

    def transients(key: str) -> np.ndarray:
        if key not in tables:
            t = load_truth(raw_dir / Path(parse_image_key(key).truth_key).name)
            tables[key] = t[t["obj_type"] == "transient"]
        return tables[key]

    out = np.zeros(len(src))
    for i in range(len(src)):
        ts, tt = transients(src[i]), transients(tgt[i])
        near_s = np.hypot(ts["x"] - xy_src[0][i], ts["y"] - xy_src[1][i]) < HOST_RADIUS_PX
        near_t = np.hypot(tt["x"] - xy_tgt[0][i], tt["y"] - xy_tgt[1][i]) < HOST_RADIUS_PX
        for oid in set(ts["object_id"][near_s]) | set(tt["object_id"][near_t]):
            f_s = ts["flux"][ts["object_id"] == oid]
            f_t = tt["flux"][tt["object_id"] == oid]
            change = abs((f_t[0] if len(f_t) else 0.0) - (f_s[0] if len(f_s) else 0.0))
            out[i] = max(out[i], change)
    return out


def score_events(
    events: object,
    raw_dir: Path,
    exposures: list[str],
    src_xy: np.ndarray,
    src_exp: np.ndarray,
    detectable_pairs: np.ndarray,
    changed_radec: np.ndarray,
) -> None:
    """Event-level precision (events within EVENT_MATCH_ARCSEC of a truth transient, and of
    any truly changed candidate pair in ``changed_radec`` (n, 2)) and recall over detectable
    transients (truth transients near a truly variable usable pair)."""
    ids, ra, dec = [], [], []
    near_detectable: set[int] = set()
    for key in exposures:
        t = load_truth(raw_dir / Path(parse_image_key(key).truth_key).name)
        t = t[t["obj_type"] == "transient"]
        ids.append(t["object_id"])
        ra.append(t["ra"])
        dec.append(t["dec"])
        sel = np.flatnonzero(detectable_pairs & (src_exp == key))
        for x, y in src_xy[sel]:
            d = np.hypot(t["x"] - x, t["y"] - y)
            if len(d) and d.min() < HOST_RADIUS_PX:
                near_detectable.add(int(t["object_id"][d.argmin()]))
    ids_a, first = np.unique(np.concatenate(ids), return_index=True)
    t_xyz = unit_vectors(np.concatenate(ra)[first], np.concatenate(dec)[first])
    e_xyz = unit_vectors(events["ra"].to_numpy(), events["dec"].to_numpy())
    sep = np.degrees(np.arccos(np.clip(e_xyz @ t_xyz.T, -1.0, 1.0))) * 3600.0
    hit = sep.min(axis=1) <= EVENT_MATCH_ARCSEC
    found = set(ids_a[sep.argmin(axis=1)[hit]].tolist())
    kinds = events["kind"].to_numpy(zero_copy_only=False)
    print(
        f"\n== events ({len(hit)}): precision {hit.mean():.0%} (truth transient within "
        f'{EVENT_MATCH_ARCSEC:g}")'
    )
    ev_i, _, _ = pairs_within(
        events["ra"].to_numpy(),
        events["dec"].to_numpy(),
        changed_radec[:, 0],
        changed_radec[:, 1],
        EVENT_MATCH_ARCSEC,
    )
    changed = np.zeros(len(hit), dtype=bool)
    changed[ev_i] = True
    print(f"  any true change (truth flux change >= {TRUE_SIGMA:g} sigma within the radius)")
    print(f"  {'kind':>9}  {'n':>4}  {'transient':>9}  {'any change':>10}")
    for k in np.unique(kinds):
        s = kinds == k
        print(f"  {k:>9}  {s.sum():4d}  {hit[s].mean():>9.0%}  {changed[s].mean():>10.0%}")
    print(f"  {'all':>9}  {len(hit):4d}  {hit.mean():>9.0%}  {changed.mean():>10.0%}")
    print(
        f"  detectable transients found as an event: {len(found & near_detectable)} of "
        f"{len(near_detectable)}"
    )


def sheet(
    rows: list[tuple[str, int, str, float, float]],
    objs_xy: dict[int, tuple[str, float, float]],
    raw_dir: Path,
    path: Path,
) -> None:
    """One line per pair: source-epoch cutout | target-epoch cutout, labelled."""
    cache: dict[str, tuple[np.ndarray, float]] = {}

    def cut(key: str, x: float, y: float) -> np.ndarray:
        if key not in cache:
            import sep

            exp = load_exposure(raw_dir / Path(key).name)
            bkg = sep.Background(exp.sci, mask=exp.dq != 0)
            cache[key] = (exp.sci - bkg.back(), bkg.globalrms)
        data, rms = cache[key]
        s = stamp(data, x, y, SHEET_STAMP)
        if s.shape != (SHEET_STAMP, SHEET_STAMP):
            s = np.zeros((SHEET_STAMP, SHEET_STAMP), np.float32)
        return asinh_to_uint8(s, rms)

    size = SHEET_STAMP * SHEET_SCALE
    cols = 2
    rows = rows[: SHEET_ROWS * cols]
    n_lines = -(-len(rows) // cols)
    img = Image.new("L", (cols * (2 * size + 260), n_lines * (size + 4)), 25)
    draw = ImageDraw.Draw(img)
    for i, (tgt_key, det, label, xt, yt) in enumerate(rows):
        src_key, xs, ys = objs_xy[det]
        r, c = divmod(i, cols)
        x0, y0 = c * (2 * size + 260), r * (size + 4)
        for j, (k, xx, yy) in enumerate(((src_key, xs, ys), (tgt_key, xt, yt))):
            tile = Image.fromarray(cut(k, xx, yy)).resize((size, size), Image.Resampling.NEAREST)
            img.paste(tile, (x0 + j * size, y0))
        for li, line in enumerate(label.split("\n")):
            draw.text((x0 + 2 * size + 6, y0 + 4 + 14 * li), line, fill=235)
    img.save(path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=Path("store"))
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--out-dir", type=Path, default=Path("out/timedomain"))
    p.add_argument("--thresh", type=float, default=6.0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    store = Store.open(args.store)
    pairs = pq.read_table(store.root / "timedomain" / "pairs.parquet")
    objs = store.objects(
        ["exposure", "x", "y", "ra", "dec", "truth_object_id", "truth_type", "snr_auto"]
    )
    det_id = objs["det_id"].to_numpy()
    row = np.searchsorted(det_id, pairs["det_id"].to_numpy())
    tid = objs["truth_object_id"].to_numpy()[row]
    ttype = np.asarray(objs["truth_type"].to_pylist())[row]

    src = pairs["source_exposure"].combine_chunks().cast("string").to_numpy(zero_copy_only=False)
    tgt = pairs["target_exposure"].combine_chunks().cast("string").to_numpy(zero_copy_only=False)
    lookup = truth_flux_lookup(args.raw_dir, store.manifest["exposures"])
    rf_src = np.array([lookup[s].get(int(t), 0.0) for s, t in zip(src, tid, strict=True)])
    rf_tgt = np.array([lookup[g].get(int(t), 0.0) for g, t in zip(tgt, tid, strict=True)])
    static = (tid >= 0) & (ttype != "transient") & (rf_src > 0)
    ratio = rf_tgt[static] / rf_src[static]
    print(
        f"model-flux ratio target/source for static objects: median {np.median(ratio):.4f}, "
        f"p1-p99 {np.percentile(ratio, 1):.4f}-{np.percentile(ratio, 99):.4f}"
    )

    usable = pairs["usable"].to_numpy()
    sigma = np.hypot(pairs["err_src"].to_numpy(), pairs["err_tgt"].to_numpy())
    xy_src = (objs["x"].to_numpy()[row], objs["y"].to_numpy()[row])
    xy_tgt = (pairs["x_tgt"].to_numpy(), pairs["y_tgt"].to_numpy())
    sn_change = transient_change(args.raw_dir, src, tgt, xy_src, xy_tgt)
    true_change = np.maximum(np.abs(rf_tgt - rf_src), sn_change) / sigma
    truly_variable = true_change >= TRUE_SIGMA
    delta = pairs["delta_sigma"].to_numpy()
    cand = usable & (np.abs(delta) >= args.thresh)
    kind = pairs["kind"].to_numpy(zero_copy_only=False)
    fast = pairs["fast"].to_numpy()

    print(
        f"{len(pairs)} pairs, {usable.sum()} usable, "
        f"{cand.sum()} candidates (|delta| >= {args.thresh:g})"
    )
    print(
        f"truly variable usable pairs (truth |d model flux| >= {TRUE_SIGMA:g} sigma): "
        f"{(truly_variable & usable).sum()}, of which transients "
        f"{(truly_variable & usable & (ttype == 'transient')).sum()}"
    )

    print(f"\n{'':>10} {'kind':>11} {'n':>5} {'transient':>10} {'truly var':>10} {'unmatched':>10}")
    for label, sel_t in (("dt<1d", fast), ("dt>=1d", ~fast)):
        for k in ("appeared", "vanished", "brightened", "faded"):
            sel = cand & sel_t & (kind == k)
            if sel.any():
                print(
                    f"{label:>10} {k:>11} {sel.sum():>5} "
                    f"{(ttype[sel] == 'transient').mean():>10.0%} "
                    f"{truly_variable[sel].mean():>10.0%} {(tid[sel] < 0).mean():>10.0%}"
                )
    slow = cand & ~fast
    precision = truly_variable[slow].mean()
    print(f"\nprecision (dt>=1d candidates that are truly variable): {precision:.0%}")
    tv = truly_variable & usable & ~fast
    recall = cand[tv].mean()
    print(f"recall of truly variable dt>=1d pairs: {recall:.0%} ({cand[tv].sum()}/{tv.sum()})")
    obj_found = np.unique(tid[slow & truly_variable])
    obj_all = np.unique(tid[tv])
    print(f"unique variable objects found: {len(obj_found)} of {len(obj_all)}")
    print("threshold sweep (dt >= 1 day):")
    for thr in (5.0, 6.0, 7.0, 8.0, 10.0):
        c = usable & (np.abs(delta) >= thr) & ~fast
        f_alarm = (usable & (np.abs(delta) >= thr) & fast).sum()
        n_obj = len(np.unique(tid[c & truly_variable]))
        print(
            f"  |delta| >= {thr:>4g}: {c.sum():4d} candidates, precision "
            f"{truly_variable[c].mean():.0%}, pair recall {c[tv].mean():.0%}, "
            f"objects {n_obj}, fast-pair false alarms {f_alarm}"
        )
    for lo, hi in ((5, 10), (10, 25), (25, 1e9)):
        s = tv & (true_change >= lo) & (true_change < hi)
        r = cand[s].mean() if s.any() else float("nan")
        print(f"  recall at true change {lo}-{hi:g} sigma: {r:.0%} (n={s.sum()})")

    false_pos = np.flatnonzero(cand & ~truly_variable)
    print(
        f"\nfalse positives: {len(false_pos)}; truth types "
        + str(dict(zip(*np.unique(ttype[false_pos], return_counts=True), strict=True)))
    )
    print(
        f"  median |delta| FP {np.median(np.abs(delta[false_pos])):.1f} vs TP "
        f"{np.median(np.abs(delta[cand & truly_variable])):.1f}; "
        f"median source S/N FP {np.median(objs['snr_auto'].to_numpy()[row][false_pos]):.0f}"
    )

    events_path = store.root / "timedomain" / "events.parquet"
    if events_path.exists():
        score_events(
            pq.read_table(events_path),
            args.raw_dir,
            store.manifest["exposures"],
            np.c_[objs["x"].to_numpy()[row], objs["y"].to_numpy()[row]],
            src,
            ~fast & usable & truly_variable,
            np.c_[objs["ra"].to_numpy()[row], objs["dec"].to_numpy()[row]][
                cand & ~fast & truly_variable
            ],
        )
    tv_static = cand & ~fast & truly_variable & (ttype != "transient")
    types, counts = np.unique(ttype[tv_static], return_counts=True)
    print(
        "  truly changed non-transient candidates by truth type: "
        + ", ".join(f"{t or 'unmatched'} {c}" for t, c in zip(types, counts, strict=True))
        + f" ({len(np.unique(tid[tv_static]))} objects)"
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    xs, ys = objs["x"].to_numpy(), objs["y"].to_numpy()
    exp_all = objs["exposure"].combine_chunks().cast("string").to_numpy(zero_copy_only=False)
    objs_xy = {int(d): (str(exp_all[i]), float(xs[i]), float(ys[i])) for i, d in enumerate(det_id)}
    xt, yt = pairs["x_tgt"].to_numpy(), pairs["y_tgt"].to_numpy()
    dt = pairs["dt_days"].to_numpy()
    for name, idx in (
        ("false_positives", false_pos),
        ("true_positives", np.flatnonzero(cand & truly_variable)),
    ):
        idx = idx[np.argsort(-np.abs(delta[idx]))]
        rows = [
            (
                str(tgt[i]),
                int(pairs["det_id"][i].as_py()),
                f"{kind[i]}  d={delta[i]:+.0f}sig\ndt={dt[i]:+.0f}d  {ttype[i] or 'unmatched'}\n"
                f"true {true_change[i]:.0f}sig",
                float(xt[i]),
                float(yt[i]),
            )
            for i in idx
        ]
        sheet(rows, objs_xy, args.raw_dir, args.out_dir / f"{name}.png")
        print(f"-> {args.out_dir / (name + '.png')}")


if __name__ == "__main__":
    main()
