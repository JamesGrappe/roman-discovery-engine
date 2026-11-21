"""Queries over a built store, rendered as contact sheets for visual triage.

roman-triage --model pca64-H158 similar 1234
roman-triage --model pca64-H158 anomalies --top-k 48
roman-triage events --top-k 20      (needs raw images: ingest with --keep-raw)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import sep
from astropy.wcs import WCS
from PIL import Image, ImageDraw

from roman_engine.concentration import read_concentration
from roman_engine.cutouts import asinh_to_uint8, stamp
from roman_engine.embed import read_embeddings
from roman_engine.groups import REPEAT_RADIUS_ARCSEC
from roman_engine.image import load_exposure
from roman_engine.index import read_neighbors, read_scores
from roman_engine.sky import unit_vectors
from roman_engine.store import Store

SHEET_COLS = 8
SHEET_SCALE = 3
LABEL_H = 14


def find_similar(
    store: Store, model: str, det_id: int, top_k: int, drop_repeats: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest neighbours of ``det_id`` from the precomputed lists: (det_ids, cosine distances).

    ``drop_repeats`` removes other observations of the query's own sky position (within
    REPEAT_RADIUS_ARCSEC), so results are other objects rather than the same one re-imaged.
    """
    ids_sorted, _ = read_embeddings(store, model)
    row = int(np.searchsorted(ids_sorted, det_id))
    if row >= len(ids_sorted) or ids_sorted[row] != det_id:
        raise KeyError(f"det_id {det_id} has no {model} embedding")
    rec = read_neighbors(store, model, np.array([row]))[0]
    ids, dist = rec["ids"].astype(np.int64), rec["dist"].astype(np.float32)
    if drop_repeats:
        pos = _rows(store, np.concatenate([[det_id], ids]), ["ra", "dec"])
        xyz = unit_vectors(pos["ra"].to_numpy(), pos["dec"].to_numpy())
        sep = np.degrees(np.arccos(np.clip(xyz[1:] @ xyz[0], -1.0, 1.0))) * 3600.0
        keep = sep > REPEAT_RADIUS_ARCSEC
        ids, dist = ids[keep], dist[keep]
    if top_k > len(ids):
        raise ValueError(f"top_k={top_k} exceeds the {len(ids)} stored neighbours available")
    return ids[:top_k], dist[:top_k]


def find_similar_deeper(
    store: Store, model: str, det_id: int, top_k: int, min_snr: float
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest neighbours of ``det_id`` among objects with ``snr_auto >= min_snr``, by exact
    search over the embeddings at query time: (det_ids, cosine distances).

    The stored lists cannot answer this: embedding neighbours share the query's depth almost
    exactly (median |dlog S/N| 0.03), so a faint query's top 32 contain no bright objects.
    Searching only the bright subset asks "what does this faint thing look like when seen
    clearly?". Other detections of the query's own sky position are excluded. For S/N 10-20
    galaxies searched against S/N >= 50, the CNN's bright neighbours have 0.36x the disk-size
    spread of random bright galaxies (PCA 0.48; scripts/eval_deeper.py).
    """
    ids_sorted, vectors = read_embeddings(store, model)
    row = int(np.searchsorted(ids_sorted, det_id))
    if row >= len(ids_sorted) or ids_sorted[row] != det_id:
        raise KeyError(f"det_id {det_id} has no {model} embedding")
    scores = read_scores(store, model)
    if not np.array_equal(scores["det_id"].to_numpy(), ids_sorted):
        raise ValueError("scores and embeddings do not cover the same det_ids")
    group = scores["group"].to_numpy()
    snr = _rows(store, ids_sorted, ["snr_auto"])["snr_auto"].to_numpy()
    cand = np.flatnonzero((snr >= min_snr) & (group != group[row]))
    if top_k > len(cand):
        raise ValueError(f"top_k={top_k} exceeds the {len(cand)} objects with S/N >= {min_snr}")
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    dist = 1.0 - unit[cand] @ unit[row]
    best = np.argsort(dist, kind="stable")[:top_k]
    return ids_sorted[cand[best]], dist[best]


def find_anomalies(
    store: Store,
    model: str,
    top_k: int,
    score: str = "anomaly_peer",
    min_snr: float = 0.0,
    include_bright: bool = False,
    galaxies_only: bool = False,
    keep_repeats: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Highest anomaly scores among objects with ``snr_auto >= min_snr``: (det_ids, scores),
    most anomalous first. Bright sources and detections in their halos are excluded unless
    ``include_bright``: they are mostly diffraction spikes and saturation structure.
    ``galaxies_only`` also drops point-like sources (``roman-concentration``), which otherwise
    fill the list as soon as stars are rarer than galaxies in the embedding. Each sky position
    appears once, at its highest-scoring detection, unless ``keep_repeats``: an odd object seen
    in 20 exposures would otherwise fill a page by itself."""
    scores = read_scores(store, model)
    det_ids = scores["det_id"].to_numpy()
    rows = _rows(store, det_ids, ["snr_auto", "bright_source", "near_bright"])
    keep = pc.greater_equal(rows["snr_auto"], min_snr)
    if not include_bright:
        flagged = pc.or_(rows["bright_source"], rows["near_bright"])
        keep = pc.and_(keep, pc.invert(flagged))
    if galaxies_only:
        conc = read_concentration(store)
        point = conc["point_like"].to_numpy()[np.searchsorted(conc["det_id"].to_numpy(), det_ids)]
        keep = pc.and_(keep, pa.array(~point))
    scores = scores.filter(keep)
    order = pc.sort_indices(scores, sort_keys=[(score, "descending")]).to_numpy()
    if not keep_repeats:
        group = scores["group"].to_numpy()[order]
        order = order[np.sort(np.unique(group, return_index=True)[1])]
    top = scores.take(pa.array(order[:top_k]))
    return top["det_id"].to_numpy(), top[score].to_numpy()


def _rows(store: Store, det_ids: np.ndarray, columns: list[str]) -> pa.Table:
    """Object rows for ``det_ids``, in the given order."""
    objs = store.objects(columns)
    pos = np.searchsorted(objs["det_id"].to_numpy(), det_ids)
    return objs.take(pa.array(pos))


def contact_sheet(store: Store, det_ids: np.ndarray, labels: list[str], path: Path) -> None:
    objs = _rows(store, det_ids, ["band", "stamp_shard", "stamp_index"])
    bands = objs["band"].to_pylist()
    if len(set(bands)) != 1:
        raise ValueError("contact sheet mixes bands")
    stamps = store.read_stamps(
        bands[0], objs["stamp_shard"].to_numpy(), objs["stamp_index"].to_numpy()
    )
    s = store.stamp_size * SHEET_SCALE
    rows = -(-len(det_ids) // SHEET_COLS)
    sheet = Image.new("L", (SHEET_COLS * (s + 4), rows * (s + LABEL_H + 4)), 30)
    draw = ImageDraw.Draw(sheet)
    for i, (st, label) in enumerate(zip(stamps, labels, strict=True)):
        r, c = divmod(i, SHEET_COLS)
        x0, y0 = c * (s + 4), r * (s + LABEL_H + 4)
        tile = Image.fromarray(asinh_to_uint8(st.astype(np.float32), noise=1.0))
        sheet.paste(tile.resize((s, s), Image.Resampling.NEAREST), (x0, y0 + LABEL_H))
        draw.text((x0 + 2, y0 + 1), label, fill=235)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


EVENT_STAMP = 48
EVENT_SCALE = 2
EVENT_MAX_EPOCHS = 8
EVENT_LABEL_W = 170


def north_up_cutout(
    wcs: WCS, data: np.ndarray, rms: float, ra: float, dec: float
) -> Image.Image | None:
    """EVENT_STAMP-pixel cutout at (ra, dec), rotated north-up and mirrored east-left, so that
    epochs taken at different telescope rolls line up by eye. None if too near the edge."""
    x, y = (float(v) for v in wcs.world_to_pixel_values(ra, dec))
    big = int(np.ceil(EVENT_STAMP * np.sqrt(2.0) / 2.0)) * 2
    st = stamp(data, x, y, big)
    if st.shape != (big, big):
        return None
    step = 1.0 / 3600.0
    nx, ny = (
        float(v) - p for v, p in zip(wcs.world_to_pixel_values(ra, dec + step), (x, y), strict=True)
    )
    ex, ey = (
        float(v) - p
        for v, p in zip(
            wcs.world_to_pixel_values(ra + step / np.cos(np.radians(dec)), dec), (x, y), strict=True
        )
    )
    # The displayed image has FITS +y up, so a counter-clockwise rotation as viewed is a
    # counter-clockwise rotation in FITS pixel coordinates.
    angle = 90.0 - np.degrees(np.arctan2(ny, nx))
    img = Image.fromarray(asinh_to_uint8(st, rms)).rotate(angle, Image.Resampling.BILINEAR)
    c = np.radians(angle)
    if ex * np.cos(c) - ey * np.sin(c) > 0:  # east ended up on the right: mirror it left
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    lo = (big - EVENT_STAMP) // 2
    return img.crop((lo, lo, lo + EVENT_STAMP, lo + EVENT_STAMP))


def event_sheet(
    store: Store, top_k: int, raw_dir: Path, path: Path, include_unconfirmed: bool = False
) -> list[str]:
    """One row per event (largest change first): the event position cut from every epoch's
    image, in date order, labelled with MJD and forced-photometry S/N. Only ``confirmed``
    events (see roman-events) unless ``include_unconfirmed``."""
    td = store.root / "timedomain"
    events = pq.read_table(td / "events.parquet")
    lc = pq.read_table(td / "lightcurves.parquet")
    ranked = np.argsort(-events["max_abs_delta"].to_numpy())
    if not include_unconfirmed:
        ranked = ranked[events["confirmed"].to_numpy()[ranked]]
    order = ranked[:top_k]
    lc_ev = lc["event_id"].to_numpy()
    requests: dict[str, list[tuple[int, int]]] = {}
    rows = []
    for r, e in enumerate(order):
        sel = np.flatnonzero(lc_ev == events["event_id"][int(e)].as_py())
        if len(sel) > EVENT_MAX_EPOCHS:
            sel = sel[np.linspace(0, len(sel) - 1, EVENT_MAX_EPOCHS).round().astype(int)]
        rows.append(sel)
        for c, i in enumerate(sel):
            requests.setdefault(lc["exposure"][int(i)].as_py(), []).append((r, c))

    size = EVENT_STAMP * EVENT_SCALE
    width = EVENT_LABEL_W + EVENT_MAX_EPOCHS * (size + 4)
    sheet = Image.new("L", (width, len(order) * (size + 18)), 25)
    draw = ImageDraw.Draw(sheet)
    ra, dec = events["ra"].to_numpy(), events["dec"].to_numpy()
    for key, cells in requests.items():  # one image in memory at a time
        exp = load_exposure(raw_dir / Path(key).name)
        bkg = sep.Background(exp.sci, mask=exp.dq != 0)
        data, rms = exp.sci - bkg.back(), bkg.globalrms
        for r, c in cells:
            e = int(order[r])
            tile = north_up_cutout(exp.wcs, data, rms, float(ra[e]), float(dec[e]))
            if tile is None:
                continue
            tile = tile.resize((size, size), Image.Resampling.NEAREST)
            x0, y0 = EVENT_LABEL_W + c * (size + 4), r * (size + 18)
            sheet.paste(tile, (x0, y0 + 16))
            i = int(rows[r][c])
            sn = lc["flux"][i].as_py() / lc["err"][i].as_py()
            draw.text((x0 + 2, y0 + 2), f"{lc['mjd'][i].as_py():.0f}  {sn:+.0f}sig", fill=235)
    labels = []
    for r, e in enumerate(order):
        ev = events.slice(int(e), 1).to_pylist()[0]
        lines = [
            f"event {ev['event_id']}  {ev['kind']}",
            f"max |d| {ev['max_abs_delta']:.0f} sig",
            f"{ev['n_epochs']} epochs",
            f"{ev['ra']:.5f} {ev['dec']:+.5f}",
        ]
        for li, line in enumerate(lines):
            draw.text((4, r * (size + 18) + 20 + 14 * li), line, fill=235)
        labels.append("  ".join(lines))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return labels


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=Path("store"))
    p.add_argument("--model", help="embedding model (similar / anomalies)")
    p.add_argument("--out-dir", type=Path, default=Path("out/triage"))
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    sub = p.add_subparsers(dest="query", required=True)
    sim = sub.add_parser("similar")
    sim.add_argument("det_id", type=int)
    sim.add_argument("--top-k", type=int, default=23)
    sim.add_argument("--keep-repeats", action="store_true")
    sim.add_argument(
        "--min-snr",
        type=float,
        help="search only objects at least this deep (live exact search, not the stored lists)",
    )
    an = sub.add_parser("anomalies")
    an.add_argument("--top-k", type=int, default=48)
    an.add_argument(
        "--score", choices=["anomaly_peer", "anomaly_rel", "anomaly_knn"], default="anomaly_peer"
    )
    an.add_argument("--min-snr", type=float, default=0.0)
    an.add_argument("--include-bright", action="store_true")
    an.add_argument("--galaxies-only", action="store_true")
    an.add_argument("--keep-repeats", action="store_true", help="list every detection")
    ev = sub.add_parser("events")
    ev.add_argument("--top-k", type=int, default=20)
    ev.add_argument("--include-unconfirmed", action="store_true")
    args = p.parse_args()
    if args.query != "events" and args.model is None:
        p.error(f"{args.query} needs --model")
    return args


def main() -> None:
    args = parse_args()
    store = Store.open(args.store)
    if args.query == "events":
        path = args.out_dir / "events.png"
        labels = event_sheet(store, args.top_k, args.raw_dir, path, args.include_unconfirmed)
        for label in labels:
            print(f"  {label}")
        print(f"-> {path}")
        return
    if args.query == "similar":
        if args.min_snr is None:
            ids, dist = find_similar(
                store, args.model, args.det_id, args.top_k, drop_repeats=not args.keep_repeats
            )
        else:
            ids, dist = find_similar_deeper(
                store, args.model, args.det_id, args.top_k, args.min_snr
            )
        ids = np.concatenate([[args.det_id], ids])
        labels = [f"Q {args.det_id}"] + [
            f"{i} d={d:.3f}" for i, d in zip(ids[1:], dist, strict=True)
        ]
        path = args.out_dir / f"similar_{args.det_id}.png"
    else:
        ids, score = find_anomalies(
            store,
            args.model,
            args.top_k,
            args.score,
            args.min_snr,
            args.include_bright,
            args.galaxies_only,
            args.keep_repeats,
        )
        labels = [f"{i} s={v:.3f}" for i, v in zip(ids, score, strict=True)]
        path = args.out_dir / f"anomalies_{args.score}_snr{args.min_snr:g}.png"
    for label in labels:
        print(f"  {label}")
    contact_sheet(store, ids, labels, path)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
