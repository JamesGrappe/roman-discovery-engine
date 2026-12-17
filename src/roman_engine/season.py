"""Season mode: every image read once, registered, differenced, searched and measured.

    roman-season freeze --store <template store> --band F146 --work-dir data/work-1018 [--positions forced-positions-F146-all]
    roman-season run    --store <season store> --band F146 --work-dir data/work-1018 [--shard K/N] [--device auto]
    roman-season merge  --store <season store> --band F146 --work-dir data/work-1018 --tag=-season
    roman-season status --store <season store> --band F146 --work-dir data/work-1018 --tag=-season
    roman-season update --store <season store> --band F146 --work-dir data/work-1018 --tag=-season

The 1018 chain reads every image four or five times (roman-align's stars, refdiff's
reference and differences, scenediff's cutouts, blockref), which a streamed season cannot
afford. Here a finished run on a template subset (e.g. every 4th image: roman-align and
roman-refdiff's reference) is frozen, and every season image is then handled once:

1. freeze: the template's star catalogue (forcedvar.star_list: stars in >= MIN_STAR_IMAGES
   usable images, in roman-align's consensus frame), its registration quality limit
   (MAX_RMS_FACTOR x the median residual) and, optionally, the positions to measure
   (roman-forcedvar --make-positions) go to ``<work>/season-<band>/``. refdiff's reference
   (``<work>/refdiff-<band>/``) is used as it is.
2. run, per image (streamed, resumable, shardable for Kaggle like refdiff --shard): stars
   (align.find_stars), registration to the frozen catalogue (align.register: the image's
   corrected header and flux scale; usable as in roman-align), then one difference from the
   reference (refdiff.difference), its detections (refdiff.detections) and forced photometry
   at the frozen positions (refdiff.forced_at). Each image's results are one
   ``<work>/season-<band>/images/<name>.npz``, so new images (a survey in progress) only add
   files: nothing already done is read again.
3. merge: the per-image files become the tables the rest of the engine reads:
   ``align.parquet``, ``headers-aligned/``, ``timedomain/scales-<band>``,
   ``refdiff-det-<band><tag>``, ``refdiff-cands-<band><tag>`` (clustered one image at a time)
   and ``refdiff-forced-<band><tag>`` (for roman-forcedvar --source refdiff --tag <tag>).
   Merging appends: images not merged before are read in parts of PART_IMAGES, each written
   as ``timedomain/refdiff-forced-<band><tag>/part-NNNN.parquet`` (a season of 10^4 images
   is ~10^9 measurements, which no laptop holds at once) and
   ``<work>/season-<band>/det<tag>/part-NNNN.parquet``, recorded in
   ``<work>/season-<band>/merged<tag>.json`` after each part (resumable). The small tables
   (align, scales, aligned headers, detections, candidates) are rebuilt from all images each
   time. A store merged before parts existed (one refdiff-forced file) is redone in parts.
4. status: what MAST lists now for the store's program, detector and band against the store,
   the processed and the merged images. update: the store (mast.update_store, the selection
   recorded in its manifest), then run, then merge: one command for a survey in progress.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from astropy.io import fits

from roman_engine.align import MAX_RMS_FACTOR, MIN_FLUX_SCALE, find_stars, register
from roman_engine.image import exposure_header
from roman_engine.power import keep_awake
from roman_engine.refdiff import Grid, candidates, detections, difference, forced_at
from roman_engine.s3 import parse_image_key
from roman_engine.store import Store
from roman_engine.stream import map_streamed

FORCED_COLUMNS = ("flux", "flux_err", "flux_core", "flux_wide", "ref_flux")
PART_IMAGES = 200
ROW_GROUP = 500_000


def season_dir(work: Path, band: str) -> Path:
    return work / f"season-{band}"


def image_name(key: str) -> str:
    return Path(key).name.removesuffix(".asdf")


def freeze(args: argparse.Namespace) -> None:
    from roman_engine.forcedvar import star_list

    d = season_dir(args.work_dir, args.band)
    d.mkdir(parents=True, exist_ok=True)
    ref = args.work_dir / f"refdiff-{args.band}"
    if not (ref / "grid.json").exists():
        raise SystemExit(f"no refdiff reference in {ref}: run roman-refdiff (--template) on the template store first")
    root = Store.open(args.store).root
    ra, dec, flux, n = star_list(root, scaled=True)  # in the reference's flux system
    np.savez(d / "catalogue.npz", ra=ra, dec=dec, flux=flux, n_images=n)
    al = pq.read_table(root / "align.parquet").to_pydict()
    rms = np.array(al["rms_mas"])[np.array(al["ok"]) & (np.array(al["rms_mas"]) > 0)]
    meta = {"band": args.band, "template_store": str(args.store), "rms_limit_mas": float(MAX_RMS_FACTOR * np.median(rms))}
    if args.positions:
        src = root / "timedomain" / f"{args.positions}.parquet"
        shutil.copy2(src, d / "positions.parquet")
        meta["positions"] = args.positions
    (d / "season.json").write_text(json.dumps(meta, indent=1))
    print(f"frozen: {len(ra)} catalogue stars, rms limit {meta['rms_limit_mas']:.1f} mas"
          f"{', positions ' + args.positions if args.positions else ''} -> {d}")


def process(
    path: Path,
    cat: dict[str, np.ndarray],
    rms_limit: float,
    grid: Grid,
    ref_dir: Path,
    pos_ra: np.ndarray | None,
    pos_dec: np.ndarray | None,
    detector: str,
    device: str,
) -> dict[str, np.ndarray]:
    """One image, read once: registration row and header, detections, forced photometry."""
    stars = find_stars(path)
    h0 = exposure_header(path)
    h, row = register(h0, stars, cat["ra"], cat["dec"], cat["flux"])
    ii, cj = row.pop("_img_idx"), row.pop("_cat_idx")
    scale = float(np.median(stars["flux"][ii] / cat["flux"][cj])) if row["ok"] else np.nan
    row["flux_scale"] = scale
    row["usable"] = bool(row["ok"] and scale >= MIN_FLUX_SCALE and row["rms_mas"] <= rms_limit)
    row["mjd"] = float(h0["MJD-OBS"])
    out: dict[str, np.ndarray] = {"row": np.array(json.dumps(row)), "header": np.array(h.tostring(sep="\n"))}
    if not row["usable"]:
        return out
    d = difference(path, scale, row["mjd"], None, grid, ref_dir, h, device)
    for k, v in detections(*d, detector).items():
        out[f"det_{k}"] = v
    if pos_ra is not None:
        diff, err, ok, _, wcs, pred = d
        f = forced_at(diff, err, ok, wcs, pred, pos_ra, pos_dec)
        for k in FORCED_COLUMNS:
            out[f"forced_{k}"] = f[k].astype(np.float32)
    return out


def season_keys(store: Store, band: str) -> list[str]:
    return [k for k in store.manifest["exposures"] if parse_image_key(k).band == band]


def run(args: argparse.Namespace) -> None:
    d = season_dir(args.work_dir, args.band)
    meta = json.loads((d / "season.json").read_text())
    cat = dict(np.load(d / "catalogue.npz"))
    ref_dir = args.work_dir / f"refdiff-{args.band}"
    grid = Grid(**json.loads((ref_dir / "grid.json").read_text()))
    pos_ra = pos_dec = None
    if (d / "positions.parquet").exists() and not args.no_forced:
        pos = pq.read_table(d / "positions.parquet", columns=["ra", "dec"])
        pos_ra, pos_dec = pos["ra"].to_numpy(), pos["dec"].to_numpy()
    keys = season_keys(Store.open(args.store), args.band)
    keys = keys[: args.limit] if args.limit else keys
    out = d / "images"
    out.mkdir(exist_ok=True)
    todo = [i for i, k in enumerate(keys) if not (out / f"{image_name(k)}.npz").exists()]
    if args.shard:
        k_shard, n_shard = (int(v) for v in args.shard.split("/"))
        todo = [i for i in todo if i % n_shard == k_shard]
    device = "cpu"
    if args.device != "cpu":
        from roman_engine.fastdiff import device_for

        device = device_for(args.device)
    n_workers = min(args.workers, args.gpu_workers) if device == "cuda" else args.workers
    print(f"season pass: {len(todo)} of {len(keys)} images to do ({len(cat['ra'])} catalogue stars, "
          f"{0 if pos_ra is None else len(pos_ra)} positions, {args.detector} detector, {device}, {n_workers} workers)")
    t0 = time.perf_counter()
    with ProcessPoolExecutor(n_workers) as pool:
        done = map_streamed(
            pool,
            process,
            [keys[i] for i in todo],
            [(cat, meta["rms_limit_mas"], grid, ref_dir, pos_ra, pos_dec, args.detector, device)] * len(todo),
            args.raw_dir,
            2 * n_workers,
        )
        for n, r in done:
            name = image_name(keys[todo[n]])
            part = out / f"{name}.part.npz"
            np.savez_compressed(part, **r)
            part.replace(out / f"{name}.npz")
            if n % 20 == 0 or n == len(todo) - 1:
                row = json.loads(str(r["row"]))
                print(f"  {n + 1}/{len(todo)} {name}: {row['n_match']} matches, rms {row['rms_mas']:.1f} mas, "
                      f"scale {row['flux_scale']:.3f}{'' if row['usable'] else ' NOT USABLE'}, "
                      f"{len(r.get('det_ra', []))} detections  [{time.perf_counter() - t0:.0f} s]")
    print(f"season pass done  [{time.perf_counter() - t0:.0f} s]")


def _merge_state(d: Path, tag: str) -> tuple[Path, dict]:
    path = d / f"merged{tag}.json"
    return path, (json.loads(path.read_text()) if path.exists() else {"parts": []})


def _write_part(d: Path, td: Path, args: argparse.Namespace, keys: list[str], n_pos: int, part: int) -> int:
    """Detections and forced photometry of these images (usable ones) as part ``part``."""
    det, forced, ukeys, mjd = {}, {}, [], []
    for k in keys:
        with np.load(d / "images" / f"{image_name(k)}.npz") as r:
            row = json.loads(str(r["row"]))
            if not row["usable"]:
                continue
            j = len(ukeys)
            ukeys.append(k)
            mjd.append(row["mjd"])
            for f in r.files:
                if f.startswith("det_") and f != "det_coverage":
                    det.setdefault(f[4:], []).append(r[f])
                elif f.startswith("forced_"):
                    forced.setdefault(f[7:], []).append(r[f])
            det.setdefault("exposure", []).append(np.full(len(r["det_ra"]), j, dtype=np.int32))
    if not ukeys:
        return 0
    mjd = np.array(mjd)
    name = f"part-{part:04d}.parquet"
    cols = {k: np.concatenate(v) for k, v in det.items()}
    e = cols.pop("exposure")
    (d / f"det{args.tag}").mkdir(exist_ok=True)
    pq.write_table(
        pa.table({"exposure": pa.DictionaryArray.from_arrays(e, pa.array(ukeys)), "mjd": mjd[e], **cols}),
        d / f"det{args.tag}" / name,
    )
    if forced:
        flux = np.concatenate(forced["flux"])
        keep = np.isfinite(flux)
        pos = np.tile(np.arange(n_pos, dtype=np.int32), len(ukeys))[keep]
        ei = np.repeat(np.arange(len(ukeys), dtype=np.int32), n_pos)[keep]
        # Slim rows: ra, dec and kind stay in forced-positions-<band><tag> (forcedvar joins on position).
        out = pa.table(
            {
                "position": pos,
                "exposure": pa.DictionaryArray.from_arrays(ei, pa.array(ukeys)),
                "mjd": mjd[ei],
                **{c: np.concatenate(forced[c])[keep] for c in FORCED_COLUMNS},
            }
        )
        del forced
        # sorted by position: forcedvar reads ranges of positions, and each row group's
        # statistics then let it skip the rest of the part
        out = out.take(np.lexsort((mjd[ei], pos)))
        (td / f"refdiff-forced-{args.band}{args.tag}").mkdir(exist_ok=True)
        pq.write_table(out, td / f"refdiff-forced-{args.band}{args.tag}" / name, row_group_size=ROW_GROUP)
        return out.num_rows
    return 0


def merge(args: argparse.Namespace) -> None:
    d = season_dir(args.work_dir, args.band)
    store = Store.open(args.store)
    root, td = store.root, store.root / "timedomain"
    td.mkdir(exist_ok=True)
    keys = season_keys(store, args.band)
    have = [k for k in keys if (d / "images" / f"{image_name(k)}.npz").exists()]
    have = have[: args.max_images] if args.max_images else have
    state_path, state = _merge_state(d, args.tag)
    single = td / f"refdiff-forced-{args.band}{args.tag}.parquet"
    if not state["parts"] and single.exists():
        print(f"{single.name} was merged in one piece: redoing it in parts")
    done = {n for part in state["parts"] for n in part}
    new = [k for k in have if image_name(k) not in done]
    print(f"merging {len(new)} new of {len(have)} processed images ({len(keys)} in the store)")
    has_pos = (d / "positions.parquet").exists()
    n_pos = pq.read_metadata(d / "positions.parquet").num_rows if has_pos else 0
    t0 = time.perf_counter()
    for i in range(0, len(new), PART_IMAGES):
        chunk = new[i : i + PART_IMAGES]
        n_rows = _write_part(d, td, args, chunk, n_pos, len(state["parts"]))
        state["parts"].append([image_name(k) for k in chunk])
        state_path.write_text(json.dumps(state))
        print(f"  part {len(state['parts']) - 1}: {len(chunk)} images, {n_rows} forced measurements  "
              f"[{time.perf_counter() - t0:.0f} s]")
    if single.exists() and state["parts"]:
        single.unlink()

    # the small tables, from every merged image
    hdr_dir = root / "headers-aligned"
    hdr_dir.mkdir(exist_ok=True)
    rows = []
    merged = [k for k in have if image_name(k) in {n for part in state["parts"] for n in part}]
    for k in merged:
        with np.load(d / "images" / f"{image_name(k)}.npz") as r:
            row = json.loads(str(r["row"]))
            rows.append(row)
            out = hdr_dir / f"{image_name(k)}.hdr"
            if row["usable"] and not out.exists():
                fits.Header.fromstring(str(r["header"]), sep="\n").totextfile(out)
    table = {c: [row[c] for row in rows] for c in rows[0]}
    pq.write_table(pa.table({"exposure": merged, **table}), root / "align.parquet")
    pq.write_table(pa.table({"exposure": merged, "scale": table["flux_scale"]}), td / f"scales-{args.band}.parquet")
    ukeys = [k for k, row in zip(merged, rows, strict=True) if row["usable"]]
    print(f"{len(ukeys)} usable images of {len(merged)} merged; aligned headers in {hdr_dir}")

    det_parts = sorted((d / f"det{args.tag}").glob("part-*.parquet"))
    det = pa.concat_tables([pq.read_table(f) for f in det_parts])
    expo = det["exposure"].cast(pa.string()).to_numpy(zero_copy_only=False)
    index = {k: j for j, k in enumerate(ukeys)}
    e = np.array([index[k] for k in expo], dtype=np.int64)
    det = det.set_column(0, "exposure", pa.DictionaryArray.from_arrays(e.astype(np.int32), pa.array(ukeys)))
    pq.write_table(det, td / f"refdiff-det-{args.band}{args.tag}.parquet")
    mjd = np.array([row["mjd"] for row in rows if row["usable"]])
    cands, n_clusters = candidates(det["ra"].to_numpy(), det["dec"].to_numpy(), det["snr"].to_numpy(), e, mjd,
                                   args.min_images, incremental=True)
    pq.write_table(cands, td / f"refdiff-cands-{args.band}{args.tag}.parquet")
    print(f"{det.num_rows} detections -> {n_clusters} clusters, {cands.num_rows} candidates")
    if has_pos:
        pq.write_table(pq.read_table(d / "positions.parquet"), td / f"forced-positions-{args.band}{args.tag}.parquet")
        print(f"forced photometry: {len(state['parts'])} parts in {td / f'refdiff-forced-{args.band}{args.tag}'}")


def status(args: argparse.Namespace) -> dict:
    """Counts at each stage: listed on MAST now, in the store, processed, merged."""
    from roman_engine.mast import listed_images
    from roman_engine.s3 import anon_fs

    d = season_dir(args.work_dir, args.band)
    store = Store.open(args.store)
    src = store.manifest.get("source", {})
    keys = season_keys(store, args.band)
    known = set(store.manifest["exposures"])
    out = {"store": len(keys)}
    if src.get("archive") == "MAST":
        listed = listed_images(anon_fs(), src["program"], src["detector"], src["band"])
        seen = set()  # every image whose header roman-mast read, kept or not
        if (store.root / "exposures.parquet").exists():
            seen = set(pq.read_table(store.root / "exposures.parquet", columns=["key"])["key"].to_pylist())
        unseen = [im.key for im in listed if im.key not in seen]
        left_out = sum(im.key in seen and im.key not in known for im in listed)
        out["listed"], out["new"], out["left_out"] = len(listed), len(unseen), left_out
        print(f"MAST lists {len(listed)} program {src['program']} WFI{src['detector']:02d} {src['band']} images: "
              f"{len(unseen)} new since the store was updated, {left_out} left out by it (other field, "
              f"quality not OK, thinning)")
    processed = [k for k in keys if (d / "images" / f"{image_name(k)}.npz").exists()]
    _, state = _merge_state(d, args.tag)
    done = {n for part in state["parts"] for n in part}
    out["processed"] = len(processed)
    out["merged"] = sum(image_name(k) in done for k in keys)
    print(f"store {out['store']} images: {out['processed']} processed (roman-season run), {out['merged']} merged "
          f"(tag {args.tag}, {len(state['parts'])} parts)")
    return out


def update(args: argparse.Namespace) -> None:
    """Store from MAST (the selection in its manifest), then run, then merge."""
    from roman_engine.mast import update_store

    src = Store.open(args.store).manifest.get("source", {})
    if src.get("archive") != "MAST":
        raise SystemExit(f"{args.store} was not made by roman-mast: nothing to update from")
    new = update_store(args.store, src["program"], src["detector"], src["band"], src.get("field"),
                       src.get("every"), src.get("limit"))
    print(f"{new} new images in the store")
    run(args)
    merge(args)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=("freeze", "run", "merge", "status", "update"))
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--band", required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw-mast"))
    p.add_argument("--positions", help="freeze: a timedomain table of positions to measure (forced photometry)")
    p.add_argument("--no-forced", action="store_true", help="run: detections only")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--gpu-workers", type=int, default=2)
    p.add_argument("--device", default="cpu", help="cpu, cuda or auto")
    p.add_argument("--detector", choices=("sep", "tiles"), default="tiles")
    p.add_argument("--shard", help="run: K/N, images whose index %% N == K")
    p.add_argument("--limit", type=int, help="run: only the first N images (testing)")
    p.add_argument("--tag", default="-season", help="merge: suffix of the tables")
    p.add_argument("--min-images", type=int, default=4, help="merge: candidates seen in >= N images")
    p.add_argument("--max-images", type=int, help="merge: only the first N processed images (testing appends)")
    return p.parse_args()


@keep_awake
def main() -> None:
    args = parse_args()
    {"freeze": freeze, "run": run, "merge": merge, "status": status, "update": update}[args.action](args)


if __name__ == "__main__":
    main()
