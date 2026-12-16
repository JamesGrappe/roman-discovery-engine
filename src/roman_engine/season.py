"""Season mode: every image read once, registered, differenced, searched and measured.

    roman-season freeze --store <template store> --band F146 --work-dir data/work-1018 [--positions forced-positions-F146-all]
    roman-season run    --store <season store> --band F146 --work-dir data/work-1018 [--shard K/N] [--device auto]
    roman-season merge  --store <season store> --band F146 --work-dir data/work-1018 --tag=-season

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


def merge(args: argparse.Namespace) -> None:
    d = season_dir(args.work_dir, args.band)
    store = Store.open(args.store)
    root, td = store.root, store.root / "timedomain"
    td.mkdir(exist_ok=True)
    keys = season_keys(store, args.band)
    have = [k for k in keys if (d / "images" / f"{image_name(k)}.npz").exists()]
    print(f"merging {len(have)} of {len(keys)} images")
    hdr_dir = root / "headers-aligned"
    hdr_dir.mkdir(exist_ok=True)
    rows, det, forced = [], {}, {}
    used: list[int] = []
    for k in have:
        with np.load(d / "images" / f"{image_name(k)}.npz") as r:
            row = json.loads(str(r["row"]))
            rows.append(row)
            if not row["usable"]:
                continue
            fits.Header.fromstring(str(r["header"]), sep="\n").totextfile(hdr_dir / f"{image_name(k)}.hdr", overwrite=True)
            j = len(used)
            used.append(len(rows) - 1)
            for f in r.files:
                if f.startswith("det_") and f != "det_coverage":
                    det.setdefault(f[4:], []).append(r[f])
                elif f.startswith("forced_"):
                    forced.setdefault(f[7:], []).append(r[f])
            det.setdefault("exposure", []).append(np.full(len(r["det_ra"]), j, dtype=np.int32))
    table = {c: [row[c] for row in rows] for c in rows[0]}
    pq.write_table(pa.table({"exposure": have, **table}), root / "align.parquet")
    pq.write_table(pa.table({"exposure": have, "scale": table["flux_scale"]}), td / f"scales-{args.band}.parquet")
    ukeys = [have[i] for i in used]
    mjd = np.array([rows[i]["mjd"] for i in used])
    print(f"{len(ukeys)} usable images; aligned headers in {hdr_dir}")

    cols = {k: np.concatenate(v) for k, v in det.items()}
    e = cols.pop("exposure")
    pq.write_table(
        pa.table({"exposure": pa.DictionaryArray.from_arrays(e, pa.array(ukeys)), "mjd": mjd[e], **cols}),
        td / f"refdiff-det-{args.band}{args.tag}.parquet",
    )
    cands, n_clusters = candidates(cols["ra"], cols["dec"], cols["snr"], e, mjd, args.min_images, incremental=True)
    pq.write_table(cands, td / f"refdiff-cands-{args.band}{args.tag}.parquet")
    print(f"{len(e)} detections -> {n_clusters} clusters, {cands.num_rows} candidates")

    if forced:
        pos = pq.read_table(d / "positions.parquet")
        n_pos = pos.num_rows
        flux = np.concatenate(forced["flux"])
        keep = np.isfinite(flux)
        p = np.tile(np.arange(n_pos, dtype=np.int32), len(ukeys))[keep]
        ei = np.repeat(np.arange(len(ukeys), dtype=np.int32), n_pos)[keep]
        # Slim rows (a season is ~10^8 measurements): ra, dec and kind stay in the positions
        # table, written beside it as forced-positions-<band><tag> (forcedvar joins on position).
        pq.write_table(pos, td / f"forced-positions-{args.band}{args.tag}.parquet")
        out = pa.table(
            {
                "position": p,
                "exposure": pa.DictionaryArray.from_arrays(ei, pa.array(ukeys)),
                "mjd": mjd[ei],
                **{c: np.concatenate(forced[c])[keep] for c in FORCED_COLUMNS},
            }
        )
        del forced
        path = td / f"refdiff-forced-{args.band}{args.tag}.parquet"
        pq.write_table(out, path)
        print(f"{out.num_rows} forced measurements ({keep.mean():.0%} usable) -> {path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=("freeze", "run", "merge"))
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
    return p.parse_args()


@keep_awake
def main() -> None:
    args = parse_args()
    {"freeze": freeze, "run": run, "merge": merge}[args.action](args)


if __name__ == "__main__":
    main()
