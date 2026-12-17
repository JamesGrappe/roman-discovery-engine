"""A store of real Roman exposures from MAST: one program, one detector, one filter.

    roman-mast --program 1054 --detector 1 --band F146

Real Roman L2 images are public in MAST's bucket (``stpubdata/roman/public/<program>/L2/``,
anonymous, us-east-1), one ``_cal.asdf`` per detector per exposure (~207 MB). A program is
terabytes, so nothing here downloads an image. This lists the program's L2 images, keeps one
detector and filter, and for each reads only its ``_wcs.asdf`` sibling (~50 KB: the pipeline
gwcs and the exposure metadata) to write:

- ``manifest.json``: the image keys as the store's exposures (no objects or stamps), so the
  pixel stages run on it unchanged and stream the images: ``roman-refdiff --store <store>
  --band F146 --template N`` downloads each image once and deletes it after use.
- ``headers/<image>.hdr``: each image's engine header (romanasdf: TAN-SIP fit to the gwcs,
  MJD-OBS, FILTER), read by ``image_header`` instead of fetching it again.
- ``exposures.parquet``: one row per image: time, exposure time, MA table, pointing, detector
  centre, quality, and the field it belongs to (``--field``).
- ``timedomain/scales-<band>.parquet``: a flux scale of 1 for every image. L2 images are
  flat-fielded and photometrically calibrated, so one band's images share units. Refdiff reads
  this table; fitting each exposure's scale against the reference is a later step.

A program may observe several fields: they are listed (largest first; detector centres within
FIELD_RADIUS_DEG are one field) and ``--field`` must then choose one. Images whose engineering quality is not OK are
left out. Rerunning adds new images and reuses cached headers; ``update_store`` does the same
from the selection recorded in the manifest (``roman-season update``).
"""

from __future__ import annotations

import argparse
import io
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import s3fs
from astropy.io import fits
from astropy.wcs import WCS
from scipy.spatial import cKDTree

from roman_engine.config import ExtractConfig
from roman_engine.image import exposure_header
from roman_engine.s3 import MAST_L2, ImageKey, anon_fs, parse_image_key, remote_header
from roman_engine.sky import unit_vectors
from roman_engine.store import Store
from roman_engine.stream import DOWNLOAD_THREADS, RETRIES, FIRST_WAIT_S

FIELD_RADIUS_DEG = 0.15
"""Detector centres closer than this (friends of friends; a detector is ~0.13 deg across) are one
field. 0.25 joined 1055's two M13 pointings on WFI14 (0.22 deg apart, no overlap): a field's
own dithers (up to 0.1 deg in 1055) still chain at 0.15."""


def list_l2(fs: s3fs.S3FileSystem, program: int) -> list[str]:
    """Every L2 ``_cal.asdf`` key of a program (paged listing: programs hold 10^4-10^5 files)."""
    bucket, prefix = MAST_L2.format(program=program).split("/", 1)
    keys: list[str] = []
    token = None
    while True:
        kw = {"Bucket": bucket, "Prefix": prefix + "/"}
        if token:
            kw["ContinuationToken"] = token
        r = fs.call_s3("list_objects_v2", **kw)
        keys += [f"{bucket}/{o['Key']}" for o in r.get("Contents", []) if o["Key"].endswith("_cal.asdf")]
        if not r.get("IsTruncated"):
            return keys
        token = r["NextContinuationToken"]


def sky_groups(ra: np.ndarray, dec: np.ndarray, radius_deg: float) -> np.ndarray:
    """Friends-of-friends labels over the whole sky (chord distances between unit vectors), for
    programs whose fields are far apart (position_groups works on one tangent plane)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    v = unit_vectors(ra, dec)
    chord = 2.0 * np.sin(np.radians(radius_deg) / 2.0)
    pairs = cKDTree(v).query_pairs(chord, output_type="ndarray")
    n = len(ra)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def header_path(store_root: Path, key: str) -> Path:
    return store_root / "headers" / (Path(key).name.removesuffix(".asdf") + ".hdr")


def aligned_header_path(store_root: Path, key: str) -> Path:
    return store_root / "headers-aligned" / (Path(key).name.removesuffix(".asdf") + ".hdr")


def image_header(store_root: Path, path: Path, fs: s3fs.S3FileSystem, key: str) -> fits.Header:
    """An image's engine header: roman-align's corrected header if there is one, else the
    file's if on disk, else the store's cached pipeline header, else the bucket
    (remote_header)."""
    aligned = aligned_header_path(store_root, key)
    if aligned.exists():
        return fits.Header.fromtextfile(aligned)
    if path.exists():
        return exposure_header(path)
    cached = header_path(store_root, key)
    if cached.exists():
        return fits.Header.fromtextfile(cached)
    return remote_header(fs, key)


def _read_wcs_file(fs: s3fs.S3FileSystem, im: ImageKey) -> tuple[fits.Header, dict]:
    """(engine header, metadata row) of one image from its ``_wcs.asdf``, retried like
    stream.fetch_retrying."""
    from roman_datamodels import datamodels as rdm

    from roman_engine import romanasdf

    wait = FIRST_WAIT_S
    for attempt in range(RETRIES + 1):
        try:
            blob = fs.cat_file(im.wcs_key)
            break
        except FileNotFoundError:
            raise
        except OSError as exc:
            if attempt == RETRIES:
                raise
            print(f"  read of {Path(im.wcs_key).name} failed ({exc}); retrying in {wait:.0f} s")
            time.sleep(wait)
            wait *= 2.0
    h = romanasdf.wcs_file_header(io.BytesIO(blob))
    with rdm.open(io.BytesIO(blob)) as m:
        e, p = m.meta.exposure, m.meta.pointing
        row = {
            "exposure_time": float(e.exposure_time),
            "ma_table": str(e.ma_table_name),
            "quality": str(e.engineering_quality),
            "pa_aperture": float(p.pa_aperture),
            "target_ra": float(p.target_ra),
            "target_dec": float(p.target_dec),
            "title": str(m.meta.program.title),
        }
    ra, dec = WCS(h).pixel_to_world_values((h["NAXIS1"] - 1) / 2, (h["NAXIS2"] - 1) / 2)
    row.update(mjd=float(h["MJD-OBS"]), ra=float(ra), dec=float(dec))
    return h, row


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--program", type=int, required=True, help="MAST program, e.g. 1054")
    p.add_argument("--detector", type=int, required=True, help="WFI detector 1-18")
    p.add_argument("--band", required=True, help="filter, e.g. F146")
    p.add_argument("--field", type=int, help="keep only this field (see the listing)")
    p.add_argument("--store", type=Path, help="default store-mast-<program>-wfi<NN>-<band>")
    p.add_argument("--limit", type=int, help="only the first N images in time (testing)")
    p.add_argument(
        "--every",
        type=int,
        help="keep every Nth image in time (thins a dense cadence to fit a streaming budget)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    band = args.band.upper()
    root = args.store or Path(f"store-mast-{args.program}-wfi{args.detector:02d}-{band}")
    update_store(root, args.program, args.detector, band, args.field, args.every, args.limit)


def listed_images(fs: s3fs.S3FileSystem, program: int, detector: int, band: str) -> list[ImageKey]:
    """The program's L2 images on one detector in one filter, as MAST lists them now."""
    return [im for im in map(parse_image_key, list_l2(fs, program)) if im.sca == detector and im.band == band]


def update_store(
    root: Path,
    program: int,
    detector: int,
    band: str,
    field: int | None = None,
    every: int | None = None,
    limit: int | None = None,
) -> int:
    """List the program on MAST, read the headers of images not seen before and register the
    selection in the store (created if needed). Returns how many exposures were new."""
    fs = anon_fs()
    t0 = time.perf_counter()
    images = listed_images(fs, program, detector, band)
    print(f"program {program}: {len(images)} WFI{detector:02d} {band} images  "
          f"[{time.perf_counter() - t0:.0f} s]")
    if not images:
        raise SystemExit("nothing to do")

    (root / "headers").mkdir(parents=True, exist_ok=True)
    rows_path = root / "exposures.parquet"
    known = {}
    if rows_path.exists():
        t = pq.read_table(rows_path).to_pylist()
        known = {r["key"]: r for r in t if header_path(root, r["key"]).exists()}
    todo = [im for im in images if im.key not in known]

    def one(im: ImageKey) -> dict:
        h, row = _read_wcs_file(fs, im)
        h.totextfile(header_path(root, im.key), overwrite=True)
        return {"key": im.key, "visit": im.visit, "exposure": im.exposure, **row}

    with ThreadPoolExecutor(DOWNLOAD_THREADS) as pool:
        for n, row in enumerate(pool.map(one, todo)):
            known[row["key"]] = row
            if (n + 1) % 100 == 0 or n == len(todo) - 1:
                print(f"  headers {n + 1}/{len(todo)}  [{time.perf_counter() - t0:.0f} s]")

    rows = sorted(known.values(), key=lambda r: r["mjd"])
    ra, dec = np.array([r["ra"] for r in rows]), np.array([r["dec"] for r in rows])
    label = sky_groups(ra, dec, FIELD_RADIUS_DEG)
    _, inv, counts = np.unique(label, return_inverse=True, return_counts=True)
    rank = np.empty_like(counts)
    rank[np.argsort(-counts, kind="stable")] = np.arange(len(counts))
    fields = rank[inv]
    for r, f in zip(rows, fields, strict=True):
        r["field"] = int(f)
    pq.write_table(pa.Table.from_pylist(rows), rows_path)

    print("fields (detector centre, images, days observed, time span):")
    mjd = np.array([r["mjd"] for r in rows])
    for f in range(len(counts)):
        s = fields == f
        nights = len(np.unique(np.floor(mjd[s] - 0.5)))
        print(f"  field {f}: RA {np.median(ra[s]):8.4f} Dec {np.median(dec[s]):+8.4f}  "
              f"{s.sum():4d} images  {nights:3d} days  "
              f"{mjd[s].min():.2f}-{mjd[s].max():.2f} ({mjd[s].max() - mjd[s].min():.1f} d)")

    keep = [r for r in rows if r["quality"] == "OK"]
    if len(keep) < len(rows):
        print(f"leaving out {len(rows) - len(keep)} images whose engineering quality is not OK")
    if field is not None:
        keep = [r for r in keep if r["field"] == field]
    elif len(counts) > 1:
        raise SystemExit(
            "several fields: refdiff grids every image's footprint, so choose one with --field"
        )
    keep = keep[::every] if every else keep
    keep = keep[:limit] if limit else keep
    keys = [r["key"] for r in keep]

    store = Store.create_or_open(root, ExtractConfig().to_dict())
    source = {
        "archive": "MAST",
        "program": program,
        "title": rows[0]["title"],
        "detector": detector,
        "band": band,
        "field": field,
        "every": every,
        "limit": limit,
        "units": "L2 cal (DN/s or MJy/sr, per pipeline build)",
    }
    new = store.register_exposures(keys, source)
    if set(store.manifest["exposures"]) != set(keys):
        raise SystemExit(
            f"{root} already lists other exposures; use a new --store for a different selection"
        )
    td = root / "timedomain"
    td.mkdir(exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "exposure": keys,
                "mjd": [r["mjd"] for r in keep],
                "scale": np.ones(len(keys)),
            }
        ),
        td / f"scales-{band}.parquet",
    )
    print(f"{root}: {len(keys)} exposures ({new} new), {sum(r['exposure_time'] for r in keep) / 3600:.1f} h "
          f"of exposure, ~{len(keys) * 0.207:.0f} GB to stream  [{time.perf_counter() - t0:.0f} s]")
    return new


if __name__ == "__main__":
    main()
