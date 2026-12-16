"""Run roman-refdiff's per-image pass on Kaggle, in shards, from the laptop.

    uv run python scripts/kaggle_run.py pack    --store store-mast-1018-wfi01-F146-every4 --band F146 --work-dir data/work-1018 --slug roman-1018-wfi01-f146
    uv run python scripts/kaggle_run.py wheel   (after code changes: a small dataset with the wheel)
    uv run python scripts/kaggle_run.py push    --slug roman-1018-wfi01-f146 --band F146 --shards 4 [--limit N] [--gpu]
    uv run python scripts/kaggle_run.py status  --slug roman-1018-wfi01-f146 --shards 4
    uv run python scripts/kaggle_run.py collect --slug roman-1018-wfi01-f146 --shards 4 --work-dir data/work-1018-kaggle --band F146

then, on the laptop, cluster everything: roman-refdiff ... --work-dir data/work-1018-kaggle
--reuse-reference --resume (no exposure is differenced again).

Season mode (roman-season: register, difference, detect and forced photometry, each image once):

    roman-season freeze --store store-mast-1018-wfi01-F146-every4 --band F146 --work-dir data/work-1018 --positions forced-positions-F146-all
    uv run python scripts/kaggle_run.py pack-season --store store-mast-1018-wfi01-F146 --band F146 --work-dir data/work-1018 --slug roman-1018-season-f146
    uv run python scripts/kaggle_run.py push    --mode season --slug roman-1018-season-f146 --ref-slug roman-1018-wfi01-f146 --shards 4
    uv run python scripts/kaggle_run.py collect --mode season --slug roman-1018-season-f146 --shards 4 --work-dir data/work-1018 --band F146
    roman-season merge --store store-mast-1018-wfi01-F146 --band F146 --work-dir data/work-1018

pack-season: a small dataset (the season store's manifest, exposures and headers; the frozen
catalogue, positions and season.json); the reference comes from --ref-slug's bundle.

pack: a private Kaggle dataset with the store's metadata (manifest, align, exposures, headers,
scales: ~14 MB), the reference (grid.json, ref.f32, ref_var.f32) and this package's wheel.
push: one private notebook per shard (scripts/kaggle_worker.py with its CONFIG filled in),
internet on, run as a committed version (the session stops itself when done). Kaggle's CLI
runs through `uvx kaggle` (not a project dependency); it reads the API token from
~/.kaggle/access_token (or KAGGLE_API_TOKEN). The Kaggle username comes from --user or
KAGGLE_USERNAME.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "kaggle"
STORE_FILES = ("manifest.json", "align.parquet", "exposures.parquet")
STORE_DIRS = ("headers", "headers-aligned")
WHEEL_SLUG = "roman-engine-wheel"


def kaggle(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    cmd = ["uvx", "--with", "six", "kaggle", *args]
    print("$", " ".join(cmd))
    return subprocess.run(cmd, check=check, text=True, capture_output=True)


def user(args: argparse.Namespace) -> str:
    u = args.user or os.environ.get("KAGGLE_USERNAME")
    if not u:
        raise SystemExit("give --user <kaggle username> or set KAGGLE_USERNAME")
    return u


def pack(args: argparse.Namespace) -> None:
    d = OUT / args.slug
    if d.exists():
        shutil.rmtree(d)
    (d / "store" / "timedomain").mkdir(parents=True)
    for f in STORE_FILES:
        shutil.copy2(args.store / f, d / "store" / f)
    for sub in STORE_DIRS:
        if (args.store / sub).is_dir():
            shutil.copytree(args.store / sub, d / "store" / sub)
    shutil.copy2(args.store / "timedomain" / f"scales-{args.band}.parquet", d / "store" / "timedomain")
    (d / "ref").mkdir()
    for f in ("grid.json", "ref.f32", "ref_var.f32"):
        shutil.copy2(args.work_dir / f"refdiff-{args.band}" / f, d / "ref" / f)
    (d / "wheel").mkdir()
    subprocess.run(["uv", "build", "--wheel", "--out-dir", str(d / "wheel")], cwd=ROOT, check=True)
    size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
    print(f"bundle {d}: {size / 1e9:.2f} GB")
    if args.no_upload:
        return
    meta = {"title": args.slug, "id": f"{user(args)}/{args.slug}", "licenses": [{"name": "CC0-1.0"}]}
    (d / "dataset-metadata.json").write_text(json.dumps(meta, indent=1))
    r = kaggle("datasets", "create", "-p", str(d), "--dir-mode", "zip", check=False)
    if r.returncode and "already" in (r.stdout + r.stderr).lower():
        r = kaggle("datasets", "version", "-p", str(d), "-m", "update", "--dir-mode", "zip", check=False)
    print(r.stdout, r.stderr)


def upload(d: Path, slug: str, args: argparse.Namespace) -> None:
    meta = {"title": slug, "id": f"{user(args)}/{slug}", "licenses": [{"name": "CC0-1.0"}]}
    (d / "dataset-metadata.json").write_text(json.dumps(meta, indent=1))
    r = kaggle("datasets", "create", "-p", str(d), "--dir-mode", "zip", check=False)
    if "already" in (r.stdout + r.stderr).lower():
        r = kaggle("datasets", "version", "-p", str(d), "-m", "update", "--dir-mode", "zip", check=False)
    print(r.stdout.strip()[-300:], r.stderr.strip()[-300:])


def pack_season(args: argparse.Namespace) -> None:
    d = OUT / args.slug
    if d.exists():
        shutil.rmtree(d)
    (d / "store" / "timedomain").mkdir(parents=True)
    for f in ("manifest.json", "exposures.parquet"):
        shutil.copy2(args.store / f, d / "store" / f)
    shutil.copytree(args.store / "headers", d / "store" / "headers")
    src = args.work_dir / f"season-{args.band}"
    (d / "season").mkdir()
    for f in ("season.json", "catalogue.npz", "positions.parquet"):
        if (src / f).exists():
            shutil.copy2(src / f, d / "season" / f)
    size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
    print(f"season bundle {d}: {size / 1e6:.1f} MB")
    if not args.no_upload:
        upload(d, args.slug, args)


def wheel(args: argparse.Namespace) -> None:
    """Upload only this package's wheel (a ~150 KB dataset), so code fixes need no bundle upload."""
    d = OUT / WHEEL_SLUG
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    subprocess.run(["uv", "build", "--wheel", "--out-dir", str(d)], cwd=ROOT, check=True)
    meta = {"title": WHEEL_SLUG, "id": f"{user(args)}/{WHEEL_SLUG}", "licenses": [{"name": "CC0-1.0"}]}
    (d / "dataset-metadata.json").write_text(json.dumps(meta, indent=1))
    r = kaggle("datasets", "create", "-p", str(d), check=False)
    if "already" in (r.stdout + r.stderr).lower():
        r = kaggle("datasets", "version", "-p", str(d), "-m", "update", check=False)
    print(r.stdout.strip()[-300:], r.stderr.strip()[-300:])


def notebook(config: dict) -> dict:
    src = (ROOT / "scripts" / "kaggle_worker.py").read_text(encoding="utf-8")
    src = re.sub(r"^CONFIG = \{.*?\}\n", f"CONFIG = {json.dumps(config)}\n", src, count=1, flags=re.M | re.S)
    cells = []
    for chunk in re.split(r"^# %%", src, flags=re.M)[1:]:
        head, _, body = chunk.partition("\n")
        if head.strip().startswith("[markdown]"):
            text = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in body.strip().splitlines())
            cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)})
        else:
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                          "source": body.strip("\n").splitlines(True)})
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}}


def push(args: argparse.Namespace) -> None:
    u = user(args)
    for k in range(args.shards):
        d = OUT / f"{args.slug}-shard-{k}"
        d.mkdir(parents=True, exist_ok=True)
        config = {"mode": args.mode, "dataset": args.slug, "band": args.band, "shard": f"{k}/{args.shards}",
                  "limit": args.limit, "extra": args.extra}
        sources = [f"{u}/{args.slug}", f"{u}/{WHEEL_SLUG}"]
        if args.mode == "season":
            if not args.ref_slug:
                raise SystemExit("--mode season needs --ref-slug (the bundle with the reference)")
            sources.insert(1, f"{u}/{args.ref_slug}")
        (d / "worker.ipynb").write_text(json.dumps(notebook(config), indent=1), encoding="utf-8")
        meta = {"id": f"{u}/{args.slug}-shard-{k}", "title": f"{args.slug}-shard-{k}",
                "code_file": "worker.ipynb", "language": "python", "kernel_type": "notebook",
                "is_private": True, "enable_gpu": args.gpu, "enable_internet": True,
                "dataset_sources": sources, "competition_sources": [], "kernel_sources": []}
        (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
        if not args.no_upload:
            r = kaggle("kernels", "push", "-p", str(d), check=False)
            print(r.stdout, r.stderr)


def status(args: argparse.Namespace) -> None:
    u = user(args)
    for k in range(args.shards):
        r = kaggle("kernels", "status", f"{u}/{args.slug}-shard-{k}", check=False)
        print(f"shard {k}: {(r.stdout or r.stderr).strip()}")


def collect(args: argparse.Namespace) -> None:
    u = user(args)
    season = args.mode == "season"
    det = args.work_dir / (f"season-{args.band}/images" if season else f"refdiff-{args.band}/detections")
    det.mkdir(parents=True, exist_ok=True)
    ref_dir = args.work_dir / f"refdiff-{args.band}"
    bundle_ref = OUT / args.slug / "ref"
    for f in ("grid.json", "ref.f32", "ref_var.f32"):
        if not season and not (ref_dir / f).exists() and (bundle_ref / f).exists():
            shutil.copy2(bundle_ref / f, ref_dir / f)
    for k in range(args.shards):
        d = OUT / "results" / f"{args.slug}-shard-{k}"
        d.mkdir(parents=True, exist_ok=True)
        r = kaggle("kernels", "output", f"{u}/{args.slug}-shard-{k}", "-p", str(d), check=False)
        print(r.stdout.strip()[-500:], r.stderr.strip()[-500:])
        for z in d.glob("season-*.zip" if season else "detections-*.zip"):
            with zipfile.ZipFile(z) as zf:
                zf.extractall(det)
        for s in d.glob("summary-*.json"):
            print(s.read_text())
    print(f"{len(list(det.glob('*.npz')))} images' results in {det}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=("pack", "pack-season", "wheel", "push", "status", "collect"))
    p.add_argument("--slug", default=WHEEL_SLUG)
    p.add_argument("--user")
    p.add_argument("--mode", choices=("refdiff", "season"), default="refdiff", help="push, collect: which pass")
    p.add_argument("--ref-slug", help="push --mode season: the bundle dataset holding the reference")
    p.add_argument("--store", type=Path)
    p.add_argument("--band", default="F146")
    p.add_argument("--work-dir", type=Path)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=0, help="push: images per run (testing)")
    p.add_argument("--gpu", action="store_true", help="push: request a GPU (uses the weekly quota)")
    p.add_argument("--extra", nargs="*", default=["--template", "216", "--min-images", "4"],
                   help="push: further roman-refdiff options, as on the laptop")
    p.add_argument("--no-upload", action="store_true", help="build the folders only")
    args = p.parse_args()
    {"pack": pack, "pack-season": pack_season, "wheel": wheel, "push": push, "status": status, "collect": collect}[args.action](args)


if __name__ == "__main__":
    main()
