"""Benchmark the real per-image season pass on the Roman Research Nexus (STScI's JupyterHub in
AWS us-east-1, next to MAST's S3 bucket).

On the laptop, build one zip (the engine wheel, the 1018 season store's metadata, the frozen
catalogue and positions, the reference, the worker and this script):

    uv run python scripts/nexus_run.py pack        # -> out/nexus/roman-nexus-1018.zip (~0.5 GB)

On the Nexus (Individual account, Small server), upload the zip, then in a Terminal:

    cd ~ && unzip -q roman-nexus-1018.zip -d roman-nexus && cd roman-nexus
    python nexus_run.py run --limit 40

`run` installs what the Nexus image lacks (the wheel without its dependencies, and sep, faiss-cpu
and a CPU-only torch only if missing; nothing already installed is upgraded), streams the first
N images of 1018's season from S3 to the server's local disk (/tmp, not the charged home
storage), runs `roman-season run` on them with one worker per CPU (scripts/kaggle_worker.py,
season mode) and prints one JSON line: wall seconds per image after start-up, CPU-seconds per
image, and what a full GBTDS season (~900,000 images) would cost on a Parallel-64 team server.
Paste that line back. Stop the server afterwards (File > Hub Control Panel > Stop My Server).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEASON_IMAGES = 900_000  # GBTDS: 6 fields x 18 detectors x ~8,400 visits per ~70-day season
P64_CPUS, P64_CREDITS_H = 64, 3.71  # Nexus Parallel-64 (m7a.16xlarge), credits per hour
LINE = re.compile(r"^\s+(\d+)/(\d+) .*\[(\d+) s\]")


def pack(args: argparse.Namespace) -> None:
    root = HERE.parent
    d = root / "out" / "nexus" / "bundle"
    if d.exists():
        shutil.rmtree(d)
    (d / "store").mkdir(parents=True)
    for f in ("manifest.json", "exposures.parquet"):
        shutil.copy2(args.store / f, d / "store" / f)
    shutil.copytree(args.store / "headers", d / "store" / "headers")
    (d / "season").mkdir()
    for f in ("season.json", "catalogue.npz", "positions.parquet"):
        shutil.copy2(args.work_dir / f"season-{args.band}" / f, d / "season" / f)
    (d / "ref").mkdir()
    for f in ("grid.json", "ref.f32", "ref_var.f32"):
        shutil.copy2(args.work_dir / f"refdiff-{args.band}" / f, d / "ref" / f)
    subprocess.run(["uv", "build", "--wheel", "--out-dir", str(d)], cwd=root, check=True)
    for f in ("nexus_run.py", "kaggle_worker.py"):
        shutil.copy2(HERE / f, d / f)
    (d / "nexus.json").write_text(json.dumps({"band": args.band, "store": args.store.name}))
    z = root / "out" / "nexus" / args.zip_name
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for f in sorted(d.rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(d))
    shutil.rmtree(d)
    print(f"{z}: {z.stat().st_size / 1e6:.0f} MB")


def pip(*a: str) -> None:
    cmd = [sys.executable, "-m", "pip", "install", "-q", *a]
    if subprocess.run(cmd).returncode:  # an environment we may not write to: user site instead
        subprocess.run([*cmd, "--user"], check=True)


def install() -> None:
    wheel = next(HERE.glob("roman_engine-*.whl"))
    pip("--no-deps", "--ignore-requires-python", "--force-reinstall", str(wheel))
    missing = [p for m, p in (("sep", "sep"), ("faiss", "faiss-cpu"), ("s3fs", "s3fs"),
                              ("roman_datamodels", "roman_datamodels")) if importlib.util.find_spec(m) is None]
    if missing:
        pip(*missing)
    if importlib.util.find_spec("torch") is None:
        pip("torch", "--index-url", "https://download.pytorch.org/whl/cpu")


def run(args: argparse.Namespace) -> None:
    if not args.no_install:
        install()
    meta = json.loads((HERE / "nexus.json").read_text())
    tmp = Path(args.tmp)
    if tmp.exists() and not args.keep:
        shutil.rmtree(tmp)
    out = tmp / "out"
    env = {**os.environ, "ROMAN_BUNDLE": str(HERE), "ROMAN_SEASON": str(HERE), "ROMAN_TEMP": str(tmp / "temp"),
           "ROMAN_OUT": str(out), "PYTHONUNBUFFERED": "1",
           "ROMAN_CONFIG": json.dumps({"mode": "season", "band": meta["band"], "shard": "0/1", "limit": args.limit})}
    cpus = os.cpu_count() or 1
    print(f"{cpus} CPUs; season pass on the first {args.limit} images of {meta['store']} (streamed from S3)")
    t0 = time.time()
    proc = subprocess.run([sys.executable, str(HERE / "kaggle_worker.py")], env=env)
    wall = time.time() - t0
    log = next(out.glob("season-shard-*.log"), None)
    text = log.read_text() if log else ""
    pts = [(int(m.group(1)), int(m.group(3))) for m in map(LINE.match, text.splitlines()) if m]
    w = re.search(r"(cpu|cuda), (\d+) workers\)", text)
    workers, device = (int(w.group(2)), w.group(1)) if w else (cpus, "?")
    done = len(list((tmp / "temp" / "work" / f"season-{meta['band']}" / "images").glob("*.npz")))
    if len(pts) >= 2 and pts[-1][0] > pts[0][0]:
        per = (pts[-1][1] - pts[0][1]) / (pts[-1][0] - pts[0][0])  # after start-up (reference load, first downloads)
    else:
        per = wall / max(done, 1)
    cpu_s = per * min(workers, cpus)  # one worker per busy CPU
    season_cpu_h = SEASON_IMAGES * cpu_s / 3600
    result = {
        "host": os.uname().nodename if hasattr(os, "uname") else "?", "cpus": cpus,
        "workers": workers, "device": device,
        "ram_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1) if hasattr(os, "sysconf") else None,
        "images": done, "returncode": proc.returncode, "wall_s": round(wall),
        "s_per_image": round(per, 2), "cpu_s_per_image": round(cpu_s, 1),
        "season_cpu_hours": round(season_cpu_h), "season_p64_hours": round(season_cpu_h / P64_CPUS),
        "season_p64_credits": round(season_cpu_h / P64_CPUS * P64_CREDITS_H),
    }
    print(json.dumps(result))
    if not args.keep:
        shutil.rmtree(tmp / "temp" / "raw", ignore_errors=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    a = sub.add_parser("pack", help="laptop: build the zip")
    a.add_argument("--store", type=Path, default=Path("store-mast-1018-wfi01-F146"))
    a.add_argument("--work-dir", type=Path, default=Path("data/work-1018"))
    a.add_argument("--band", default="F146")
    a.add_argument("--zip-name", default="roman-nexus-1018.zip")
    b = sub.add_parser("run", help="Nexus: install, run the season pass on N images, report")
    b.add_argument("--limit", type=int, default=40)
    b.add_argument("--tmp", default="/tmp/roman")
    b.add_argument("--keep", action="store_true", help="keep downloaded images and results")
    b.add_argument("--no-install", action="store_true", help="the engine is already installed (local test)")
    args = p.parse_args()
    (pack if args.action == "pack" else run)(args)


if __name__ == "__main__":
    main()
