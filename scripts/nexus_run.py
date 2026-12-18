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

Injection test (PLAN step 3: injected microlensing events through the pixel path, scored):

    uv run python scripts/nexus_run.py pack-inject     # -> out/nexus/roman-nexus-inject.zip (~1 MB)

On the Nexus (Medium server: 8 CPUs, 64 GB), upload the zip and run in a notebook cell (a busy
cell keeps the server from being stopped as idle; a terminal job may not):

    !cd ~ && unzip -oq roman-nexus-inject.zip -d roman-inject && cd roman-inject && python nexus_run.py inject

It fetches the 1,901 OpenUniverse2024 time-domain exposures and truth tables (~76 GB) to /tmp,
runs roman-scenediff on refdiff's injected-event candidates (S/N >= 8) and roman-ultds, and
writes ~/roman-inject/inject-results.zip (the scene tables, the scored candidates, the log).
`--steps scenediff,ultds` resumes after the fetch.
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


INJ_TABLES = ("scales-H158", "ulens-inject", "refdiff-cands-H158-inj")
INJ_OUT = ("scene-H158-inj", "scene-events-H158-inj", "ulens-tds-H158")


def pack_inject(args: argparse.Namespace) -> None:
    """The injection test's remaining stages (PLAN step 3): scenediff re-measures refdiff's
    injected-event candidates, ultds fits and scores them. The zip holds the engine and the
    time-domain store's small tables; the 1,901 exposures and truth tables are fetched on the
    Nexus from the OpenUniverse2024 bucket."""
    root = HERE.parent
    d = root / "out" / "nexus" / "bundle-inject"
    if d.exists():
        shutil.rmtree(d)
    td = d / "store-tds" / "timedomain"
    td.mkdir(parents=True)
    shutil.copy2(args.store / "manifest.json", d / "store-tds" / "manifest.json")
    for t in INJ_TABLES:
        shutil.copy2(args.store / "timedomain" / f"{t}.parquet", td / f"{t}.parquet")
    subprocess.run(["uv", "build", "--wheel", "--out-dir", str(d)], cwd=root, check=True)
    shutil.copy2(HERE / "nexus_run.py", d / "nexus_run.py")
    z = root / "out" / "nexus" / "roman-nexus-inject.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for f in sorted(d.rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(d))
    shutil.rmtree(d)
    print(f"{z}: {z.stat().st_size / 1e6:.1f} MB")


def engine(module: str, *argv: str, log: Path) -> None:
    """One roman-engine command, its output both shown (keeps the Nexus from calling the session
    idle) and appended to ``log``."""
    cmd = [sys.executable, "-u", "-c", f"from roman_engine.{module} import main; main()", *argv]
    print("$ roman-" + module, " ".join(argv), flush=True)
    with log.open("a") as fh, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as p:
        for line in p.stdout:
            print(line, end="", flush=True)
            fh.write(line)
    if p.returncode:
        raise SystemExit(f"roman-{module} failed ({p.returncode}): see {log}")


def inject(args: argparse.Namespace) -> None:
    if not args.no_install:
        install()
        if importlib.util.find_spec("VBMicrolensing") is None:
            pip("VBMicrolensing")
    store = HERE / "store-tds"
    raw = Path(args.raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    log = HERE / "inject.log"
    t0 = time.time()
    steps = args.steps.split(",")
    if "fetch" in steps:  # images + truth tables to the server's local disk (resumable)
        engine("stream", "--store", str(store), "--raw-dir", str(raw), log=log)
    if "scenediff" in steps:
        engine("scenediff", "--store", str(store), "--band", "H158", "--raw-dir", str(raw),
               "--candidates", "refdiff-cands-H158-inj", "--min-snr", "8",
               "--inject", str(store / "timedomain" / "ulens-inject.parquet"), "--tag=-inj",
               "--workers", str(args.workers), "--chunk", str(args.chunk), log=log)
    if "ultds" in steps:
        engine("ultds", "--store", str(store), "--raw-dir", str(raw), "--workers", str(args.workers), log=log)
    res = HERE / "inject-results.zip"
    with zipfile.ZipFile(res, "w", zipfile.ZIP_DEFLATED) as zf:
        for t in INJ_OUT:
            f = store / "timedomain" / f"{t}.parquet"
            if f.exists():
                zf.write(f, f.name)
        zf.write(log, log.name)
    print(f"done in {(time.time() - t0) / 3600:.1f} h -> {res} ({res.stat().st_size / 1e6:.1f} MB): download it, "
          f"then stop the server (the images in {raw} vanish with it)")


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
    c = sub.add_parser("pack-inject", help="laptop: zip for the injection test (step 3)")
    c.add_argument("--store", type=Path, default=Path("store-tds"))
    e = sub.add_parser("inject", help="Nexus: fetch the TDS exposures, scenediff, ultds")
    e.add_argument("--raw-dir", default="/tmp/raw-tds")
    e.add_argument("--workers", type=int, default=max((os.cpu_count() or 2) - 1, 1),
                   help="image-cutting processes (default: CPUs - 1; ~2.5 GB in all measured with 4)")
    e.add_argument("--chunk", type=int, default=3000, help="candidates held in memory at once")
    e.add_argument("--steps", default="fetch,scenediff,ultds")
    e.add_argument("--no-install", action="store_true")
    args = p.parse_args()
    {"pack": pack, "run": run, "pack-inject": pack_inject, "inject": inject}[args.action](args)


if __name__ == "__main__":
    main()
