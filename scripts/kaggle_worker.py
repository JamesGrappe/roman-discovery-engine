# %% [markdown]
# # roman-engine shard worker
#
# Runs one shard of a per-image pass on Kaggle: images stream from MAST's public S3 bucket,
# the reference and store metadata come from the attached datasets, and the per-image results
# are zipped into /kaggle/working for the laptop to collect (scripts/kaggle_run.py collect).
# Pushed by scripts/kaggle_run.py, which fills CONFIG.
#
# mode "refdiff": `roman-refdiff --shard` (difference + detect) with the bundle's store.
# mode "season": `roman-season run --shard` (register, difference, detect, forced photometry)
# with a season dataset (the season store's manifest and headers, the frozen catalogue and
# positions) plus the bundle's reference.

# %%
CONFIG = {"mode": "refdiff", "dataset": "roman-1018-wfi01-f146", "band": "F146", "shard": "0/1", "limit": 0,
          "extra": ["--template", "216", "--min-images", "4"]}

# %%
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

if os.environ.get("ROMAN_CONFIG"):  # off Kaggle (scripts/nexus_run.py): CONFIG from the environment
    CONFIG.update(json.loads(os.environ["ROMAN_CONFIG"]))
ON_KAGGLE = Path("/kaggle/input").exists()
if ON_KAGGLE:  # the datasets' folders, wherever Kaggle mounted them
    INPUT = next(p.parents[1] for p in Path("/kaggle/input").rglob("grid.json") if p.parent.name == "ref")
    SEASON = next((p.parents[1] for p in Path("/kaggle/input").rglob("season.json") if p.parent.name == "season"), None)
else:
    INPUT = Path(os.environ["ROMAN_BUNDLE"]).resolve()
    SEASON = Path(os.environ["ROMAN_SEASON"]).resolve() if os.environ.get("ROMAN_SEASON") else None
TEMP = (Path("/kaggle/temp") if ON_KAGGLE else Path(os.environ.get("ROMAN_TEMP", "kaggle-temp"))).resolve()
OUT = (Path("/kaggle/working") if ON_KAGGLE else Path(os.environ.get("ROMAN_OUT", "kaggle-out"))).resolve()
for d in (TEMP, OUT):
    d.mkdir(parents=True, exist_ok=True)

if ON_KAGGLE:
    # the code dataset's wheel (roman-engine-wheel) if attached, else the bundle's (the mounts'
    # file times say nothing about which is newer)
    wheels = sorted(Path("/kaggle/input").rglob("roman_engine-*.whl"))
    wheel = next((w for w in wheels if "roman-engine-wheel" in str(w)), wheels[0])
    print("installing", wheel)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--ignore-requires-python", str(wheel)], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "roman_datamodels", "s3fs", "sep", "faiss-cpu", "VBMicrolensing"], check=True)

# %%
band = CONFIG["band"]
season = CONFIG["mode"] == "season"
if season and SEASON is None:
    raise SystemExit("mode season needs a season dataset (kaggle_run.py pack-season)")
store = TEMP / "store"
if not store.exists():
    shutil.copytree((SEASON if season else INPUT) / "store", store)
ref = TEMP / "work" / f"refdiff-{band}"
ref.mkdir(parents=True, exist_ok=True)
for f in ("grid.json", "ref.f32", "ref_var.f32"):
    if (ref / f).is_symlink() and not (ref / f).exists():
        (ref / f).unlink()  # a broken link
    if not (ref / f).exists():
        try:
            os.symlink(INPUT / "ref" / f, ref / f)
        except OSError:
            shutil.copy2(INPUT / "ref" / f, ref / f)
k_shard, n_shard = CONFIG["shard"].split("/")
common = ["--store", str(store), "--band", band, "--raw-dir", str(TEMP / "raw"), "--work-dir", str(TEMP / "work"),
          "--detector", "tiles", "--device", "auto", "--workers", str(os.cpu_count() or 4), "--shard", CONFIG["shard"]]
if season:
    sdir = TEMP / "work" / f"season-{band}"
    sdir.mkdir(exist_ok=True)
    for f in (SEASON / "season").iterdir():
        if not (sdir / f.name).exists():
            shutil.copy2(f, sdir / f.name)
    cmd = [sys.executable, "-c", "from roman_engine.season import main; main()", "run", *common]
    results = sdir / "images"
else:
    cmd = [sys.executable, "-c", "from roman_engine.refdiff import main; main()", *common,
           "--reuse-reference", "--resume", *CONFIG["extra"]]
    results = ref / "detections"
if CONFIG["limit"]:
    cmd += ["--limit", str(CONFIG["limit"])]
print(" ".join(cmd))
t0 = time.time()
log = OUT / f"{CONFIG['mode']}-shard-{k_shard}-of-{n_shard}.log"
with log.open("w") as fh:
    proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1"})
print(log.read_text()[-3000:])

# %%
files = sorted(results.glob("*.npz")) if results.exists() else []
files = [f for f in files if not f.name.endswith(".part.npz")]
zpath = OUT / f"{'season' if season else 'detections'}-{k_shard}-of-{n_shard}.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:
    for f in files:
        z.write(f, f.name)
summary = {"mode": CONFIG["mode"], "shard": CONFIG["shard"], "images": len(files), "returncode": proc.returncode,
           "seconds": round(time.time() - t0), "zip": zpath.name}
(OUT / f"summary-{k_shard}-of-{n_shard}.json").write_text(json.dumps(summary))
print(json.dumps(summary))
if proc.returncode:
    raise SystemExit(f"{CONFIG['mode']} failed ({proc.returncode}): see {log.name}")
