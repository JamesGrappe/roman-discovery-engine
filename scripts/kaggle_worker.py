# %% [markdown]
# # roman-engine shard worker
#
# Runs one shard of `roman-refdiff` (difference + detect) on Kaggle: images stream from MAST's
# public S3 bucket, the reference and store metadata come from the attached dataset, and the
# per-exposure detections are zipped into /kaggle/working for the laptop to collect
# (scripts/kaggle_run.py collect). Pushed by scripts/kaggle_run.py, which fills CONFIG.

# %%
CONFIG = {"dataset": "roman-1018-wfi01-f146", "band": "F146", "shard": "0/1", "limit": 0,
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

ON_KAGGLE = Path("/kaggle/input").exists()
if ON_KAGGLE:  # the dataset's folder, wherever Kaggle mounted it
    INPUT = next(p.parents[1] for p in Path("/kaggle/input").rglob("grid.json") if p.parent.name == "ref")
else:
    INPUT = Path(os.environ["ROMAN_BUNDLE"]).resolve()
TEMP = (Path("/kaggle/temp") if ON_KAGGLE else Path(os.environ.get("ROMAN_TEMP", "kaggle-temp"))).resolve()
OUT = (Path("/kaggle/working") if ON_KAGGLE else Path(os.environ.get("ROMAN_OUT", "kaggle-out"))).resolve()
for d in (TEMP, OUT):
    d.mkdir(parents=True, exist_ok=True)

if ON_KAGGLE:
    # the newest wheel: from the code dataset (roman-engine-wheel) if attached, else the bundle's
    wheel = max(Path("/kaggle/input").rglob("roman_engine-*.whl"), key=lambda p: p.stat().st_mtime)
    print("installing", wheel)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--ignore-requires-python", str(wheel)], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "roman_datamodels", "s3fs", "sep", "faiss-cpu", "VBMicrolensing"], check=True)

# %%
store = TEMP / "store"
if not store.exists():
    shutil.copytree(INPUT / "store", store)
work = TEMP / "work" / f"refdiff-{CONFIG['band']}"
work.mkdir(parents=True, exist_ok=True)
for f in ("grid.json", "ref.f32", "ref_var.f32"):
    if (work / f).is_symlink() and not (work / f).exists():
        (work / f).unlink()  # a broken link
    if not (work / f).exists():
        try:
            os.symlink(INPUT / "ref" / f, work / f)
        except OSError:
            shutil.copy2(INPUT / "ref" / f, work / f)
k_shard, n_shard = CONFIG["shard"].split("/")
cmd = [
    sys.executable, "-c", "from roman_engine.refdiff import main; main()",
    "--store", str(store), "--band", CONFIG["band"], "--raw-dir", str(TEMP / "raw"),
    "--work-dir", str(TEMP / "work"), "--reuse-reference", "--resume",
    "--detector", "tiles", "--device", "auto", "--workers", str(os.cpu_count() or 4),
    "--shard", CONFIG["shard"], *CONFIG["extra"],
]
if CONFIG["limit"]:
    cmd += ["--limit", str(CONFIG["limit"])]
print(" ".join(cmd))
t0 = time.time()
log = OUT / f"refdiff-shard-{k_shard}-of-{n_shard}.log"
with log.open("w") as fh:
    proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1"})
print(log.read_text()[-3000:])

# %%
det = work / "detections"
files = sorted(det.glob("*.npz")) if det.exists() else []
files = [f for f in files if not f.name.endswith(".part.npz")]
zpath = OUT / f"detections-{k_shard}-of-{n_shard}.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:
    for f in files:
        z.write(f, f.name)
summary = {"shard": CONFIG["shard"], "exposures": len(files), "returncode": proc.returncode,
           "seconds": round(time.time() - t0), "zip": zpath.name}
(OUT / f"summary-{k_shard}-of-{n_shard}.json").write_text(json.dumps(summary))
print(json.dumps(summary))
if proc.returncode:
    raise SystemExit(f"refdiff failed ({proc.returncode}): see {log.name}")
