# %% [markdown]
# # Roman engine: cloud benchmark
#
# Measures, for real Roman images (program 1018, WFI01, F146, from MAST's public S3 bucket):
#
# 1. download speed from S3 (one stream, and several in parallel);
# 2. seconds per image for the engine's per-image work, on CPU (numpy/scipy) and on GPU
#    (torch): load, background, high-pass, kernel fit, convolve and subtract, detect, and a
#    matched filter at 50,000 positions.
#
# On Kaggle: Settings -> Internet on (needs a phone-verified account), Accelerator -> GPU T4,
# then Save Version -> Save & Run All (Commit): it runs in the background and the session stops
# itself when done. The result is also saved as bench-kaggle-<gpu|cpu>.json in the Output tab. Locally: `uv run python scripts/kaggle_bench.py --local-dir data/raw-1018`.
# The last cell prints one JSON line: paste it back.

# %%
import importlib.util
import subprocess
import sys

missing = [m for m in ("roman_datamodels", "s3fs", "sep") if importlib.util.find_spec(m) is None]
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)

# %%
import argparse
import json
import os
import platform
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import roman_datamodels as rdm
import s3fs
import sep
from scipy import ndimage

try:
    import torch

    GPU = torch.cuda.is_available()
except ImportError:
    torch, GPU = None, False

KEYS = [  # every 4th F146 image of 1018 field 0, WFI01: block 1 (same pointing as each other)
    f"stpubdata/roman/public/1018/L2/r01018010030010010{n:02d}_0001_wfi01_f146_cal.asdf"
    for n in (1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45)
]
N_DOWNLOAD = 8
N_PARALLEL = 4
N_IMAGES = 8
N_POSITIONS = 50_000
HP_SIGMA = 4.0
R_KERNEL = 4
FIT_SAMPLES = 60_000
PSF_SIGMA = 0.8
DETECT_SIGMA = 5.0

in_notebook = "ipykernel" in sys.modules
p = argparse.ArgumentParser()
p.add_argument("--local-dir", type=Path, help="images already on disk (skips the download test)")
p.add_argument("--work", type=Path, default=Path("/kaggle/temp") if Path("/kaggle").exists() else Path("bench-tmp"))
args = p.parse_args([] if in_notebook else None)
args.work.mkdir(parents=True, exist_ok=True)

machine = {
    "host": "kaggle" if Path("/kaggle").exists() else platform.node(),
    "cpus": os.cpu_count(),
    "ram_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1) if hasattr(os, "sysconf") else None,
    "disk_free_gb": round(shutil.disk_usage(args.work).free / 1e9, 1),
    "gpu": torch.cuda.get_device_name(0) if GPU else None,
}
print(machine)

# %% Download speed
fs = s3fs.S3FileSystem(anon=True, client_kwargs={"region_name": "us-east-1"})
result = {"machine": machine}
if args.local_dir:
    paths = [args.local_dir / Path(k).name for k in KEYS]
    paths = [q for q in paths if q.exists()][:N_IMAGES]
else:
    def get(key: str) -> tuple[Path, float]:
        dest = args.work / Path(key).name
        t = time.perf_counter()
        fs.get(key, str(dest))
        return dest, time.perf_counter() - t

    t0 = time.perf_counter()
    one = [get(k) for k in KEYS[:2]]
    single = sum(q.stat().st_size for q, _ in one) / (time.perf_counter() - t0) / 1e6
    t0 = time.perf_counter()
    with ThreadPoolExecutor(N_PARALLEL) as ex:
        many = list(ex.map(get, KEYS[2 : 2 + N_DOWNLOAD]))
    parallel = sum(q.stat().st_size for q, _ in many) / (time.perf_counter() - t0) / 1e6
    result["download_mb_s"] = {"single": round(single, 1), f"parallel_{N_PARALLEL}": round(parallel, 1)}
    print(result["download_mb_s"])
    paths = [q for q, _ in one + many][:N_IMAGES]
print(f"{len(paths)} images")

# %% The per-image work
def load(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with rdm.open(path) as m:
        sci = np.ascontiguousarray(m.data, dtype=np.float32)
        var = np.ascontiguousarray(np.asarray(m.err, dtype=np.float32) ** 2)
        bad = (np.asarray(m.dq) != 0) | ~np.isfinite(sci) | ~np.isfinite(var) | (var <= 0)
    sci[bad], var[bad] = 0.0, 1.0
    return sci, var, bad


rng = np.random.default_rng(0)
pos = rng.uniform(20, 4068, size=(N_POSITIONS, 2))
offs = [(dy, dx) for dy in range(-R_KERNEL, R_KERNEL + 1) for dx in range(-R_KERNEL, R_KERNEL + 1)]


def cpu_work(sci, var, bad, ref):
    t = {}
    s = time.perf_counter()
    data = sci - sep.Background(sci, mask=bad).back()
    t["background"] = time.perf_counter() - s
    s = time.perf_counter()
    good = (~bad).astype(np.float64)
    w = ndimage.gaussian_filter(good, HP_SIGMA)
    hp = data - ndimage.gaussian_filter(np.where(bad, 0, data), HP_SIGMA) / np.maximum(w, 1e-3)
    rhp = ref - ndimage.gaussian_filter(ref, HP_SIGMA)
    t["high_pass"] = time.perf_counter() - s
    s = time.perf_counter()
    ys = rng.integers(R_KERNEL, 4088 - R_KERNEL, FIT_SAMPLES)
    xs = rng.integers(R_KERNEL, 4088 - R_KERNEL, FIT_SAMPLES)
    a = np.stack([rhp[ys - dy, xs - dx] for dy, dx in offs] + [np.ones(FIT_SAMPLES)], 1)
    sol, *_ = np.linalg.lstsq(a, hp[ys, xs], rcond=None)
    t["kernel_fit"] = time.perf_counter() - s
    s = time.perf_counter()
    kern = sol[:-1].reshape(2 * R_KERNEL + 1, -1)
    diff = hp - ndimage.convolve(rhp, kern, mode="constant") - sol[-1]
    t["convolve_subtract"] = time.perf_counter() - s
    s = time.perf_counter()
    sig = np.sqrt(np.maximum(var, 1e-12))
    lab, n = ndimage.label(np.abs(diff) > DETECT_SIGMA * sig)
    t["detect"] = time.perf_counter() - s
    s = time.perf_counter()
    iv = np.where(bad, 0, 1 / np.maximum(var, 1e-12))
    num = ndimage.gaussian_filter(diff * iv, PSF_SIGMA)
    den = ndimage.gaussian_filter(iv, PSF_SIGMA / np.sqrt(2))
    iy, ix = pos[:, 1].astype(int), pos[:, 0].astype(int)
    flux = num[iy, ix] / np.maximum(den[iy, ix], 1e-30)
    t["matched_filter"] = time.perf_counter() - s
    return t, int(n), float(np.nanmedian(flux))


def gauss_kernel(sigma: float, dev):
    r = int(np.ceil(4 * sigma))
    x = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    g = torch.exp(-(x**2) / (2 * sigma**2))
    return g / g.sum(), r


def gblur(img, sigma):  # separable Gaussian, zero padding (as ndimage mode="constant" is not; close enough)
    g, r = gauss_kernel(sigma, img.device)
    x = img[None, None]
    x = torch.nn.functional.conv2d(x, g.view(1, 1, 1, -1), padding=(0, r))
    x = torch.nn.functional.conv2d(x, g.view(1, 1, -1, 1), padding=(r, 0))
    return x[0, 0]


def gpu_work(sci, var, bad, ref):
    t = {}
    dev = "cuda"
    s = time.perf_counter()
    data_np = sci - sep.Background(sci, mask=bad).back()  # sep stays on the CPU
    t["background"] = time.perf_counter() - s
    s = time.perf_counter()
    data, v = torch.from_numpy(data_np).to(dev), torch.from_numpy(var).to(dev)
    b, r_ = torch.from_numpy(bad).to(dev), torch.from_numpy(ref.astype(np.float32)).to(dev)
    torch.cuda.synchronize()
    t["to_gpu"] = time.perf_counter() - s
    s = time.perf_counter()
    good = (~b).float()
    hp = data - gblur(torch.where(b, 0, data), HP_SIGMA) / gblur(good, HP_SIGMA).clamp_min(1e-3)
    rhp = r_ - gblur(r_, HP_SIGMA)
    torch.cuda.synchronize()
    t["high_pass"] = time.perf_counter() - s
    s = time.perf_counter()
    ys = torch.randint(R_KERNEL, 4088 - R_KERNEL, (FIT_SAMPLES,), device=dev)
    xs = torch.randint(R_KERNEL, 4088 - R_KERNEL, (FIT_SAMPLES,), device=dev)
    a = torch.stack([rhp[ys - dy, xs - dx] for dy, dx in offs] + [torch.ones(FIT_SAMPLES, device=dev)], 1)
    sol = torch.linalg.lstsq(a, hp[ys, xs][:, None]).solution[:, 0]
    torch.cuda.synchronize()
    t["kernel_fit"] = time.perf_counter() - s
    s = time.perf_counter()
    kern = sol[:-1].reshape(1, 1, 2 * R_KERNEL + 1, -1).flip(-1, -2)
    diff = hp - torch.nn.functional.conv2d(rhp[None, None], kern, padding=R_KERNEL)[0, 0] - sol[-1]
    torch.cuda.synchronize()
    t["convolve_subtract"] = time.perf_counter() - s
    s = time.perf_counter()
    mask = (diff.abs() > DETECT_SIGMA * v.clamp_min(1e-12).sqrt()).cpu().numpy()
    lab, n = ndimage.label(mask)  # connected components on the CPU
    t["detect"] = time.perf_counter() - s
    s = time.perf_counter()
    iv = torch.where(b, 0, 1 / v.clamp_min(1e-12))
    num = gblur(diff * iv, PSF_SIGMA)
    den = gblur(iv, PSF_SIGMA / np.sqrt(2))
    p_ = torch.from_numpy(pos.astype(np.int64)).to(dev)
    flux = (num[p_[:, 1], p_[:, 0]] / den[p_[:, 1], p_[:, 0]].clamp_min(1e-30)).cpu().numpy()
    torch.cuda.synchronize()
    t["matched_filter"] = time.perf_counter() - s
    return t, int(n), float(np.nanmedian(flux))


# %% Run
ref = None
rows = {"cpu": [], "gpu": []}
for i, path in enumerate(paths):
    s = time.perf_counter()
    sci, var, bad = load(path)
    t_load = time.perf_counter() - s
    if ref is None:  # the first image is the reference
        ref = sci - sep.Background(sci, mask=bad).back()
        continue
    t, n_cpu, _ = cpu_work(sci, var, bad, ref)
    rows["cpu"].append({"load": t_load, **t})
    if GPU:
        gpu_work(sci, var, bad, ref) if i == 1 else None  # warm-up (CUDA start, kernels)
        t, n_gpu, _ = gpu_work(sci, var, bad, ref)
        rows["gpu"].append({"load": t_load, **t})
    print(f"image {i}: cpu {sum(rows['cpu'][-1].values()):.1f} s"
          + (f", gpu {sum(rows['gpu'][-1].values()):.1f} s" if GPU else "")
          + f"  (detections cpu {n_cpu}" + (f", gpu {n_gpu})" if GPU else ")"))

# %% Summary: paste this line back
for k in ("cpu", "gpu"):
    if rows[k]:
        med = {s: round(float(np.median([r[s] for r in rows[k]])), 3) for s in rows[k][0]}
        med["total_s_per_image"] = round(sum(med.values()), 2)
        result[k] = med
print(json.dumps(result))
out_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else args.work
tag = "gpu" if GPU else "cpu"
(out_dir / f"bench-{machine['host']}-{tag}.json").write_text(json.dumps(result, indent=1))
for q in args.work.glob("*.asdf"):  # leave no images behind in a committed version's output
    if not args.local_dir:
        q.unlink()
