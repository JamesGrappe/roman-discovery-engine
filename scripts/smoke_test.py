"""Phase 0 smoke test: S3 listing -> one Roman SCA image -> sep extraction -> 24 PNG cutouts."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import sep
from PIL import Image

from roman_engine.cutouts import asinh_to_uint8, inside_mask, stamp
from roman_engine.image import load_exposure, pixel_scale_arcsec
from roman_engine.s3 import ROMAN_PREVIEW, anon_fs, fetch, first_science_key, list_dir

ROOT = Path(__file__).resolve().parents[1]
N_CUTOUTS = 24
STAMP = 64
DETECT_SIGMA = 1.5
MIN_AREA = 5


def peak_rss_mib() -> float:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [  # PROCESS_MEMORY_COUNTERS
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        c = Counters(cb=ctypes.sizeof(Counters))
        get_info = ctypes.windll.psapi.GetProcessMemoryInfo
        get_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        current_process = wintypes.HANDLE(-1)  # GetCurrentProcess() pseudo-handle
        ok = get_info(current_process, ctypes.byref(c), c.cb)
        if not ok:
            raise ctypes.WinError()
        return c.PeakWorkingSetSize / 2**20

    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**10  # KiB on Linux


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--survey", default="RomanWAS", choices=["RomanWAS", "RomanTDS"])
    p.add_argument("--band", default="H158")
    p.add_argument("--key", help="explicit S3 key (bucket/path); overrides --survey/--band")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    p.add_argument("--out-dir", type=Path, default=ROOT / "out" / "smoke")
    return p.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    fs = anon_fs()

    print(f"s3://{ROMAN_PREVIEW}/")
    for entry in list_dir(fs, ROMAN_PREVIEW):
        print(f"  {entry.removeprefix(ROMAN_PREVIEW + '/')}")

    key = args.key or first_science_key(fs, args.survey, args.band)
    print(f"\nimage: s3://{key}")
    path = fetch(fs, key, args.raw_dir)
    exp = load_exposure(path)

    sx, sy = pixel_scale_arcsec(exp.wcs)
    print(f"band:        {exp.band}")
    print(f"shape:       {exp.sci.shape}  dtype on disk: {exp.source_dtype}  in memory: float32")
    print(f"WCS:         {exp.wcs.has_celestial}  ({' / '.join(exp.wcs.wcs.ctype)})")
    print(f"pixel scale: {sx:.4f} x {sy:.4f} arcsec/px")
    print(f"DQ nonzero:  {np.count_nonzero(exp.dq) / exp.dq.size:.2%} of pixels")

    mask = exp.dq != 0
    bkg = sep.Background(exp.sci, mask=mask)
    data = exp.sci - bkg.back()
    sep.set_extract_pixstack(2_000_000)
    sep.set_sub_object_limit(4096)
    objs = sep.extract(data, DETECT_SIGMA, err=bkg.globalrms, mask=mask, minarea=MIN_AREA)
    flux = objs["flux"]
    print(f"\nbackground:  global {bkg.globalback:.4g}, rms {bkg.globalrms:.4g}")
    print(f"sources:     {len(objs)}  (thresh {DETECT_SIGMA} sigma, minarea {MIN_AREA})")
    pct = (5, 25, 50, 75, 95, 99)
    flux_pct = np.percentile(flux, pct)
    print("flux pct:    " + "  ".join(f"p{q}={v:.4g}" for q, v in zip(pct, flux_pct, strict=True)))

    usable = np.flatnonzero(inside_mask(objs["x"], objs["y"], data.shape, STAMP))
    chosen = np.random.default_rng(args.seed).choice(usable, size=N_CUTOUTS, replace=False)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for stale in args.out_dir.glob("cutout_*.png"):
        stale.unlink()
    for i in chosen:
        x, y = float(objs["x"][i]), float(objs["y"][i])
        png = asinh_to_uint8(stamp(data, x, y, STAMP), bkg.globalrms)
        Image.fromarray(png).save(args.out_dir / f"cutout_{i:06d}_x{x:.0f}_y{y:.0f}.png")

    written = sorted(args.out_dir.glob("cutout_*.png"))
    assert len(written) == N_CUTOUTS, f"expected {N_CUTOUTS} cutouts, found {len(written)}"
    print(f"\ncutouts:     {len(written)} x {STAMP}x{STAMP} -> {args.out_dir}")
    print(f"peak RSS:    {peak_rss_mib():.0f} MiB")
    print(f"wall clock:  {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
