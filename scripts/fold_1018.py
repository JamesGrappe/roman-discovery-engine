# Phase-fold the 16 strongest 1018 variables (scenediff light curves) on a fine Lomb-Scargle
# period over both blocks; writes out/forcedvar-1018-wfi01-all/folded.png.
import numpy as np, pyarrow.parquet as pq, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
from astropy.timeseries import LombScargle
S = Path("store-mast-1018-wfi01-F146-every4")
t = {k: np.asarray(v) for k, v in pq.read_table(S / "timedomain/forced-variables-F146-scene-all.parquet").to_pydict().items()}
var = t["variable"].astype(bool)
sc = pq.read_table(S / "timedomain/scene-F146-all.parquet", columns=["candidate", "mjd", "flux", "err"])
cand = sc["candidate"].to_numpy(); MJD, F, E = (sc[c].to_numpy() for c in ["mjd", "flux", "err"])
v = np.flatnonzero(var)
v = v[np.argsort(-t["excess"][v])][:16]
fig, axes = plt.subplots(4, 4, figsize=(16, 12)); res = []
for ax, j in zip(axes.ravel(), v):
    m = (cand == t["position"][j]) & np.isfinite(F)
    mjd, f, e = MJD[m], F[m], E[m]
    th = (mjd - mjd.min()) * 24
    b = th > 24
    # independent fine LS on the two blocks together, 2 h - 60 h
    freq = np.linspace(1 / 60, 1 / 2, 200000)
    pw = LombScargle(th, f, e).power(freq)
    P = 1 / freq[np.argmax(pw)]
    ph = (th / P) % 1
    ax.errorbar(ph, f, e, fmt="o", ms=2, lw=0.4, color="C0", alpha=0.7)
    ax.errorbar(ph[~b], f[~b], e[~b], fmt="o", ms=2.5, lw=0.4, color="C3", label="block 1")
    ax.set_title(f"{t['ra'][j]:.4f} {t['dec'][j]:+.4f}  ref {t['ref_flux'][j]:.0f}\nP = {P:.3f} h (forcedvar {t['period_h'][j]:.1f})", fontsize=8)
    # fold quality: scatter about a binned mean vs raw scatter
    bins = np.linspace(0, 1, 21); idx = np.digitize(ph, bins) - 1
    mean = np.array([np.median(f[idx == k]) if (idx == k).any() else np.nan for k in range(20)])
    resid = f - mean[idx]
    q = np.nanstd(resid) / np.std(f)
    res.append((P, q))
    ax.text(0.02, 0.92, f"fold rms / raw rms {q:.2f}", transform=ax.transAxes, fontsize=7)
axes[0, 0].legend(fontsize=7)
for ax in axes[-1]: ax.set_xlabel("phase")
fig.tight_layout(); fig.savefig("out/forcedvar-1018-wfi01-all/folded.png", dpi=90)
for P, q in res: print(f"P {P:7.3f} h  fold/raw {q:.2f}")
