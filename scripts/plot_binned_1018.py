# Light curves of variables found only by forcedvar's binned statistic (every-4, refdiff forced
# photometry), common term removed per exposure as in forcedvar; 16 drawn at random.
#   uv run python scripts/plot_binned_1018.py [store] [tag] [binned-only|controls]
# Writes out/forcedvar-1018-binned/<what><tag>.png.
import sys
import numpy as np, pyarrow.parquet as pq, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path

from roman_engine.refdiff import forced_table
store, tag, what = (sys.argv[1:] + ["store-mast-1018-wfi01-F146-every4", "-all", "binned-only"][len(sys.argv) - 1:])[:3]
td = Path(store) / "timedomain"
v = {k: np.asarray(x) for k, x in pq.read_table(td / f"forced-variables-F146{tag}.parquet").to_pydict().items()}
byx = (v["excess"] > 3) & (v["eta"] < 1)
is_c = v["kind"] == "control"
pick = np.flatnonzero(v["variable"].astype(bool) & ~byx & (is_c if what == "controls" else ~is_c))
rng = np.random.default_rng(1)
pick = rng.choice(pick, min(16, len(pick)), replace=False)
want = set(v["position"][pick].tolist())
path = forced_table(td, "F146", tag)
t = pq.read_table(path, columns=["position", "mjd", "flux", "ref_flux"])
pos, mjd, f, ref = (t[c].to_numpy().astype(np.float64) if c != "position" else t[c].to_numpy() for c in ("position", "mjd", "flux", "ref_flux"))
del t
kinds = pq.read_table(td / f"forced-positions-F146{tag}.parquet", columns=["kind"])["kind"].to_numpy(zero_copy_only=False)
ctrl = kinds[pos] == "control"
sel = ctrl | np.isin(pos, list(want))  # only what is needed: controls (common term) and the picks
pos, mjd, f, ref, ctrl = pos[sel], mjd[sel], f[sel], ref[sel], ctrl[sel]
exps, e = np.unique(mjd, return_inverse=True)
fc = f.copy()
for k in range(len(exps)):
    m = (e == k) & ctrl & np.isfinite(f) & (ref > 0)
    a = np.c_[np.ones(m.sum()), ref[m]]
    keep = np.ones(m.sum(), bool)
    for _ in range(3):
        coef, *_ = np.linalg.lstsq(a[keep], f[m][keep], rcond=None)
        r = f[m] - a @ coef
        keep = np.abs(r) < 3 * 1.4826 * np.median(np.abs(r[keep]))
    fc[e == k] -= coef[0] + coef[1] * np.maximum(ref[e == k], 0)
fig, axes = plt.subplots(4, 4, figsize=(18, 12))
t0 = mjd.min()
for ax, j in zip(axes.ravel(), pick):
    m = (pos == v["position"][j]) & np.isfinite(fc)
    th = (mjd[m] - t0) * 24
    y = fc[m]
    blk = th > 100
    ms = 1 if len(th) > 400 else 2
    for b, col in ((False, "C3"), (True, "C0")):
        s = blk == b
        x = th[s] - (th[s].min() if b else 0) + (0 if not b else th[~blk].max() + 5)
        ax.plot(x, y[s], ".", ms=ms, color=col, alpha=0.5)
        ed = np.arange(x.min(), x.max() + 0.5, 0.5)
        idx = np.digitize(x, ed)
        ys = y[s]
        bm = [(x[idx == i].mean(), ys[idx == i].mean()) for i in np.unique(idx) if (idx == i).sum() >= 3]
        if bm:
            ax.plot(*np.array(bm).T, "-", color="k", lw=0.8)
    ax.set_title(f"pos {v['position'][j]} {v['kind'][j]} ref {v['ref_flux'][j]:.0f}\nbinned {v['binned_first'][j]:.1f}/{v['binned_last'][j]:.1f} "
                 f"excess {v['excess'][j]:.1f} eta {v['eta'][j]:.2f} P {v['period_h'][j]:.1f} h", fontsize=7)
for ax in axes[-1]: ax.set_xlabel("hours (block 2 shifted next to block 1)")
fig.tight_layout(); fig.savefig(f"out/forcedvar-1018-binned/{what}{tag}.png", dpi=80)
print("ok", len(pick))
