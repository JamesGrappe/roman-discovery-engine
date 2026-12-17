"""Independent check: OGLE-IV LMC RR Lyrae (Soszynski et al. 2016) in program 1018's field.

    uv run python scripts/ogle_rrl_1018.py [store] [tag]

Needs data/ogle/{ident,RRab,RRc,RRd}.dat from
https://www.astrouw.edu.pl/ogle/ogle4/OCVS/lmc/rrlyr/. For every OGLE RR Lyrae on our grid's
filled cells: nearest position (within MATCH_ARCSEC), forcedvar's verdict and statistics,
and the light curve folded on OGLE's period. OGLE's period and time of maximum predict when
each star peaks in 2026, ~5000 days later (period errors ~1e-6 d: < 0.02 in phase), so the
phase at which our light curve peaks (from a 3-harmonic fit at OGLE's period) is a test of our
timing and photometry that uses nothing of ours but the light curve. Writes
out/ogle-rrl-1018/{matches.csv,folded.png}.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from roman_engine.blockref import load
from roman_engine.refdiff import Grid
from roman_engine.sky import tangent_arcsec

MATCH_ARCSEC = 0.5
BLEND_ARCSEC = 1.0
PERIOD_TOL = 0.05
HARMONICS = 3
HJD_MINUS_MJD = 2400000.5 - 2450000.0  # OGLE times are HJD - 2450000

store = Path(sys.argv[1] if len(sys.argv) > 1 else "store-mast-1018-wfi01-F146")
tag = sys.argv[2] if len(sys.argv) > 2 else "-season"
band = "F146"
ogle = Path("data/ogle")
work = Path("data/work-1018")
out = Path("out/ogle-rrl-1018")
out.mkdir(parents=True, exist_ok=True)
td = store / "timedomain"


def sexa(s: str, hours: bool) -> float:
    sign = -1.0 if s.startswith("-") else 1.0
    d, m, x = (abs(float(v)) for v in s.split(":"))
    return sign * (d + m / 60 + x / 3600) * (15.0 if hours else 1.0)


ident = {}
for line in (ogle / "ident.dat").read_text().splitlines():
    f = line.split()
    ident[f[0]] = (f[1], sexa(f[2], True), sexa(f[3], False))
params = {}
for name in ("RRab", "RRc", "RRd"):
    for line in (ogle / f"{name}.dat").read_text().splitlines():
        def num(a: int, b: int) -> float:  # README byte ranges, 1-based inclusive; "-" is missing
            v = line[a - 1 : b].strip()
            return float(v) if v not in ("", "-") else np.nan

        params[line[:20].strip()] = dict(I=num(23, 28), P=num(38, 46), T0=num(59, 68), Iamp=num(71, 75))

grid = Grid(**json.loads((work / f"refdiff-{band}" / "grid.json").read_text()))
refs = [load(work / f"blockref-{band}" / f"b{k}" / "ref.f32", grid) for k in (0, 1)]
ids = np.array([i for i in ident if i in params])
ra = np.array([ident[i][1] for i in ids])
dec = np.array([ident[i][2] for i in ids])
near = (np.abs(dec - grid.centre_dec) < 1.0) & (np.abs(ra - grid.centre_ra) * np.cos(np.radians(dec)) < 1.0)
ids, ra, dec = ids[near], ra[near], dec[near]
xy = tangent_arcsec(ra, dec, grid.centre_ra, grid.centre_dec)
ix = np.round((xy[:, 0] - grid.x0) / grid.cell - 0.5).astype(int)
iy = np.round((xy[:, 1] - grid.y0) / grid.cell - 0.5).astype(int)
on = (ix >= 0) & (ix < grid.nx) & (iy >= 0) & (iy < grid.ny)
inside = np.zeros(len(ids), dtype=bool)
inside[on] = np.isfinite(refs[0][iy[on], ix[on]]) | np.isfinite(refs[1][iy[on], ix[on]])
del refs
print(f"OGLE RR Lyrae on the field's filled cells: {inside.sum()} "
      f"({', '.join(f'{t} {sum(ident[i][0] == t for i in ids[inside])}' for t in ('RRab', 'RRc', 'RRd'))})")

pos = pq.read_table(td / f"forced-positions-{band}{tag}.parquet")
pra, pdec = pos["ra"].to_numpy(), pos["dec"].to_numpy()
pxy = tangent_arcsec(pra, pdec, grid.centre_ra, grid.centre_dec)
from scipy.spatial import cKDTree  # noqa: E402

tree = cKDTree(pxy)
d, nearest = tree.query(xy[inside])
# astrometric offset between the catalogues, from the close matches
close = d < 1.0
off = np.median(xy[inside][close] - pxy[nearest[close]], axis=0)
print(f"OGLE - ours: {off[0] * 1000:+.0f}, {off[1] * 1000:+.0f} mas (median of {close.sum()} within 1\")")
d, nearest = tree.query(xy[inside] - off)
fv = pq.read_table(td / f"forced-variables-{band}{tag}.parquet").to_pydict()
row_of = {p: j for j, p in enumerate(fv["position"])}
br = pq.read_table(td / f"blockref-{band}{tag}.parquet").to_pydict()
spike_of = dict(zip(br["position"], br["spike_dist"], strict=True))

rows = []
for k, i in enumerate(ids[inside]):
    p, sep, how = int(nearest[k]), float(d[k]), "nearest"
    # OGLE's ~1" seeing blends what Roman resolves: within BLEND_ARCSEC, prefer the position
    # that forcedvar found variable with OGLE's period (an independent agreement)
    for q in sorted(tree.query_ball_point(xy[inside][k] - off, BLEND_ARCSEC),
                    key=lambda q: np.hypot(*(pxy[q] - xy[inside][k] + off))):
        j = row_of.get(q)
        if j is not None and fv["variable"][j] and abs(fv["period_h"][j] / (params[i]["P"] * 24) - 1) < PERIOD_TOL:
            p, sep, how = q, float(np.hypot(*(pxy[q] - xy[inside][k] + off))), "period"
            break
    r = dict(id=i, type=ident[i][0], **params[i], sep_arcsec=sep, match=how,
             position=p if sep < (MATCH_ARCSEC if how == "nearest" else BLEND_ARCSEC) else -1)
    j = row_of.get(p) if r["position"] >= 0 else None
    if j is not None:
        for c in ("kind", "ref_flux", "variable", "excess", "binned", "eta", "amplitude", "period_h", "blend", "n_points"):
            r[c] = fv[c][j]
    r["spike_dist"] = spike_of.get(p, np.nan) if j is not None else np.nan
    rows.append(r)

matched = [r for r in rows if r["position"] >= 0 and "variable" in r]
found = [r for r in matched if r["variable"]]
print(f"matched (nearest within {MATCH_ARCSEC}\", or within {BLEND_ARCSEC}\" with OGLE's period): "
      f"{len(matched)} of {len(rows)}; flagged variable: {len(found)}")
for r in rows:
    if r["position"] < 0 or "variable" not in r:
        print(f"  not measured: {r['id']} {r['type']} I={r['I']:.2f} nearest position {r['sep_arcsec']:.2f}\"")
    elif not r["variable"]:
        print(f"  missed: {r['id']} {r['type']} I={r['I']:.2f} P={r['P']:.3f} d Iamp={r['Iamp']:.2f} "
              f"kind={r['kind']} ref={r['ref_flux']:.0f} excess={r['excess']:.2f} binned={r['binned']:.2f} "
              f"blend={r['blend']} n={r['n_points']}")

# light curves of the matched ones, folded on OGLE's ephemeris
want = sorted({r["position"] for r in matched})
lc = pq.read_table(td / f"refdiff-forced-{band}{tag}.parquet", columns=["position", "mjd", "flux", "flux_err"],
                   filters=[("position", "in", want)])
P_, M_, F_, E_ = (lc[c].to_numpy() for c in ("position", "mjd", "flux", "flux_err"))


def harmonic_fit(phase: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.column_stack([np.ones_like(phase)] + [f(2 * np.pi * h * phase) for h in range(1, HARMONICS + 1)
                                                  for f in (np.cos, np.sin)])
    sol, *_ = np.linalg.lstsq(a * w[:, None], y * w, rcond=None)
    grid_ph = np.linspace(0, 1, 1000, endpoint=False)
    ag = np.column_stack([np.ones_like(grid_ph)] + [f(2 * np.pi * h * grid_ph) for h in range(1, HARMONICS + 1)
                                                    for f in (np.cos, np.sin)])
    return grid_ph, ag @ sol


for r in matched:
    m = (P_ == r["position"]) & np.isfinite(F_) & (E_ > 0)
    hjd = M_[m] + HJD_MINUS_MJD  # heliocentric correction (< 0.006 d here) left out
    ph = ((hjd - r["T0"]) / r["P"]) % 1.0
    g, model = harmonic_fit(ph, F_[m], 1.0 / E_[m])
    r["phase_max"] = float(g[np.argmax(model)])
    r["phase_cover"] = float(len(np.unique(np.floor(ph * 20))) / 20)
    tot = r["ref_flux"] + model
    r["amp_mag"] = float(2.5 * np.log10(tot.max() / tot.min())) if tot.min() > 0 else np.nan
    r["_ph"], r["_f"], r["_g"], r["_m"] = ph, F_[m], g, model

good = [r for r in matched if r["phase_cover"] >= 0.6]
dph = np.array([((r["phase_max"] + 0.5) % 1.0) - 0.5 for r in good])
print(f"phase of maximum (0 = OGLE's ephemeris) for {len(good)} with >= 60% phase coverage: "
      f"median {np.median(dph):+.3f}, spread {1.4826 * np.median(np.abs(dph - np.median(dph))):.3f}; "
      f"within +-0.1: {(np.abs(dph) < 0.1).sum()}")
ph_h = np.array([r["period_h"] for r in matched], dtype=float)
P_h = np.array([r["P"] * 24 for r in matched])
ok = np.isfinite(ph_h)
print(f"forcedvar's own period within 5% of OGLE's: {(np.abs(ph_h[ok] / P_h[ok] - 1) < 0.05).sum()} of {ok.sum()}")

cols = ["id", "type", "I", "P", "Iamp", "sep_arcsec", "match", "position", "kind", "ref_flux", "variable", "excess", "binned",
        "eta", "amplitude", "period_h", "blend", "n_points", "spike_dist", "phase_max", "phase_cover", "amp_mag"]
with open(out / "matches.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({c: r.get(c, "") for c in cols})

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

show = sorted(matched, key=lambda r: r["I"])[:24]
nc = 6
fig, axes = plt.subplots((len(show) + nc - 1) // nc, nc, figsize=(3.2 * nc, 2.6 * ((len(show) + nc - 1) // nc)),
                         squeeze=False)
for ax, r in zip(axes.ravel(), show, strict=False):
    for sh in (0, 1):
        ax.plot(r["_ph"] + sh, r["_f"], ".", ms=1.5, color="C0" if r["variable"] else "C3", alpha=0.5)
        ax.plot(r["_g"] + sh, r["_m"], "-", color="k", lw=0.8)
    ax.axvline(1.0, color="g", lw=0.8)
    ax.set_title(f"{r['id'][-5:]} {r['type']} P={r['P']:.3f}d\nmax at {r['phase_max']:.2f}"
                 f"{'' if r['variable'] else '  (missed)'}", fontsize=8)
    ax.tick_params(labelsize=6)
for ax in axes.ravel()[len(show):]:
    ax.axis("off")
fig.supxlabel("phase from OGLE's time of maximum (green: predicted maximum)")
plt.tight_layout()
plt.savefig(out / "folded.png", dpi=80)
print(f"-> {out}/matches.csv, folded.png")
