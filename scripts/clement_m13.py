"""Independent check: Clement's catalogue of variable stars in M13 (NGC 6205) on 1055 WFI14.

    uv run python scripts/clement_m13.py [store] [tag]

Needs data/clement/C1639p365.html from https://www.astro.utoronto.ca/~cclement/cat/C1639p365
(positions, periods, types; no epochs, so unlike the OGLE check there is no timing test).
For every catalogued variable (CST, "constant", left out) on the grid's filled cells: the
nearest position within MATCH_ARCSEC (or within BLEND_ARCSEC one that forcedvar found
variable with the catalogue's period), forcedvar's verdict, why not if not (saturated: the
SATURATED bit of the DQ plane within SAT_BOX_PX of its pixel in one template exposure; a
stare's reference is mostly empty cells, so its holes do not mark saturated stars), and the
light curve, folded on the catalogue period where it is under the
17 h span. Writes out/clement-m13/{matches.csv,curves.png}.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from astropy.io import fits
from astropy.wcs import WCS

from roman_engine.blockref import load
from roman_engine.image import load_exposure
from roman_engine.refdiff import Grid, forced_table
from roman_engine.sky import tangent_arcsec

MATCH_ARCSEC = 0.5
BLEND_ARCSEC = 1.0
PERIOD_TOL = 0.05
SATURATED = 2  # DQ bit
SAT_BOX_PX = 1
ROW = re.compile(r"^(\S+)\s+(\d\d:\d\d:\d\d\.\d+)\s+([+-]\d\d:\d\d:\d\d\.\d+)")

store = Path(sys.argv[1] if len(sys.argv) > 1 else "store-mast-1055-wfi14-F146")
tag = sys.argv[2] if len(sys.argv) > 2 else "-season"
band = "F146"
work = Path("data/work-1055")
out = Path("out/clement-m13")
out.mkdir(parents=True, exist_ok=True)
td = store / "timedomain"


def sexa(s: str, hours: bool) -> float:
    sign = -1.0 if s.startswith("-") else 1.0
    d, m, x = (abs(float(v)) for v in s.split(":"))
    return sign * (d + m / 60 + x / 3600) * (15.0 if hours else 1.0)


text = re.sub(r"<[^>]*>", "", Path("data/clement/C1639p365.html").read_text(encoding="utf-8", errors="replace"))
cat = []
for line in text.splitlines():
    m = ROW.match(line)
    if not m:
        continue
    vtype = line[60:65].strip()
    if vtype.startswith("CST"):
        continue
    per = line[36:44].strip()
    cat.append(dict(id=m.group(1), ra=sexa(m.group(2), True), dec=sexa(m.group(3), False),
                    P=float(per) if re.fullmatch(r"[0-9.]+", per) else np.nan,
                    mag=line[45:51].strip(), amp=line[52:57].strip(), type=vtype or "?"))
print(f"Clement M13: {len(cat)} variables listed (CST left out)")

grid = Grid(**json.loads((work / f"refdiff-{band}" / "grid.json").read_text()))
ref = load(work / f"refdiff-{band}" / "ref.f32", grid)
ra = np.array([c["ra"] for c in cat])
dec = np.array([c["dec"] for c in cat])
xy = tangent_arcsec(ra, dec, grid.centre_ra, grid.centre_dec)
fx = (xy[:, 0] - grid.x0) / grid.cell - 0.5
fy = (xy[:, 1] - grid.y0) / grid.cell - 0.5
ix, iy = np.round(fx).astype(int), np.round(fy).astype(int)
on = (ix >= 0) & (ix < grid.nx) & (iy >= 0) & (iy < grid.ny)
# inside the footprint: filled cells around it (a saturated star's own hole still counts)
inside = np.zeros(len(cat), dtype=bool)
r_box = 40
for k in np.flatnonzero(on):
    box = ref[max(iy[k] - r_box, 0) : iy[k] + r_box, max(ix[k] - r_box, 0) : ix[k] + r_box]
    inside[k] = np.isfinite(box).mean() > 0.3
del ref
raw = sorted(Path("data/raw-1055").glob("*_cal.asdf"))[0]
exp = load_exposure(raw)
wcs = WCS(fits.Header.fromtextfile(str(next((Path(store.name + "-every8") / "headers-aligned").glob(raw.stem + "*")))))
px, py = (np.rint(v).astype(int) for v in wcs.world_to_pixel_values(ra, dec))
sat = np.zeros(len(cat), dtype=bool)
for k in range(len(cat)):
    b = exp.dq[max(py[k] - SAT_BOX_PX, 0) : py[k] + SAT_BOX_PX + 1, max(px[k] - SAT_BOX_PX, 0) : px[k] + SAT_BOX_PX + 1]
    sat[k] = b.size > 0 and bool((b & SATURATED).any())
del exp
print(f"on the field: {inside.sum()}  ({', '.join(f'{t} {n}' for t, n in sorted({c['type']: sum(cc['type'] == c['type'] for cc in np.array(cat)[inside]) for c in np.array(cat)[inside]}.items()))})")

pos = pq.read_table(td / f"forced-positions-{band}{tag}.parquet")
pxy = tangent_arcsec(pos["ra"].to_numpy(), pos["dec"].to_numpy(), grid.centre_ra, grid.centre_dec)
tree = cKDTree(pxy)
d0, n0 = tree.query(xy[inside])
close = d0 < 1.0
off = np.median(xy[inside][close] - pxy[n0[close]], axis=0) if close.sum() >= 3 else np.zeros(2)
print(f"catalogue - ours: {off[0] * 1000:+.0f}, {off[1] * 1000:+.0f} mas (median of {close.sum()} within 1\")")
fv = pq.read_table(td / f"forced-variables-{band}{tag}.parquet").to_pydict()
row_of = {p: j for j, p in enumerate(fv["position"])}

rows = []
for k, c in zip(np.flatnonzero(inside), np.array(cat)[inside], strict=True):
    q0 = xy[k] - off
    d, p = tree.query(q0)
    how = "nearest"
    for q in sorted(tree.query_ball_point(q0, BLEND_ARCSEC), key=lambda q: np.hypot(*(pxy[q] - q0))):
        j = row_of.get(q)
        if (j is not None and fv["variable"][j] and np.isfinite(c["P"])
                and abs(fv["period_h"][j] / (c["P"] * 24) - 1) < PERIOD_TOL):
            p, d, how = q, float(np.hypot(*(pxy[q] - q0))), "period"
            break
    r = dict(c, sep_arcsec=float(d), match=how, saturated=bool(sat[k]),
             position=int(p) if d < (MATCH_ARCSEC if how == "nearest" else BLEND_ARCSEC) else -1)
    j = row_of.get(r["position"]) if r["position"] >= 0 else None
    if j is not None:
        for col in ("kind", "ref_flux", "variable", "excess", "binned", "eta", "amplitude", "period_h", "blend", "n_points"):
            r[col] = fv[col][j]
    rows.append(r)

for r in rows:
    if r.get("variable"):
        verdict = "variable" + (" (saturated core)" if r["saturated"] else "")
    elif "variable" in r:
        verdict = f"not flagged (excess {r['excess']:.2f}, binned {r['binned']:.2f}, ref {r['ref_flux']:.0f})"
    elif r["saturated"]:
        verdict = "saturated"
    else:
        verdict = f"no position within {MATCH_ARCSEC}\" (nearest {r['sep_arcsec']:.2f}\")"
    per = f"P {r['P']:.4f} d" if np.isfinite(r["P"]) else "P --"
    ours = f", ours {r['period_h'] / 24:.4f} d" if r.get("variable") and np.isfinite(r.get("period_h", np.nan)) else ""
    print(f"  V{r['id']:<6} {r['type']:<6} {per}{ours}  V={r['mag']:<6}: {verdict}")
    r["verdict"] = verdict
found = sum(bool(r.get("variable")) for r in rows)
print(f"flagged variable: {found} of {len(rows)} on the field; "
      f"{sum(r['saturated'] for r in rows)} saturated, "
      f"{sum(bool(r.get('variable')) for r in rows if not r['saturated'])} of {sum(not r['saturated'] for r in rows)} unsaturated")

cols = ["id", "type", "P", "mag", "amp", "sep_arcsec", "match", "position", "saturated", "kind", "ref_flux",
        "variable", "excess", "binned", "eta", "amplitude", "period_h", "blend", "n_points", "verdict"]
with open(out / "matches.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({c: r.get(c, "") for c in cols})

show = [r for r in rows if "variable" in r]
if show:
    want = sorted({r["position"] for r in show})
    lc = pq.read_table(forced_table(td, band, tag), columns=["position", "mjd", "flux", "flux_err"],
                       filters=[("position", "in", want)])
    P_, M_, F_ = (lc[c].to_numpy() for c in ("position", "mjd", "flux"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nc = 5
    nr = -(-len(show) // nc)
    fig, axes = plt.subplots(nr, nc, figsize=(3.3 * nc, 2.6 * nr), squeeze=False)
    t0 = M_.min()
    for ax, r in zip(axes.ravel(), show, strict=False):
        m = P_ == r["position"]
        h = (M_[m] - t0) * 24
        ax.plot(h, F_[m], ".", ms=1.5, color="C0" if r.get("variable") else "C3")
        ax.set_title(f"V{r['id']} {r['type']} P={r['P']:.3f}d\n"
                     f"{'variable' if r.get('variable') else 'NOT flagged'}"
                     f"{'' if not np.isfinite(r.get('period_h', np.nan)) else f', ours {r['period_h']:.1f} h'}", fontsize=8)
        ax.tick_params(labelsize=6)
    for ax in axes.ravel()[len(show):]:
        ax.axis("off")
    fig.supxlabel("hours")
    plt.tight_layout()
    plt.savefig(out / "curves.png", dpi=80)
print(f"-> {out}/matches.csv, curves.png")
