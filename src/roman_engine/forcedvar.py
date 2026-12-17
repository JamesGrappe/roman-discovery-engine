"""Variable stars from refdiff forced photometry, calibrated on control stars.

    roman-forcedvar --store <store> --band F146 --make-positions
    roman-refdiff --store <store> --band F146 ... --forced <store>/timedomain/forced-positions-F146.parquet
    roman-forcedvar --store <store> --band F146 [--plots out/forcedvar]

``--make-positions`` writes the positions to measure: refdiff's candidates (refdiff-cands,
e.g. ``--min-images 4``) and N_CONTROLS control stars, spread evenly in log flux, from
roman-align's star list of its reference image, at least CONTROL_CLEAR_ARCSEC from any
candidate. ``--all-stars`` adds every star found in at least MIN_STAR_IMAGES of the usable
images (kind ``star``; controls are then drawn from these too), so variables that refdiff's
detection threshold missed are measured as well. ``--tag`` names the set (positions,
scenediff output and the variables table share it).

Reads ``refdiff-forced-<band>.parquet`` (or, with ``--source scene``, roman-scenediff's
``scene-<band>.parquet`` measured at the same positions) (roman-refdiff --forced: the difference flux at each
position in every exposure, from a positions table whose ``kind`` column marks candidates and
``control`` stars) and decides which positions vary:

1. Common term. Each exposure's control stars give an offset and a slope of difference
   against reference flux (a background error, and a flux-scale or PSF-width mismatch shared
   by every star; the slope is ~+4.5% with refdiff's dither-averaged reference in program 1054).
   Both are removed from every position: f = flux - offset_exposure - slope_exposure * ref.
   Exposures whose control stars still scatter MAX_IMAGE_RMS times more than usual are dropped.
2. Noise floor. A non-variable star's robust scatter is modelled as
   floor^2 = (K err)^2 + (ALPHA ref_flux)^2: the reported error (pixel noise, the reference's, and
   refdiff's ETA x prediction) plus a PSF mismatch growing with the star's flux, ALPHA from the
   controls. It extrapolates to stars fainter than the controls, where a lookup would not.
3. Statistics per position: excess = scatter / floor, and the von Neumann ratio
   eta = mean squared successive difference / variance in time order (about 2 for
   uncorrelated noise, well below 1 for variation smooth over several exposures).
4. Variable: excess > max(MIN_EXCESS, the controls' EXCESS_PCT percentile) and
   eta < MAX_ETA, with at least MIN_POINTS measurements. The same cut applied to the controls
   counts false positives. A variable within BLEND_ARCSEC of a stronger one is flagged
   ``blend``; one varying by more than MAX_REL_AMPLITUDE times its reference flux ``no_ref_source``. A
   Lomb-Scargle period (between MIN_PERIOD_H and twice the time
   span) is reported; a period longer than the span is only a lower limit.

``--with-psfmatch`` adds roman-psfmatch's measurements of degraded images (day 1 in program
1054): each image gets the common term of its controls removed and its errors scaled by its
controls' spread around their day-15 medians; a position's ``step`` is its error-weighted day-1
mean minus its day-15 median over the combined error, renormalised to the controls' robust
spread. Positions with |step| > STEP_SIGMA that do not vary within day 15 are ``slow``.

Memory: the measurements are read in two passes, never all at once (a season per detector
is ~10^9). First the control stars' rows (the common term per exposure, the exposures left
out), then positions in ranges of ~CHUNK_ROWS rows for the statistics; the noise floor, the
cuts, blends and the step need only one row per position. Light curves are read again only
for the variables, controls and slow positions (periods, plots). roman-season merge writes
its parts sorted by position, so a range reads only its own row groups.

Writes ``timedomain/forced-variables-<band>.parquet`` (one row per position: ra, dec, kind,
ref_flux, scatter, floor, excess, eta, amplitude, period_h, variable) and, with --plots, light
curves of the strongest variables next to control stars.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from astropy.timeseries import LombScargle

from roman_engine.colours import group_centres
from roman_engine.groups import incremental_groups
from roman_engine.sky import pairs_within

N_CONTROLS = 2000
CONTROL_CLEAR_ARCSEC = 1.0
STAR_CLEAR_ARCSEC = 0.3
STAR_MATCH_ARCSEC = 0.1
MIN_STAR_IMAGES = 10
MAX_IMAGE_RMS = 3.0
"""An exposure whose control stars scatter more than this times the median exposure's (robust
rms of each control's residual over its own robust spread) is left out: in program 1054 the
first exposure of day 15 (flux scale 0.946, mildly smeared, past roman-align's cut) is 6x."""
STEP_SIGMA = 5.0
"""--with-psfmatch: a position whose day-1 mean differs from its day-15 median by more than
this (step, in units of the control stars' robust spread) changed between the days."""
MIN_STEP_IMAGES = 2
BLOCK_GAP_DAYS = 1.0
"""Exposures separated by more than this are different blocks (1018: two blocks 12.3 d apart).
Variability is then measured about each block's own median, and the change between the first
and last block is the ``step`` (slow changers), as with --with-psfmatch."""
MIN_EXCESS = 3.0
BIN_HOURS = 0.5
MIN_BIN_POINTS = 3
MIN_BINNED = 3.0
"""binned: each block's points in BIN_HOURS bins (>= MIN_BIN_POINTS points), each bin mean
divided by its noise (the point-to-point scatter, robust rms of successive differences / sqrt 2,
over sqrt n), rms over bins. ~1 for noise; a signal slower than a bin grows as sqrt(points per
bin), so unlike excess (scatter / floor, an amplitude-to-noise ratio) it gains from cadence:
1018 at full cadence (4x the points) found no more variables by excess. Variable when binned >
max(MIN_BINNED, the controls' EXCESS_PCT percentile), as well as by excess and eta. With
blocks, binned is required in the first and the last block separately (binned_first,
binned_last): on 1018 every-4 the single statistic passed 9 of ~2000 controls at 3, as many as
its rate among all positions, so persistence is what separates stars from stretches of bad
data."""
EXCESS_PCT = 99.5
CHUNK_ROWS = 20_000_000
"""Measurements per pass-2 range (~1.5 GB of arrays)."""
MAX_ETA = 1.0
MIN_POINTS = 20
MIN_PERIOD_H = 0.3
MAX_REL_AMPLITUDE = 1.5
"""A variable whose 5-95% amplitude exceeds this times its reference flux varies by more than
the light of whatever is there: a new source, or (in 1054's checks, the top two) single-pixel
outliers near the position. Flagged ``no_ref_source``, listed apart, to be confirmed in the
images. Pulsating stars and eclipsing binaries stay below ~1."""
BLEND_ARCSEC = 0.6
"""A variable within this of another variable with a larger amplitude (DN/s) is flagged as a
blend: its aperture can pick up the other star's wing (refdiff's WIDE_RADIUS_PX is 0.55")."""


class Measurements:
    """Forced measurements on disk (a parquet file or a directory of parts), read by position."""

    def __init__(self, path: Path, pos: str, err: str) -> None:
        import pyarrow.dataset as ds

        self.data = ds.dataset(path, format="parquet")
        self.cols = {"pos": pos, "mjd": "mjd", "flux": "flux", "err": err, "ref": "ref_flux"}
        self.n_rows = sum(f.metadata.num_rows for f in self.data.get_fragments())

    def exposures(self) -> np.ndarray:
        """Sorted unique mjd, streamed one batch at a time."""
        seen = [np.unique(b.column(0).to_numpy()) for b in self.data.to_batches(columns=["mjd"])]
        return np.unique(np.concatenate(seen))

    def read(self, lo: int | None = None, hi: int | None = None, ids: np.ndarray | None = None) -> dict:
        """Rows with lo <= position < hi, or position in ids: pos, mjd, flux, err, ref."""
        import pyarrow.dataset as ds

        field = ds.field(self.cols["pos"])
        filt = field.isin(pa.array(np.asarray(ids, dtype=np.int64))) if ids is not None else (field >= lo) & (field < hi)
        t = self.data.to_table(columns=list(self.cols.values()), filter=filt)
        out = {k: t[c].to_numpy() for k, c in self.cols.items()}
        out["pos"] = out["pos"].astype(np.int64)
        for k in ("flux", "err", "ref"):
            out[k] = out[k].astype(np.float64)
        return out


def position_stats(
    pos: np.ndarray, mjd: np.ndarray, f: np.ndarray, err: np.ndarray, ref: np.ndarray, block: np.ndarray, n_blocks: int
) -> tuple[np.ndarray, dict, np.ndarray, np.ndarray, np.ndarray]:
    """Per position (sorted): (positions, statistics, n points, block change, block counts)."""
    order = np.lexsort((mjd, pos))
    pos_s = pos[order]
    starts = np.r_[0, np.flatnonzero(np.diff(pos_s)) + 1] if len(pos_s) else np.zeros(0, dtype=np.int64)
    ends = np.r_[starts[1:], len(pos_s)]
    n = len(starts)
    out = {k: np.full(n, np.nan) for k in ("ref_flux", "median", "scatter", "err", "eta", "amplitude", "period_h", "binned", "binned_first", "binned_last")}
    npts = np.zeros(n, dtype=np.int32)
    block_change = np.full(n, np.nan)
    block_n = np.zeros((n, 2), dtype=np.int64)
    for j, (a, b) in enumerate(zip(starts, ends, strict=True)):
        s = order[a:b]
        npts[j] = len(s)
        if len(s) < MIN_POINTS:
            continue
        y = f[s]
        bl = block[s]
        med = np.median(y)
        dev = y.copy()
        for k in np.unique(bl):
            dev[bl == k] -= np.median(y[bl == k])
        var = np.var(dev)
        same = bl[1:] == bl[:-1]
        out["ref_flux"][j] = np.median(ref[s])
        out["median"][j] = med
        out["scatter"][j] = 1.4826 * np.median(np.abs(dev))
        out["err"][j] = np.median(err[s])
        out["eta"][j] = np.mean(np.diff(dev)[same] ** 2) / var if var > 0 and same.any() else np.nan
        out["amplitude"][j] = np.percentile(dev, 95) - np.percentile(dev, 5)
        if same.any():
            dd = np.diff(dev)[same]
            sig_pp = 1.4826 * np.median(np.abs(dd - np.median(dd))) / np.sqrt(2.0)
            t_h = (mjd[s] - mjd[s][0]) * 24.0
            _, bi, bc = np.unique(np.c_[bl, np.floor(t_h / BIN_HOURS)], axis=0, return_inverse=True, return_counts=True)
            bi = bi.ravel()
            full = bc >= MIN_BIN_POINTS
            if sig_pp > 0 and full.sum() >= 2:
                bmean = np.bincount(bi, weights=dev, minlength=len(bc)) / bc
                z = bmean * np.sqrt(bc) / sig_pp
                out["binned"][j] = np.sqrt(np.mean(z[full] ** 2))
                if n_blocks > 1:  # each end block alone: a lasting variable passes in both
                    bin_block = np.bincount(bi, weights=bl, minlength=len(bc)) / bc
                    for key, k in (("binned_first", 0), ("binned_last", n_blocks - 1)):
                        m = full & (bin_block == k)
                        if m.sum() >= 2:
                            out[key][j] = np.sqrt(np.mean(z[m] ** 2))
        if n_blocks > 1:
            a_, b_ = bl == 0, bl == n_blocks - 1
            if a_.sum() >= MIN_STEP_IMAGES and b_.sum() >= MIN_STEP_IMAGES:
                block_change[j] = np.median(y[b_]) - np.median(y[a_])
                block_n[j] = (a_.sum(), b_.sum())
    return pos_s[starts], out, npts, block_change, block_n


def fit_floor(ref: np.ndarray, err: np.ndarray, scatter: np.ndarray) -> tuple[float, float]:
    """(K, ALPHA) of floor^2 = (K err)^2 + (ALPHA ref)^2, from the controls (medians, so the few
    variables among them do not pull). K: the median scatter / error of the fainter half, where
    the pixel noise dominates (refdiff's error on 1018 is ~1.4x the scatter: its ETA term for
    the PSF turning with the roll is too large within one roll; scenediff's ~1). ALPHA: the
    median scatter beyond K err per unit reference flux."""
    keep = np.isfinite(ref) & np.isfinite(err) & np.isfinite(scatter) & (ref > 0) & (err > 0)
    ref, err, scatter = ref[keep], err[keep], scatter[keep]
    faint = ref <= np.median(ref)
    k = float(np.median(scatter[faint] / err[faint]))
    extra = np.sqrt(np.maximum(scatter**2 - (k * err) ** 2, 0.0))
    return k, float(np.median(extra / ref))


def star_list(store: Path, scaled: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(ra, dec, flux, n_images) of every star in roman-align's star lists of the usable images
    (aligned headers): detections within STAR_MATCH_ARCSEC are one star, kept when found in at
    least MIN_STAR_IMAGES images (so single-image noise peaks and cosmic rays drop out).
    Grouped one image at a time (incremental_groups): all pairs at once grow with images squared
    (1018, 216 images x 64k stars: 79 GB before it was stopped). ``scaled``: fluxes divided by
    each image's roman-align flux scale first (the system refdiff's reference is in)."""
    from astropy.io import fits
    from astropy.wcs import WCS

    al = pq.read_table(store / "align.parquet").to_pydict()
    flag = "usable" if "usable" in al else "ok"
    ras, decs, fluxes, image = [], [], [], []
    for key, ok, fscale in zip(al["exposure"], al[flag], al["flux_scale"], strict=True):
        if not ok:
            continue
        name = Path(key).name.removesuffix(".asdf")
        st = np.load(store / "align" / "stars" / f"{name}.npz")
        wcs = WCS(fits.Header.fromtextfile(store / "headers-aligned" / f"{name}.hdr"))
        r, d = wcs.pixel_to_world_values(st["x"], st["y"])
        ras.append(np.asarray(r))
        decs.append(np.asarray(d))
        fluxes.append(st["flux"] / fscale if scaled else st["flux"])
        image.append(np.full(len(st["flux"]), len(image)))
    ra, dec, flux = np.concatenate(ras), np.concatenate(decs), np.concatenate(fluxes)
    label = incremental_groups(ra, dec, np.concatenate(image), STAR_MATCH_ARCSEC)
    _, inv, count = np.unique(label, return_inverse=True, return_counts=True)
    _, sra, sdec = group_centres(ra, dec, label)
    order = np.lexsort((flux, inv))
    starts = np.r_[0, np.cumsum(count)[:-1]]
    sflux = flux[order][starts + (count - 1) // 2]
    keep = count >= MIN_STAR_IMAGES
    return sra[keep], sdec[keep], sflux[keep], count[keep]


def make_positions(store: Path, band: str, tag: str = "", all_stars: bool = False) -> None:
    """refdiff's candidates plus N_CONTROLS control stars (and, with ``all_stars``, every other
    star of star_list, kind "star"), as ``timedomain/forced-positions-<band><tag>.parquet``.
    Controls are at least CONTROL_CLEAR_ARCSEC from any candidate; other stars at least
    STAR_CLEAR_ARCSEC (closer ones are the candidate)."""
    from astropy.io import fits
    from astropy.wcs import WCS

    td = store / "timedomain"
    cands = pq.read_table(td / f"refdiff-cands-{band}.parquet")
    cra, cdec = cands["ra"].to_numpy(), cands["dec"].to_numpy()
    if all_stars:
        ra, dec, flux, _ = star_list(store)
    else:
        al = pq.read_table(store / "align.parquet").to_pydict()
        best = int(np.argmax(al["n_stars"]))
        name = Path(al["exposure"][best]).name.removesuffix(".asdf")
        st = np.load(store / "align" / "stars" / f"{name}.npz")
        wcs = WCS(fits.Header.fromtextfile(store / "headers-aligned" / f"{name}.hdr"))
        ra, dec = (np.asarray(v) for v in wcs.pixel_to_world_values(st["x"], st["y"]))
        flux = st["flux"]

    def clear_of_candidates(radius: float) -> np.ndarray:
        i, _, _ = pairs_within(ra, dec, cra, cdec, radius)
        free = np.ones(len(ra), dtype=bool)
        free[i] = False
        return free

    free = clear_of_candidates(CONTROL_CLEAR_ARCSEC)
    lf = np.log10(np.maximum(flux, 1.0))
    edges = np.quantile(lf[free], np.linspace(0, 1, 21))
    rng = np.random.default_rng(0)
    pick: set[int] = set()
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        idx = np.flatnonzero(free & (lf >= lo) & (lf <= hi))
        pick.update(rng.choice(idx, min(N_CONTROLS // 20, len(idx)), replace=False).tolist())
    c = np.array(sorted(pick))
    others = np.zeros(0, dtype=np.int64)
    if all_stars:
        rest = clear_of_candidates(STAR_CLEAR_ARCSEC)
        rest[c] = False
        others = np.flatnonzero(rest)
    n = cands.num_rows
    n_images = cands["n_images"].to_numpy() if "n_images" in cands.column_names else np.zeros(n, int)
    out = td / f"forced-positions-{band}{tag}.parquet"
    pq.write_table(
        pa.table({
            "ra": np.r_[cra, ra[c], ra[others]],
            "dec": np.r_[cdec, dec[c], dec[others]],
            "kind": pa.array(
                ["candidate"] * n + ["control"] * len(c) + ["star"] * len(others)
            ).dictionary_encode(),
            "n_images": np.r_[n_images, np.zeros(len(c) + len(others), dtype=n_images.dtype)],
        }),
        out,
    )
    print(f"{n} candidates + {len(c)} control stars + {len(others)} other stars -> {out}")


def image_scatter(pos: np.ndarray, e: np.ndarray, f: np.ndarray, sel: np.ndarray, n_exp: int) -> np.ndarray:
    """Per exposure: robust rms over the ``sel`` measurements of (f - the position's median) /
    the position's robust spread."""
    idx = np.flatnonzero(sel & np.isfinite(f))
    order = idx[np.argsort(pos[idx], kind="stable")]
    bounds = np.flatnonzero(np.diff(pos[order])) + 1
    z = np.full(len(f), np.nan)
    for s in np.split(order, bounds):
        if len(s) < MIN_POINTS:
            continue
        med = np.median(f[s])
        mad = 1.4826 * np.median(np.abs(f[s] - med))
        if mad > 0:
            z[s] = (f[s] - med) / mad
    out = np.full(n_exp, np.nan)
    for k in range(n_exp):
        zk = z[(e == k) & np.isfinite(z)]
        if len(zk):
            out[k] = 1.4826 * np.median(np.abs(zk))
    return out


def common_term(ref: np.ndarray, flux: np.ndarray) -> tuple[float, float]:
    """(offset, slope) of flux = offset + slope * ref over one exposure's control stars:
    least squares, refitted twice without points beyond 3 robust sigma (variable stars among
    the controls, outlier pixels)."""
    keep = np.ones(len(ref), dtype=bool)
    coef = np.zeros(2)
    for _ in range(3):
        a = np.c_[np.ones(keep.sum()), ref[keep]]
        coef, *_ = np.linalg.lstsq(a, flux[keep], rcond=None)
        res = flux - (coef[0] + coef[1] * ref)
        mad = 1.4826 * np.median(np.abs(res[keep]))
        keep = np.abs(res) < 3 * mad
    return float(coef[0]), float(coef[1])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--band", required=True)
    p.add_argument("--tag", default="", help="suffix of the measurement table (--tag of the stage)")
    p.add_argument(
        "--source",
        choices=("refdiff", "scene"),
        default="refdiff",
        help="refdiff: refdiff-forced (binned reference); scene: roman-scenediff on the same "
        "positions (leave-one-out local-quadratic reference, sharper)",
    )
    p.add_argument("--plots", type=Path, help="directory for light-curve and excess plots")
    p.add_argument("--make-positions", action="store_true", help="write the positions to measure and stop")
    p.add_argument(
        "--block-ref",
        action="store_true",
        help="block step from roman-blockref (blockref-<band><tag>: the two blocks' references, "
        "PSF-matched) instead of the light curves' block medians",
    )
    p.add_argument(
        "--with-psfmatch",
        action="store_true",
        help="also read roman-psfmatch's day-1 measurements (psfmatch-<band><tag>) and compute "
        "each position's change between the days (step)",
    )
    p.add_argument(
        "--all-stars",
        action="store_true",
        help="with --make-positions: also every star of roman-align's star lists (kind star)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.make_positions:
        make_positions(args.store, args.band, args.tag, args.all_stars)
        return
    td = args.store / "timedomain"
    positions = pq.read_table(td / f"forced-positions-{args.band}{args.tag}.parquet")
    kind_all = np.asarray(positions["kind"].to_pylist())
    ra_all, dec_all = positions["ra"].to_numpy(), positions["dec"].to_numpy()
    if args.source == "scene":
        # roman-scenediff --candidates forced-positions-<band>: candidate = positions row.
        src = Measurements(td / f"scene-{args.band}{args.tag}.parquet", "candidate", "err_pix")
    else:
        from roman_engine.refdiff import forced_table

        src = Measurements(forced_table(td, args.band, args.tag), "position", "flux_err")
    exps = src.exposures()
    if len(exps) == 0:
        raise SystemExit("the forced table has no measurements: check the reference "
                         "(roman-refdiff's 'good pixels with a reference prediction')")

    # pass 1: the control stars, for the common term and the exposures to leave out
    c = src.read(ids=np.flatnonzero(kind_all == "control"))
    e_c = np.searchsorted(exps, c["mjd"])
    offset, common = np.zeros(len(exps)), np.zeros(len(exps))
    for k in range(len(exps)):
        s_ = (e_c == k) & (c["ref"] > 0) & np.isfinite(c["flux"])
        if s_.sum() >= 10:
            offset[k], common[k] = common_term(c["ref"][s_], c["flux"][s_])

    def corrected(m: dict) -> np.ndarray:
        e_ = np.searchsorted(exps, m["mjd"])
        return m["flux"] - offset[e_] - common[e_] * np.maximum(m["ref"], 0.0)

    rms = image_scatter(c["pos"], e_c, corrected(c), np.ones(len(e_c), dtype=bool), len(exps))
    del c
    bad_exp = rms > MAX_IMAGE_RMS * np.nanmedian(rms)
    if bad_exp.any():
        print(f"leaving out {bad_exp.sum()} exposure(s) whose control stars scatter "
              f"{', '.join(f'{v:.1f}' for v in rms[bad_exp])}x (median {np.nanmedian(rms):.2f}): "
              + ", ".join(f"{(exps[k] - exps.min()) * 24:.2f} h" for k in np.flatnonzero(bad_exp)))
    print(f"common term per exposure: {np.median(common):+.3f} of the reference flux "
          f"(range {common.min():+.3f} to {common.max():+.3f}) plus an offset of "
          f"{np.median(offset):+.2f} DN/s (range {offset.min():+.2f} to {offset.max():+.2f})")

    edges = np.flatnonzero(np.diff(exps) > BLOCK_GAP_DAYS)
    block_of_exp = np.zeros(len(exps), dtype=np.int64)
    for edge in edges:
        block_of_exp[edge + 1 :] += 1
    n_blocks = int(block_of_exp.max()) + 1
    if n_blocks > 1:
        print(f"{n_blocks} blocks (gaps > {BLOCK_GAP_DAYS} d): variability within blocks, step between "
              f"the first and last")

    def kept(m: dict) -> dict:
        """Rows of exposures not left out, with the corrected flux f and the block."""
        e_ = np.searchsorted(exps, m["mjd"])
        keep = ~bad_exp[e_]
        m = {k: v[keep] for k, v in m.items()}
        m["f"] = corrected(m)
        m["block"] = block_of_exp[np.searchsorted(exps, m["mjd"])]
        return m

    # pass 2: statistics per position, a range of positions at a time
    n_chunks = max(1, -(-src.n_rows // CHUNK_ROWS))
    bounds = np.linspace(0, len(kind_all), n_chunks + 1).round().astype(np.int64)
    parts = []
    for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
        m = kept(src.read(lo, hi))
        parts.append(position_stats(m["pos"], m["mjd"], m["f"], m["err"], m["ref"], m["block"], n_blocks))
        del m
        if n_chunks > 1:
            print(f"  positions {lo}-{hi}: {len(parts[-1][0])} measured")
    pos = np.concatenate([q[0] for q in parts])
    out = {k: np.concatenate([q[1][k] for q in parts]) for k in parts[0][1]}
    npts, block_change, block_n = (np.concatenate([q[i] for q in parts]) for i in (2, 3, 4))
    del parts
    n = len(pos)
    first = np.arange(n)  # one row per position from here on
    kind, ra, dec = kind_all[pos], ra_all[pos], dec_all[pos]
    is_ctrl = kind == "control"
    t_first, t_last = exps[~bad_exp].min(), exps[~bad_exp].max()
    k_err, alpha = fit_floor(out["ref_flux"][is_ctrl], out["err"][is_ctrl], out["scatter"][is_ctrl])
    floor = np.sqrt((k_err * out["err"]) ** 2 + (alpha * np.maximum(out["ref_flux"], 0)) ** 2)
    excess = out["scatter"] / floor
    good = np.isfinite(excess) & np.isfinite(out["eta"])
    thr = max(MIN_EXCESS, float(np.percentile(excess[good & is_ctrl], EXCESS_PCT)))
    by_excess = good & (excess > thr) & (out["eta"] < MAX_ETA)
    if n_blocks > 1:
        # both end blocks, each above the cut: persistence, not a stretch of bad data
        bmin = np.fmin(out["binned_first"], out["binned_last"])
        bmin[~(np.isfinite(out["binned_first"]) & np.isfinite(out["binned_last"]))] = np.nan
    else:
        bmin = out["binned"]
    has_b = np.isfinite(bmin)
    thr_b = max(MIN_BINNED, float(np.percentile(bmin[has_b & is_ctrl], EXCESS_PCT))) if (has_b & is_ctrl).any() else np.inf
    by_binned = has_b & (bmin > thr_b)
    variable = by_excess | by_binned
    print(f"noise floor: {k_err:.2f} x the reported error (+) {alpha:.1%} of the reference flux")
    print(f"controls: excess median {np.median(excess[good & is_ctrl]):.2f}, eta median "
          f"{np.median(out['eta'][good & is_ctrl]):.2f}")
    print(f"cut: excess > {thr:.2f} and eta < {MAX_ETA}: {(by_excess & ~is_ctrl).sum()} of "
          f"{(good & ~is_ctrl).sum()} measured positions, {(by_excess & is_ctrl).sum()} of "
          f"{(good & is_ctrl).sum()} controls (false positives)")
    print(f"cut: binned ({BIN_HOURS} h bins{', in each end block' if n_blocks > 1 else ''}; controls' median "
          f"{np.nanmedian(bmin[is_ctrl]):.2f}) > {thr_b:.2f}: "
          f"{(by_binned & ~is_ctrl).sum()} positions ({(by_binned & ~by_excess & ~is_ctrl).sum()} not found by excess), "
          f"{(by_binned & is_ctrl).sum()} of {(has_b & is_ctrl).sum()} controls; either: {(variable & ~is_ctrl).sum()}")

    blend = np.zeros(n, dtype=bool)
    v = np.flatnonzero(variable)
    i, j, _ = pairs_within(ra[first[v]], dec[first[v]], ra[first[v]], dec[first[v]], BLEND_ARCSEC)
    other = i != j
    i, j = v[i[other]], v[j[other]]
    blend[i[out["amplitude"][j] > out["amplitude"][i]]] = True
    no_ref = variable & (out["amplitude"] > MAX_REL_AMPLITUDE * out["ref_flux"])
    star = variable & ~blend & ~no_ref & ~is_ctrl
    print(f"{(blend & ~is_ctrl).sum()} within {BLEND_ARCSEC}\" of a stronger variable (blend), "
          f"{(no_ref & ~is_ctrl).sum()} varying by more than {MAX_REL_AMPLITUDE}x the reference flux (no_ref_source): "
          f"{star.sum()} variable stars")

    step = np.full(n, np.nan)
    change = np.full(n, np.nan)
    n_matched = np.zeros(n, dtype=np.int64)
    slow = np.zeros(n, dtype=bool)
    matched_rows = None
    if args.with_psfmatch:
        upos = pos[first]
        m = pq.read_table(td / f"psfmatch-{args.band}{args.tag}.parquet")
        mpos = m["candidate"].to_numpy()
        mjd1, f1 = m["mjd"].to_numpy(), m["flux"].to_numpy()
        e1, r1 = m["err_pix"].to_numpy(), m["ref_flux"].to_numpy()
        j1 = np.minimum(np.searchsorted(upos, mpos), n - 1)
        valid = (upos[j1] == mpos) & np.isfinite(f1) & np.isfinite(out["median"][j1])
        mpos, mjd1, f1, e1, r1, j1 = (a[valid] for a in (mpos, mjd1, f1, e1, r1, j1))
        mctrl = is_ctrl[j1]
        exps1, k1 = np.unique(mjd1, return_inverse=True)
        scale1 = np.ones(len(exps1))
        for k in range(len(exps1)):
            sk = mctrl & (k1 == k) & (r1 > 0)
            o, a = common_term(r1[sk], f1[sk])
            f1[k1 == k] -= o + a * np.maximum(r1[k1 == k], 0.0)
        res = f1 - out["median"][j1]
        for k in range(len(exps1)):
            sk = mctrl & (k1 == k)
            scale1[k] = 1.4826 * np.median(np.abs(res[sk] / e1[sk]))
        e1s = e1 * scale1[k1]
        w = 1.0 / e1s**2
        sw = np.bincount(j1, w, minlength=n)
        n_matched = np.bincount(j1, minlength=n)
        with np.errstate(invalid="ignore", divide="ignore"):
            change = np.bincount(j1, w * res, minlength=n) / sw
            sig1 = 1.0 / np.sqrt(sw)
            sig15 = 1.2533 * np.maximum(out["scatter"], floor) / np.sqrt(npts)
            z = change / np.hypot(sig1, sig15)
        cz = z[is_ctrl & (n_matched >= MIN_STEP_IMAGES) & np.isfinite(z)]
        width = 1.4826 * np.median(np.abs(cz - np.median(cz)))
        step = z / width
        has = (n_matched >= MIN_STEP_IMAGES) & np.isfinite(step)
        slow = has & (np.abs(step) > STEP_SIGMA) & ~variable
        print(f"day 1 (roman-psfmatch, {len(exps1)} images, errors scaled by "
              f"{', '.join(f'{v:.1f}' for v in scale1)}): {has.sum()} positions measured on both days; "
              f"step normalised by the controls' spread ({width:.2f})")
        print(f"  |step| > {STEP_SIGMA}: {(slow & ~is_ctrl).sum()} positions not variable within day 15 "
              f"(slow), {(has & (np.abs(step) > STEP_SIGMA) & variable & ~is_ctrl).sum()} variables; "
              f"{(slow & is_ctrl).sum()} of {(has & is_ctrl).sum()} controls")
        rate = (slow & is_ctrl).sum() / max((has & is_ctrl).sum(), 1)
        print(f"  expected from the controls' rate ({rate:.2%}): ~{rate * (has & ~is_ctrl).sum():.0f} "
              f"false slow positions among {(has & ~is_ctrl).sum()}")
        matched_rows = (j1, mjd1, f1, e1s)
        top_slow = np.flatnonzero(slow & ~is_ctrl)
        top_slow = top_slow[np.argsort(-np.abs(step[top_slow]))]
        for j in top_slow[:15]:
            r = out["ref_flux"][j]
            print(f"  slow: RA {ra[first[j]]:.6f} Dec {dec[first[j]]:+.6f}  ref {r:7.1f}  day 1 - day 15 "
                  f"{change[j]:+8.1f} ({change[j] / r if r > 0 else np.inf:+6.1%})  step {step[j]:+6.1f}  "
                  f"n {n_matched[j]}")

    if n_blocks > 1 and not args.with_psfmatch:
        if args.block_ref:
            br = pq.read_table(td / f"blockref-{args.band}{args.tag}.parquet")
            upos = pos[first]
            o = np.argsort(upos)
            k = np.searchsorted(upos[o], br["position"].to_numpy())
            k = np.minimum(k, n - 1)
            hit = upos[o][k] == br["position"].to_numpy()
            rows = o[k[hit]]
            block_change = np.full(n, np.nan)
            sig = np.full(n, np.nan)
            from roman_engine.blockref import EDGE_CELLS, SPIKE_ZONE

            meta = br.schema.metadata or {}
            zone = float(meta.get(b"spike_zone", SPIKE_ZONE))  # smaller where spikes were modelled
            clear = (br["spike_dist"].to_numpy()[hit] >= zone) & (br["edge_dist"].to_numpy()[hit] >= EDGE_CELLS)
            block_change[rows[clear]] = br["change"].to_numpy()[hit][clear]
            sig[rows[clear]] = br["err"].to_numpy()[hit][clear]
            print(f"block step from roman-blockref (PSF-matched block references): {hit.sum()} positions, "
                  f"{(~clear).sum()} left out within {zone:.0f} core radii of a saturated star "
                  f"(spikes turn with the roll) or {EDGE_CELLS} cells of a footprint edge")
        else:
            with np.errstate(invalid="ignore", divide="ignore"):
                sig = 1.2533 * np.maximum(out["scatter"], floor) * np.sqrt(1.0 / block_n[:, 0] + 1.0 / block_n[:, 1])
        with np.errstate(invalid="ignore", divide="ignore"):
            z = block_change / sig
        cz = z[is_ctrl & np.isfinite(z)]
        width = 1.4826 * np.median(np.abs(cz - np.median(cz)))
        step = z / width
        change = block_change
        n_matched = block_n[:, 1]
        has = np.isfinite(step)
        slow = has & (np.abs(step) > STEP_SIGMA) & ~variable
        rate = (slow & is_ctrl).sum() / max((has & is_ctrl).sum(), 1)
        print(f"block step (last - first block, normalised by the controls' spread {width:.2f}): "
              f"|step| > {STEP_SIGMA}: {(slow & ~is_ctrl).sum()} slow positions (not variable within "
              f"blocks), {(has & (np.abs(step) > STEP_SIGMA) & variable & ~is_ctrl).sum()} variables; "
              f"{(slow & is_ctrl).sum()} of {(has & is_ctrl).sum()} controls (expect "
              f"~{rate * (has & ~is_ctrl).sum():.0f} false)")
        is_cand = kind[first] == "candidate"
        print(f"  by kind: {(slow & is_cand).sum()} of {(has & is_cand).sum()} refdiff candidates, "
              f"{(slow & ~is_cand & ~is_ctrl).sum()} of {(has & ~is_cand & ~is_ctrl).sum()} other stars. "
              f"Candidates are where a difference image (reference mostly from the longest block) "
              f"differed, so a block change is what selected them: trust the stars' rate, not theirs.")
        top_slow = np.flatnonzero(slow & ~is_ctrl)
        top_slow = top_slow[np.argsort(-np.abs(step[top_slow]))]
        for j in top_slow[:15]:
            r = out["ref_flux"][j]
            print(f"  slow: RA {ra[first[j]]:.6f} Dec {dec[first[j]]:+.6f}  ref {r:7.1f}  last - first block "
                  f"{change[j]:+8.1f} ({change[j] / r if r > 0 else np.inf:+6.1%})  step {step[j]:+6.1f}")

    # light curves again, only where needed: periods of the variables, plots
    need = variable | is_ctrl | slow
    lc = kept(src.read(ids=pos[need]))
    j_of = np.searchsorted(pos, lc["pos"])
    order = np.lexsort((lc["mjd"], j_of))
    js = j_of[order]
    starts = np.searchsorted(js, np.arange(n), side="left")
    ends = np.searchsorted(js, np.arange(n), side="right")
    mjd, f, err = lc["mjd"], lc["f"], lc["err"]
    span_h = (t_last - t_first) * 24
    for j in np.flatnonzero(variable):
        s = order[starts[j] : ends[j]]
        hours = (mjd[s] - t_first) * 24
        n_freq = int(min(max(4000, 5 * span_h / MIN_PERIOD_H), 200_000))
        freq = np.linspace(1 / (2 * span_h), 1 / MIN_PERIOD_H, n_freq)
        power = LombScargle(hours, f[s], err[s]).power(freq)
        out["period_h"][j] = 1 / freq[np.argmax(power)]

    pq.write_table(
        pa.table({
            "position": pos[first],
            "ra": ra[first],
            "dec": dec[first],
            "kind": kind[first],
            "n_points": npts,
            **out,
            "floor": floor,
            "excess": excess,
            "variable": variable,
            "blend": blend,
            "no_ref_source": no_ref,
            "day1_change": change,
            "day1_n": n_matched,
            "step": step,
            "slow": slow,
        }),
        td / f"forced-variables-{args.band}{'-scene' if args.source == 'scene' else ''}{args.tag}.parquet",
    )
    top = np.flatnonzero(star)
    top = top[np.argsort(-excess[top])]
    odd = np.flatnonzero(no_ref & ~is_ctrl)
    if len(odd):
        print("varying by more than the reference flux (check the images):")
        for j in odd[np.argsort(-excess[odd])]:
            print(f"  RA {ra[first[j]]:.6f} Dec {dec[first[j]]:+.6f}  ref {out['ref_flux'][j]:6.1f} "
                  f"+- {out['err'][j]:.1f}  amplitude {out['amplitude'][j]:6.1f} DN/s  excess {excess[j]:5.1f}")
    print(f"variables (span {span_h:.1f} h; periods above it are lower limits):")
    for j in top[:40]:
        r = out["ref_flux"][j]
        print(f"  RA {ra[first[j]]:.6f} Dec {dec[first[j]]:+.6f}  ref {r:8.1f}  amplitude "
              f"{out['amplitude'][j] / r if r > 0 else np.inf:6.1%}  excess {excess[j]:5.1f}  "
              f"eta {out['eta'][j]:.2f}  period {out['period_h'][j]:4.1f} h")
    if args.plots:
        plot(args.plots, top, is_ctrl, good, out, excess, thr, mjd, f, err, order, starts, ends, ra, dec, first)
        if matched_rows is not None or n_blocks > 1:
            plot_two_days(args.plots, slow & ~is_ctrl, variable & ~is_ctrl & (np.abs(step) > STEP_SIGMA), step,
                          change, out, mjd, f, err, order, starts, ends, ra, dec, first, matched_rows)


def plot_two_days(outdir, slow, var_step, step, change, out, mjd, f, err, order, starts, ends, ra, dec, first, matched) -> None:
    """Both days for the largest steps: slow changers first, then variables that also stepped."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if matched is None:
        j1 = np.zeros(0, dtype=np.int64)
        mjd1 = f1 = e1 = np.zeros(0)
    else:
        j1, mjd1, f1, e1 = matched
    t0 = min(mjd.min(), mjd1.min()) if len(mjd1) else mjd.min()
    a = np.flatnonzero(slow)
    a = a[np.argsort(-np.abs(step[a]))][:8]
    b = np.flatnonzero(var_step)
    b = b[np.argsort(-np.abs(step[b]))][:8]
    picks = [(j, "slow") for j in a] + [(j, "variable") for j in b]
    if not picks:
        return
    rows = -(-len(picks) // 4)
    fig, axes = plt.subplots(rows, 4, figsize=(13, 2.6 * rows), squeeze=False)
    for ax, (j, lab) in zip(axes.ravel(), picks):
        s = order[starts[j] : ends[j]]
        ax.errorbar(mjd[s] - t0, f[s], err[s], fmt="o", ms=2, lw=0.6, color="C0")
        m = j1 == j
        ax.errorbar(mjd1[m] - t0, f1[m] + out["median"][j], e1[m], fmt="s", ms=4, lw=0.8, color="C3", label="day 1")
        ax.axhline(out["median"][j], color="0.7", lw=0.6)
        ax.set_title(f"{lab} {ra[first[j]]:.4f} {dec[first[j]]:+.4f}\nref {out['ref_flux'][j]:.0f}  "
                     f"change {change[j]:+.0f}  step {step[j]:+.1f}", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes.ravel()[len(picks):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("days", fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "two-days.png", dpi=80)
    plt.close(fig)


def plot(outdir, top, is_ctrl, good, out, excess, thr, mjd, f, err, order, starts, ends, ra, dec, first) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)
    t0 = mjd.min()
    rng = np.random.default_rng(0)
    bright = good & is_ctrl & (out["ref_flux"] > np.median(out["ref_flux"][good & is_ctrl]))
    picks = [(j, True) for j in top[:12]] + [(j, False) for j in rng.choice(np.flatnonzero(bright), 4, replace=False)]
    fig, axes = plt.subplots(4, 4, figsize=(13, 10), sharex=True)
    for ax, (j, var) in zip(axes.ravel(), picks):
        s = order[starts[j] : ends[j]]
        ax.errorbar((mjd[s] - t0) * 24, f[s], err[s], fmt="o", ms=3, lw=0.8, color="C0" if var else "0.4")
        ax.axhline(0, color="0.7", lw=0.6)
        label = f"variable, P~{out['period_h'][j]:.1f} h" if var else "control star"
        ax.set_title(f"{label}\n{ra[first[j]]:.4f} {dec[first[j]]:+.4f}  ref {out['ref_flux'][j]:.0f}  "
                     f"excess {excess[j]:.1f}  eta {out['eta'][j]:.2f}", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("hours", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("difference flux (DN/s)", fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "lightcurves.png", dpi=80)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    v = good & (excess > thr) & (out["eta"] < MAX_ETA)
    ax.scatter(out["ref_flux"][good & is_ctrl], excess[good & is_ctrl], s=4, c="0.6", label="control stars")
    ax.scatter(out["ref_flux"][good & ~is_ctrl], excess[good & ~is_ctrl], s=4, c="C1", alpha=0.5, label="candidates and stars")
    ax.scatter(out["ref_flux"][v & ~is_ctrl], excess[v & ~is_ctrl], s=14, facecolors="none", edgecolors="C3",
               label=f"variables (excess > {thr:.1f}, eta < {MAX_ETA})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axhline(thr, color="C3", lw=0.8, ls="--")
    ax.set_xlabel("reference aperture flux (DN/s)")
    ax.set_ylabel("scatter / noise floor")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "excess.png", dpi=90)
    plt.close(fig)
    print(f"plots in {outdir}")


if __name__ == "__main__":
    main()
