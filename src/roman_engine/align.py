"""Register a store's images to each other: corrected WCS headers and flux scales from stars.

    roman-align --store store-mast-1054-wfi01-F146 --band F146 --raw-dir data/raw-mast

Differencing assumes every image's WCS is right to a small fraction of a pixel. Real data need
not be: program 1054 was observed unguided and its pipeline WCS is off by 1-22 px between
images. This measures the images against each other instead:

1. Stars. One streamed pass over the images (each downloaded, measured, deleted): stars are
   local maxima (PEAK_BOX) at least STAR_SIGMA times the local background rms above it, away
   from unusable pixels and the edge (in crowded fields sep merges stars into blends; peaks do
   not). Positions come from a log-parabola fit to the peak and its four neighbours (unbiased
   for a Gaussian core); fluxes are the background-subtracted FLUX_BOX x FLUX_BOX sum. Each
   image's list is kept in ``<store>/align/stars/`` so a rerun downloads nothing.
2. Registration. The image with the most stars is the first reference. Every other image, in
   order of distance from it, is matched to a growing catalogue of registered stars: the
   coarse offset is the peak of the histogram of all star-pair offsets within SEARCH_ARCSEC,
   then an affine map of the image's own gnomonic plane (about its CRVAL) is fitted to stars
   matched within MATCH_ARCSEC, with 3-sigma clipping, twice. The fit becomes the header:
   CD' = M CD and CRVAL moved by the fitted shift (SIP unchanged). Stars of the image not yet
   in the catalogue are added, so images that miss the first reference chain through others.
3. Frame. The images are then shifted together by the median correction, so the common frame
   is the consensus of the pipeline WCSs rather than the first reference's.
4. Flux scale: the median ratio of an image's star fluxes to the catalogue's.
5. Quality: a registered image is usable unless degraded: flux scale below MIN_FLUX_SCALE
   (stars spread beyond the box: trailing, defocus) or residual rms above MAX_RMS_FACTOR
   times the median. The reference must be sharp, and a sharp reference does not predict a
   smeared image, so refdiff uses usable images only (PSF matching would be needed for more).

Writes ``<store>/headers-aligned/<image>.hdr`` (read before the pipeline header by refdiff),
``<store>/align.parquet`` (one row per image: matches, residual rms, correction, flux scale,
ok = registered, usable) and ``<store>/timedomain/scales-<band>.parquet``. Images that fail to register (fewer
than MIN_MATCHES matches) get no aligned header, and refdiff leaves them out.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import sep
from astropy.io import fits
from astropy.wcs import WCS
from scipy import ndimage
from scipy.spatial import cKDTree

from roman_engine.image import load_exposure
from roman_engine.mast import header_path, image_header
from roman_engine.power import keep_awake
from roman_engine.s3 import anon_fs, parse_image_key
from roman_engine.sky import offset_positions, tangent_arcsec
from roman_engine.store import Store
from roman_engine.stream import map_streamed

STAR_SIGMA = 30.0
PEAK_BOX = 5
FLUX_BOX = 5
EDGE_PX = 8
SEARCH_ARCSEC = 30.0
HIST_BIN_ARCSEC = 0.2
MATCH_ARCSEC = 0.15
COARSE_STARS = 2000
"""The coarse shift uses only the brightest this many stars of the image and of the nearby
catalogue: on a crowded field (1018: 65k stars against a 108k catalogue) all pairs within
SEARCH_ARCSEC took 48 s and 10 GB per image; the affine fit then uses every star."""
MIN_MATCHES = 50
FIT_ITERATIONS = 2
MIN_FLUX_SCALE = 0.9
"""An image whose stars keep less of the reference's flux in the FLUX_BOX box is degraded:
in program 1054 the first exposure of each day-1 visit is trailed (unguided drift), with
scales 0.55-0.67, and the second smeared, 0.73-0.78; day-15 images are 0.95-1.00."""
MAX_RMS_FACTOR = 3.0
"""Degraded too: residual rms above this times the median (smeared stars centroid badly)."""


def find_stars(path: Path) -> dict[str, np.ndarray]:
    """Bright, unsaturated stars of one image: pixel position, flux, peak."""
    exp = load_exposure(path)
    bad = (exp.dq != 0) | ~np.isfinite(exp.sci)
    sci = np.ascontiguousarray(np.where(bad, 0.0, exp.sci), dtype=np.float32)
    bkg = sep.Background(sci, mask=bad)
    r = np.where(bad, 0.0, sci - bkg.back()).astype(np.float64)
    near_bad = ndimage.binary_dilation(bad, iterations=(FLUX_BOX // 2) + 1)
    pk = (r == ndimage.maximum_filter(r, PEAK_BOX)) & (r > STAR_SIGMA * bkg.rms()) & ~near_bad
    e = EDGE_PX
    pk[:e], pk[-e:], pk[:, :e], pk[:, -e:] = False, False, False, False
    y, x = np.nonzero(pk)
    c, left, right = r[y, x], r[y, x - 1], r[y, x + 1]
    down, up = r[y - 1, x], r[y + 1, x]
    ok = (left > 0) & (right > 0) & (down > 0) & (up > 0)
    y, x, c, left, right, down, up = (a[ok] for a in (y, x, c, left, right, down, up))
    lc, ll, lr, ld, lu = (np.log(a) for a in (c, left, right, down, up))
    with np.errstate(invalid="ignore", divide="ignore"):
        dx = 0.5 * (ll - lr) / (ll - 2 * lc + lr)
        dy = 0.5 * (ld - lu) / (ld - 2 * lc + lu)
    good = np.isfinite(dx) & np.isfinite(dy) & (np.abs(dx) < 0.6) & (np.abs(dy) < 0.6)
    flux = ndimage.uniform_filter(r, FLUX_BOX)[y, x] * FLUX_BOX**2
    return {
        "x": (x + dx)[good],
        "y": (y + dy)[good],
        "flux": flux[good],
        "peak": c[good],
    }


def coarse_shift(ref: np.ndarray, img: np.ndarray) -> tuple[np.ndarray, int, float]:
    """(shift to add to ``img``, peak count, background count per bin) from the histogram of
    every (ref - img) pair offset within SEARCH_ARCSEC; both (n, 2) in arcsec."""
    tree = cKDTree(ref)
    lists = tree.query_ball_point(img, SEARCH_ARCSEC)
    counts = np.fromiter((len(v) for v in lists), dtype=np.int64, count=len(lists))
    if counts.sum() == 0:
        return np.zeros(2), 0, 0.0
    j = np.concatenate([np.asarray(v, dtype=np.int64) for v in lists if v])
    i = np.repeat(np.arange(len(img)), counts)
    d = ref[j] - img[i]
    nb = int(round(2 * SEARCH_ARCSEC / HIST_BIN_ARCSEC))
    h, ex, ey = np.histogram2d(d[:, 0], d[:, 1], bins=nb, range=[[-SEARCH_ARCSEC, SEARCH_ARCSEC]] * 2)
    a, b = np.unravel_index(h.argmax(), h.shape)
    peak = np.array([(ex[a] + ex[a + 1]) / 2, (ey[b] + ey[b + 1]) / 2])
    near = d[np.hypot(*(d - peak).T) < 2 * HIST_BIN_ARCSEC]
    return np.median(near, axis=0), int(h.max()), float(h.mean())


def fit_affine(ref: np.ndarray, img: np.ndarray, shift: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(M, t, matched img indices, matched ref indices): ref ~ M img + t, fitted to nearest
    neighbours within MATCH_ARCSEC of the current prediction, 3-sigma clipped."""
    m, t = np.eye(2), shift.copy()
    tree = cKDTree(ref)
    ii = jj = np.zeros(0, dtype=np.int64)
    for radius in (3 * MATCH_ARCSEC, MATCH_ARCSEC, MATCH_ARCSEC):
        pred = img @ m.T + t
        dist, j = tree.query(pred, distance_upper_bound=radius)
        ii = np.flatnonzero(np.isfinite(dist))
        jj = j[ii]
        if len(ii) < MIN_MATCHES:
            break
        for _ in range(3):
            a = np.c_[img[ii], np.ones(len(ii))]
            sol, *_ = np.linalg.lstsq(a, ref[jj], rcond=None)
            res = np.hypot(*(a @ sol - ref[jj]).T)
            keep = res < max(3 * np.sqrt(np.mean(res**2)), 1e-4)
            ii, jj = ii[keep], jj[keep]
        m, t = sol[:2].T, sol[2]
    return m, t, ii, jj


def corrected_header(h: fits.Header, m: np.ndarray, t_arcsec: np.ndarray) -> fits.Header:
    """``h`` with its gnomonic plane (about CRVAL) mapped by xi' = M xi + t: CD' = M CD and
    CRVAL moved to the sky position of t."""
    out = h.copy()
    cd = np.array([[h["CD1_1"], h["CD1_2"]], [h["CD2_1"], h["CD2_2"]]])
    new = m @ cd
    out["CD1_1"], out["CD1_2"], out["CD2_1"], out["CD2_2"] = (float(v) for v in new.ravel())
    ra, dec = offset_positions(
        np.array([h["CRVAL1"]]), np.array([h["CRVAL2"]]), np.array([t_arcsec[0]]), np.array([t_arcsec[1]])
    )
    out["CRVAL1"], out["CRVAL2"] = float(ra[0]), float(dec[0])
    out["LATPOLE"] = float(dec[0])
    return out


def star_sky(h: fits.Header, stars: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    ra, dec = WCS(h).pixel_to_world_values(stars["x"], stars["y"])
    return np.asarray(ra), np.asarray(dec)


def register(
    h: fits.Header,
    stars: dict[str, np.ndarray],
    cat_ra: np.ndarray,
    cat_dec: np.ndarray,
    cat_flux: np.ndarray | None = None,
) -> tuple[fits.Header, dict]:
    """One image against the catalogue: (corrected header, fit summary). With ``cat_flux``,
    the coarse shift uses the brightest COARSE_STARS on each side."""
    ra0, dec0 = float(h["CRVAL1"]), float(h["CRVAL2"])
    ref = tangent_arcsec(cat_ra, cat_dec, ra0, dec0)
    ra, dec = star_sky(h, stars)
    img = tangent_arcsec(ra, dec, ra0, dec0)
    # Only catalogue stars near this image's footprint take part in the shift search.
    lo, hi = img.min(axis=0) - SEARCH_ARCSEC, img.max(axis=0) + SEARCH_ARCSEC
    near = np.all((ref >= lo) & (ref <= hi), axis=1)
    ref_idx = np.flatnonzero(near)
    if cat_flux is not None and len(ref_idx) > COARSE_STARS:
        bright_ref = ref_idx[np.argsort(-cat_flux[ref_idx])[:COARSE_STARS]]
        bright_img = np.argsort(-stars["flux"])[:COARSE_STARS]
        shift, peak, bg = coarse_shift(ref[bright_ref], img[bright_img])
    else:
        shift, peak, bg = coarse_shift(ref[ref_idx], img)
    out = h
    m_tot, t_tot = np.eye(2), np.zeros(2)
    ii = jj = np.zeros(0, dtype=np.int64)
    rms = np.nan
    for it in range(FIT_ITERATIONS):
        m, t, ii, jj = fit_affine(ref[ref_idx], img, shift if it == 0 else np.zeros(2))
        if len(ii) < MIN_MATCHES:
            break
        out = corrected_header(out, m, t)
        m_tot, t_tot = m @ m_tot, m @ t_tot + t
        # Re-project through the corrected header for the next iteration (exact update).
        ra, dec = star_sky(out, stars)
        img = tangent_arcsec(ra, dec, ra0, dec0)
        rms = float(np.sqrt(np.mean(np.sum((img[ii] - ref[ref_idx][jj]) ** 2, axis=1))))
    ok = len(ii) >= MIN_MATCHES
    rot = float(np.degrees(np.arctan2(m_tot[1, 0] - m_tot[0, 1], m_tot[0, 0] + m_tot[1, 1])))
    return out, {
        "ok": ok,
        "n_stars": len(stars["x"]),
        "n_match": len(ii),
        "peak_pairs": peak,
        "bg_pairs": bg,
        "rms_mas": rms * 1e3,
        "shift_east_mas": float(t_tot[0] * 1e3),
        "shift_north_mas": float(t_tot[1] * 1e3),
        "rotation_deg": rot,
        "scale_change": float(np.sqrt(abs(np.linalg.det(m_tot)))) - 1.0,
        "_img_idx": ii,
        "_cat_idx": ref_idx[jj],
    }


def usable_keys(store_root: Path, keys: list[str]) -> list[str]:
    """``keys`` without the images roman-align could not register or marked degraded (all of
    them when the store has no align.parquet)."""
    path = store_root / "align.parquet"
    if not path.exists():
        return keys
    al = pq.read_table(path)
    flag = "usable" if "usable" in al.column_names else "ok"
    good = {k for k, ok in zip(al["exposure"].to_pylist(), al[flag].to_pylist(), strict=True) if ok}
    kept = [k for k in keys if k in good]
    print(f"roman-align: {len(kept)} images, {len(keys) - len(kept)} left out (not registered or degraded)")
    return kept


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--band", required=True)
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw-mast"))
    p.add_argument("--workers", type=int, default=4)
    return p.parse_args()


@keep_awake
def main() -> None:
    args = parse_args()
    store = Store.open(args.store)
    root = store.root
    keys = [k for k in store.manifest["exposures"] if parse_image_key(k).band == args.band]
    names = [Path(k).name.removesuffix(".asdf") for k in keys]
    star_dir = root / "align" / "stars"
    star_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    todo = [i for i, n in enumerate(names) if not (star_dir / f"{n}.npz").exists()]
    if todo:
        print(f"finding stars in {len(todo)} of {len(keys)} images (streamed)")
        with ProcessPoolExecutor(args.workers) as pool:
            done = map_streamed(pool, find_stars, [keys[i] for i in todo], [()] * len(todo), args.raw_dir, 2 * args.workers)
            for n, s in done:
                part = star_dir / f"{names[todo[n]]}.part.npz"
                np.savez(part, **s)
                part.replace(star_dir / f"{names[todo[n]]}.npz")
                if n % 10 == 0 or n == len(todo) - 1:
                    print(f"  stars {n + 1}/{len(todo)}: {len(s['x'])}  [{time.perf_counter() - t0:.0f} s]")
    stars = [dict(np.load(star_dir / f"{n}.npz")) for n in names]

    # Pipeline headers (never an aligned one: registration starts from the pipeline WCS).
    fs = anon_fs()
    headers = []
    for k in keys:
        cached = header_path(root, k)
        headers.append(fits.Header.fromtextfile(cached) if cached.exists() else image_header(root, args.raw_dir / Path(k).name, fs, k))

    first = int(np.argmax([len(s["x"]) for s in stars]))
    centres = np.array([WCS(h).pixel_to_world_values(h["NAXIS1"] / 2, h["NAXIS2"] / 2) for h in headers])
    sep_deg = tangent_arcsec(centres[:, 0], centres[:, 1], *centres[first]) / 3600.0
    order = np.argsort(np.hypot(*sep_deg.T), kind="stable")
    print(f"reference image {names[first]} ({len(stars[first]['x'])} stars)")

    aligned: dict[int, fits.Header] = {first: headers[first]}
    rows: dict[int, dict] = {}
    cra, cdec = star_sky(headers[first], stars[first])
    cflux = stars[first]["flux"].copy()
    rows[first] = {"ok": True, "n_stars": len(cra), "n_match": len(cra), "peak_pairs": 0, "bg_pairs": 0.0,
                   "rms_mas": 0.0, "shift_east_mas": 0.0, "shift_north_mas": 0.0, "rotation_deg": 0.0,
                   "scale_change": 0.0, "flux_scale": 1.0}
    for i in order:
        if i == first:
            continue
        h, row = register(headers[i], stars[i], cra, cdec, cflux)
        ii, cj = row.pop("_img_idx"), row.pop("_cat_idx")
        scale = float(np.median(stars[i]["flux"][ii] / cflux[cj])) if row["ok"] else np.nan
        row["flux_scale"] = scale
        rows[i] = row
        if row["ok"]:
            aligned[i] = h
            ra, dec = star_sky(h, stars[i])
            new = np.ones(len(ra), dtype=bool)
            new[ii] = False
            # Only stars well clear of the catalogue join it (no near-duplicates).
            if new.any():
                d, _ = cKDTree(tangent_arcsec(cra, cdec, *centres[first])).query(
                    tangent_arcsec(ra[new], dec[new], *centres[first]), distance_upper_bound=2 * MATCH_ARCSEC
                )
                add = np.flatnonzero(new)[~np.isfinite(d)]
                cra, cdec = np.r_[cra, ra[add]], np.r_[cdec, dec[add]]
                cflux = np.r_[cflux, stars[i]["flux"][add] / scale]
        print(f"  {names[i]}: {row['n_match']:5d} matches, rms {row['rms_mas']:5.1f} mas, correction "
              f"({row['shift_east_mas']:+7.0f}, {row['shift_north_mas']:+7.0f}) mas, rot {row['rotation_deg'] * 3600:+6.1f}\", "
              f"flux scale {scale:.3f}{'' if row['ok'] else '  FAILED'}")

    # Consensus frame: undo the median correction, so the reference's own error is removed.
    ok_idx = [i for i in aligned]
    med = np.median([[rows[i]["shift_east_mas"], rows[i]["shift_north_mas"]] for i in ok_idx], axis=0) / 1e3
    out_dir = root / "headers-aligned"
    out_dir.mkdir(exist_ok=True)
    for i in ok_idx:
        h = corrected_header(aligned[i], np.eye(2), -med)
        h.totextfile(out_dir / f"{names[i]}.hdr", overwrite=True)
    for f in out_dir.glob("*.hdr"):
        if f.stem not in {names[i] for i in ok_idx}:
            f.unlink()
    print(f"frame: every image shifted by ({-med[0] * 1e3:+.0f}, {-med[1] * 1e3:+.0f}) mas (median correction)")

    table = {k: [rows[i][k] for i in range(len(keys))] for k in rows[first]}
    reg = np.array(table["ok"])
    rms_all = np.array(table["rms_mas"])
    med_rms = np.median(rms_all[reg & (rms_all > 0)])
    usable = (
        reg
        & (np.array(table["flux_scale"]) >= MIN_FLUX_SCALE)
        & (rms_all <= MAX_RMS_FACTOR * med_rms)
    )
    table["usable"] = usable.tolist()
    pq.write_table(pa.table({"exposure": keys, **table}), root / "align.parquet")
    for i in np.flatnonzero(reg & ~usable):
        print(f"  degraded: {names[i]} (flux scale {table['flux_scale'][i]:.2f}, rms {rms_all[i]:.0f} mas)")
    print(f"{usable.sum()} usable, {(reg & ~usable).sum()} degraded")
    ok = reg
    td = root / "timedomain"
    td.mkdir(exist_ok=True)
    mjd = [float(h["MJD-OBS"]) for h in headers]
    pq.write_table(
        pa.table({
            "exposure": [k for k, o in zip(keys, ok) if o],
            "mjd": [m for m, o in zip(mjd, ok) if o],
            "scale": [s for s, o in zip(table["flux_scale"], ok) if o],
        }),
        td / f"scales-{args.band}.parquet",
    )
    rms = np.array(table["rms_mas"])[ok]
    print(f"{ok.sum()}/{len(keys)} images registered; residual rms median {np.median(rms):.1f} mas "
          f"(max {rms.max():.1f}); catalogue {len(cra)} stars  [{time.perf_counter() - t0:.0f} s]")


if __name__ == "__main__":
    main()
