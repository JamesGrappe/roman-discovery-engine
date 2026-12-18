"""Point-source point-lens (Paczyński) microlensing fits and the features used to classify
events.

A lens passing within u0 Einstein radii of a background source at time t0 magnifies it by

    A(u) = (u² + 2) / (u sqrt(u² + 4)),   u(t) = sqrt(u0² + ((t - t0) / tE)²)

in every band alike. Each band's observed flux is F = Fs A + Fb (the source and any unlensed
blend light), linear in (Fs, Fb), which are therefore solved exactly for every trial
(t0, u0, tE). Only those three are searched: first on a grid over hour-binned data, then by
Nelder-Mead on every point.

Bands are a mapping name -> LightCurve; nothing assumes a particular band or number of bands.
The ``primary`` band (the one with the most points) carries the cadence that resolves planetary
anomalies.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from roman_engine.optimize import nelder_mead

BIN_DAYS = 1.0 / 24.0
"""Binning for the coarse grid search only."""
GRID_TE = np.logspace(-1.5, 2.5, 21)  # days
GRID_U0 = np.logspace(-3.0, 0.3, 12)
N_PEAKS = 4
"""Candidate t0 values tried in the grid: the highest binned points, PEAK_SEP_DAYS apart."""
PEAK_SEP_DAYS = 5.0
WINDOWS_DAYS = (0.04, 0.12, 0.4, 1.2, 4.0)
"""Sliding-window widths for localised deviations from the fit (1 hour to 4 days)."""
LOG_U0_RANGE = (-4.0, np.log10(3.0))
LOG_TE_RANGE = (-2.0, 3.0)
"""Search bounds. Without the u0 bound, a faint wide event degenerates into u0 >> 1 with a huge,
mostly cancelled source and blend flux (A - 1 ~ 2/u0^4 scaled up)."""
PENALTY = 1e6
MATCH_DAYS = 0.05
"""Primary-band binning and maximum time offset for the achromaticity test."""
OTHER_SEASON_DAYS = 100.0
"""Brightenings this far from t0 are in another bulge season: microlensing does not repeat."""
EVENT_TE = 3.0
"""Points beyond EVENT_TE tE of t0 are 'baseline' for noise rescaling and repeat searches."""


@dataclass(frozen=True)
class LightCurve:
    t: np.ndarray  # days
    flux: np.ndarray
    err: np.ndarray


def mag_to_flux(
    mag: np.ndarray, err: np.ndarray, zp: float = 22.0
) -> tuple[np.ndarray, np.ndarray]:
    flux = 10.0 ** (-0.4 * (mag - zp))
    return flux, flux * 0.4 * np.log(10.0) * err


def magnification(t: np.ndarray, t0: float, u0: float, te: float) -> np.ndarray:
    u2 = u0**2 + ((t - t0) / te) ** 2
    return (u2 + 2.0) / np.sqrt(u2 * (u2 + 4.0))


def linear_fluxes(a: np.ndarray, lc: LightCurve) -> tuple[float, float, float]:
    """(Fs, Fb, chi2) of the weighted least-squares F = Fs A + Fb."""
    w = 1.0 / lc.err**2
    sw, sa, saa = w.sum(), (w * a).sum(), (w * a * a).sum()
    sf, saf = (w * lc.flux).sum(), (w * a * lc.flux).sum()
    det = sw * saa - sa * sa
    if det <= 1e-12 * sw * saa:  # A constant to float precision: no magnification to fit
        mean = sf / sw
        r = (lc.flux - mean) / lc.err
        return 0.0, float(mean), float(r @ r)
    fs = (sw * saf - sa * sf) / det
    fb = (saa * sf - sa * saf) / det
    r = (lc.flux - fs * a - fb) / lc.err
    return float(fs), float(fb), float(r @ r)


def flat_chi2(lc: LightCurve) -> float:
    w = 1.0 / lc.err**2
    mean = (w * lc.flux).sum() / w.sum()
    r = (lc.flux - mean) / lc.err
    return float(r @ r)


def binned(lc: LightCurve, width: float) -> LightCurve:
    """Inverse-variance means in bins of ``width`` days (empty bins dropped)."""
    k = np.floor((lc.t - lc.t.min()) / width).astype(np.int64)
    w = 1.0 / lc.err**2
    n = int(k.max()) + 1
    sw = np.bincount(k, w, n)
    ok = sw > 0
    t = np.bincount(k, w * lc.t, n)[ok] / sw[ok]
    f = np.bincount(k, w * lc.flux, n)[ok] / sw[ok]
    return LightCurve(t, f, 1.0 / np.sqrt(sw[ok]))


def pspl_chi2(theta: np.ndarray, bands: dict[str, LightCurve]) -> float:
    """chi2 at (t0, log10 u0, log10 tE), with a quadratic penalty outside the search bounds."""
    lu = float(np.clip(theta[1], *LOG_U0_RANGE))
    lt = float(np.clip(theta[2], *LOG_TE_RANGE))
    penalty = PENALTY * ((theta[1] - lu) ** 2 + (theta[2] - lt) ** 2)
    t0, u0, te = theta[0], 10.0**lu, 10.0**lt
    chi2 = sum(linear_fluxes(magnification(lc.t, t0, u0, te), lc)[2] for lc in bands.values())
    return chi2 + penalty


def primary_band(bands: dict[str, LightCurve]) -> str:
    return max(bands, key=lambda b: len(bands[b].t))


def peak_times(lc: LightCurve) -> np.ndarray:
    """Up to N_PEAKS times of the highest hour-binned fluxes, PEAK_SEP_DAYS apart."""
    b = binned(lc, BIN_DAYS)
    out: list[float] = []
    for i in np.argsort(-(b.flux / b.err)):
        if all(abs(b.t[i] - t) > PEAK_SEP_DAYS for t in out):
            out.append(float(b.t[i]))
        if len(out) == N_PEAKS:
            break
    return np.array(out)


@dataclass(frozen=True)
class PsplFit:
    t0: float
    u0: float
    te: float
    chi2: float
    fluxes: dict[str, tuple[float, float]]  # band -> (Fs, Fb)

    def model(self, band: str, t: np.ndarray) -> np.ndarray:
        fs, fb = self.fluxes[band]
        return fs * magnification(t, self.t0, self.u0, self.te) + fb


def fit_pspl(bands: dict[str, LightCurve]) -> PsplFit:
    coarse = {b: binned(lc, BIN_DAYS) for b, lc in bands.items()}
    starts = []
    for t0 in peak_times(bands[primary_band(bands)]):
        for te in GRID_TE:
            for u0 in GRID_U0:
                theta = np.array([t0, np.log10(u0), np.log10(te)])
                starts.append((pspl_chi2(theta, coarse), theta))
    starts.sort(key=lambda s: s[0])
    best_theta, best_chi2 = starts[0][1], np.inf
    for _, theta in starts[:3]:
        step = np.array([0.1 * 10.0 ** theta[2], 0.2, 0.1])
        x, chi2 = nelder_mead(lambda th: pspl_chi2(th, bands), theta, step)
        if chi2 < best_chi2:
            best_theta, best_chi2 = x, chi2
    t0 = best_theta[0]
    u0 = 10.0 ** float(np.clip(best_theta[1], *LOG_U0_RANGE))
    te = 10.0 ** float(np.clip(best_theta[2], *LOG_TE_RANGE))
    fluxes = {}
    for b, lc in bands.items():
        fs, fb, _ = linear_fluxes(magnification(lc.t, t0, u0, te), lc)
        fluxes[b] = (fs, fb)
    return PsplFit(float(t0), float(u0), float(te), float(best_chi2), fluxes)


def window_excess(t: np.ndarray, z: np.ndarray, width: float) -> tuple[np.ndarray, np.ndarray]:
    """(centres, sum over each half-overlapping window of (z² - 1)) for normalised residuals z,
    windows of ``width`` days stepped by width/2."""
    k = np.floor((t - t.min()) / (width / 2.0)).astype(np.int64)
    n = int(k.max()) + 2
    s = np.bincount(k, z * z - 1.0, n)
    centres = t.min() + (np.arange(n - 1) + 1.0) * width / 2.0
    return centres, s[:-1] + s[1:]


def chromatic_rchi2(primary: LightCurve, other: LightCurve) -> float:
    """Reduced chi2 of ``other``'s flux as a linear function of ``primary``'s at the same
    times, F_other = a F_primary + c. Lensing magnifies every band by the same A(t), single or
    binary lens alike, so any lensing light curve satisfies it (up to finite-source limb
    darkening); a variable that changes colour does not. ``primary`` is binned to MATCH_DAYS
    and only bins within MATCH_DAYS of an ``other`` point are used."""
    b = binned(primary, MATCH_DAYS)
    j = np.clip(np.searchsorted(b.t, other.t), 1, len(b.t) - 1)
    j = np.where(np.abs(b.t[j - 1] - other.t) < np.abs(b.t[j] - other.t), j - 1, j)
    ok = np.abs(b.t[j] - other.t) <= MATCH_DAYS
    if ok.sum() < 3:
        return np.nan
    x, y, ex, ey = b.flux[j[ok]], other.flux[ok], b.err[j[ok]], other.err[ok]
    a, c = 0.0, float(np.mean(y))
    for _ in range(3):  # weights depend on the slope through the propagated primary error
        w = 1.0 / (ey**2 + (a * ex) ** 2)
        sw, sx, sy = w.sum(), (w * x).sum(), (w * y).sum()
        sxx, sxy = (w * x * x).sum(), (w * x * y).sum()
        a = (sw * sxy - sx * sy) / (sw * sxx - sx * sx)
        c = (sy - a * sx) / sw
    w = 1.0 / (ey**2 + (a * ex) ** 2)
    r = y - a * x - c
    return float((w * r * r).sum() / (len(r) - 2))


def features(bands: dict[str, LightCurve], fit: PsplFit) -> dict[str, float]:
    """Everything the classifier looks at, for one event."""
    p = primary_band(bands)
    out: dict[str, float] = {
        "t0": fit.t0,
        "u0": fit.u0,
        "te": fit.te,
        "chi2_pspl": fit.chi2,
        "chi2_flat": sum(flat_chi2(lc) for lc in bands.values()),
        "n_points": float(sum(len(lc.t) for lc in bands.values())),
    }
    for b, lc in bands.items():
        fs, fb = fit.fluxes[b]
        out[f"fs_{b}"] = fs / (fs + fb)
        z = (lc.flux - fit.model(b, lc.t)) / lc.err
        base = np.abs(lc.t - fit.t0) > EVENT_TE * fit.te
        out[f"rchi2_base_{b}"] = float(np.mean(z[base] ** 2)) if base.any() else np.nan
        near = ~base
        out[f"rchi2_event_{b}"] = float(np.mean(z[near] ** 2)) if near.any() else np.nan
    lc = bands[p]
    scale = np.sqrt(out[f"rchi2_base_{p}"])
    z = (lc.flux - fit.model(p, lc.t)) / (lc.err * scale)
    near = np.abs(lc.t - fit.t0) <= EVENT_TE * fit.te
    best, where, width = 0.0, np.nan, np.nan
    for w in WINDOWS_DAYS:
        c, s = window_excess(lc.t[near], z[near], w) if near.sum() > 1 else (np.zeros(0),) * 2
        if len(s) and s.max() > best:
            i = int(np.argmax(s))
            best, where, width = float(s[i]), float(c[i]), w
    out["anomaly_dchi2"] = best
    out["anomaly_tau"] = (where - fit.t0) / fit.te
    out["anomaly_width_te"] = width / fit.te
    excess = float(np.sum(z[near] ** 2 - 1.0))
    out["event_excess"] = excess
    # Share of the whole event's misfit inside the single most deviant window: a planet's
    # perturbation is local, a stellar binary usually distorts the whole event.
    out["anomaly_share"] = best / excess if excess > 0 else 0.0
    # Size of the deviation relative to the magnified source flux (blend-independent), with
    # the noise subtracted in quadrature.
    fs = fit.fluxes[p][0]
    inside = near & (np.abs(lc.t - where) <= width / 2.0) if np.isfinite(where) else near & False
    if inside.sum() > 1 and fs > 0:
        lensed = fs * magnification(lc.t[inside], fit.t0, fit.u0, fit.te)
        r = (lc.flux[inside] - fit.model(p, lc.t[inside])) / lensed
        e = lc.err[inside] * scale / lensed
        out["anomaly_amp"] = float(np.sqrt(max(np.mean(r * r) - np.mean(e * e), 0.0)))
    else:
        out["anomaly_amp"] = np.nan
    # Brightenings outside the event (repeating variables): the largest positive excursion.
    far = ~near
    rep = 0.0
    for w in WINDOWS_DAYS[2:]:
        if far.sum() > 1:
            zz = np.where(z[far] > 0, z[far], 0.0)
            _, s = window_excess(lc.t[far], zz, w)
            rep = max(rep, float(s.max()))
    out["repeat_dchi2"] = rep
    other_season = np.abs(lc.t - fit.t0) > OTHER_SEASON_DAYS
    rep = 0.0
    for w in WINDOWS_DAYS[2:]:
        if other_season.sum() > 1:
            zz = np.where(z[other_season] > 0, z[other_season], 0.0)
            _, s = window_excess(lc.t[other_season], zz, w)
            rep = max(rep, float(s.max()))
    out["other_season_dchi2"] = rep
    for b in bands:
        if b != p:
            out[f"chromatic_{b}"] = chromatic_rchi2(bands[p], bands[b])
    out["peak_mag"] = float(magnification(np.array([fit.t0]), fit.t0, fit.u0, fit.te)[0])
    return out


DETECT_DCHI2 = 300.0
"""chi2(flat) - chi2(single lens) for a detected event."""
VARIABLE_U0 = 2.9
"""A best fit at the u0 bound means no lens-shaped brightening: some other variable."""
ANOMALY_DCHI2 = 100.0
"""Largest windowed deviation from the single-lens fit for an anomalous (binary/planet) event."""
PLANET_SHARE = 0.6
PLANET_MAX_EXCESS = 3e4
"""A planet candidate's deviation holds >= PLANET_SHARE of the event's misfit (it is local)
and the whole event's misfit stays below PLANET_MAX_EXCESS (it does not distort the event)."""
FFP_MAX_TE = 2.0
MIN_TE = 0.1
"""Free-floating-planet candidates: single-lens events with MIN_TE <= tE < FFP_MAX_TE days."""
KINDS = ("none", "variable", "single", "ffp", "binary", "planet")


def classify(f: dict[str, float]) -> str:
    """One of KINDS from features(). Calibrated on the 2018 data challenge (docs/REFERENCE.md)."""
    if f["chi2_flat"] - f["chi2_pspl"] <= DETECT_DCHI2:
        return "none"
    if f["u0"] > VARIABLE_U0:
        return "variable"
    if f["anomaly_dchi2"] > ANOMALY_DCHI2:
        local = f["anomaly_share"] > PLANET_SHARE and f["event_excess"] < PLANET_MAX_EXCESS
        return "planet" if local else "binary"
    return "ffp" if MIN_TE <= f["te"] < FFP_MAX_TE else "single"
