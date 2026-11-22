"""Fixed-length vectors of microlensing light curves, for find_similar on events.

Every event is put on its own clock, tau = (t - t0) / tE, over |tau| <= TAU_MAX, so events of
any duration, brightness and blending line up:

- shape: log10 of the observed magnification (F - Fb) / Fs, from the single-lens fit's fluxes
  (blend-independent), binned in tau;
- anomaly: the binned deviation from the single-lens fit in noise units (sum z / sqrt n per
  bin), soft-thresholded so that noise is zero, then squashed with asinh so that a caustic
  crossing and a small planetary bump differ in sign and location more than in amplitude.

Empty bins take the fit's own value (shape) or zero (anomaly). ``embed`` joins the binned
curve to standardised classifier features (FEATURES), which describe an anomaly wherever it
falls.
"""

from __future__ import annotations

import numpy as np

from roman_engine.microlensing import LightCurve, PsplFit, magnification, primary_band

TAU_MAX = 2.0
N_BINS = 64
ANOMALY_FLOOR = 2.0
ANOMALY_SOFTEN = 3.0
"""Per-bin deviation S/N is soft-thresholded at ANOMALY_FLOOR (noise contributes nothing) and
the excess squashed as asinh(excess / ANOMALY_SOFTEN)."""
MIN_LOG_A = -1.0


def event_vector(bands: dict[str, LightCurve], fit: PsplFit) -> np.ndarray:
    """(2 N_BINS,) float32: binned log magnification, then binned anomaly."""
    lc = bands[primary_band(bands)]
    fs, fb = fit.fluxes[primary_band(bands)]
    tau = (lc.t - fit.t0) / fit.te
    use = np.abs(tau) < TAU_MAX
    edges = np.linspace(-TAU_MAX, TAU_MAX, N_BINS + 1)
    centres = 0.5 * (edges[1:] + edges[:-1])
    k = np.clip(np.searchsorted(edges, tau[use]) - 1, 0, N_BINS - 1)
    model_a = magnification(centres * fit.te + fit.t0, fit.t0, fit.u0, fit.te)
    shape = np.log10(model_a)
    anomaly = np.zeros(N_BINS)
    if use.any() and fs > 0:
        a_obs = (lc.flux[use] - fb) / fs
        w = (fs / lc.err[use]) ** 2
        sw = np.bincount(k, w, N_BINS)
        mean_a = np.bincount(k, w * a_obs, N_BINS)
        filled = sw > 0
        shape[filled] = np.log10(np.maximum(mean_a[filled] / sw[filled], 10.0**MIN_LOG_A))
        z = (lc.flux[use] - fit.model(primary_band(bands), lc.t[use])) / lc.err[use]
        n = np.bincount(k, minlength=N_BINS)
        s = np.bincount(k, z, N_BINS)
        snr = s[n > 0] / np.sqrt(n[n > 0])
        excess = np.sign(snr) * np.maximum(np.abs(snr) - ANOMALY_FLOOR, 0.0)
        anomaly[n > 0] = np.arcsinh(excess / ANOMALY_SOFTEN)
    return np.r_[shape, anomaly].astype(np.float32)


FEATURES = (
    "te",
    "u0",
    "anomaly_dchi2",
    "anomaly_share",
    "anomaly_amp",
    "anomaly_width_te",
    "event_excess",
    "other_season_dchi2",
    "peak_mag",
)
"""Classifier features (microlensing.features) that join the binned curve: they describe the
anomaly wherever it falls, which the curve bins cannot."""
FEATURE_WEIGHT = 2.0
"""Weight of the feature block against the curve block (each first scaled to unit RMS per
dimension). On the 2018 data challenge, 5 nearest neighbours share the true class for 67% of
planets with both blocks, 27% with the curve alone and 61% with the features alone."""
SHARE_CLIP = (-1.0, 2.0)


def embed(
    curves: np.ndarray, rows: list[dict[str, float]], band_features: tuple[str, ...]
) -> np.ndarray:
    """(n, d) float32 set-level vectors: the curve halves scaled to unit RMS, then the
    standardised features (signed log10(1 + |x|), anomaly_share clipped instead), weighted."""
    v = curves.astype(np.float64)
    for half in (slice(0, N_BINS), slice(N_BINS, 2 * N_BINS)):
        v[:, half] /= np.sqrt(np.mean(v[:, half] ** 2))
    v /= np.sqrt(v.shape[1])
    cols = []
    for name in FEATURES + band_features:
        x = np.array([r[name] for r in rows], dtype=np.float64)
        x = np.where(np.isfinite(x), x, np.nanmedian(x))
        if name == "anomaly_share":
            x = np.clip(x, *SHARE_CLIP)
        else:
            x = np.sign(x) * np.log10(1.0 + np.abs(x))
        cols.append((x - x.mean()) / x.std())
    f = np.stack(cols, axis=1) / np.sqrt(len(cols))
    return np.c_[v, FEATURE_WEIGHT * f].astype(np.float32)


def nearest(vectors: np.ndarray, k: int) -> np.ndarray:
    """(n, k) indices of each vector's k nearest others (exact L2)."""
    v = vectors.astype(np.float64)
    sq = (v * v).sum(axis=1)
    d = sq[:, None] + sq[None, :] - 2.0 * v @ v.T
    np.fill_diagonal(d, np.inf)
    return np.argsort(d, axis=1)[:, :k]
