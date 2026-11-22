"""Binary-lens fits (VBMicrolensing) for events whose single-lens fit leaves an anomaly.

Parameters: separation s (Einstein radii), mass ratio q, impact parameter u0, trajectory angle
alpha, source radius rho (Einstein radii), tE and t0. As in the single-lens fit, each band's
source and blend fluxes are solved exactly at every step.

Starting points come from the anomaly's time (Gould & Loeb 1992). A planet perturbs the light
curve where the source passes its caustic; a planetary caustic lies on the lens axis at
s - 1/s from the host. The source at the anomaly is at (tau_a, u0) from the host, so
|s - 1/s| = u_a = sqrt(tau_a^2 + u0^2) gives s (one root above 1, one below) and the axis
points at the source, which fixes alpha up to the reflections tried. An anomaly near the peak
(u_a < CENTRAL_U) is a central caustic, which does not fix s: a grid of s and alpha is tried
instead. Each start is tried at every q in GRID_LOG_Q.

Starts are ranked on hour-binned data; the best N_REFINE are refined by Nelder-Mead on
REFINE_BIN_DAYS bins of the points within FIT_TAU tE of t0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import VBMicrolensing

from roman_engine.microlensing import LightCurve, PsplFit, binned, linear_fluxes
from roman_engine.optimize import nelder_mead

GRID_LOG_Q = (-4.5, -3.5, -2.5, -1.5, -0.5)
CENTRAL_U = 0.15
CENTRAL_S = (0.6, 0.8, 1.0, 1.25, 1.65)
CENTRAL_ALPHA = tuple(np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False))
START_LOG_RHO = -3.0
FIT_TAU = 3.0
GRID_BIN_DAYS = 1.0 / 24.0
REFINE_BIN_DAYS = 1.0 / 48.0
N_REFINE = 3
REFINE_ITER = 600
BOUNDS = np.array(
    [
        [-1.0, 1.0],  # log10 s
        [-6.0, 0.0],  # log10 q
        [-3.0, 3.0],  # u0
        [-np.inf, np.inf],  # alpha
        [-4.5, -1.0],  # log10 rho
        [-2.0, 3.0],  # log10 tE
        [-np.inf, np.inf],  # t0
    ]
)
PENALTY = 1e6
TOLERANCE = 1e-3
LN10 = np.log(10.0)

_VBM = VBMicrolensing.VBMicrolensing()
_VBM.RelTol = TOLERANCE
_VBM.Tol = TOLERANCE


@dataclass(frozen=True)
class BinaryFit:
    s: float
    q: float
    u0: float
    alpha: float
    rho: float
    te: float
    t0: float
    chi2: float


def magnification(theta: np.ndarray, t: np.ndarray) -> np.ndarray:
    """theta = (log10 s, log10 q, u0, alpha, log10 rho, log10 tE, t0)."""
    ls, lq, u0, alpha, lr, lt, t0 = theta
    params = [ls * LN10, lq * LN10, u0, alpha, lr * LN10, lt * LN10, t0]
    return np.asarray(_VBM.BinaryLightCurve(params, t.tolist())[0])


def chi2(theta: np.ndarray, bands: dict[str, LightCurve]) -> float:
    clipped = np.clip(theta, BOUNDS[:, 0], BOUNDS[:, 1])
    penalty = PENALTY * float(np.sum((theta - clipped) ** 2))
    total = sum(linear_fluxes(magnification(clipped, lc.t), lc)[2] for lc in bands.values())
    return total + penalty


def starts(fit: PsplFit, anomaly_tau: float) -> list[np.ndarray]:
    u0 = fit.u0
    geometry: list[tuple[float, float]] = []
    if np.isfinite(anomaly_tau):
        ua = float(np.hypot(anomaly_tau, u0))
        theta = float(np.arctan2(u0, anomaly_tau))
        s_major = (ua + np.sqrt(ua * ua + 4.0)) / 2.0
        for s in (s_major, 1.0 / s_major):
            for alpha in (theta, -theta, np.pi - theta, np.pi + theta):
                geometry.append((s, alpha % (2.0 * np.pi)))
        if ua < CENTRAL_U:
            geometry += [(s, a) for s in CENTRAL_S for a in CENTRAL_ALPHA]
    else:
        geometry = [(s, a) for s in CENTRAL_S for a in CENTRAL_ALPHA]
    out = []
    for lq in GRID_LOG_Q:
        for s, alpha in geometry:
            out.append(
                np.array([np.log10(s), lq, u0, alpha, START_LOG_RHO, np.log10(fit.te), fit.t0])
            )
    return out


def window(bands: dict[str, LightCurve], fit: PsplFit, width: float) -> dict[str, LightCurve]:
    """Each band within FIT_TAU tE of t0, binned to ``width`` days."""
    out = {}
    for b, lc in bands.items():
        near = np.abs(lc.t - fit.t0) <= FIT_TAU * fit.te
        if near.sum() > 2:
            out[b] = binned(LightCurve(lc.t[near], lc.flux[near], lc.err[near]), width)
    return out


def fit_binary(bands: dict[str, LightCurve], fit: PsplFit, anomaly_tau: float) -> BinaryFit:
    coarse = window(bands, fit, GRID_BIN_DAYS)
    ranked = sorted(starts(fit, anomaly_tau), key=lambda th: chi2(th, coarse))
    fine = window(bands, fit, REFINE_BIN_DAYS)
    best, best_chi2 = ranked[0], np.inf
    for theta in ranked[:N_REFINE]:
        step = np.array([0.05, 0.3, 0.05 + 0.1 * abs(theta[2]), 0.1, 0.3, 0.05, 0.05 * fit.te])
        x, c = nelder_mead(lambda th: chi2(th, fine), theta, step, max_iter=REFINE_ITER)
        if c < best_chi2:
            best, best_chi2 = x, c
    x = np.clip(best, BOUNDS[:, 0], BOUNDS[:, 1])
    return BinaryFit(
        s=float(10.0 ** x[0]),
        q=float(10.0 ** x[1]),
        u0=float(x[2]),
        alpha=float(x[3] % (2.0 * np.pi)),
        rho=float(10.0 ** x[4]),
        te=float(10.0 ** x[5]),
        t0=float(x[6]),
        chi2=best_chi2,
    )
