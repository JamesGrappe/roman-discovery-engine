"""Derivative-free minimisation (Nelder-Mead), numpy only."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

REFLECT, EXPAND, CONTRACT, SHRINK = 1.0, 2.0, 0.5, 0.5


def nelder_mead(
    f: Callable[[np.ndarray], float],
    x0: np.ndarray,
    step: np.ndarray,
    max_iter: int = 400,
    ftol: float = 1e-6,
) -> tuple[np.ndarray, float]:
    """(x, f(x)) at a local minimum, from a simplex of x0 and x0 + step along each axis. Stops
    when the simplex's function values agree to ``ftol`` (absolute) or after ``max_iter``."""
    simplex = np.vstack([x0, x0 + np.diag(step)])
    values = np.array([f(x) for x in simplex])
    for _ in range(max_iter):
        order = np.argsort(values)
        simplex, values = simplex[order], values[order]
        if values[-1] - values[0] <= ftol:
            break
        centroid = simplex[:-1].mean(axis=0)
        xr = centroid + REFLECT * (centroid - simplex[-1])
        fr = f(xr)
        if fr < values[0]:
            xe = centroid + EXPAND * (xr - centroid)
            fe = f(xe)
            simplex[-1], values[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < values[-2]:
            simplex[-1], values[-1] = xr, fr
        else:
            xc = centroid + CONTRACT * (simplex[-1] - centroid)
            fc = f(xc)
            if fc < values[-1]:
                simplex[-1], values[-1] = xc, fc
            else:
                simplex[1:] = simplex[0] + SHRINK * (simplex[1:] - simplex[0])
                values[1:] = [f(x) for x in simplex[1:]]
    best = int(np.argmin(values))
    return simplex[best], float(values[best])
