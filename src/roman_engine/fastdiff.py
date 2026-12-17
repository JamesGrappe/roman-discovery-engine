"""Faster per-image differencing and detection for roman-refdiff.

Two independent speed-ups, both checked against the original on program 1018 (LMC, crowded):

- ``--detector tiles`` (``sep_tiles``): sep.extract with its default settings on an
  N_TILES x N_TILES grid of tiles overlapping by TILE_OVERLAP_PX, keeping each object whose
  centre falls in its tile's own area. sep's cost on a crowded difference grows faster than its
  area (whole image 27-100 s, tiles ~4 s), while the objects found agree with the whole-image
  run to 99.1-99.9% (within 1 px). A replica of sep's segmentation and cleaning in torch was
  tried first and dropped: it matched only 80% of sep's objects outside spike zones.
- ``--device cuda`` (``difference_t``): the reference bilinearly interpolated at the
  exposure's pixel centres and subtracted on the GPU, with refdiff.difference's noise model
  (pixel variance + reference variance + (ETA x prediction)^2): ~6 s on the CPU, < 1 s on a
  laptop RTX 2000 or a Kaggle T4.
"""

from __future__ import annotations

import numpy as np
import sep
import torch

N_TILES = 8
TILE_OVERLAP_PX = 64


def device_for(pref: str = "auto") -> str:
    if pref == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if pref == "cuda":
        raise RuntimeError("--device cuda but no CUDA device")
    return "cpu"


def sep_tiles(
    diff: np.ndarray, thresh: float, err: np.ndarray, mask: np.ndarray, minarea: int
) -> tuple[np.ndarray, np.ndarray]:
    """(x, y) of sep.extract's objects (default settings), run tile by tile (module docstring)."""
    ny, nx = diff.shape
    ey = np.linspace(0, ny, N_TILES + 1).astype(int)
    ex = np.linspace(0, nx, N_TILES + 1).astype(int)
    xs, ys = [], []
    for a, b in zip(ey[:-1], ey[1:], strict=True):
        for c, d in zip(ex[:-1], ex[1:], strict=True):
            y0, y1 = max(a - TILE_OVERLAP_PX, 0), min(b + TILE_OVERLAP_PX, ny)
            x0, x1 = max(c - TILE_OVERLAP_PX, 0), min(d + TILE_OVERLAP_PX, nx)
            if mask[y0:y1, x0:x1].all():
                continue
            o = sep.extract(
                np.ascontiguousarray(diff[y0:y1, x0:x1]),
                thresh,
                err=np.ascontiguousarray(err[y0:y1, x0:x1]),
                mask=np.ascontiguousarray(mask[y0:y1, x0:x1]),
                minarea=minarea,
            )
            x, y = o["x"] + x0, o["y"] + y0
            own = (x >= c - 0.5) & (x < d - 0.5) & (y >= a - 0.5) & (y < b - 0.5)
            xs.append(x[own])
            ys.append(y[own])
    if not xs:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(xs), np.concatenate(ys)


def bilinear_t(
    img: torch.Tensor, fx: torch.Tensor, fy: torch.Tensor, own: bool = False
) -> torch.Tensor:
    """``img`` (ny, nx; cell values at cell centres, NaN where empty) at continuous cell
    coordinates (fx, fy: column, row with cell centres at i + 0.5), NaN off the grid or where any
    of the four cells is NaN; ``own``: there the point's own cell (as refdiff.bilinear)."""
    ny, nx = img.shape
    gx, gy = fx - 0.5, fy - 0.5
    i0, j0 = torch.floor(gx).long(), torch.floor(gy).long()
    tx, ty = (gx - i0).to(img.dtype), (gy - j0).to(img.dtype)
    inside = (i0 >= 0) & (j0 >= 0) & (i0 < nx - 1) & (j0 < ny - 1)
    i0 = torch.where(inside, i0, 0)
    j0 = torch.where(inside, j0, 0)
    flat = img.reshape(-1)
    base = j0 * nx + i0
    out = (
        flat[base] * (1 - tx) * (1 - ty)
        + flat[base + 1] * tx * (1 - ty)
        + flat[base + nx] * (1 - tx) * ty
        + flat[base + nx + 1] * tx * ty
    )
    out = torch.where(inside, out, torch.full_like(out, float("nan")))
    if own:
        ix, iy = torch.floor(fx).long(), torch.floor(fy).long()
        on = (ix >= 0) & (iy >= 0) & (ix < nx) & (iy < ny)
        mine = flat[torch.where(on, iy * nx + ix, 0)]
        mine = torch.where(on, mine, torch.full_like(mine, float("nan")))
        out = torch.where(torch.isfinite(out), out, mine)
    return out


def difference_t(
    data: np.ndarray,
    var: np.ndarray,
    good: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    ref: np.ndarray,
    ref_var: np.ndarray,
    eta: float,
    device: str,
    own: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(diff, err, ok, pred) as refdiff.difference computes them, on ``device``; ``ref`` and
    ``ref_var`` are 2-D windows that ``cx``/``cy`` (cell coordinates) are relative to.
    Interpolation in float32 (~1e-7 relative, far below the noise)."""
    t = lambda a, dt=torch.float32: torch.from_numpy(np.ascontiguousarray(a)).to(device, dt)  # noqa: E731
    fx, fy = t(cx, torch.float64), t(cy, torch.float64)
    pred = bilinear_t(t(ref), fx, fy, own)
    pvar = bilinear_t(t(ref_var), fx, fy, own)
    del fx, fy
    d, v, g = t(data), t(var), t(good, torch.bool)
    ok = g & torch.isfinite(pred) & torch.isfinite(pvar)
    zero = torch.zeros((), device=device)
    diff = torch.where(ok, d - pred, zero)
    err = torch.sqrt(torch.where(ok, v + pvar + (eta * pred.clamp_min(0.0)) ** 2, torch.ones((), device=device)))
    out = tuple(x.cpu().numpy() for x in (diff, err, ok, pred))
    del d, v, g, ok, diff, err, pred, pvar
    if device == "cuda":
        torch.cuda.empty_cache()
    return out
