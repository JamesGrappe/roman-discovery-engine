"""Loading OpenUniverse2024 single-SCA FITS images (SCI / ERR / DQ extensions)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales


@dataclass(frozen=True, slots=True)
class Exposure:
    """One band of one detector read. Multi-band data is a collection of these, keyed by band."""

    band: str
    sci: np.ndarray
    err: np.ndarray
    dq: np.ndarray
    wcs: WCS
    source_dtype: np.dtype


def _native_f32(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float32)


def load_exposure(path: Path) -> Exposure:
    with fits.open(path) as hdul:
        sci_hdu = hdul["SCI"]
        return Exposure(
            band=str(hdul[0].header["FILTER"]).strip(),
            sci=_native_f32(sci_hdu.data),
            err=_native_f32(hdul["ERR"].data),
            dq=np.ascontiguousarray(hdul["DQ"].data),
            wcs=WCS(sci_hdu.header),
            source_dtype=sci_hdu.data.dtype,
        )


def pixel_scale_arcsec(wcs: WCS) -> tuple[float, float]:
    """Projection-plane pixel scale at the reference pixel, in arcsec/pixel along each axis."""
    sx, sy = proj_plane_pixel_scales(wcs.celestial) * 3600.0
    return float(sx), float(sy)
