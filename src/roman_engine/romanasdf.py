"""Roman L2 calibrated detector images (ASDF, ``WFI_IMAGE``) as engine exposures.

Real Roman data from MAST arrives as one ASDF file per detector per exposure (``*_cal.asdf``),
read with roman_datamodels. ``image.load_exposure`` and ``image.exposure_header`` dispatch here
for ``.asdf`` files, so every stage that reads OpenUniverse FITS reads these unchanged:

- ``data`` is the science array; ``err`` (a standard deviation in Roman products) is squared,
  because the engine's ERR convention, from OpenUniverse, is a variance.
- ``dq`` keeps only the flags that make a pixel unusable (BAD_FLAGS). Informational flags such
  as JUMP_DET (a cosmic-ray jump that ramp fitting already handled) leave the pixel in.
- The gwcs (``meta.wcs``) is converted to a FITS TAN-SIP header, fitted to MAX_PIX_ERROR px
  over the detector, so the engine's astropy-WCS code paths serve both formats.
- The mid-exposure time becomes MJD-OBS and the optical element FILTER.

Units: L2 images are in DN/s or MJy/sr depending on the pipeline build. The engine calibrates
each exposure's flux scale empirically (roman-lightcurves), so only consistency within a band
matters.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from astropy.io import fits
from roman_datamodels import datamodels as rdm
from roman_datamodels.dqflags import pixel

BAD_FLAGS = int(
    pixel.DO_NOT_USE
    | pixel.SATURATED
    | pixel.DROPOUT
    | pixel.NON_SCIENCE
    | pixel.DEAD
    | pixel.HOT
    | pixel.UNRELIABLE_SLOPE
    | pixel.OTHER_BAD_PIXEL
    | pixel.REFERENCE_PIXEL
)
MAX_PIX_ERROR = 0.01


def _sip(gwcs: Any, nx: int, ny: int, meta: Any) -> fits.Header:
    box = ((-0.5, nx - 0.5), (-0.5, ny - 0.5))
    h = gwcs.to_fits_sip(
        bounding_box=box, max_pix_error=MAX_PIX_ERROR, max_inv_pix_error=MAX_PIX_ERROR
    )
    h["NAXIS1"], h["NAXIS2"] = nx, ny
    start, end = meta.exposure.start_time, meta.exposure.end_time
    h["MJD-OBS"] = float(0.5 * (start.mjd + end.mjd))
    h["FILTER"] = str(meta.instrument.optical_element)
    return h


def sip_header(model: rdm.ImageModel) -> fits.Header:
    """FITS header: NAXIS1/2, MJD-OBS, FILTER and a TAN-SIP fit to the model's gwcs."""
    ny, nx = model.data.shape
    return _sip(model.meta.wcs, nx, ny, model.meta)


def wcs_file_header(source: Path | BinaryIO) -> fits.Header:
    """The same header from an L2 image's ``_wcs.asdf`` sibling (~50 KB: the pipeline gwcs and
    the exposure metadata, no pixels), so an image's header needs no 200 MB download. The
    detector size comes from the gwcs bounding box."""
    with rdm.open(source) as model:
        (x0, x1), (y0, y1) = (tuple(iv) for iv in model.wcs_l2.bounding_box.bounding_box(order="F"))
        return _sip(model.wcs_l2, round(x1 - x0), round(y1 - y0), model.meta)


def read(path: Path) -> tuple[fits.Header, np.ndarray, np.ndarray, np.ndarray, np.dtype]:
    """(header, sci, variance, dq of unusable pixels, source dtype) of one L2 image."""
    with rdm.open(path) as model:
        h = sip_header(model)
        sci = np.ascontiguousarray(model.data, dtype=np.float32)
        var = np.ascontiguousarray(np.asarray(model.err, dtype=np.float32) ** 2)
        dq = np.ascontiguousarray(np.asarray(model.dq) & BAD_FLAGS)
        return h, sci, var, dq, np.asarray(model.data).dtype


def header(path: Path) -> fits.Header:
    with rdm.open(path) as model:
        return sip_header(model)
