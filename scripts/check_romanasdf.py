"""Round-trip check of the Roman L2 ASDF reader (romanasdf) on an OpenUniverse exposure.

    uv run python scripts/check_romanasdf.py data/raw-tds/Roman_TDS_simple_model_H158_242_5.fits.gz

Writes the exposure as a WFI_IMAGE (roman_datamodels): data, err as a standard deviation, DQ
mapped to DO_NOT_USE, and a gwcs fitted to the FITS WCS as a degree-5 polynomial, the form of
Roman's own distortion model. Reads it back through image.load_exposure and reports the pixel
and sky differences against the FITS reading.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.time import Time
from gwcs.wcstools import wcs_from_points
from roman_datamodels import datamodels as rdm
from roman_datamodels.dqflags import pixel

from roman_engine.image import exposure_header, load_exposure


def to_asdf(fits_path: Path, out: Path) -> None:
    exp = load_exposure(fits_path)
    mjd = float(exposure_header(fits_path)["MJD-OBS"])
    ny, nx = exp.sci.shape
    g = np.linspace(0, nx - 1, 40)
    gx, gy = np.meshgrid(g, g)
    ra, dec = exp.wcs.pixel_to_world_values(gx.ravel(), gy.ravel())
    gw = wcs_from_points((gx.ravel(), gy.ravel()), SkyCoord(ra, dec, unit="deg"), poly_degree=5)
    gw.bounding_box = ((-0.5, nx - 0.5), (-0.5, ny - 0.5))
    m = rdm.ImageModel.create_fake_data(shape=(ny, nx))
    m.data = exp.sci
    m.err = np.sqrt(exp.err).astype(np.float16)
    m.dq = np.where(exp.dq != 0, pixel.DO_NOT_USE, 0).astype(np.uint32)
    m.meta.wcs = gw
    m.meta.instrument.optical_element = "F158"
    m.meta.exposure.start_time = Time(mjd - 0.0017, format="mjd")
    m.meta.exposure.end_time = Time(mjd + 0.0017, format="mjd")
    m.save(out)


def main() -> None:
    fits_path = Path(sys.argv[1])
    ref = load_exposure(fits_path)
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "check_cal.asdf"
        to_asdf(fits_path, out)
        got = load_exposure(out)
        h = exposure_header(out)
    print(f"sci identical: {np.array_equal(ref.sci, got.sci)}")
    rel = np.abs(got.err - ref.err) / ref.err
    print(f"variance: median relative difference {np.median(rel):.1e} (err stored as float16)")
    print(f"bad pixels: FITS {(ref.dq != 0).sum()}, ASDF {(got.dq != 0).sum()}")
    print(f"MJD-OBS {h['MJD-OBS']:.5f}, FILTER {h['FILTER']}")
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 4087, 2000), rng.uniform(0, 4087, 2000)
    ra, dec = ref.wcs.pixel_to_world_values(x, y)
    bx, by = got.wcs.world_to_pixel_values(ra, dec)
    err = np.hypot(bx - x, by - y)
    print(f"sky -> pixel through the ASDF WCS: max error {err.max():.4f} px, rms {err.std():.4f}")


if __name__ == "__main__":
    main()
