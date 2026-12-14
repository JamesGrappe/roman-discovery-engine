"""Anonymous (unsigned) access to the OpenUniverse2024 bucket on AWS Open Data, and to real
Roman L2 images in MAST's public bucket (``stpubdata/roman/public/<program>/L2/``; both are in
us-east-1, so one filesystem reads either)."""

from __future__ import annotations

import gzip
import io
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import s3fs
from astropy.io import fits

BUCKET = "nasa-irsa-simulations"
ROMAN_PREVIEW = f"{BUCKET}/openuniverse2024/roman/preview"

MAST_L2 = "stpubdata/roman/public/{program}/L2"
_MAST_NAME = re.compile(
    r"r(?P<visit>\d{19})_(?P<exposure>\d{4})_wfi(?P<det>\d{2})_(?P<band>f\d{3})_cal\.asdf$"
)
_IMAGE_NAME = re.compile(
    r"Roman_(?P<short>[A-Z]+)_simple_model_(?P<band>\w+?)_(?P<visit>\d+)_(?P<sca>\d+)\.fits(\.gz)?$"
)


@dataclass(frozen=True, slots=True)
class ImageKey:
    """One single-SCA exposure: simulated, under ``<survey>/images/simple_model/<band>/<visit>/``
    (survey ``RomanTDS`` etc.), or real, a MAST L2 ``_cal.asdf`` (survey ``MAST<program>``,
    upper-case band such as ``F146``, the 19-digit visit id, and the exposure within the visit)."""

    key: str
    survey: str
    band: str
    visit: int
    sca: int
    exposure: int = 1

    @property
    def is_mast(self) -> bool:
        return self.survey.startswith("MAST")

    @property
    def wcs_key(self) -> str:
        """A MAST image's ``_wcs.asdf`` sibling: its gwcs and metadata without the pixels."""
        if not self.is_mast:
            raise ValueError(f"{self.key} is not a MAST L2 image")
        return self.key.removesuffix("_cal.asdf") + "_wcs.asdf"

    @property
    def truth_key(self) -> str:
        if self.is_mast:
            raise ValueError(f"real data has no truth table: {self.key}")
        short = self.survey.removeprefix("Roman")
        name = f"Roman_{short}_index_{self.band}_{self.visit}_{self.sca}.txt"
        return f"{ROMAN_PREVIEW}/{self.survey}/truth/{self.band}/{self.visit}/{name}"


def parse_image_key(key: str) -> ImageKey:
    m = _MAST_NAME.search(key)
    if m is not None:
        program = Path(key).parent.parent.name
        return ImageKey(
            key=key,
            survey=f"MAST{program}",
            band=m["band"].upper(),
            visit=int(m["visit"]),
            sca=int(m["det"]),
            exposure=int(m["exposure"]),
        )
    m = _IMAGE_NAME.search(key)
    if m is None:
        raise ValueError(f"not a simple_model image key: {key}")
    return ImageKey(
        key=key,
        survey=f"Roman{m['short']}",
        band=m["band"],
        visit=int(m["visit"]),
        sca=int(m["sca"]),
    )


def anon_fs() -> s3fs.S3FileSystem:
    return s3fs.S3FileSystem(anon=True, client_kwargs={"region_name": "us-east-1"})


def list_dir(fs: s3fs.S3FileSystem, prefix: str) -> list[str]:
    return sorted(fs.ls(prefix, detail=False))


def first_science_key(fs: s3fs.S3FileSystem, survey: str, band: str) -> str:
    """First single-SCA image under ``<survey>/images/simple_model/<band>/``, in lexical order."""
    band_prefix = f"{ROMAN_PREVIEW}/{survey}/images/simple_model/{band}"
    first_visit = list_dir(fs, band_prefix)[0]
    return next(k for k in list_dir(fs, first_visit) if k.endswith((".fits", ".fits.gz")))


def band_visits(fs: s3fs.S3FileSystem, survey: str, band: str) -> list[int]:
    prefix = f"{ROMAN_PREVIEW}/{survey}/images/simple_model/{band}"
    return sorted(int(Path(p).name) for p in list_dir(fs, prefix))


def visit_image_keys(fs: s3fs.S3FileSystem, survey: str, band: str, visit: int) -> list[ImageKey]:
    prefix = f"{ROMAN_PREVIEW}/{survey}/images/simple_model/{band}/{visit}"
    keys = [parse_image_key(k) for k in list_dir(fs, prefix)]
    return sorted(keys, key=lambda k: k.sca)


def fetch(fs: s3fs.S3FileSystem, key: str, dest_dir: Path) -> Path:
    """Download ``key`` into ``dest_dir`` unless already cached there. Downloads land in a
    ``.part`` file renamed on completion, so a cached file is always complete and reusing it
    needs no network access."""
    dest = dest_dir / Path(key).name
    if not dest.exists():
        dest_dir.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        fs.get(key, str(part))
        part.replace(dest)
    return dest


def remote_header(fs: s3fs.S3FileSystem, key: str, ext: int = 1) -> fits.Header:
    """Header of extension ``ext`` of a (gzipped) FITS file in the bucket, reading only the
    file's first blocks. For a MAST L2 image, the engine header (romanasdf) built from its
    small ``_wcs.asdf`` sibling."""
    if key.endswith(".asdf"):
        from roman_engine import romanasdf  # roman_datamodels is slow to import

        return romanasdf.wcs_file_header(io.BytesIO(fs.cat_file(parse_image_key(key).wcs_key)))
    with fs.open(key, block_size=REMOTE_HEADER_BLOCK) as f:
        return fits.getheader(gzip.GzipFile(fileobj=f) if key.endswith(".gz") else f, ext)


REMOTE_HEADER_BLOCK = 1 << 18


def observation_dates(fs: s3fs.S3FileSystem, survey: str, cache_dir: Path) -> np.ndarray:
    """MJD of every visit of ``survey``, indexed by visit number, from the survey's
    observation-sequence table (row = visit). One small file instead of a FITS header per
    exposure."""
    keys = [
        k
        for k in list_dir(fs, f"{ROMAN_PREVIEW}/{survey}")
        if "_obseq_" in k and k.endswith(".fits") and "radec" not in k
    ]
    if len(keys) != 1:
        raise ValueError(f"expected one observation-sequence table for {survey}, found {keys}")
    with fits.open(fetch(fs, keys[0], cache_dir)) as hdul:
        return np.asarray(hdul[1].data["date"], dtype=np.float64)
