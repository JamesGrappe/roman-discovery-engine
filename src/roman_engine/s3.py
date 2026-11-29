"""Anonymous (unsigned) access to the OpenUniverse2024 bucket on AWS Open Data."""

from __future__ import annotations

import gzip
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import s3fs
from astropy.io import fits

BUCKET = "nasa-irsa-simulations"
ROMAN_PREVIEW = f"{BUCKET}/openuniverse2024/roman/preview"

_IMAGE_NAME = re.compile(
    r"Roman_(?P<short>[A-Z]+)_simple_model_(?P<band>\w+?)_(?P<visit>\d+)_(?P<sca>\d+)\.fits(\.gz)?$"
)


@dataclass(frozen=True, slots=True)
class ImageKey:
    """One single-SCA simulated exposure under ``<survey>/images/simple_model/<band>/<visit>/``."""

    key: str
    survey: str
    band: str
    visit: int
    sca: int

    @property
    def truth_key(self) -> str:
        short = self.survey.removeprefix("Roman")
        name = f"Roman_{short}_index_{self.band}_{self.visit}_{self.sca}.txt"
        return f"{ROMAN_PREVIEW}/{self.survey}/truth/{self.band}/{self.visit}/{name}"


def parse_image_key(key: str) -> ImageKey:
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
    file's first blocks."""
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
