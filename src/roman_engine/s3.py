"""Anonymous (unsigned) access to the OpenUniverse2024 bucket on AWS Open Data."""

from __future__ import annotations

from pathlib import Path

import s3fs

BUCKET = "nasa-irsa-simulations"
ROMAN_PREVIEW = f"{BUCKET}/openuniverse2024/roman/preview"


def anon_fs() -> s3fs.S3FileSystem:
    return s3fs.S3FileSystem(anon=True, client_kwargs={"region_name": "us-east-1"})


def list_dir(fs: s3fs.S3FileSystem, prefix: str) -> list[str]:
    return sorted(fs.ls(prefix, detail=False))


def first_science_key(fs: s3fs.S3FileSystem, survey: str, band: str) -> str:
    """First single-SCA image under ``<survey>/images/simple_model/<band>/``, in lexical order."""
    band_prefix = f"{ROMAN_PREVIEW}/{survey}/images/simple_model/{band}"
    first_visit = list_dir(fs, band_prefix)[0]
    return next(k for k in list_dir(fs, first_visit) if k.endswith((".fits", ".fits.gz")))


def fetch(fs: s3fs.S3FileSystem, key: str, dest_dir: Path) -> Path:
    """Download ``key`` into ``dest_dir`` unless an identically sized copy is already there."""
    dest = dest_dir / Path(key).name
    if not dest.exists() or dest.stat().st_size != fs.size(key):
        dest_dir.mkdir(parents=True, exist_ok=True)
        fs.get(key, str(dest))
    return dest
