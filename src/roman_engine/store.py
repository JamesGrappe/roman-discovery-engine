"""On-disk catalogue + cutout store, laid out as static files readable by HTTP range requests.

    store/
      manifest.json                       schema, counts, extraction config, models
      objects/part-<first det_id>.parquet one row per (detection, band)
      stamps/<band>/shard-<n>.f16         raw fixed-size records, ``stamp*stamp`` float16 each

A stamp's byte offset in its shard is ``stamp_index * stamp * stamp * 2``.
``manifest.json`` is the commit point: anything on disk beyond what it records is a partial write
from an interrupted run and is discarded on open.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA_VERSION = 1
SHARD_RECORDS = 65_536


class Store:
    def __init__(self, root: Path, manifest: dict[str, Any]) -> None:
        self.root = root
        self.manifest = manifest

    @classmethod
    def create_or_open(cls, root: Path, extract: dict[str, Any]) -> Store:
        path = root / "manifest.json"
        if path.exists():
            store = cls.open(root)
            if store.manifest["extract"] != extract:
                raise ValueError(
                    f"store {root} was built with {store.manifest['extract']}, not {extract}"
                )
            return store
        manifest = {
            "schema": SCHEMA_VERSION,
            "stamp_size": extract["stamp"],
            "stamp_dtype": "float16",
            "stamp_units": "background-subtracted counts / noise_rms",
            "shard_records": SHARD_RECORDS,
            "n_objects": 0,
            "bands": {},
            "exposures": [],
            "extract": extract,
            "models": {},
        }
        store = cls(root, manifest)
        store._commit()
        return store

    @classmethod
    def open(cls, root: Path) -> Store:
        manifest = json.loads((root / "manifest.json").read_text())
        if manifest["schema"] != SCHEMA_VERSION:
            raise ValueError(f"store schema {manifest['schema']} != {SCHEMA_VERSION}")
        store = cls(root, manifest)
        store._discard_uncommitted()
        return store

    @property
    def stamp_size(self) -> int:
        return int(self.manifest["stamp_size"])

    @property
    def _record_bytes(self) -> int:
        return self.stamp_size * self.stamp_size * 2

    def _shard_path(self, band: str, shard: int) -> Path:
        return self.root / "stamps" / band / f"shard-{shard:05d}.f16"

    def _commit(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.root / "manifest.json.tmp"
        tmp.write_text(json.dumps(self.manifest, indent=2))
        tmp.replace(self.root / "manifest.json")

    def _discard_uncommitted(self) -> None:
        for part in (self.root / "objects").glob("part-*.parquet"):
            if int(part.stem.removeprefix("part-")) >= self.manifest["n_objects"]:
                part.unlink()
        for band_dir in (self.root / "stamps").glob("*"):
            count = self.manifest["bands"].get(band_dir.name, 0)
            for shard_path in band_dir.glob("shard-*.f16"):
                shard = int(shard_path.stem.removeprefix("shard-"))
                keep = min(max(count - shard * SHARD_RECORDS, 0), SHARD_RECORDS)
                if keep == 0:
                    shard_path.unlink()
                elif shard_path.stat().st_size > keep * self._record_bytes:
                    with shard_path.open("r+b") as f:
                        f.truncate(keep * self._record_bytes)

    def has_exposure(self, exposure: str) -> bool:
        return exposure in self.manifest["exposures"]

    def append(
        self, exposure: str, band: str, columns: dict[str, np.ndarray], stamps: np.ndarray
    ) -> None:
        n = len(stamps)
        first_det = int(self.manifest["n_objects"])
        first_stamp = int(self.manifest["bands"].get(band, 0))
        self._write_stamps(band, first_stamp, stamps)

        loc = np.arange(first_stamp, first_stamp + n, dtype=np.int64)
        table = pa.table(
            {
                "det_id": np.arange(first_det, first_det + n, dtype=np.int64),
                "exposure": pa.array([exposure] * n, pa.string()).dictionary_encode(),
                "band": pa.array([band] * n, pa.string()).dictionary_encode(),
                **columns,
                "stamp_shard": (loc // SHARD_RECORDS).astype(np.int32),
                "stamp_index": (loc % SHARD_RECORDS).astype(np.int32),
            }
        )
        (self.root / "objects").mkdir(parents=True, exist_ok=True)
        pq.write_table(table, self.root / "objects" / f"part-{first_det:010d}.parquet")

        self.manifest["n_objects"] = first_det + n
        self.manifest["bands"][band] = first_stamp + n
        self.manifest["exposures"].append(exposure)
        self._commit()

    def _write_stamps(self, band: str, first: int, stamps: np.ndarray) -> None:
        flat = np.ascontiguousarray(stamps, dtype=np.float16).reshape(len(stamps), -1)
        (self.root / "stamps" / band).mkdir(parents=True, exist_ok=True)
        i = 0
        while i < len(flat):
            shard, offset = divmod(first + i, SHARD_RECORDS)
            take = min(len(flat) - i, SHARD_RECORDS - offset)
            path = self._shard_path(band, shard)
            with path.open("r+b" if path.exists() else "wb") as f:
                f.seek(offset * self._record_bytes)
                f.write(flat[i : i + take].tobytes())
            i += take

    def set_model(self, name: str, meta: dict[str, Any]) -> None:
        self.manifest["models"][name] = meta
        self._commit()

    def objects(self, columns: list[str] | None = None) -> pa.Table:
        cols = None if columns is None else sorted({"det_id", *columns})
        return pq.read_table(self.root / "objects", columns=cols).sort_by("det_id")

    def stamp_shards(self, band: str) -> Iterator[np.ndarray]:
        """Memory-mapped (m, size, size) float16 arrays, one per shard, in stamp order."""
        count = int(self.manifest["bands"][band])
        for shard in range(-(-count // SHARD_RECORDS)):
            m = min(count - shard * SHARD_RECORDS, SHARD_RECORDS)
            yield np.memmap(
                self._shard_path(band, shard),
                dtype=np.float16,
                mode="r",
                shape=(m, self.stamp_size, self.stamp_size),
            )

    def read_stamps(self, band: str, shard: np.ndarray, index: np.ndarray) -> np.ndarray:
        out = np.empty((len(shard), self.stamp_size, self.stamp_size), dtype=np.float16)
        maps = dict(enumerate(self.stamp_shards(band)))
        for i, (s, j) in enumerate(zip(shard, index, strict=True)):
            out[i] = maps[int(s)][int(j)]
        return out
