"""On-disk catalogue + cutout store, laid out as static files readable by HTTP range requests.

    store/
      manifest.json                       schema, counts, extraction config, models
      objects/part-<first det_id>.parquet one row per (detection, band)
      stamps/<band>/shard-<n>.f16         raw fixed-size records, ``stamp*stamp`` float16 each
      masks/<band>/shard-<n>.bits         same order, ``stamp*stamp/8`` bytes: packed bitmask of
                                          pixels owned by other detected sources
      stamps-x<s>/<band>/, masks-x<s>/<band>/
                                          optional wider views (``roman-widestamps``): the same
                                          records over an s-times wider field, s x s binned

A stamp's byte offset in its shard is ``stamp_index * stamp * stamp * 2``.
``manifest.json`` is the commit point (written atomically): anything on disk beyond what it
records is either a partial write from an interrupted run or an append in progress. Readers
ignore it; only the appending writer (``create_or_open``) discards it. There must be at most one
writer at a time: ingest appends, and model commands only add their own entry to the manifest,
so run them after ingest finishes.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

SCHEMA_VERSION = 2
SHARD_RECORDS = 65_536
SHARD_SUFFIX = {"stamps": ".f16", "masks": ".bits"}


def _base_kind(kind: str) -> str:
    """``stamps-x2`` -> ``stamps``."""
    return kind.split("-")[0]


class Store:
    def __init__(self, root: Path, manifest: dict[str, Any]) -> None:
        self.root = root
        self.manifest = manifest

    @classmethod
    def create_or_open(cls, root: Path, extract: dict[str, Any]) -> Store:
        path = root / "manifest.json"
        if path.exists():
            store = cls.open(root)
            store._discard_uncommitted()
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
            "mask_encoding": "np.packbits over the flattened stamp, big-endian bit order",
            "mask_semantics": "1 = pixel in another detected source's dilated segment",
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
        """Open for reading (and for model commands that add manifest entries). Never touches
        uncommitted data, so it is safe while an ingest is appending."""
        manifest = json.loads((root / "manifest.json").read_text())
        if manifest["schema"] != SCHEMA_VERSION:
            raise ValueError(f"store schema {manifest['schema']} != {SCHEMA_VERSION}")
        return cls(root, manifest)

    @property
    def stamp_size(self) -> int:
        return int(self.manifest["stamp_size"])

    def _record_bytes(self, kind: str) -> int:
        pixels = self.stamp_size * self.stamp_size
        return {"stamps": pixels * 2, "masks": pixels // 8}[_base_kind(kind)]

    def _shard_path(self, kind: str, band: str, shard: int) -> Path:
        return self.root / kind / band / f"shard-{shard:05d}{SHARD_SUFFIX[_base_kind(kind)]}"

    def _commit(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.root / "manifest.json.tmp"
        tmp.write_text(json.dumps(self.manifest, indent=2))
        tmp.replace(self.root / "manifest.json")

    def _discard_uncommitted(self) -> None:
        for part in (self.root / "objects").glob("part-*.parquet"):
            if int(part.stem.removeprefix("part-")) >= self.manifest["n_objects"]:
                part.unlink()
        for kind, suffix in SHARD_SUFFIX.items():
            record = self._record_bytes(kind)
            for band_dir in (self.root / kind).glob("*"):
                count = self.manifest["bands"].get(band_dir.name, 0)
                for shard_path in band_dir.glob(f"shard-*{suffix}"):
                    shard = int(shard_path.stem.removeprefix("shard-"))
                    keep = min(max(count - shard * SHARD_RECORDS, 0), SHARD_RECORDS)
                    if keep == 0:
                        shard_path.unlink()
                    elif shard_path.stat().st_size > keep * record:
                        with shard_path.open("r+b") as f:
                            f.truncate(keep * record)

    def has_exposure(self, exposure: str) -> bool:
        return exposure in self.manifest["exposures"]

    def append(
        self,
        exposure: str,
        band: str,
        columns: dict[str, np.ndarray],
        stamps: np.ndarray,
        neighbor_masks: np.ndarray,
    ) -> None:
        n = len(stamps)
        if neighbor_masks.shape != stamps.shape:
            raise ValueError(f"masks {neighbor_masks.shape} do not match stamps {stamps.shape}")
        first_det = int(self.manifest["n_objects"])
        first_stamp = int(self.manifest["bands"].get(band, 0))
        stamp_bytes = np.ascontiguousarray(stamps, dtype=np.float16).reshape(n, -1).view(np.uint8)
        mask_bytes = np.packbits(neighbor_masks.reshape(n, -1), axis=1)
        self._write_records("stamps", band, first_stamp, stamp_bytes)
        self._write_records("masks", band, first_stamp, mask_bytes)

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

    def register_exposures(self, keys: list[str], source: dict[str, Any]) -> int:
        """List exposures without ingesting them (no objects or stamps): the pixel stages
        (roman-refdiff) need only the exposure list. Records where the list came from under
        ``manifest["source"]``. Returns how many keys were new."""
        known = set(self.manifest["exposures"])
        new = [k for k in keys if k not in known]
        self.manifest["exposures"].extend(new)
        self.manifest["source"] = source
        self._commit()
        return len(new)

    def _write_records(self, kind: str, band: str, first: int, records: np.ndarray) -> None:
        """Write (n, record_bytes) uint8 rows at record positions first..first+n."""
        record = self._record_bytes(kind)
        if records.shape[1:] != (record,):
            raise ValueError(f"{kind} records are {records.shape[1:]}, expected ({record},)")
        (self.root / kind / band).mkdir(parents=True, exist_ok=True)
        i = 0
        while i < len(records):
            shard, offset = divmod(first + i, SHARD_RECORDS)
            take = min(len(records) - i, SHARD_RECORDS - offset)
            path = self._shard_path(kind, band, shard)
            with path.open("r+b" if path.exists() else "wb") as f:
                f.seek(offset * record)
                f.write(records[i : i + take].tobytes())
            i += take

    def write_scale(
        self, band: str, scale: int, first: int, stamps: np.ndarray, masks: np.ndarray
    ) -> None:
        """Write wide-view records at stamp positions first..first+n (uncommitted until
        :meth:`commit_scale`)."""
        n = len(stamps)
        stamp_bytes = np.ascontiguousarray(stamps, dtype=np.float16).reshape(n, -1).view(np.uint8)
        self._write_records(f"stamps-x{scale}", band, first, stamp_bytes)
        self._write_records(f"masks-x{scale}", band, first, np.packbits(masks.reshape(n, -1), 1))

    def commit_scale(self, band: str, scale: int, meta: dict[str, Any]) -> None:
        """Record that every stamp of ``band`` now has its ``scale`` view."""
        self.manifest.setdefault("scales", {}).setdefault(band, {})[str(scale)] = meta | {
            "n": int(self.manifest["bands"][band])
        }
        self._commit()

    def scales(self, band: str) -> list[int]:
        return [1, *sorted(int(s) for s in self.manifest.get("scales", {}).get(band, {}))]

    def _kind(self, base: str, band: str, scale: int) -> str:
        if scale == 1:
            return base
        meta = self.manifest.get("scales", {}).get(band, {}).get(str(scale))
        if meta is None:
            raise KeyError(f"no x{scale} views of {band}: run roman-widestamps")
        if meta["n"] != self.manifest["bands"][band]:
            raise ValueError(
                f"x{scale} views cover {meta['n']} of {self.manifest['bands'][band]} {band} "
                "stamps (ingested since?): rerun roman-widestamps"
            )
        return f"{base}-x{scale}"

    def set_model(self, name: str, meta: dict[str, Any]) -> None:
        self.manifest["models"][name] = meta
        self._commit()

    def objects(self, columns: list[str] | None = None) -> pa.Table:
        """Committed catalogue rows, sorted by det_id."""
        cols = None if columns is None else sorted({"det_id", *columns})
        n = self.manifest["n_objects"]
        parts = sorted(
            p
            for p in (self.root / "objects").glob("part-*.parquet")
            if int(p.stem.removeprefix("part-")) < n
        )
        return pa.concat_tables(
            [pq.read_table(p, columns=cols) for p in parts], promote_options="permissive"
        ).sort_by("det_id")

    def band_objects(self, band: str, columns: list[str]) -> pa.Table:
        """Committed catalogue rows of one band, sorted by det_id (= stamp order)."""
        objs = self.objects(sorted({"band", *columns}))
        return objs.filter(pc.equal(objs["band"], band))

    def _shard_counts(self, band: str) -> Iterator[tuple[int, int]]:
        count = int(self.manifest["bands"][band])
        for shard in range(-(-count // SHARD_RECORDS)):
            yield shard, min(count - shard * SHARD_RECORDS, SHARD_RECORDS)

    def stamp_shards(self, band: str, scale: int = 1) -> Iterator[np.ndarray]:
        """Memory-mapped (m, size, size) float16 arrays, one per shard, in stamp order."""
        s = self.stamp_size
        kind = self._kind("stamps", band, scale)
        for shard, m in self._shard_counts(band):
            path = self._shard_path(kind, band, shard)
            yield np.memmap(path, dtype=np.float16, mode="r", shape=(m, s, s))

    def mask_shards(self, band: str, scale: int = 1) -> Iterator[np.ndarray]:
        """Memory-mapped (m, size*size/8) packed neighbour masks, aligned with ``stamp_shards``."""
        record = self._record_bytes("masks")
        kind = self._kind("masks", band, scale)
        for shard, m in self._shard_counts(band):
            path = self._shard_path(kind, band, shard)
            yield np.memmap(path, dtype=np.uint8, mode="r", shape=(m, record))

    def read_masks(
        self, band: str, shard: np.ndarray, index: np.ndarray, scale: int = 1
    ) -> np.ndarray:
        maps = dict(enumerate(self.mask_shards(band, scale)))
        packed = np.stack([maps[int(s)][int(j)] for s, j in zip(shard, index, strict=True)])
        return self.unpack_masks(packed)

    def unpack_masks(self, packed: np.ndarray) -> np.ndarray:
        s = self.stamp_size
        return np.unpackbits(packed, axis=1, count=s * s).astype(bool).reshape(-1, s, s)

    def read_stamps(
        self, band: str, shard: np.ndarray, index: np.ndarray, scale: int = 1
    ) -> np.ndarray:
        out = np.empty((len(shard), self.stamp_size, self.stamp_size), dtype=np.float16)
        maps = dict(enumerate(self.stamp_shards(band, scale)))
        for i, (s, j) in enumerate(zip(shard, index, strict=True)):
            out[i] = maps[int(s)][int(j)]
        return out
