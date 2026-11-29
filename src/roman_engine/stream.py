"""Exposures on demand: downloaded just before they are processed and deleted after.

The time-domain stages read every exposure of a band, which does not fit on a laptop for real
Roman data (one bulge detector season is ~1 TB). ``map_streamed`` runs a per-exposure function
over a process pool with each exposure fetched from the bucket into ``raw_dir`` AHEAD exposures
in advance (DOWNLOAD_THREADS at a time), and deleted once its result is in. At most AHEAD +
the pool's backlog of exposures are on disk at once. Exposures already in ``raw_dir`` are used
in place and never deleted, so a fully local run behaves exactly as before.

Downloading overlaps processing: at the ~57 MB/s measured from the OpenUniverse bucket, one
time-domain exposure (~40 MB) arrives in under a second, faster than refdiff processes it, so
a streamed pass should take about as long as a local one. Each streamed pass downloads every
exposure once; ``roman-refdiff --template`` needs one pass in all.

    roman-fetch --store store --raw-dir data/raw --verify manifests/raw-wide.sha256

re-downloads a store's raw exposures and truth tables and checks them against the recorded
checksums (sha256sum format).
"""

from __future__ import annotations

import argparse
import hashlib
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from roman_engine.s3 import anon_fs, fetch, parse_image_key
from roman_engine.store import Store

AHEAD = 16
DOWNLOAD_THREADS = 8


def map_streamed(
    pool: Executor,
    fn: Callable[..., Any],
    keys: list[str],
    extra: list[tuple[Any, ...]],
    raw_dir: Path,
    backlog: int,
    keep: frozenset[int] = frozenset(),
    delete: frozenset[int] = frozenset(),
) -> Iterator[tuple[int, Any]]:
    """(i, fn(path_i, *extra[i])) for every key, in order, with at most ``backlog`` calls
    queued on the pool. Keys not in ``raw_dir`` are downloaded first. After fn returns, the
    file is deleted if this call downloaded it and i is not in ``keep``, or if i is in
    ``delete`` (a file kept by an earlier pass)."""
    fs = anon_fs()
    local = [(raw_dir / Path(k).name).exists() for k in keys]
    with ThreadPoolExecutor(DOWNLOAD_THREADS) as downloader:
        downloads: dict[int, Future[Path]] = {}
        running: deque[tuple[int, Path, Future[Any]]] = deque()
        queued = 0

        def finish() -> tuple[int, Any]:
            i, path, fut = running.popleft()
            result = fut.result()
            if (not local[i] and i not in keep) or i in delete:
                path.unlink()
            return i, result

        for i in range(len(keys)):
            while queued < min(len(keys), i + AHEAD):
                downloads[queued] = downloader.submit(fetch, fs, keys[queued], raw_dir)
                queued += 1
            path = downloads.pop(i).result()
            running.append((i, path, pool.submit(fn, path, *extra[i])))
            if len(running) > backlog:
                yield finish()
        while running:
            yield finish()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def read_checksums(path: Path) -> dict[str, str]:
    """{file name: sha256} from a sha256sum listing."""
    out = {}
    for line in path.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        out[name.lstrip("*")] = digest
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--raw-dir", type=Path, required=True)
    p.add_argument("--verify", type=Path, help="sha256sum listing to check every file against")
    p.add_argument("--band", help="only this band's exposures")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    store = Store.open(args.store)
    images = [parse_image_key(k) for k in store.manifest["exposures"]]
    if args.band:
        images = [im for im in images if im.band == args.band]
    keys = [k for im in images for k in (im.key, im.truth_key)]
    fs = anon_fs()
    with ThreadPoolExecutor(DOWNLOAD_THREADS) as pool:
        paths = list(pool.map(lambda k: fetch(fs, k, args.raw_dir), keys))
    print(f"{len(paths)} files in {args.raw_dir}")
    if args.verify:
        expected = read_checksums(args.verify)
        with ThreadPoolExecutor(4) as pool:
            got = dict(zip(paths, pool.map(sha256, paths), strict=True))
        bad = [p.name for p, d in got.items() if expected.get(p.name) != d]
        print(f"{len(got) - len(bad)} match the checksums, {len(bad)} do not: {bad[:10]}")


if __name__ == "__main__":
    main()
