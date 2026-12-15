"""Exposures on demand: downloaded just before they are processed and deleted after.

The time-domain stages read every exposure of a band, which does not fit on a laptop for real
Roman data (one bulge detector season is ~1 TB). ``map_streamed`` runs a per-exposure function
over a process pool with each exposure fetched from the bucket into ``raw_dir`` AHEAD exposures
in advance (DOWNLOAD_THREADS at a time), and deleted once its result is in. At most AHEAD +
the pool's backlog of exposures are on disk at once. Every file a streamed run downloads is
listed in ``raw_dir/.streamed``. Only those are ever deleted, so files put there by hand or by
``roman-ingest --keep-raw`` are used in place and kept, and a file left behind by an
interrupted run is still deleted by the next one.

Campus Wi-Fi drops briefly: a failed download is retried RETRIES times with doubling waits
(about 2 minutes in all) before the run stops. Longer outages stop the run, and the stage
resumes from its own record of finished exposures (``roman-refdiff --resume``).

Downloading overlaps processing: at the ~57 MB/s measured from the OpenUniverse bucket, one
time-domain exposure (~40 MB) arrives in under a second, faster than refdiff processes it, so
a streamed pass should take about as long as a local one. Each streamed pass downloads every
exposure once; ``roman-refdiff --template`` needs one pass in all.

    roman-fetch --store store --raw-dir data/raw --verify manifests/raw-wide.sha256

re-downloads a store's raw exposures and truth tables and checks them against the recorded
checksums (sha256sum format), and

    roman-fetch --store store-tds --speed-test

times SPEED_TEST_FILES downloads (to memory, nothing is written) and estimates one full pass
over the store's exposures, to check a network before a streamed run.
"""

from __future__ import annotations

import argparse
import hashlib
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import s3fs

from roman_engine.s3 import anon_fs, fetch, parse_image_key
from roman_engine.store import Store

AHEAD = 16
DOWNLOAD_THREADS = 8
RETRIES = 6
FIRST_WAIT_S = 2.0
LEDGER = ".streamed"
SPEED_TEST_FILES = 16
_LEDGER_LOCK = threading.Lock()


def streamed_names(raw_dir: Path) -> set[str]:
    """Names of the files in ``raw_dir`` that streamed runs downloaded (and may delete)."""
    ledger = raw_dir / LEDGER
    return set(ledger.read_text().split()) if ledger.exists() else set()


def is_local(raw_dir: Path, key: str) -> bool:
    """On disk and not put there by a streamed run: used in place, never deleted."""
    name = Path(key).name
    return (raw_dir / name).exists() and name not in streamed_names(raw_dir)


def fetch_retrying(fs: s3fs.S3FileSystem, key: str, raw_dir: Path, record: bool = True) -> Path:
    """s3.fetch, retried on network errors with doubling waits (a missing key is not). With
    ``record``, a file this downloads is listed in the ledger before it lands, so streamed
    runs may delete it."""
    dest = raw_dir / Path(key).name
    if dest.exists():
        return dest
    raw_dir.mkdir(parents=True, exist_ok=True)
    if record:
        with _LEDGER_LOCK, (raw_dir / LEDGER).open("a") as ledger:
            print(dest.name, file=ledger)
    wait = FIRST_WAIT_S
    for _ in range(RETRIES):
        try:
            return fetch(fs, key, raw_dir)
        except FileNotFoundError:
            raise
        except OSError as exc:
            print(f"  download of {dest.name} failed ({exc}); retrying in {wait:.0f} s")
            time.sleep(wait)
            wait *= 2.0
    return fetch(fs, key, raw_dir)


def map_streamed(
    pool: Executor,
    fn: Callable[..., Any],
    keys: list[str],
    extra: list[tuple[Any, ...]],
    raw_dir: Path,
    backlog: int,
    keep: frozenset[int] = frozenset(),
) -> Iterator[tuple[int, Any]]:
    """(i, fn(path_i, *extra[i])) for every key, in order, with at most ``backlog`` calls
    queued on the pool. Keys not in ``raw_dir`` are downloaded first. After fn returns, a
    file that a streamed run downloaded is deleted unless i is in ``keep`` (needed by a later
    pass, which deletes it)."""
    fs = anon_fs()
    local = [is_local(raw_dir, k) for k in keys]
    with ThreadPoolExecutor(DOWNLOAD_THREADS) as downloader:
        downloads: dict[int, Future[Path]] = {}
        running: deque[tuple[int, Path, Future[Any]]] = deque()
        queued = 0

        def finish() -> tuple[int, Any]:
            i, path, fut = running.popleft()
            result = fut.result()
            if not local[i] and i not in keep:
                path.unlink()
            return i, result

        for i in range(len(keys)):
            while queued < min(len(keys), i + AHEAD):
                downloads[queued] = downloader.submit(fetch_retrying, fs, keys[queued], raw_dir)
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


def speed_test(fs: s3fs.S3FileSystem, keys: list[str]) -> None:
    """Download SPEED_TEST_FILES of ``keys`` (spread through the list) to memory and estimate
    one pass over all of them."""
    sample = keys[:: max(len(keys) // SPEED_TEST_FILES, 1)][:SPEED_TEST_FILES]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(DOWNLOAD_THREADS) as pool:
        sizes = list(pool.map(lambda k: len(fs.cat_file(k)), sample))
    rate = sum(sizes) / (time.perf_counter() - t0)
    total = sum(sizes) / len(sizes) * len(keys)
    print(
        f"{sum(sizes) / 1e6:.0f} MB in {sum(sizes) / rate:.1f} s: {rate / 1e6:.0f} MB/s. "
        f"One pass over {len(keys)} exposures (~{total / 1e9:.0f} GB): "
        f"~{total / rate / 60:.0f} min of downloading"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--raw-dir", type=Path, help="where to download (not with --speed-test)")
    p.add_argument("--verify", type=Path, help="sha256sum listing to check every file against")
    p.add_argument("--band", help="only this band's exposures")
    p.add_argument("--speed-test", action="store_true", help="time downloads, write nothing")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    store = Store.open(args.store)
    images = [parse_image_key(k) for k in store.manifest["exposures"]]
    if args.band:
        images = [im for im in images if im.band == args.band]
    fs = anon_fs()
    if args.speed_test:
        speed_test(fs, [im.key for im in images])
        return
    keys = [k for im in images for k in ((im.key,) if im.is_mast else (im.key, im.truth_key))]
    with ThreadPoolExecutor(DOWNLOAD_THREADS) as pool:
        paths = list(pool.map(lambda k: fetch_retrying(fs, k, args.raw_dir, False), keys))
    print(f"{len(paths)} files in {args.raw_dir}")
    if args.verify:
        expected = read_checksums(args.verify)
        with ThreadPoolExecutor(4) as pool:
            got = dict(zip(paths, pool.map(sha256, paths), strict=True))
        bad = [p.name for p, d in got.items() if expected.get(p.name) != d]
        print(f"{len(got) - len(bad)} match the checksums, {len(bad)} do not: {bad[:10]}")


if __name__ == "__main__":
    main()
