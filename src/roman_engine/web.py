"""Static web viewer support: export flat per-object columns and small JSON lists next to the
store, and serve the repository locally with HTTP range requests.

    roman-web --store store               writes store/web/
    roman-serve --port 8000               then open http://localhost:8000/viewer/

The viewer (``viewer/index.html``) needs no backend: every cutout, neighbour list and catalogue
value is one HTTP range request into a fixed-record file, so any static host that honours
``Range`` (S3, GitHub Pages, nginx) serves it as is. Python's ``http.server`` ignores ``Range``
(it would send a whole 512 MB shard per cutout), hence ``roman-serve``.

    store/web/
      index.json             counts, bands, record layouts, models, column files, anomaly lists
      cols/<name>.<dtype>    one little-endian value per det_id (det_id = row)
      models/<model>.det.i32 embedding row -> det_id (sorted), to locate neighbour records
      events.json            confirmed pair-based events with their light curves
      variables-<band>.json  confirmed light-curve variables (roman-lightcurves), by peak pull
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import re
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from roman_engine.embed import read_embeddings
from roman_engine.index import read_scores
from roman_engine.store import Store
from roman_engine.triage import find_anomalies

COLUMNS = {
    "ra": "<f8",
    "dec": "<f8",
    "snr_auto": "<f4",
    "stamp_shard": "<i4",
    "stamp_index": "<i4",
    "visit": "<i4",
}
TOP_ANOMALIES = 200
LIGHTCURVE_BAND = "H158"


def export(store: Store) -> Path:
    out = store.root / "web"
    (out / "cols").mkdir(parents=True, exist_ok=True)
    (out / "models").mkdir(parents=True, exist_ok=True)
    objs = store.objects([*COLUMNS, "band"])
    det_id = objs["det_id"].to_numpy()
    if not np.array_equal(det_id, np.arange(len(det_id))):
        raise ValueError("det_ids are not 0..n-1; the viewer indexes columns by det_id")

    columns: dict[str, dict[str, Any]] = {}
    for name, dtype in COLUMNS.items():
        path = out / "cols" / f"{name}.{dtype[1:]}"
        objs[name].to_numpy().astype(dtype).tofile(path)
        columns[name] = {"dtype": dtype[1:], "file": f"cols/{path.name}"}
    bands = sorted(store.manifest["bands"])
    band_code = pc.index_in(objs["band"].combine_chunks().cast("string"), value_set=pa.array(bands))
    band_code.to_numpy(zero_copy_only=False).astype("<u1").tofile(out / "cols" / "band.u1")
    columns["band"] = {"dtype": "u1", "file": "cols/band.u1", "values": bands}

    models: dict[str, Any] = {}
    for name, meta in store.manifest["models"].items():
        if "neighbors_k" not in meta:
            continue
        ids, _ = read_embeddings(store, name)
        ids.astype("<i4").tofile(out / "models" / f"{name}.det.i32")
        top_ids, top_scores = find_anomalies(
            store, name, TOP_ANOMALIES, "anomaly_peer", min_snr=20.0, galaxies_only=True
        )
        scores = read_scores(store, name)
        models[name] = {
            "band": meta["band"],
            "k": meta["neighbors_k"],
            "record_bytes": meta["neighbor_record_bytes"],
            "n": len(ids),
            "det_file": f"models/{name}.det.i32",
            "top_anomalies": [
                {"det_id": int(i), "score": round(float(s), 4)}
                for i, s in zip(top_ids, top_scores, strict=True)
            ],
            "n_scored": scores.num_rows,
        }

    index = {
        "n_objects": len(det_id),
        "stamp_size": store.stamp_size,
        "shard_records": store.manifest["shard_records"],
        "bands": bands,
        "columns": columns,
        "models": models,
        "events": export_events(store, out),
        "variables": export_variables(store, out, LIGHTCURVE_BAND),
    }
    (out / "index.json").write_text(json.dumps(index, indent=1))
    return out


def export_events(store: Store, out: Path) -> str | None:
    td = store.root / "timedomain"
    if not (td / "events.parquet").exists():
        return None
    events = pq.read_table(td / "events.parquet")
    events = events.filter(events["confirmed"])
    lc = pq.read_table(td / "lightcurves.parquet")
    lc_ev = lc["event_id"].to_numpy()
    rows = []
    for e in events.to_pylist():
        sel = lc_ev == e["event_id"]
        rows.append(
            {
                "event_id": e["event_id"],
                "ra": e["ra"],
                "dec": e["dec"],
                "kind": e["kind"],
                "n_candidates": e["n_candidates"],
                "amplitude_sigma": round(e["amplitude_sigma"], 2),
                "mjd": np.round(lc["mjd"].to_numpy()[sel], 4).tolist(),
                "flux": np.round(lc["flux"].to_numpy()[sel], 2).tolist(),
                "err": np.round(lc["err"].to_numpy()[sel], 2).tolist(),
            }
        )
    (out / "events.json").write_text(json.dumps(rows))
    return "events.json"


def export_variables(store: Store, out: Path, band: str) -> str | None:
    """Confirmed light-curve variables, strongest first, each with its full light curve."""
    td = store.root / "timedomain"
    if not (td / f"variables-{band}.parquet").exists():
        return None
    var = pq.read_table(td / f"variables-{band}.parquet")
    var = var.filter(var["confirmed"]).sort_by([("max_pull", "descending")])
    lc = pq.read_table(td / f"lc-{band}.parquet", columns=["group", "mjd", "flux", "err"])
    lc = lc.filter(pc.is_in(lc["group"], value_set=var["group"])).sort_by("mjd")
    lc_group = lc["group"].to_numpy()
    rows = []
    for v in var.to_pylist():
        sel = lc_group == v["group"]
        rows.append(
            {
                "group": v["group"],
                "ra": v["ra"],
                "dec": v["dec"],
                "n_epochs": v["n_epochs"],
                "n_high": v["n_high"],
                "max_pull": round(v["max_pull"], 2),
                "peak_mjd": round(v["peak_mjd"], 4),
                "baseline": round(v["baseline"], 2),
                "mjd": np.round(lc["mjd"].to_numpy()[sel], 4).tolist(),
                "flux": np.round(lc["flux"].to_numpy()[sel], 2).tolist(),
                "err": np.round(lc["err"].to_numpy()[sel], 2).tolist(),
            }
        )
    name = f"variables-{band}.json"
    (out / name).write_text(json.dumps(rows))
    return name


class RangeHandler(http.server.SimpleHTTPRequestHandler):
    """SimpleHTTPRequestHandler plus single-range ``Range: bytes=a-b`` support."""

    _remaining: int | None = None

    def send_head(self) -> BinaryIO | None:  # type: ignore[override]
        m = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        path = Path(self.translate_path(self.path))
        if m is None or not path.is_file():
            return super().send_head()
        size = path.stat().st_size
        start = int(m[1])
        end = min(int(m[2]) if m[2] else size - 1, size - 1)
        if start > end:
            self.send_error(416, "Requested Range Not Satisfiable")
            return None
        f = path.open("rb")
        f.seek(start)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(str(path)))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        self._remaining = end - start + 1
        return f  # closed by the base class after copyfile

    def copyfile(self, source: BinaryIO, outputfile: BinaryIO) -> None:  # type: ignore[override]
        remaining = self._remaining
        if remaining is None:
            super().copyfile(source, outputfile)
            return
        while remaining > 0:
            chunk = source.read(min(remaining, 1 << 16))
            if not chunk:
                break
            outputfile.write(chunk)
            remaining -= len(chunk)
        self._remaining = None


def export_main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=Path("store"))
    args = p.parse_args()
    out = export(Store.open(args.store))
    print(f"-> {out}")


def serve_main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--root", type=Path, default=Path())
    args = p.parse_args()
    os.chdir(args.root)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), RangeHandler)
    print(f"serving {args.root.resolve()} at http://localhost:{args.port}/viewer/")
    server.serve_forever()
