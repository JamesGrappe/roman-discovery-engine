# Roman discovery engine

A zero-cost pipeline that turns Nancy Grace Roman Space Telescope survey images into a
searchable catalogue of cutouts. It supports three kinds of question:

- **find_similar**: objects that look like this one
- **find_anomalies**: the oddest-looking objects, with artifacts filtered out
- **time-domain events**: things that appeared, vanished or changed between epochs

It currently runs on the OpenUniverse2024 simulated Roman imagery (AWS Open Data, anonymous
reads), so every result can be scored against simulation truth. Real Roman data (ASDF, via
MAST) is a later phase.

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 and all dependencies are pinned.
`torch` comes from PyTorch's CUDA 12.8 index.

```
uv sync
```

## Pipeline

| Step | Command | Output |
|---|---|---|
| Ingest | `roman-ingest --all-visits --keep-raw` | catalogue, 64×64 cutouts, neighbour masks, halo flags |
| Point-source flag | `roman-concentration` | `derived/concentration.parquet` |
| PCA baseline | `roman-embed` | `embeddings/pca64-H158-ba0.8/` |
| Wide views (optional) | `roman-widestamps --scale 2` | `stamps-x2/`, `masks-x2/` (needs `--keep-raw`) |
| CNN embedding | `roman-train --epochs 20` (`--scales 1 2` adds the wide view) | `embeddings/cnn256-H158/`, `models/cnn256-H158.pt` |
| Anomaly CNN (depth adversary) | `roman-train --epochs 20 --adv-weight 1 --p-depth-mismatch 0.5 --name cnn256-H158-inv` | `embeddings/cnn256-H158-inv/` |
| Remove S/N directions | `roman-debias --model cnn256-H158 --iterations 3` | `embeddings/cnn256-H158-nosnr3/` |
| Exact k-NN + anomaly scores | `roman-index --model <model>` | `neighbors/<model>/` |
| Time-domain pairs | `roman-timedomain` | `timedomain/pairs.parquet`, `candidates.parquet` |
| Events + light curves | `roman-events` | `timedomain/events.parquet`, `lightcurves.parquet` |
| Visual triage | `roman-triage --model cnn256-H158-nosnr3 similar <det_id>` | contact sheet PNG |
| | `roman-triage --model cnn256-H158-nosnr3 similar <det_id> --min-snr 50` | bright look-alikes of a faint object |
| | `roman-triage --model cnn256-H158-inv anomalies --min-snr 20 --galaxies-only` | |
| | `roman-triage events --top-k 20` | every epoch of each event |

`bash scripts/build_all.sh` runs every step after ingest, logging each stage to `out/run/`.

Use the debiased CNN (`-nosnr3`) for similarity and the adversary-trained CNN (`-inv`) for
anomalies. Debiasing makes similarity less sensitive to depth but costs sensitivity to
artifact-like oddities; the adversary model ranks injected trails and arcs highest.

Embedding neighbours match the query's depth almost exactly, so the stored lists never pair a
faint object with bright ones. `similar --min-snr X` instead runs an exact search at query time
over objects with S/N >= X: "what does this faint thing look like when seen clearly?"

## Store layout

Everything is a static file. A browser can fetch any one cutout or neighbour list with a single
HTTP range request, so the eventual public UI needs no backend.

```
store/
  manifest.json                      commit point: counts, exposures, extraction config, models
  objects/part-<first det_id>.parquet  one row per detection (photometry, shape, flags)
  stamps/<band>/shard-<n>.f16        65,536 fixed records per shard, 64×64 float16 in noise units
  masks/<band>/shard-<n>.bits        same order, bit-packed "pixel belongs to another source"
  embeddings/<model>/part-*.parquet  det_id + float16 vector
  neighbors/<model>/shard-<n>.bin    k × (int32 det_id, float16 cosine distance) per object
  neighbors/<model>/scores.parquet   anomaly_knn, anomaly_rel (vs other objects), position group
  derived/concentration.parquet      concentration index, point_like
  timedomain/*.parquet               pairs, candidates, events, light curves
```

Each sky position is seen in ~23 exposures (median). Detections within 0.15" of each other
form a position group (friends-of-friends, exact float64 matching in `sky.py`). Anomaly scores
skip the object's own group, so revisits don't make an object look ordinary. The stored
neighbour lists keep repeats, and `find_similar` drops them at query time.

There is one writer at a time (ingest appends). Readers only see what the manifest has
committed, so reading during an ingest is safe.

## Evaluation (simulation truth; never used by the pipeline itself)

| Script | Measures |
|---|---|
| `scripts/eval_phase1.py --model M --holdout` | type agreement of neighbours, S/N leakage, intrinsic size/ellipticity/redshift coherence of other-object neighbours against S/N-matched random galaxies, field leakage, repeat-observation recall, anomaly composition |
| `scripts/eval_injection.py --model M --holdout` | how highly injected cosmic rays, trails and arcs rank as anomalies; S/N invariance (degrade bright galaxies, re-embed) |
| `scripts/eval_deeper.py --model M` | faint held-out galaxies searched against bright ones: shape/redshift coherence of the look-alikes |
| `scripts/eval_timedomain.py` | precision and recall of changes and events against the simulated supernovae |
| `scripts/sweep_detection.py --visit V` | detection purity and completeness against sep threshold |

Learned models train only outside a held-out sky region (the lowest-Dec 30%). `--holdout`
scores queries only from that region.

### Current results (full preview store: 247 H158 exposures, 460,469 detections; held-out queries)

| model | star/galaxy agreement | same object in 10-NN (all / S/N ≥ 50) | size spread vs random (S/N ≥ 30) | injected trails / cosmic rays / arcs in top 1% | 2× / 5×-degraded galaxy in own 10-NN | truncated in top-100 `anomaly_rel` | faint → bright look-alikes, size spread |
|---|---|---|---|---|---|---|---|
| PCA (`pca64-H158-ba0.8`) | 89% | 22 / 55% | 0.50 | 16 / 2 / 12% | — / 1% | 22% | 0.48 |
| CNN (`cnn256-H158`) | 98% | 46 / 80% | 0.39 | 82 / 64 / 15% | 95 / 31% | 28% | 0.36 |
| CNN −S/N (`-nosnr3`) | 98% | 45 / 79% | 0.39 | 70 / 58 / 6% | — / 39% | 28% | 0.37 |
| CNN, depth adversary (`-inv`) | 98% | 43 / 77% | 0.40 | **95** / 55 / **33%** | 49 / 27% | **8%** | 0.35 |
| CNN, mismatched-depth pairs (`-mm`) | 98% | 45 / 79% | 0.40 | 92 / 52 / 25% | 59 / 36% | 26% | 0.36 |
| CNN, stamp + 2×-wide view (`-x2`) | 98% | 75 / 91%* | 0.39 | 71 / 46 / 17% | 97 / 52%* | 10% | 0.39 |

- Size spread is the mean |Δ log disk radius| to the 10 nearest *other* objects (repeat
  detections skipped), divided by the same for S/N-matched random galaxies; lower is better.
  Ellipticity behaves the same way. Redshift spread is 0.93–0.96 for every model: one band
  carries almost no redshift information.
- \* The wide view also shows the object's surroundings, which are identical in every exposure
  of that position, so the x2 model partly recognises *places*. That inflates its repeat and
  degradation recall; it does not improve similarity between different objects.
- Recommended: `-nosnr3` for similarity, `-inv` for anomalies. `-x2` removes most truncated
  objects from the anomaly lists too, but misses more injected defects than `-inv`.

Earlier versions of this table (before 2026-11-20) counted repeat detections as neighbours in
the size and redshift columns, which made every model look about 1.6× better than it is.

Time-domain, at 6σ: 83% of candidate pairs are real changes, and 133 of 192 variable objects
are found. Confirmed events (≥ 5 candidate pairs): 157, of which 73% are real supernovae,
covering 116 distinct supernovae.

## Known limits

- Single band (H158) only. There is no colour information yet.
- Time-domain checks use forced aperture photometry, not image differencing, so faint changes
  on bright hosts are diluted.
- Thresholds (detection, bright-star halos, time-domain 6σ, elongation cut, point-source cut)
  are calibrated on the simulations and must be re-checked on real data.
- The simulation contains no moving objects and no cosmic rays, so neither is tested.
- FAISS is used only for embedding search. Its float32 range and k-NN search on sky unit
  vectors are wrong at sub-arcsecond scale once the catalogue is large, so all positional
  matching goes through `sky.pairs_within`.
