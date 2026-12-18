# Roman discovery engine: technical reference

Command-by-command reference, store layout and every scored result. For an overview see the
[README](../README.md); for what comes next, [PLAN.md](../PLAN.md).

## Overview

A zero-cost pipeline that turns Nancy Grace Roman Space Telescope survey images into a
searchable catalogue of cutouts. It supports three kinds of question:

- **find_similar**: objects that look like this one (morphology, and colour across bands)
- **find_anomalies**: the oddest-looking objects, with artifacts filtered out
- **time-domain events**: things that appeared, vanished or changed between epochs

It runs on the OpenUniverse2024 simulated Roman imagery (AWS Open Data, anonymous reads), so
every result can be scored against simulation truth, and on real Roman images from MAST (see
Real data).

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 and all dependencies are pinned.
`torch` comes from PyTorch's CUDA 12.8 index.

```
uv sync
```

Commands below are installed in the project environment: prefix them with `uv run` (e.g.
`uv run roman-serve`), or activate `.venv` first.

## Pipeline

| Step | Command | Output |
|---|---|---|
| Ingest (per band) | `roman-ingest --band H158 --all-visits --keep-raw` (also J129, Y106, F184) | catalogue, 64×64 cutouts, neighbour masks, halo flags |
| Point-source flag | `roman-concentration` | `derived/concentration.parquet` |
| PCA baseline | `roman-embed` | `embeddings/pca64-H158-ba0.8/` |
| Wide views (optional) | `roman-widestamps --scale 2` | `stamps-x2/`, `masks-x2/` |
| CNN embedding | `roman-train --epochs 20` (`--scales 1 2` adds the wide view) | `embeddings/cnn256-H158/`, `models/cnn256-H158.pt` |
| Anomaly CNN (depth adversary) | `roman-train --epochs 20 --adv-weight 1 --p-depth-mismatch 0.5 --name cnn256-H158-inv` | `embeddings/cnn256-H158-inv/` |
| Remove S/N directions | `roman-debias --model cnn256-H158 --iterations 3` | `embeddings/cnn256-H158-nosnr3/` |
| Multi-band colours | `roman-colours` | `derived/colours.parquet` |
| Morphology + colour | `roman-combine --model cnn256-H158-nosnr3 --alpha 1` | `embeddings/cnn256-H158-nosnr3-col1/` |
| Exact k-NN + anomaly scores | `roman-index --model <model>` | `neighbors/<model>/` |
| Light curves + variables | `roman-lightcurves --band H158` | `timedomain/lc-H158.parquet`, `variables-H158.parquet` |
| Time-domain pairs (older) | `roman-timedomain` | `timedomain/pairs.parquet`, `candidates.parquet` |
| Events from pairs | `roman-events` | `timedomain/events.parquet`, `lightcurves.parquet` |
| Image differencing, stage 1 (candidates) | `roman-diffphot --band H158` | `timedomain/diff-H158.parquet`, `diff-events-H158.parquet` |
| Image differencing, stage 2 (re-measure) | `roman-scenediff --band H158` | `timedomain/scene-H158.parquet`, `scene-events-H158.parquet` |
| Reference differencing, stage 1 for the time-domain survey | `roman-refdiff --band H158` | `timedomain/refdiff-det-H158.parquet`, `refdiff-cands-H158.parquet` |
| Real-data store (MAST: one program, detector, filter) | `roman-mast --program 1054 --detector 1 --band F146 --field 0` | `store-mast-…/manifest.json`, `headers/`, `exposures.parquet` |
| Register real images (WCS + flux scale + quality) | `roman-align --store store-mast-… --band F146` | `headers-aligned/`, `align.parquet`, `timedomain/scales-F146.parquet` |
| Variable stars from forced photometry | `roman-forcedvar --make-positions`, `roman-refdiff --forced …`, `roman-forcedvar` | `timedomain/refdiff-forced-F146.parquet`, `forced-variables-F146.parquet` |
| Microlensing fits + classes (light-curve sets) | `roman-microlensing --rmdc <dir>` | `store-rmdc/microlensing-features.parquet`, `-vectors`, `-neighbours` |
| Web viewer data | `roman-web` | `web/` |
| Visual triage | `roman-triage --model cnn256-H158-nosnr3-col1 similar <det_id>` | contact sheet PNG |
| | `roman-triage --model cnn256-H158-nosnr3 similar <det_id> --min-snr 50` | bright look-alikes of a faint object |
| | `roman-triage --model cnn256-H158-inv-col1 anomalies --min-snr 20 --galaxies-only` | |
| | `roman-triage events --top-k 20` | every epoch of each event |

`bash scripts/build_all.sh` runs every step after ingest, logging each stage to `out/run/`.

Recommended models:
- similarity: `cnn256-H158-nosnr3-col1` (debiased CNN morphology + colours)
- anomalies: `cnn256-H158-inv-col1` (adversary-trained CNN + colours)
- bright look-alikes of a faint object (`similar --min-snr X`): `cnn256-H158-nosnr3`. A faint
  object's colours are shrunk toward the mean, which pulls look-alikes toward average colours.

Embedding neighbours match the query's depth almost exactly, so the stored lists never pair a
faint object with bright ones. `similar --min-snr X` instead runs an exact search at query time
over objects with S/N >= X: "what does this faint thing look like when seen clearly?"

### Real data

Real Roman L2 images are public in MAST's S3 bucket (`stpubdata/roman/public/<program>/L2/`,
anonymous), one ~207 MB `_cal.asdf` per detector per exposure. Programs are terabytes, so
`roman-mast` downloads no images: it lists one program's images for one detector and filter,
reads each image's ~50 KB `_wcs.asdf` sibling for its header and metadata, and writes a store
that `roman-refdiff` streams from (each image downloaded just before use and deleted after):

```
roman-mast --program 1054 --detector 1 --band F146            # lists the program's fields
roman-mast --program 1054 --detector 1 --band F146 --field 0
roman-align --store store-mast-1054-wfi01-F146 --band F146
roman-refdiff --store store-mast-1054-wfi01-F146 --band F146 --raw-dir data/raw-mast     --work-dir data/work-mast --template 35
```

`roman-align` is needed because pipeline WCSs need not agree to a fraction of a pixel (program
1054 was observed unguided). It registers every image to the others with their own stars
(one streamed pass; residuals 4-12 mas on good images), measures flux scales, and marks
trailed or smeared images as not usable; refdiff then uses the aligned headers and usable
images only. On 1054 field 0 (WFI01, F146) the 10 day-1 images are trailed and left out;
refdiff on the 35 day-15 images predicts 99.6% of good pixels.

Variable stars, then (the reference is reused; one more streamed pass):

```
roman-refdiff ... --template 35 --resume --min-images 4      # candidates seen in >= 4 images
roman-forcedvar --store store-mast-1054-wfi01-F146 --band F146 --make-positions
roman-scenediff --store store-mast-1054-wfi01-F146 --band F146 --raw-dir data/raw-mast     --candidates forced-positions-F146 --chunk 5000
roman-forcedvar --store store-mast-1054-wfi01-F146 --band F146 --source scene     --plots out/forcedvar-1054-wfi01-scene
```

`roman-scenediff` measures each position against a leave-one-out reference: every pixel is
predicted from the other images' samples by a local quadratic, with no binning or
interpolation (`roman-refdiff --forced ...` and `--source refdiff` give the binned-reference
version, 3.8% floor).

Every candidate and 2,000 control stars are measured in every image (fades too).
`roman-forcedvar` removes a per-image offset and slope measured on the controls, models a
non-variable star's scatter as its reported error plus a fraction of its flux (from the
controls), and calls a position variable when its scatter is > 3x that floor and smooth in
time (von Neumann eta < 1; noise gives ~2). On 1054 field 0:

| reference | floor (beyond pixel noise) | variable stars | controls passing |
|---|---|---|---|
| refdiff (binned, `--forced`) | 3.8% of flux | 128 | 0 of 1,865 |
| scenediff (leave-one-out) | 1.0% of flux | 395 | 2 of 2,000 (both look like real variables) |

The scenediff set contains all of refdiff's; light curves are mutually uncorrelated (mean r
+0.005; controls +0.018). Positions varying by more than their reference flux are listed
apart: the strongest such were single-pixel outliers. Detected amplitudes start at ~15%:
the limit is refdiff's candidate list, not the photometry.

Every star, then (38,123 positions; `--keep-raw` downloads each image once for all chunks):

```
roman-forcedvar --store store-mast-1054-wfi01-F146 --band F146 --make-positions --all-stars --tag=-all
roman-scenediff --store store-mast-1054-wfi01-F146 --band F146 --raw-dir data/raw-mast \
    --candidates forced-positions-F146-all --tag=-all --chunk 6000 --keep-raw
roman-forcedvar --store store-mast-1054-wfi01-F146 --band F146 --source scene --tag=-all \
    --plots out/forcedvar-1054-wfi01-all
```

(`--tag=-all` with `=`: argparse reads a bare `-all` as an option.) 19 minutes. 444 variable
stars: the candidates' 397 plus 54 of 34,066 other stars (0.16%) with amplitudes down to ~7%
(median 12%), which refdiff's detection threshold missed. These are smooth in time, mutually
uncorrelated (mean r +0.007) and not clustered on the detector (nearest neighbour 27" vs 28"
for random stars). 7 of 2,000 control stars pass too, with the same small smooth variations:
most likely real variables among the random controls. `roman-forcedvar` also leaves out
exposures whose control stars scatter > 3x the usual: here the first day-15 exposure (6x;
mildly smeared), after which the controls' eta median is 2.05, as for pure noise.

Degraded images (day 1, 14 days earlier) through PSF matching:

```
roman-psfmatch --store store-mast-1054-wfi01-F146 --band F146 --work-dir data/work-mast \
    --positions forced-positions-F146-all --tag=-all
roman-forcedvar ... --source scene --tag=-all --with-psfmatch --plots out/forcedvar-1054-wfi01-all
```

`roman-psfmatch` fits a 9x9 kernel per 512 px tile between the high-passed image and the
high-passed reference and measures every position with the kernel-convolved matched filter.
It works (71 s for 4 images), but on 1054 the day-1 images cannot carry a 14-day baseline:
the first exposures (streaked, ramp fitting broken into blocks) are beyond any kernel, and
the second exposures match to ~5x the noise (a usable image: ~2x), because a scene moving
during the ramp changes each pixel's fitted slope differently, not a convolution. A star's
day-1 flux scatters by ~14% (mean of four ~7%) against ~1% on day 15. `--with-psfmatch`
finds 9 "slow" positions (|step| > 5) where the controls' rate predicts ~34 false ones; their
day-1 points jump by 200-300 DN/s within 1.4 h. No credible change between the days.

Guided programs: 1018 (LMC crowded field, 864 F146 images per detector in two blocks 12.3
days apart) and 1055 (M13, two fields of ~730 images in 0.7 d each). `roman-mast --every N`
thins a dense cadence; `roman-align` on every 20th image of 1018 finds all usable, pipeline
WCS within 2 mas.

1018 field 0, WFI01 F146, every 4th image (216 images over 13 days), every star:

```
bash scripts/run_1018.sh            # align, refdiff, positions, scenediff, forcedvar (~10 h)
bash scripts/run_1018.sh scenediff  # resume from a stage
uv run python scripts/fold_1018.py  # folded light curves of the strongest variables
```

`roman-refdiff --detector tiles --device cuda` runs sep on overlapping tiles and the
difference on the GPU: 6-9 s per image per worker on a crowded field instead of 75-118 s,
with 99.4% of detections identical.

With forcedvar's `binned` statistic (half-hour bin means against the point-to-point noise,
required in both blocks), which unlike the excess gains from cadence: 370 variables at every
4th image and 521 at full cadence (864 images, `roman-season`), mostly eclipsing binaries
and 3-5 h pulsators down to ~2% amplitude (scripts/plot_binned_1018.py). Without it:
297 variables within the two blocks with scenediff's measurements, 281 with refdiff's forced
photometry (8 min instead of scenediff's 8 h; 268 in common with scenediff's earlier list),
0 of ~2000 controls passing either. `roman-forcedvar` scales the reported errors to the
controls' scatter (refdiff's are 1.3x too large on 1018, scenediff's 1.24x too small for
faint stars; before this calibration scenediff gave 350 with 1 control). The brightest are RR
Lyrae of the LMC (periods 9.6-14.6 h, a common brightness): folded on one period, both
blocks lie on one sawtooth.

Season mode reads each image once. `roman-season freeze` keeps a template run's star
catalogue, registration limit and positions; `roman-season run` registers each new image to
that catalogue and differences, searches and measures it in one pass (streamed, resumable,
`--shard K/N` for Kaggle); `roman-season merge` writes the usual tables (align, aligned
headers, scales, refdiff-det/cands/forced with tag `-season`) for `roman-forcedvar --source
refdiff --tag=-season`. On an image shared with the every-4 chain it reproduces the WCS
within 0.1 mas, the flux scale to 1e-4 and the forced fluxes to 0.007 sigma.

For a survey in progress, `roman-season status` compares what MAST lists now for the store's
program, detector and band with the store, the processed and the merged images, and
`roman-season update` adds the new images to the store (the selection recorded in its
manifest), processes them and merges them. Merging appends: new images are written as parts
of 200 (`timedomain/refdiff-forced-<band><tag>/part-NNNN.parquet`, ~10 s each), so a season of
10^9 measurements is never held at once; detections and candidates are rebuilt from all
parts. Merging 1018's 864 images as 800 then 64 gives the one-piece merge's tables exactly
(85.8M forced measurements, 2.66M detections, 40,440 candidates). A large backlog is better
processed on Kaggle (`scripts/kaggle_run.py --mode season`) before `update` merges it.
`roman-forcedvar` never holds a season at once either: it reads the control stars first, then
ranges of positions (parts are sorted by position), and light curves again only where it
needs them; on 1018's 86M measurements it takes 105 s.

Between the blocks, `roman-blockref` compares one reference per block, PSF-matched, and
`roman-forcedvar --block-ref` uses it. Saturated stars' diffraction spikes turn with the roll;
`--spike-model` stacks each block's saturated stars into an empirical spikes-and-halo
template (one roll per block) and fits and subtracts it at all 2,435 cores (found in each
block's reference), so only positions within 6 core radii (instead of 12) are left out: 75,778
stars with a block step instead of 55,754. The step is then corrected per tile for the blocks' relative flux scale (+0.7%, which
had made bright stars look brighter), gets a 0.7% x flux error floor, and its errors are
widened where the stars around a position scatter more (residual spikes, the brightest star's
halo, poorly matched tiles). 54 stars change by more than 5 sigma between the blocks (0.07%)
against 0 of 1,540 controls (a rate below ~0.2%, so candidates, not yet confirmed); the 0.78% "at the controls' rate" before was noise in both.
5-sigma detectable change over 13 days: 3.5% (ref 300-3000) to 8.9% (ref 10-30).

Independent check: of OGLE-IV's 57 LMC RR Lyrae on the 1018 field, forcedvar flags all 54
measured in both blocks (two after Roman resolves OGLE's blend: the variable is a neighbour
0.2-0.5" away). The two seen in one block only are not flagged (by design: persistence) and
one sits on masked pixels. Folded on OGLE's 2012 ephemeris, our light curves peak at phase
+0.05 +- 0.06 for most; six peak 0.3-0.5 cycles off, more than OGLE's period errors allow
(period changes?). `scripts/ogle_rrl_1018.py` (catalogue in data/ogle from OGLE's site).

1055 (M13 core, WFI14, 740 images over 17 h at one pointing; `scripts/run_1055.sh`): a stare
fills a quarter of the half-pixel reference cells, so refdiff marks such a reference and
predicts each pixel from its own cell. 30 variables. Of Clement's 25 catalogued variables on
the field, 17 are saturated in F146 (all brighter than V ~ 15, including the RR Lyrae); of the
other 8, the two SX Phe stars and two eclipsing binaries are flagged with the catalogue period
(`scripts/clement_m13.py`).

### Colours

Bands are separate exposures with their own pointing, roll and pixel grid, so cutouts are not
stacked as channels. `roman-colours` measures every H158 position group in a fixed aperture in
every covering exposure of every band (median per band). `roman-combine` turns those into
asinh-magnitude colours relative to H158, shrinks each toward the population mean by its own
error (so noisy or missing colours say little), standardises them and appends them to the
morphology vector. The weight `--alpha 1` was chosen on the training region; larger values buy
a little more redshift coherence for noticeably worse shape matching.

### Anomaly scores

`roman-index` writes three scores per object, all computed against *other* objects (repeat
detections of the same position are skipped):

- `anomaly_knn`: mean distance to the 10 nearest neighbours. Dominated by faint, noisy stamps.
- `anomaly_rel`: that distance divided by the neighbours' own (a local-density ratio, as in LOF).
  The bright, large end of the population is sparse everywhere, so ordinary big bright galaxies
  rank high: 72% of the top 100 galaxies (S/N ≥ 20) are in the brightest 10%.
- `anomaly_peer` (default): how unusual `anomaly_rel` is *for an object of that S/N and size*,
  as a robust z-score of its log within 10 × 10 equal-count S/N × size bins (`peers.py`). The
  top 100 sit at the median S/N and size, and it catches more injected defects (below).

| `cnn256-H158-inv`, injected into held-out S/N ≥ 20 galaxies | cosmic rays in top 1% | trails | arcs |
|---|---|---|---|
| `anomaly_rel` | 55% | 95% | 33% |
| `anomaly_peer` | **63%** | 95% | **42%** |

Top-100 held-out anomalies (S/N ≥ 20, outside halos) that are stars: 30% → 16% (`-inv-col1`),
38% → 30% (`-nosnr3-col1`). Anomaly lists show each sky position once, at its highest-scoring
detection (`--keep-repeats` lists every detection). `roman-index --model M --peers-only` adds
`anomaly_peer` to an existing index.

### Web viewer

```
uv run roman-web      # once, after the pipeline: writes store/web/
uv run roman-serve    # then open http://localhost:8000/viewer/
```

`viewer/index.html` is plain HTML/JS with no dependencies and no backend. Every cutout,
neighbour list and catalogue value is one HTTP range request into a fixed-record file, so any
static host that honours `Range` (S3, GitHub Pages, nginx) serves the repository as is.
`roman-serve` exists because Python's `http.server` ignores `Range`.

Tabs: **Similar objects** (stored k-NN lists, repeat detections hidden), **Anomalies** (top 200
per model) and **Events** (light-curve variables by default, or the older pair-based events). The
URL hash records the current tab or query (`#similar/<model>/<det_id>`, `#anomalies`, `#events`).

## Store layout

```
store/
  manifest.json                      commit point: counts, exposures, extraction config, models
  objects/part-<first det_id>.parquet  one row per detection (photometry, shape, flags)
  stamps/<band>/shard-<n>.f16        65,536 fixed records per shard, 64×64 float16 in noise units
  masks/<band>/shard-<n>.bits        same order, bit-packed "pixel belongs to another source"
  stamps-x2/, masks-x2/              optional 2×-wider binned views, same record order
  embeddings/<model>/part-*.parquet  det_id + float16 vector
  neighbors/<model>/shard-<n>.bin    k × (int32 det_id, float16 cosine distance) per object
  neighbors/<model>/scores.parquet   anomaly_knn, anomaly_rel (vs other objects), anomaly_peer
                                     (vs objects of similar S/N and size), position group
  derived/                           concentration, colours
  timedomain/*.parquet               light curves, variables, pairs, events
  web/                               flat columns and JSON lists for the viewer
```

Each sky position is seen in ~23 exposures per band (median). Detections within 0.15" of each
other form a position group (friends-of-friends, exact float64 matching in `sky.py`). Anomaly
scores skip the object's own group, so revisits don't make an object look ordinary. The stored
neighbour lists keep repeats, and `find_similar` drops them at query time.

There is one writer at a time (ingest appends). Readers only see what the manifest has
committed, so reading during an ingest is safe.

### Disk use, raw images and streaming

Raw images are public and can be fetched again, so they need not stay on disk.
`manifests/raw-wide.sha256` and `manifests/raw-tds.sha256` hold the SHA-256 of every raw
image and truth table used for the results here, and

```
roman-fetch --store store --raw-dir data/raw --verify manifests/raw-wide.sha256
```

downloads a store's raw files again and checks them. Stages that read raw images (colours,
diffphot, lightcurves, scenediff) need them on disk.

`roman-refdiff` instead downloads any exposure missing from `--raw-dir` just before it is
processed and deletes it after (`stream.py`, 16 ahead, 8 at a time), so it runs with the raw
images off disk. Its two passes would download each exposure twice. With `--template N`, the
reference is built from the N earliest exposures only, and each is downloaded once.

- **Ownership.** Streamed runs list what they download in `<raw-dir>/.streamed` and delete
  only those files, so images kept on purpose are never removed.
- **Retries.** A failed download is retried 6 times with doubling waits (~2 minutes).
- **Resuming.** Each exposure's detections are saved as they finish, so
  `roman-refdiff ... --resume` continues an interrupted run. Checked on 12 exposures: local,
  streamed and resumed (4 exposures redone) runs gave identical detection tables and left
  only the ledger behind.

Check a network before a streamed run:

```
roman-fetch --store store-tds --speed-test    # 16 exposures to memory, estimates a full pass
```

The bucket gave ~57 MB/s on one network and 24 MB/s on another. A full time-domain pass is
~74 GB, so 22 or 52 minutes of downloading, against ~40 minutes of refdiff processing per
pass. Below ~30 MB/s a streamed pass waits on the network.

Deleted to save space (Nov 2026): `data/raw` (wide-survey images, 35 GB) and
`store-tds/stamps` (time-domain cutouts, 42 GB; no time-domain stage reads them). An ingest
appending to `store-tds` would need its stamp shards rebuilt first.

## Evaluation (simulation truth; never used by the pipeline itself)

| Script | Measures |
|---|---|
| `scripts/eval_phase1.py --model M --holdout` | type agreement of neighbours, S/N leakage, intrinsic size/ellipticity/redshift coherence of other-object neighbours against S/N-matched random galaxies, field leakage, repeat-observation recall, anomaly composition (`--train-region` for tuning) |
| `scripts/eval_injection.py --model M --holdout` | how highly injected cosmic rays, trails and arcs rank as anomalies; S/N invariance (degrade bright galaxies, re-embed) |
| `scripts/eval_deeper.py --model M` | faint held-out galaxies searched against bright ones: shape/redshift coherence of the look-alikes |
| `scripts/eval_sn_census.py --events F` | recall of *every* simulated supernova (detected or not) by peak S/N and by offset from the nearest detection |
| `scripts/eval_timedomain.py` | precision and recall of pair candidates and events |
| `scripts/sweep_detection.py --visit V` | detection purity and completeness against sep threshold |

Learned models train only outside a held-out sky region (the lowest-Dec 30%). `--holdout`
scores queries only from that region.

### Current results (wide survey: H158 + J129, Y106, F184; 460,469 H158 detections; held-out queries)

| model | star/galaxy agreement | same object in 10-NN (all / S/N ≥ 50) | size spread vs random (S/N ≥ 30) | redshift spread vs random (all / S/N ≥ 30) | injected trails / cosmic rays / arcs in top 1% | 2× / 5×-degraded galaxy in own 10-NN | truncated in top-100 `anomaly_rel` |
|---|---|---|---|---|---|---|---|
| PCA (`pca64-H158-ba0.8`) | 89% | 22 / 55% | 0.50 | 0.99 / 0.93 | 16 / 2 / 12% | — / 1% | 22% |
| CNN (`cnn256-H158`) | 98% | 46 / 80% | 0.39 | 1.00 / 0.95 | 82 / 64 / 15% | 95 / 31% | 28% |
| CNN −S/N (`-nosnr3`) | 98% | 45 / 79% | 0.39 | 1.00 / 0.96 | 70 / 58 / 6% | — / 39% | 28% |
| CNN, depth adversary (`-inv`) | 98% | 43 / 77% | 0.40 | 0.99 / 0.93 | **95** / 55 / **33%** | 49 / 27% | 8% |
| CNN, mismatched-depth pairs (`-mm`) | 98% | 45 / 79% | 0.40 | 0.99 / 0.93 | 92 / 52 / 25% | 59 / 36% | 26% |
| CNN, stamp + 2×-wide view (`-x2`) | 98% | 75 / 91%* | 0.39 | 0.99 / 0.93 | 71 / 46 / 17% | 97 / 52%* | 10% |
| CNN −S/N + colour (`-nosnr3-col1`) | **99%** | 77 / —† | 0.41 | **0.29 / 0.17** | — | — | **3%** |
| CNN adversary + colour (`-inv-col1`) | **99%** | 77 / —† | 0.42 | 0.28 / 0.16 | — | — | 4% |

- Size and redshift spread: mean |Δ| to the 10 nearest *other* objects (repeat detections
  skipped), divided by the same for S/N-matched random galaxies; lower is better.
- \* The wide view also shows the object's surroundings, which are identical in every exposure
  of that position, so the x2 model partly recognises *places*.
- † Repeat detections of one position share one colour measurement, so colour models find
  repeats more easily; it says nothing about similarity between different objects.
- Injection and degradation tests re-embed modified H158 stamps and have no colour to re-measure,
  so they are not run on colour models.

Earlier versions of this table (before 2026-11-20) counted repeat detections as neighbours in
the size and redshift columns, which made every model look about 1.6× better than it is.

### Time-domain results (wide survey, H158; every simulated supernova as the denominator)

133 simulated supernovae reach peak S/N ≥ 5 in at least one H158 exposure.

| method | runtime | events | precision | recall (S/N ≥ 5) |
|---|---|---|---|---|
| light curves (`roman-lightcurves`, ≥ 2 epochs ≥ 5σ above baseline) | 3 min | 128 | **88%** | 61% |
| pairs (`roman-timedomain` + `roman-events`, ≥ 5 candidate pairs) | hours | 157 | 73% | 66% |
| differencing stage 1 (`roman-diffphot`, best threshold) | 40 min | 71 | 42% | 23% |
| differencing stage 2 (`roman-scenediff` on stage 1's 1,968 candidates) | 3 min | 54 | 83% | 32% |
| light curves + stage 2 events > 0.5" from any light-curve event | | 145 | 83% | **65%** |

The photometric methods measure at catalogued positions, so they find most supernovae that
have their own detection but few of those 0.15–2" from the nearest detection (on a host, never
deblended): light curves find 15% of those 33. Differencing searches the pixels around every
position instead. Stage 1 resamples each epoch onto a common grid, and Roman's undersampled PSF
leaves interpolation residuals, so most of its candidates are false. Stage 2 re-measures each
candidate without resampling: every epoch's pixels are predicted from the other epochs' pixel
samples at the same sky positions (a local quadratic through the dense dither pattern), and
events must be point-like in the difference, which rejects diffraction spikes that come and go
with the roll. Adding its events to the light curves doubles recall of offset supernovae
(15% → 30%) for a small loss of precision. Stage 1 is now the limit: it proposes only 39% of
the offset supernovae.

### Time-domain survey (RomanTDS, H158, 1,901 exposures)

The time-domain survey revisits a small field hundreds of times (5.4M detections, 112,729
positions, 15.4M light-curve points), which pair-based methods cannot handle. It is ingested
into a separate store:

```
roman-ingest --survey RomanTDS --band H158 --all-visits --keep-raw --store store-tds --raw-dir data/raw-tds
roman-lightcurves --store store-tds --band H158 --raw-dir data/raw-tds --incremental
```

`--incremental` groups detections exposure by exposure. All-pairs friends-of-friends needs about
10^9 pairs here and runs out of memory; on the wide store the two groupings agree for 99.2% of
detections and give the same supernova scores. Light curves take 20 minutes.

| | supernovae with peak S/N ≥ 5 | events | precision | recall |
|---|---|---|---|---|
| light curves (≥ 2 epochs ≥ 5σ, `confirmed`) | 600 | 709 | 80% | **71%** |
| `n_high >= 3` | | 585 | 88% | 66% |
| `n_high >= 2`, `max_pull >= 8` | | 494 | 90% | 64% |
| `n_high >= 4`, `max_pull >= 8` | | 433 | **93%** | 58% |

With dense cadence, a stricter cut on `variables-H158.parquet` trades recall for purity.

Recall is 84% for supernovae with their own detection, 35% at 0.15–0.5" from the nearest
detection and 0% beyond: the same host-offset limit as in the wide survey.

#### Differencing on the time-domain survey

`roman-diffphot` does not scale to 1,901 exposures (its resampled patches alone would be about
100 GB), so stage 1 here is `roman-refdiff`. It builds one reference of the whole field on a
half-pixel (0.055") sky grid: every good pixel of every exposure, flux-calibrated, goes into the
cell under its centre, and each cell holds the inverse-variance mean. With ~170 dithered epochs
per position at random roll angles, that is a well-sampled image of the pixel-convolved scene,
built without interpolating any undersampled exposure. Each exposure is then differenced
against the reference interpolated at its own pixel centres, point-like positive residuals at
S/N ≥ 5 are kept, and residuals within 0.3" seen on at least two nights become candidates.
Stage 2 is the same `roman-scenediff`, which on this field predicts each pixel from at most 64
other epochs spread through time.

```
roman-refdiff --store store-tds --band H158 --raw-dir data/raw-tds          # ~85 min reference, ~80 min differences, 45 GB scratch
roman-scenediff --store store-tds --raw-dir data/raw-tds --candidates refdiff-cands-H158 --min-snr 8   # ~75 min
```

| | events | precision | recall | own detection (468) | 0.15–0.5" (84) | 0.5–2" (41) |
|---|---|---|---|---|---|---|
| refdiff candidates (≥ 2 nights) | 38,942 | 3% | 88% | 90% | 88% | 63% |
| refdiff candidates, peak S/N ≥ 8 (stage 2 input) | 12,168 | 7% | 86% | 89% | 82% | 61% |
| stage 2 `confirmed` | 419 | 78% | 49% | 55% | 17% | **41%** |
| light curves `confirmed` | 709 | 80% | 71% | 84% | 35% | 0% |
| light curves + stage 2 events > 0.5" from any light-curve event | 849 | 72% | **76%** | 86% | 40% | **41%** |
| same, stage 2 events with concentration ≥ 0.5 | 789 | 77% | 75% | 86% | 39% | 37% |

The reference finds almost every supernova, including most of those on their hosts, but needs
stage 2 to reject the residuals of bright galaxies and stars (PSF rotation that the roll-averaged
reference cannot follow). Stage 2 keeps 41% of the supernovae 0.5–2" from the nearest
detection, which light curves cannot see at all. It keeps few at 0.15–0.5": that close to a host
core, its noise is set by the host's epoch-to-epoch residuals.

## Planets: microlensing (2018 Roman data challenge)

Roman will find most of its planets by microlensing in the Galactic Bulge Time Domain Survey
(see PLAN.md). That survey has no public image simulation yet, so the light-curve stage is
built and scored on the 2018 Roman Microlensing Data Challenge (Zenodo
10.5281/zenodo.18041245): 293 simulated Roman light curves (W149 every 15 minutes, Z087 every
~12 hours, several seasons) with a full answer key.

```
curl -L -o rmdc.tar https://zenodo.org/api/records/18041245/files/microlensing-data-challenge-2018-dataset.tar/content
tar -xf rmdc.tar -C data/rmdc2018 && tar -xzf data/rmdc2018/microlensing-data-challenge-2018-dataset/lc.tar.gz -C data/rmdc2018/microlensing-data-challenge-2018-dataset
roman-microlensing --rmdc data/rmdc2018/microlensing-data-challenge-2018-dataset   # 1 min
roman-microlensing --rmdc ... --binary   # adds binary-lens fits of the 93 anomalous events: hours
```

Each event gets a single-lens (Paczyński) fit: (t0, u0, tE) are searched on a grid over
hour-binned data and refined by Nelder-Mead, and each band's source and blend fluxes are
solved exactly at every step (numpy only). The classifier then reads its residuals:

- **detected**: the fit beats a flat line by Δχ² > 300;
- **variable**: the best fit is pinned at the u0 bound (no lens-shaped brightening);
- **anomalous**: some window of 1 hour to 4 days deviates from the fit by Δχ² > 100;
- **planet**: an anomaly that is local (≥ 60% of the event's misfit in that one window) and
  does not distort the whole event; otherwise **binary**;
- **free-floating planet**: a single-lens event with 0.1 ≤ tE < 2 days.

With `--binary`, every anomalous event also gets a binary-lens fit (VBMicrolensing: s, q, u0,
α, ρ, tE, t0; fluxes again solved exactly). Starting points come from the anomaly's time: a
planetary caustic lies on the lens axis at |s − 1/s| from the host, which fixes s and the
trajectory angle up to reflections. Near-peak anomalies (central caustics) get a grid of s and
α instead, and every start is tried at five values of q. When the fit is good (χ² per binned
point < 2), it decides: **planet** if q < 0.01 (about 10 Jupiter masses around a solar-mass
host), else **binary**. Poor fits keep the single-lens rule above.

| assigned (rows), true (columns) | single lens (58) | free-floating planet (16) | bound planet (43) | stellar binary (83) | cataclysmic variable (93) |
|---|---|---|---|---|---|
| none / variable | 1 | 2 | 1 | 17 | **93** |
| single | **52** | 4 | 0 | 14 | 0 |
| free-floating planet | 5 | **10** | 1 | 0 | 0 |
| binary | 0 | 0 | 7 | **49** (40) | 0 |
| planet | 0 | 0 | **34** | 3 (12) | 0 |

(In brackets: without `--binary`.) Bound planets: **92% precision, 79% recall** with
`--binary` (2-fold cross-validation of the fit-quality and q cuts, 200 random splits: 88%
precision, 16–84% range 82–94%, 80% recall). Without it: 74% / 79% (cross-validated 67–72% /
78–80%). Of the 36 true planets with a good fit, 21 have q within a factor of 2 of the truth
and 20 have s within 25%. Most of the rest are close/wide (s ↔ 1/s) or central-caustic
degeneracies. Free-floating planets: 62% precision, 62% recall. Every
cataclysmic variable is rejected. Single-lens fits recover t0 within 0.1 tE for 98% of single
lenses and tE within 20% for 90%.

### Similar events

`roman-microlensing` also writes a vector per event (`microlensing-vectors.parquet`, float16)
and each event's 10 nearest events (`microlensing-neighbours.parquet`, exact L2), so "find
events like this one" works on light curves as on galaxies. The vector joins the light curve
on the event's own clock, τ = (t − t0)/tE over |τ| < 2 (64 bins of log magnification, 64 of
deviation from the single-lens fit, soft-thresholded at 2σ), to the classifier's features,
which describe an anomaly wherever it falls.

| true class | 5 nearest share it | chance |
|---|---|---|
| single lens | 87% | 20% |
| free-floating planet | 36% | 5% |
| bound planet | 67% | 14% |
| stellar binary | 54% | 28% |
| cataclysmic variable | 85% | 32% |

The binned curve alone gives 27% for planets: their anomalies fall at different τ, so bins do
not line up.

Where the classifier fails, and why:
- The binary-lens search often ends in a local minimum for strong caustic crossings: 23 of the
  52 true binaries it fits have χ² per point above 2, 13 of them at a planetary q (< 0.02). That is
  why only good fits are trusted. Those events keep the single-lens rule, which handles them
  well, because their misfit is spread over the event.
- 5 of the 9 missed planets have a good fit at a stellar q (0.03–0.2). These are probably the
  close/wide and planet/binary degeneracies of central caustics, where a different model
  fits as well. Two more are high-magnification events whose binary fit failed.
- The 3 binaries still called planets have good fits at q < 0.005 against a true q of
  0.15–0.55.
- Run time: 7.9 hours on 4 workers for the 93 fits (14–160 s per event when tested alone;
  long or caustic-crossing events take much longer).
- The 5 stellar lenses called free-floating planets are low-mass stars with short events;
  tE alone cannot give the mass (that needs the Einstein radius or parallax).
- The cuts are tuned on these same 293 events. The Roman survey design has changed since 2018
  (12-minute cadence, 6 fields), and real data will have systematics the simulation lacks.

## Known limits

- Colours use four wide-survey bands (Y106, J129, H158, F184); morphology uses H158 only.
- Positions come from H158 detections: an object detected only in another band has no colour
  vector or light curve.
- Light curves are measured at catalogued positions, so supernovae offset from their host and
  never detected separately need the differencing stages, which still miss most of those
  0.15–0.5" from a host core (see above).
- Thresholds (detection, bright-star halos, time-domain 5σ/6σ, elongation cut, point-source cut)
  are calibrated on the simulations and must be re-checked on real data.
- The simulation contains no moving objects and no cosmic rays, so neither is tested.
- sep's detections depend slightly on what the process ran before (~0.03% differ on a rerun),
  so anything that re-segments raw images matches rows by position, not by index.
- FAISS is used only for embedding search. Its float32 range and k-NN search on sky unit
  vectors are wrong at sub-arcsecond scale once the catalogue is large, so all positional
  matching goes through `sky.pairs_within`.
