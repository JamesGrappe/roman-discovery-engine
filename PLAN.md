# Project plan

Living plan for the Roman discovery engine. docs/REFERENCE.md describes what exists and how well it
works. This file covers what comes next, in recommended order, and why.

Hard constraints (unchanged): $0 budget, anonymous public data only, one laptop (32 GB RAM,
8 GB GPU, ~130 GB free disk). Every method must be scored against simulation truth before it
is trusted, and must repoint at real Roman data (ASDF from MAST) by configuration.

## Where things stand (Dec 2026)

| track | status |
|---|---|
| find_similar (CNN morphology + colours) | done, scored; viewer |
| find_anomalies (peer-normalised, artifact-filtered) | done, scored with injections; viewer |
| supernovae, wide survey | light curves + differencing: 83% precision, 65% recall |
| supernovae, time-domain survey (TDS) | light curves + reference differencing: 72% / 76%, host-offset 0.5–2" 0% → 41% |
| planets: microlensing light curves | steps 1–2 done (classifier, binary-lens fits, similar events) on the 2018 data challenge: bound planets 92% precision / 79% recall (cross-validated 88% / 80%), free-floating 62% / 62% |
| pixel-level microlensing injection (step 3) | built (`roman-ulinject`, `--inject` in refdiff/scenediff, `roman-ultds`); full run paused after a low-memory kill: **next** |
| planets: physical parameters (step 3b) | not started: fits give mass ratio q and separation s in Einstein radii only, not masses, AU or distances |
| transits (step 4) | not started: no planet sizes yet |
| real Roman data (ASDF, MAST) | streamed end to end on the laptop (resumable, Kaggle shards for full seasons): align, refdiff, season pass, merge, forcedvar. Validated: 1018 (LMC) recovers all 54 OGLE RR Lyrae measured in both blocks, maxima on OGLE's ephemeris; 1055 (M13, a stare) recovers the 4 of 8 unsaturated catalogued variables that clearly vary, at the right periods (17 of 25 saturated) |
| real planet data | none yet: no public data has a microlensing cadence over days to weeks; the first high-cadence GBTDS season is planned for ~Feb-Apr 2027 |

What a planet entry needs and what the engine gives today:

| property | microlensing (built) | transits (step 4) |
|---|---|---|
| detection and classification | yes (simulated light curves, scored) | no |
| planet/star mass ratio q | yes | no |
| planet mass (Earth/Jupiter masses) | no: needs the lens mass (step 3b) | no: needs radial velocities, out of reach for bulge stars |
| planet radius | never (microlensing does not measure size) | yes, relative to the star's radius |
| distance from its star (AU) | projected s in Einstein radii; AU needs theta_E and the lens distance (3b) | yes, from the period and a stellar mass |
| distance from us | needs parallax or a Galactic model (3b) | needs a stellar model |

## Finding planets with Roman

Roman's planet science comes almost entirely from the **Galactic Bulge Time Domain Survey
(GBTDS)**: six fields, 1.7 deg² toward the Galactic centre, imaged in F146 every ~12 minutes
for ~70-day seasons. Six such seasons are spread over five years, with low-cadence seasons in
between and a bluer filter (F087 or F213) every ~12 hours. The first high-cadence season is
planned for roughly Feb–Apr 2027. Roman data has no proprietary period.

| method | what Roman is expected to find | signal in our data | fit for this engine |
|---|---|---|---|
| **Microlensing**: a foreground star's gravity magnifies a background star; a planet around the lens adds a short blip | ~1,400 bound planets, Mars mass upward, at 1–10 AU, down to ~0.1 Earth mass[^penny] | an achromatic, symmetric brightening lasting days to weeks, with a deviation lasting hours | **primary**: needs only light curves |
| **Free-floating planets** (microlensing with no host) | hundreds, down to Mars mass[^johnson] | a single short event (tE ≲ 1–2 days, hours for Earth mass) | primary: the same machinery |
| **Transits**: a planet crossing its star dims it periodically | ~60,000–200,000, mostly giants, 7,000–12,000 smaller than 4 R⊕[^wilson] | periodic box-shaped dips, 0.1–1% deep, a few hours long | secondary: needs precise detrending in crowded fields and many false-positive checks |
| Astrometric wobble | giant planets around nearby bulge-field stars | sub-mas periodic position shifts | later: needs astrometry far beyond our current catalogue |
| Coronagraph direct imaging | technology demonstration, a handful of known systems | n/a | out of scope: not survey data |

[^penny]: Penny et al. 2019. The survey design has changed since (6 fields, 12 min); updated yields are in preparation.
[^johnson]: Johnson et al. 2020.
[^wilson]: Wilson et al. 2023, arXiv:2305.16204 (pixel-level simulations).

### What makes it hard on a laptop

- **Volume.** A season is ~50,000 visits × 18 detectors, roughly 1,000,000 detector images
  (~100 TB). The engine cannot ingest all of it. The plan is one detector's patch of one
  field (~8,500 images per season, ~1 TB streamed). Each image is processed and discarded,
  and only light curves and the reference are kept. That is about 1/100 of the survey, and
  it should still contain about 10 bound planets per season-equivalent at the published
  yields.
- **Crowding.** The bulge has ~10⁸ stars in 1.7 deg², and most microlensing sources are
  unresolved blends. Per-star photometry is the wrong primitive: difference imaging against a
  deep reference is the standard method, and `roman-refdiff` already does it. The same
  architecture applies: build the reference from dithered epochs, difference each epoch,
  detect variable pixels, then take light curves only where something varies.
- **False positives.** Cataclysmic variables, flaring stars, eclipsing binaries, stellar
  binary lenses and detector systematics all mimic planets. Every stage gets a labelled
  false-positive class in its evaluation.

### Free test data

| data | what | labels | use |
|---|---|---|---|
| 2018 Roman Microlensing Data Challenge (Zenodo 10.5281/zenodo.18041245, 105 MB, in `data/rmdc2018/`) | 293 simulated Roman light curves (W149 at 15 min, Z087 every ~12 h) | full answer key: 74 single lenses (~15 of them free-floating planets), 83 stellar binaries, 43 bound planets, 93 cataclysmic variables | **microlensing classifier and fitter, scored** |
| OpenUniverse2024 TDS (already ingested) | high-latitude images, ~5-day cadence | supernovae only | pixel-level injection of microlensing and transit signals to test the image path |
| KMTNet public season releases, OGLE EWS | real ground-based bulge microlensing light curves | published classifications | test on real events (poorer cadence and noise) |
| Kepler / TESS (MAST, anonymous S3) | real space photometry | confirmed planets and false positives | transit search and vetting, scored |

None of the public OpenUniverse buckets hold simulated bulge images (checked: the
`nasa-irsa-simulations` bucket has only `openuniverse2024/`).

## Recommended order

Each step ends with a scored result in docs/REFERENCE.md and a commit.

Next, in order (Dec 2026), so that the engine is ready when the first GBTDS season is public:

1. Step 3: finish the pixel-level injection run (a few days). Without an end-to-end score
   from pixels to classified planets, results on real bulge images cannot be trusted.
2. Step 3b: physical parameters of microlensing planets (~1-2 weeks).
3. Step 4: transit search and vetting (~1-2 weeks).
4. Step 5: real-data readiness for the bulge (1055 field 1, 1054 day 15, saturated stars,
   a stare's error model), then the first GBTDS season on one detector (~1 TB: about a day
   streamed on eduroam, a few hours on 4 Kaggle CPU shards).

### 1. Microlensing event finder and classifier (light curves): done

Result (docs/REFERENCE.md, "Planets: microlensing"): bound planets 92% precision, 79% recall with the
binary-lens fits (74% / 79% without); free-floating planets 62% / 62%; every cataclysmic
variable rejected.

Open follow-ups, in order of value:
- 1c. Binary-lens search for caustic crossings. Half the stellar binaries end in a local
  minimum. Starts from the caustic-crossing times (two sharp jumps bracket a caustic) would
  fix that, and so would a broader (s, q, α) grid at the coarse stage. This is also the
  run-time problem (7.9 h for 93 events).
- 1d. Degenerate solutions. Fit both s and 1/s, and planet and binary families, for
  central-caustic events and report all solutions within Δχ² < 10. That is the field's
  practice, and real discoveries need it.

`roman-microlensing` on the 2018 data challenge set:

1. Variability: χ² of a flat line, and its improvement from a smooth peak.
2. Point-source point-lens (Paczyński) fit with source and blend flux per band. The
   nonlinear parameters are (t0, u0, tE); the fluxes are linear and solved exactly at each
   step, in numpy only.
3. Microlensing vs false positives: achromatic (both bands give one magnification curve), a
   single symmetric peak with a flat baseline, no repeats. Cataclysmic variables repeat,
   change colour and rise fast.
4. Anomalies: localised residuals from the single-lens fit (Δχ² in sliding windows of hours
   to days, relative to tE) flag binary lenses and planets.
5. Planet vs stellar binary: the duration and size of the deviation relative to tE (a
   planet's is short and small) as a first cut, then a binary-lens fit (VBMicrolensing,
   `--binary`) whose mass ratio decides when the fit is good.
6. Free-floating planets: single-lens events with tE ≲ 2 d.

Scored as precision and recall per class, and parameter recovery (t0, tE, u0) against the
answer key.

### 2. Light-curve similarity (find_similar for time series): done

Result: 5 nearest events share the true class for 67% of planets (chance 14%) and 87% of
single lenses (chance 20%). Not yet in the viewer.

Original scope:

Embed each event's light curve (resampled in (t − t0)/tE, magnification-normalised) so that
"more events like this one" works for light curves as it does for galaxies. This is the
engine's headline feature applied to the planet track. Score it as the fraction of nearest
neighbours that share the query's true class.

### 3. Image-level microlensing on simulated pixels

Inject microlensing events (and a few planetary anomalies) into the OpenUniverse TDS
exposures at random stars and galaxy-free positions. Run `roman-refdiff` → light curves at
variable positions → step 1's classifier. This tests the full pixel path at TDS cadence (too
slow for planets, but it exercises every component).

Status: built (`roman-ulinject`, `--inject` in refdiff/scenediff, `roman-ultds`); the full run
was killed for low memory. Restart it with what the real-data work has since added: the
streamed, resumable chain, the RAM guard, chunked forcedvar, and Kaggle shards for the
per-image passes. Also worth injecting into real Roman images (1018 or 1055: real noise,
crowding and PSF) at their 1.4-1.9 min cadence, close to the GBTDS's, where planetary
anomalies are resolved. Score: events recovered, classes, and (t0, tE, u0, s, q) against the
injected values.

### 3b. Physical parameters of microlensing planets

The fits give q, s (in Einstein radii), tE and rho. Masses and distances need the angular
Einstein radius theta_E and the microlensing parallax pi_E:

- theta_E = theta_* / rho, where the source's angular radius theta_* comes from its colour and
  magnitude (F146 with F087 or F213, taken every ~12 h in the GBTDS; source flux from the
  fit, a colour-surface-brightness relation, extinction from the red clump in the same field).
  Needs rho measured, i.e. a caustic crossing or close approach (most planetary events).
- pi_E from the Earth's orbital motion in long events (tE >~ 20 d over a 70-day season): add
  (pi_E,N, pi_E,E) to the single- and binary-lens fits (VBMicrolensing supports it).
- With both: lens mass M_L = theta_E / (kappa pi_E), pi_rel = theta_E pi_E and so the lens
  distance; planet mass q M_L; projected separation s theta_E D_L in AU.
- With only theta_E or neither (most events): a Bayesian estimate from a Galactic model
  (bulge and disc density, velocities, mass function), numpy only, giving masses and
  distances with uncertainties. Report which constraints each estimate used.
- Later, lens flux: Roman resolves the lens from the source years after the event (excess
  flux at the source's position constrains the lens mass now).
- Score: the 2018 data challenge answer key (check whether it holds lens masses and
  distances) and injected events with known physical parameters. Catalogue output: one row
  per planet, with every solution within delta chi^2 < 10 (step 1d: s <-> 1/s and other
  degeneracies).

### 4. Transit search

Box least squares (`astropy.timeseries.BoxLeastSquares`; astropy is already a dependency)
on detrended light curves, then vetting: odd/even depths, secondary eclipses, a centroid shift
in the difference image (a blended eclipsing binary moves the centroid), and a duration
consistent with the star's density. Score on injected transits plus Kepler/TESS known planets
and false positives.

Outputs: period, depth (radius ratio), duration, a/R_* and, with a stellar radius and mass
from the star's colour and magnitude, the planet's radius and orbital distance. Masses are out
of reach (bulge stars are too faint for radial velocities). Roman-specific: in crowded fields
a transit's depth is diluted by blended light; the difference image's flux against the
reference's matched-filter flux can correct it. Real-data rehearsal: 1018's 21-h block and
1055's 17-h stare can test detrending and an hours-long search, though not planets (too
short for most periods).

### 5. Real-data readiness

- Done: ASDF reader for Roman L2 products (`romanasdf.py`; `image.load_exposure` and
  `exposure_header` dispatch on `.asdf`). Round trip on an OpenUniverse exposure written as a
  WFI_IMAGE with a polynomial gwcs: pixels identical, sky to pixel within 0.009 px.
- Done: `stream.py`. Exposures are downloaded just ahead of processing and deleted after.
  `roman-refdiff --template N` builds the reference from the N earliest exposures, so each
  exposure is downloaded once. Downloads are retried (~2 min) and recorded in a ledger, so only
  streamed files are deleted. `--resume` continues an interrupted run from saved per-exposure
  detections. `roman-fetch --speed-test` measures a network first. Mostly used on campus
  Wi-Fi (eduroam: no data cap, variable speed; 24 MB/s measured), so resuming matters more
  than raw speed. Checked on 12 exposures: local, streamed and resumed runs identical.
- Next, so that every stage reads each exposure once:
  - Choose the template size on the full time-domain run: supernova recall against the
    all-epoch reference, and the share of pixels with a prediction.
  - scenediff: streamed, it would download everything once per candidate chunk. Instead,
    cut every candidate's cutouts in one streamed pass and keep them on disk (~0.8 MB per
    candidate, ~10 GB for 12,000, against 76 GB of images), then measure.
  - Flux scales: today from a separate lightcurves pass. On real data, fit each exposure's
    scale against the reference during differencing (bright, unvarying pixels).
- Real data on MAST: public S3 bucket `stpubdata` (AWS us-east-1, anonymous), opened with
  roman_datamodels. Published as of 2026-12-14 under `roman/public/<program>/{L2,L3,L4}`:
  53 commissioning programs (1006-1096), L2 `_cal.asdf` per detector (~207 MB, DN/s), L3
  coadds, L4 per-exposure source catalogues (`_cat.parquet`). Time-series programs: 1054
  "Early GBTDS observations" (F146 + 7 filters, 366 visits, 3.7 TB), 1018 and 1055 crowded
  field time series (F146, 3.2 and 6.0 TB), 1062 HLTDS demo (0.4 TB). First check (1006
  WFI01 F213, LMC): reader works unchanged; 99% of engine detections match L4 within 2 px,
  0.13 px median offset, SIP WCS equals the gwcs; engine recovers 80% of L4 sources at
  20-22 mag but 43% at 22-24 (crowding: L4 deblends more); detection takes 150 s per
  detector in this field.
- Done: `roman-mast` builds a store from a MAST listing (one program, detector, filter, field)
  using only the `_wcs.asdf` siblings; `parse_image_key`/`remote_header` accept MAST keys;
  refdiff reads cached headers. Smoke test: streamed refdiff on 4 images of 1054 WFI01 F146
  runs end to end. Program 1054 per detector: 6 bulge fields x 45 F146 images on two days 14
  d apart (10 on day 1, 35 on day 15), same roll; day 15 is offset ~1,700 px, so a day-1
  template predicts 51% of day-15 pixels (header-only estimate; 20 images: 96%).
- Done: full streamed refdiff on 1054 field 0, WFI01 F146, `--template 10` (45 images, 43 min,
  60% of good pixels predicted). Not usable yet: 492k detections, and the day-1 images that
  built the reference give 16.6k each, because stars are not subtracted. Cause: program 1054
  was observed unguided (`guide_mode: NONE`) and the pipeline WCS (tweakreg COMPLETE, rmse
  0.02-0.29) is wrong by 1.4, 2.3 and 22 px in three of four day-1 images, measured by star
  pair-offset histograms between images. The reference averages misaligned images (its
  half-pixel cells are salt and pepper). Also: the second exposure of each day-1 pair has a
  ~30% lower background (18.5 vs 27 DN/s).
- Done: `roman-align` registers each image to a growing star catalogue (pair-offset
  histogram, then an affine fit of the image's gnomonic plane, written as CD/CRVAL), measures
  flux scales, and marks degraded images. Offline check: a planted 2.4" shift and 30"
  rotation recovered to 0.3 mas. On 1054 field 0: day-15 images register to 4-12 mas (their
  pipeline WCS was already within 18 mas); the 10 day-1 images are trailed (first exposure of
  each visit streaked, second smeared; flux scale 0.55-0.78) and are left out. Refdiff on the
  35 day-15 images: 99.6% of pixels predicted, ~2,100 detections per image at median S/N 6.7
  (was 9-24k unsubtracted stars); 267 positions recur in >= 8 of 35 images.
- Done: light curves. `roman-refdiff --forced` (one streamed pass, reference reused) measures
  2,052 candidates (`--min-images 4`) and 2,000 control stars in all 35 images;
  `roman-forcedvar` finds 120 variable stars (scatter > 3x a floor = error (+) 3.9% of flux,
  von Neumann eta < 1) and 0 of 1,865 controls. Checked: difference stamps of a bright
  variable show a clean star-shaped fade; the variables' light curves are uncorrelated (mean
  r +0.014, controls +0.010). The two strongest raw detections were single-pixel outliers near
  faint positions; amplitude > 1.5x the reference flux now flags these (4) apart.
- Limits: every image's difference carries +4.5% of each star's flux (removed per image) and
  stars scatter by 3.9% of their flux: the reference is the dither-averaged scene, slightly
  wider than any single image. Variations below ~15% are lost. Periods are rough (5.4 h span).
- Done: sharper reference. roman-scenediff runs on real stores (aligned headers, usable
  images, streamed; reports the reference's matched-filter flux and the pixel-noise error) and
  `roman-forcedvar --source scene` reads it. Common term +4.7% -> +0.3% of flux (now fitted
  as offset + slope per image: one image has a -20 DN/s background offset), floor 3.9% -> 1.0%,
  variables 120 -> 395 (all 120 recovered), 2 of 2,000 controls pass (22% and 10% smooth
  variations: likely real). 4,052 positions x 35 images in 3 min.
- Done: every star. `--make-positions --all-stars` (stars in >= 10 of the usable images'
  align lists: 34,071 besides 2,052 candidates and 2,000 controls); scenediff `--keep-raw`
  (one download for 7 chunks; 19 min). 444 variables; 54 new among 34,066 stars (amplitudes
  ~7-20%), smooth, mutually uncorrelated, not spatially clustered. forcedvar drops exposures
  whose controls scatter > 3x usual (the first day-15 exposure, 6x; flux scale 0.946 passed
  roman-align's 0.9 cut).
- Done, negative result: PSF matching of the day-1 images (`roman-psfmatch`, forcedvar
  `--with-psfmatch` with per-image error scaling from controls and a day-to-day `step`).
  First exposures: streaked and blocky (unguided drift during the ramp), beyond any kernel.
  Second exposures (4 with flux scale >= 0.7): ~75% of the light in a compact core, the rest
  smeared tens of px; best match ~5x noise (two-scale kernels out to 40 px, raw background +
  quadratic, hole masking, high-pass all tried; day-15 image ~2x). Per-star day-1 scatter
  ~14% of flux; 9 slow candidates vs ~34 expected false from controls. 1054's day 1 cannot
  give a 14-day baseline; long baselines need guided data.
- Done: guiding checked (meta.guide_star.guide_mode, read remotely from the ASDF header, ~1 s
  per image). 1054: day 1 NONE, day 15 WIM (as found). 1018 and 1055: WIM throughout.
  - 1018 "Crowded Field Time Series", WFI01 F146 field 0 (LMC, RA 80.50 Dec -69.50, the
    1006 field): 864 images, a 1.9-min cadence in two blocks 12.3 d apart (6.7 h at roll
    93.6, 21.4 h at roll 106.4); 179 GB per pass. Every 20th image (44) through roman-align:
    all usable, pipeline WCS within 2 mas, residuals 2-11 mas, ~64k stars per image; block 1
    reads 2.5% brighter (flux scale 1.025; roll), removed by the scales and common term.
  - 1055 "Time series of a second crowded field" (M13): two fields, each ~730 images in
    0.7 d at one roll (field 0 on MJD 61348, field 1 on 61315). WFI01 is in the cluster's
    outskirts: every 40th image of field 0 (19) all usable, ~2,300 stars, residuals ~54 mas
    (faint-star centroids).
  - roman-mast: whole-sky field grouping (1018 spans > 10 deg), `--every N` thinning.
- Done: chain on 1018 field 0, WFI01 F146, every 4th image (216, 42 GB kept on disk;
  `scripts/run_1018.sh [stage]` resumes from a stage). align 85 min (all usable, 8.4 mas),
  refdiff 68 min (18,026 candidates), scenediff 8 h for 123,377 positions (a cut pool of 4 and
  a measuring pool of 14: measuring, ~3 CPU-s per position at 216 epochs, was the cost, not
  reading images). Fixes on the way: star_list grouped 14M detections pairwise (79 GB, killed)
  -> incremental_groups (30 s; 1054 list 99.8% the same).
  - 350 variables within blocks (1 of 2000 controls; ~61 false expected over 121k). The
    brightest cluster at 9.6-14.6 h with reference fluxes ~130-270: RRab stars of the LMC.
    Folded on one period across both blocks (12 days apart) they make one sawtooth curve,
    folded rms 0.2-0.4 of raw (scripts/fold_1018.py).
  - Block step from the light curves (superseded, see roman-blockref below): not trustworthy. Controls' spread 6x the within-block
    estimate; 74.5% of refdiff candidates flag, because refdiff's reference is mostly the
    longer block, so candidates are selected for block differences. Stars: 4.0% vs controls
    1.6%. Ruled out: detector-fixed artefacts (no pixel match across rolls), misregistration
    (no dipole). Seen: within 3 px of stars > 2000 DN/s the first block is brighter by
    0.2-0.4% of the star's flux (core shape or rate nonlinearity, not removed by the linear
    common term). Needs per-block references and a brightness-dependent block term.
  - scenediff err column looks overestimated against the folded scatter: check.
- Done: `roman-blockref`, the block step from one reference per block (refdiff's
  accumulation on its grid, 54 and 162 images, 8 min), PSF-matched per 1024-cell tile (13x13
  kernel both ways, the better kept), matched filter on the difference (forcedvar
  `--block-ref`). PSF matching alone did not help (controls 13x their formal error, 85% of
  candidates slow): cutouts showed the cause, saturated stars' diffraction spikes, which turn
  with the roll (12.8 deg) and which no kernel matches, and which the earlier bright-star test
  missed (saturated stars are holes, absent from align's star lists). Positions within 12
  core radii of a saturated core (2,103 cores found as compact holes; 41% of positions) or
  40 cells of a footprint edge are left out. Then: stars slow at 0.78% (433 of 55,754) vs
  controls 0.75% (9 of 1,208): no slow changers among stars beyond noise; 5-sigma detectable
  change 1.9% (ref 300-3000) to 9.5% (ref 10-30) over 13 days. 222 refdiff candidates still
  flag (pre-selected for block differences, some in clumps near the edge): to inspect, not
  claimed. Formal blockref errors are ~12x small (correlated cells, kernel); the step is
  normalised on controls.
- Done (Dec 16): faster refdiff per image (`fastdiff.py`), step 1 of the cloud plan. Profile on
  1018: sep.extract took 27-118 s per crowded difference (5% of pixels above 3 sigma), the
  difference itself ~6 s. `--detector tiles`: sep with default settings on 8x8 tiles
  overlapping by 64 px, ~4 s, kept detections 99.4% identical to whole-image sep on 8 images
  (22-47 extra of ~5,100 per image). `--device cuda`: interpolation and subtraction in torch,
  identical to ~1e-6 of the error (forced photometry, 16,149 positions). Detect is now 6-9 s
  per worker instead of 75-118 s. Tried and dropped: a torch replica of sep's segmentation
  (sep's clean() re-implemented from its source matched only ~80% of sep's objects outside
  spike zones). On Windows, several processes on one 8 GB GPU spill into system RAM (a
  4-worker run was killed for low memory): `--gpu-workers` (default 2), float32
  interpolation. Kaggle benchmark (scripts/kaggle_bench): S3 113 MB/s with 4 streams, T4 ~
  laptop GPU; a detector-season should fit one 12 h session.
- Done (Dec 16): Kaggle sharding, step 2 of the cloud plan, tested locally only:
  `roman-refdiff --shard K/N` (difference every N-th exposure, save detections, stop; a
  `--resume` run over the merged folder clusters), `scripts/kaggle_worker.py` (one shard on
  Kaggle: reference and store metadata from a private dataset, images streamed from S3,
  detections zipped to /kaggle/working) and `scripts/kaggle_run.py` (pack, push one notebook
  per shard with `uvx kaggle`, status, collect). Waiting on an API token for the first real run.
- Phase B (season scale), started Dec 16:
  - Error calibration (A1): `roman-forcedvar` fits floor^2 = (K err)^2 + (ALPHA ref)^2, K
    from the fainter half of the controls. 1018: refdiff K = 0.76, scenediff K = 1.24; the
    controls' median excess is now 1.00 for both. Variables: scenediff 297 (was 350 with
    K = 1), refdiff forced 281, 0 of ~2000 controls each.
  - B1, detect-first season mode: `roman-season` (freeze / run / merge). refdiff's forced
    photometry at a frozen position list replaces scenediff in the per-image pass (8 min vs
    8 h at 123k positions x 216 images; 268 of scenediff's earlier 351 variables, the 37
    missed being faint and marginal). Registration to the frozen catalogue (star_list with
    fluxes in the reference's scale system) reproduces roman-align. Output 2.1 MB per image.
  - B4 rehearsal, done Dec 16: 1018 at full cadence (864 images, 179 GB streamed,
    store-mast-1018-wfi01-F146) as 4 Kaggle CPU shards of 216 (scripts/kaggle_run.py --mode
    season): 39-50 min each, run at once, $0, no GPU hours; 1.8 GB of results. All 864
    usable. Laptop: merge (2.66M detections -> 40,440 candidates in >= 4 images; 85.8M forced
    measurements) then forcedvar (~25 min, >= 5.5 GB RAM free throughout). 270 variables,
    1 of 1992 controls; 255 in common with the every-4 refdiff list, 265 with the original
    351. Fixes on the way: Kaggle mounted the bundle's old wheel (pick roman-engine-wheel by
    name), and align.register's coarse shift paired all 65k x 108k stars within 30" (48 s,
    10 GB per image: 4 workers killed) -> brightest 2000 each side (1.2 s). forcedvar joins
    kind/ra/dec through the positions table (slim season rows).
  - Learned: forcedvar's excess (scatter / floor) is an amplitude-to-noise ratio, so 4x the
    epochs did not find more variables (the missed every-4 ones sit at excess 2.65-2.94).
    A statistic whose significance grows with the number of points (chi-square of the
    smoothed light curve, or a periodogram power with its false-alarm probability) is what
    would turn full cadence into depth.
  - Done: forcedvar's `binned` statistic (BIN_HOURS = 0.5 h bins, each bin mean over its
    noise from the point-to-point scatter, rms over bins; required in the first and in the
    last block separately). every-4: 292 positions (93 new), 0 of 1500 controls; 370
    variables in all (281 before). Full cadence: 492 (268 new), 521 variables in all (270
    before). The 3 controls passing only binned at full cadence are real variables (an 8 h
    binary with alternating minima, an 11 h and a 20 h star): at this depth controls hold
    real variables (~0.2%) and stop being a clean false-positive count. 16 random binned-only
    variables at each cadence (scripts/plot_binned_1018.py) are eclipsing binaries (excess
    misses them: its robust scatter ignores rare dips) and 3-5 h pulsators, some at ~2%.
    A single-statistic version (no per-block requirement) passed 9 of ~2000 controls.
  - B2, done for one roll per block (1018): `roman-blockref --spike-model`. Each block
    reference's spikes are one pattern on the sky, so an empirical template (median of the
    250 largest cores' +-384-cell stamps over their fitted amplitude, sub-cell centres, 3
    rounds) is fitted and subtracted at every core, brightest first. Stars' spread of the
    block change (units of err) at 2-4 / 4-6 / 6-9 / 9-12 core radii: 86 / 50 / 29 / 18 ->
    28 / 19 / 14.5 / 12.7 (11.7 far away). Zone 12 -> 6 core radii (55,754 stars with a step
    before). Then found and fixed: (a) a relative flux scale the kernel sum left
    between the blocks, +0.5-0.7% (bright stars +16 sigma on median): per-tile offset + slope
    through the medians of faint and bright stars; (b) bright stars scattered 3x their err:
    beta = 0.7% floor; (c) residual spikes (err x 1.04-1.3 by band of core radii); (d) slow
    stars clustered in two tiles near the brightest star (core r = 23 cells, halo beyond the
    template; spread 1.7x within 400 cells): err x the spread among each position's 200
    nearest stars over all (>1.1 for 22%); (e) the top 'slow' positions were 1-1.5" from a
    saturated star whose hole had a masked streak in block 1, so the union of the blocks'
    holes failed the compactness test: cores are now found per block and merged (2,435
    instead of 2,103). Result: 54 slow stars in 34 tiles (0.07%; 53 at full cadence), 0 of 1,540 controls
    (rate < ~0.2%: candidates); 75,778 stars with a step; before B2 0.78% vs 0.75%, i.e. all noise. 5-sigma change 3.5-8.9%.
    For a season whose roll changes within a block, the template would be built in detector
    coordinates and rotated per exposure into the reference (not needed for 1018).
  - Independent check against OGLE-IV's LMC RR Lyrae (Soszynski et al. 2016;
    scripts/ogle_rrl_1018.py, full cadence): 57 on the field's filled cells (43 RRab, 10 RRc,
    4 RRd); astrometric offset OGLE - ours (-87, +40) mas. 54 flagged variable by forcedvar,
    i.e. every one measured in both blocks. Two of them only after Roman resolved OGLE's blend
    (the variable is a neighbour 0.23" and 0.52" from OGLE's centroid, matched by period:
    13215's I amplitude of 0.09 mag was a bright companion diluting it). Not flagged: 13265 and
    13276, inside one block's footprint only (forcedvar's binned needs both; allowing one block
    would pass ~0.5% of controls on 18% of positions, ~90 false for ~30 found); not measured:
    13338 (off block 0, masked pixels beside it in block 1). Folded on OGLE's ephemeris ~5000 d
    on, our maxima fall at phase +0.05 (spread 0.06; NIR maxima lag the optical), 36 of 53
    within +-0.1; 6 clean light curves peak 0.3-0.5 cycles off, beyond OGLE's period errors
    (0.02-0.07 extrapolated): period changes since OGLE-IV, open. forcedvar's own period
    within 5% of OGLE's for 45 of 54 (RRd: between the two modes; some RRab 5-8% off, two
    1-day windows).
  - B5, done: `roman-season status` (MAST listing now vs store vs processed vs merged; 1018:
    865 listed, 1 left out by the store, 0 new) and `roman-season update` (mast.update_store
    from the manifest's recorded selection, then run, then merge). Merge appends parts of
    PART_IMAGES = 200 (forced photometry as a parquet directory, detections per part in the
    work dir, state in merged<tag>.json after each part); forced_table() lets forcedvar and
    the scripts read either form. Test: 800 then 64 images = the one-piece merge exactly.
  - forcedvar in chunks, done: pass 1 reads only the control stars (common term, exposures
    left out), pass 2 positions in ranges of CHUNK_ROWS = 20M rows (the statistics), the
    rest needs one row per position; light curves are read again only for variables,
    controls and slow positions (periods, plots). Season parts are written sorted by
    position (row groups of 500k) so a range skips the other row groups. 1018 full cadence
    (86M rows, 5 ranges): identical output in every column, 105 s instead of ~25 min, >= 16
    GB free throughout (5 GB before; the old cost was mostly 86M-row kind/ra/dec arrays).
    every-4 refdiff (old single file, unsorted): identical, 60 s. Scene: 442 variables (297
    before, which predated binned: the 145 binned-only ones are the difference).
  - 1055 field 0 on WFI14 (M13 core, 740 images, 17.0 h at 1.4 min, one pointing): template
    from every 8th image (93), season streamed all 740 (5400 s), scripts/run_1055.sh. Fields
    are now grouped within FIELD_RADIUS_DEG = 0.15 (WFI14's two M13 pointings are 0.22 deg
    apart). A stare fills only a quarter of the half-pixel reference cells (every exposure's
    pixel centres land in the same cells; jitter ~2 mas): bilinear was defined on 0.9% of
    pixels. refdiff now marks such a reference (Grid.stare: < 50% of filled cells with all
    four neighbours; 1055: 0.7%, so 1018 is unchanged) and falls back to the pixel's own cell,
    exactly that pixel's mean: 100% predicted. 42M measurements, 58,979 positions, 30
    variables (11 excess + 24 binned, 1 and 2 of 1,986 controls). Reported errors are 2x the
    scatter (noise floor 0.47; ETA's roll term does not apply to a stare).
    Clement's catalogue (scripts/clement_m13.py): 25 variables on the field, 17 saturated in
    F146 (DQ SATURATED; every one brighter than V ~ 15: the RR Lyrae, Cepheids, LPVs); of the
    8 unsaturated, 4 flagged with the catalogue period (SX Phe V47 and V55; eclipsing V48 and
    V57 at P/2), not: V56 (SX Phe, 35 min, small amplitude), V51 (type unknown, flat), V50 and
    V53 (no position within 0.5", beside bright stars). Two RR Lyrae seen in their
    unsaturated wing: V34 flagged (period right), V36 visible but under the cut.
- Next (after steps 3, 3b and 4): 1055's other M13 pointing (field 1 on WFI02, 33 days
  earlier); other detectors of 1054 (day 15 only); recovering saturated stars (the RR Lyrae
  of M13) from their wings or unsaturated reads; a stare's error model (1055's reported
  errors are 2x the scatter); variable classification once baselines allow. An empirical PSF
  to fill saturated cores would help both psfmatch (their smeared light) and the reference.
- One GBTDS detector season is ~1 TB, so it can only be streamed, at ~11 hours per pass at
  24 MB/s. Faster ways to cover it: a wired campus connection, or running near the data (AWS
  us-east-1).
- When the first GBTDS season appears on MAST (planned ~Feb-Apr 2027), run it on one
  detector and publish every candidate event with its light curve, classification and (step
  3b) physical parameters in the viewer. `roman-season status`/`update` follow the season as
  it is released.

### Smaller items carried over

- Viewer: TDS differencing events (refdiff + scenediff) as a source in the Events tab.
- Supernovae within 0.15–0.5" of a host core (17% recall in stage 2): noise there is the
  host's epoch-to-epoch residual. A roll-angle-aware reference (predict each epoch from
  epochs at similar roll) is the most promising fix.
- Re-check all thresholds on real data (see docs/REFERENCE.md, Known limits).

## Decisions needed

- `scipy` is now installed (roman_datamodels and gwcs need it) but not used directly; using it
  for fitting would be a further decision.
