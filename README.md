# Roman Discovery Engine

**An open, zero-cost pipeline for finding planets, variable stars, transients and unusual
galaxies in images from NASA's Nancy Grace Roman Space Telescope.**

[![License: BSD-3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![Status: research prototype](https://img.shields.io/badge/status-research%20prototype-orange.svg)
![Data: Roman (MAST) + OpenUniverse2024](https://img.shields.io/badge/data-Roman%20MAST%20%7C%20OpenUniverse2024-purple.svg)

The engine reads Roman Wide Field Instrument (WFI) images straight from public cloud storage,
processes each image once, and turns the survey into:

- **light curves** of every star it can measure;
- **candidate events**: microlensing, supernovae and variable stars;
- **searchable catalogues** of galaxy cutouts ("find objects like this one", "show me the oddest
  ones").

It is built and tested on a single laptop with free cloud compute. Every method is scored
against simulation truth or independent catalogues before it is trusted.

> **Status (Dec 2026):** a research prototype by an undergraduate at the University of
> Virginia.
>
> - It runs end to end on real Roman commissioning data from MAST.
> - It recovers known variable stars in the Large Magellanic Cloud and in the globular cluster
>   M13.
> - It classifies simulated microlensing planets at 92% precision and 79% recall.
>
> The first high-cadence season of Roman's Galactic Bulge Time-Domain Survey, the planet
> survey, is planned for early 2027. See [PLAN.md](PLAN.md) for the roadmap.

<p align="center">
  <img src="docs/images/ogle-rrlyrae-1018.png" width="900"
       alt="Folded Roman light curves of OGLE RR Lyrae stars in the LMC">
  <br>
  <em>RR Lyrae stars in the Large Magellanic Cloud, measured by this engine in 864 real Roman
  images (program 1018). The curves are folded on the independent OGLE-IV ephemeris. The green
  line is OGLE's predicted time of maximum, extrapolated about 5,000 days.</em>
</p>

---

## Contents

- [Background](#background)
- [Goals](#goals)
- [How it works](#how-it-works)
- [Results so far](#results-so-far)
- [Quick start](#quick-start)
- [Running at survey scale (free cloud compute)](#running-at-survey-scale-free-cloud-compute)
- [Repository layout](#repository-layout)
- [Data sources](#data-sources)
- [Related projects and further reading](#related-projects-and-further-reading)
- [Limitations](#limitations)
- [Contributing](#contributing)
- [Citing and acknowledgements](#citing-and-acknowledgements)
- [License](#license)

---

## Background

### The Roman Space Telescope

The [Nancy Grace Roman Space Telescope](https://science.nasa.gov/mission/roman-space-telescope/)
is NASA's next flagship astrophysics observatory. Its main camera, the Wide Field Instrument
(WFI):

- has 18 near-infrared detectors of 4096 × 4096 pixels, with 0.11″ pixels;
- covers about 0.28 square degrees per pointing, at least 100 times Hubble's infrared field;
- keeps Hubble-like resolution over that whole field.

Roman has **no proprietary period**: every image becomes public at the Mikulski Archive for
Space Telescopes ([MAST](https://archive.stsci.edu/missions-and-data/roman)), including on
Amazon S3. Anyone can analyse the data, which is the premise of this project.

### The Galactic Bulge Time-Domain Survey and microlensing planets

Roman's main planet search is the **Galactic Bulge Time-Domain Survey (GBTDS)**. It covers six
fields, about 1.7 deg², toward the crowded centre of the Milky Way:

- each field is imaged every ~12 minutes in the wide F146 filter;
- an observing season lasts ~70 days, and there are six high-cadence seasons over the
  five-year mission ([ROTAC report](https://arxiv.org/abs/2505.10574)).

That comes to roughly 900,000 detector images (~190 TB) per season.

Roman finds planets there mainly by **gravitational microlensing**:

- When a foreground star passes almost exactly in front of a background star, its gravity
  bends and magnifies the background star's light for days to weeks.
- If the foreground star has a planet, the planet can add a brief extra blip, lasting hours,
  to the light curve ([Gould & Loeb 1992](https://ui.adsabs.harvard.edu/abs/1992ApJ...396..104G)).
- Microlensing is sensitive to planets that other methods rarely reach: cold planets at 1–10 AU
  from their stars, planets down to about Mars mass, and **free-floating planets** with no host
  star at all.

Roman is expected to find about 1,400 bound planets
([Penny et al. 2019](https://ui.adsabs.harvard.edu/abs/2019ApJS..241....3P)) and hundreds of
free-floating ones
([Johnson et al. 2020](https://ui.adsabs.harvard.edu/abs/2020AJ....160..123J)). It should also
find tens of thousands of transiting planets in the same images
([Wilson et al. 2023](https://arxiv.org/abs/2305.16204)).

### Why another pipeline?

The Roman project and its science teams will produce official catalogues. An **independent,
open** pipeline still adds value:

- **Cross-checks.** Independent discoveries test the official ones, and different methods catch
  different events.
- **Speed and openness.** Anyone can rerun, inspect and change every step.
- **Teaching and accessibility.** The engine shows how far a student can go on a $0 budget with
  public data and free compute.

---

## Goals

1. **Find microlensing events and their planets** in the GBTDS, including free-floating planets,
   and classify them: single lens, planet, stellar binary or false positive.
2. **Measure the physical parameters** of each planet: mass ratio and separation now; masses and
   distances next (see [PLAN.md](PLAN.md), step 3b).
3. **Search for transiting planets** in the same light curves (planned, step 4).
4. **Catalogue variable stars and transients** across Roman's time-domain surveys.
5. **Make galaxy morphology searchable**: "find similar" and "find anomalies" over millions of
   cutouts, with a static web viewer.
6. **Stay free and reproducible.** Public data only, free compute only, and every result scored
   against simulation truth or independent catalogues.

---

## How it works

The engine uses **difference imaging**, the standard technique of ground-based microlensing
surveys such as OGLE ([Woźniak 2000](https://ui.adsabs.harvard.edu/abs/2000AcA....50..421W)),
MOA and KMTNet, adapted to Roman's undersampled, crowded images. In a crowded field, measuring
each star separately breaks down: most microlensing sources are unresolved blends. Instead, the
engine builds one deep reference image and subtracts it from every new image. Anything that
changed then stands out on a flat background.

```mermaid
flowchart LR
    S3[("MAST / AWS S3<br>Roman L2 images<br>(ASDF)")] -->|stream, never stored| A
    subgraph P["per-image pass (cloud workers)"]
        A[Register<br>roman-align] --> D[Difference vs<br>reference<br>roman-refdiff] --> F[Detect + forced<br>photometry<br>roman-season]
    end
    T[("Template subset<br>(e.g. every 8th image)")] --> R[Deep reference<br>half-pixel grid]
    R --> D
    F -->|small results| M[Merge<br>roman-season merge]
    M --> V[Variability<br>roman-forcedvar]
    V --> L[Microlensing fits<br>+ classifier<br>roman-microlensing]
    V --> C[(Catalogues,<br>light curves,<br>viewer)]
    L --> C
```

### 1. Streaming ingestion

Images are read anonymously from MAST's public S3 bucket (`stpubdata/roman/public/...`):

- Each image is downloaded just ahead of use, processed, and deleted. Nothing in the main pass
  needs the full survey on disk.
- Downloads are retried and recorded in a ledger, so a dropped connection resumes where it
  stopped.
- `roman-mast` builds a lightweight "store" for one program, detector, filter and pointing,
  using only the small `_wcs.asdf` header files.

### 2. Registration (`roman-align`)

Each image is matched to a growing star catalogue: a pair-offset histogram, then an affine fit.
This corrects the pipeline's WCS (accurate to a few milliarcseconds) and measures each image's
flux scale. Images that are trailed or badly guided are flagged and left out.

### 3. A deep reference image (`roman-refdiff`)

Roman's pixels undersample the PSF. Instead of interpolating each undersampled image, the engine
drops every good pixel, at its exact sky position, into a **half-pixel grid**. Averaging many
dithered images this way recovers the well-sampled scene, convolved with the pixel. Each new
image is predicted by interpolating this reference at its own pixel centres.

For **stares** (one pointing, no dithers, as in program 1055), the reference is marked as a
stare and each pixel is predicted from its own cell instead.

Bright saturated stars are handled in a separate block-reference stage (`roman-blockref`):

- each block reference gets an **empirical model of the diffraction spikes and halos**, which is
  subtracted from every saturated star;
- per-tile flux calibrations correct the reference's flux scale.

### 4. The per-image season pass (`roman-season run`)

Each image is processed once:

- **Register** it to the reference.
- **Difference** it, on CPU or GPU.
- **Detect** new sources with [SEP](https://github.com/sep-developers/sep), a Python version of
  Source Extractor, run on overlapping tiles for speed.
- **Forced photometry**: measure the flux at every catalogued star position, plus control stars
  used to calibrate the noise.

This is the expensive, parallel part. It runs in shards on free cloud workers (Kaggle, or the
Roman Research Nexus) and returns only small files. `roman-season status` and `update` follow a
season as MAST releases it, and `merge` appends new images in sorted parts.

### 5. Variability (`roman-forcedvar`)

Works through positions in chunks, so memory stays bounded even for tens of millions of
measurements. A star is flagged as variable when both of these hold:

- its scatter exceeds a calibrated noise floor (the excess);
- its light curve is smooth in time (von Neumann η), or its binned light curve deviates.

Persistence is required across observing blocks. Control stars measure the false-positive rate
directly. Periods come from Lomb–Scargle.

### 6. Microlensing (`roman-microlensing`)

Each light curve gets these fits:

- a point-source point-lens (Paczyński) fit with fluxes solved exactly;
- an anomaly search in sliding windows;
- **binary-lens fits** with [VBMicrolensing](https://github.com/valboz/VBMicrolensing) (Bozza
  2010; Bozza et al. 2018). These are started from caustic geometry and fitted in s, q, u₀, α,
  ρ, t_E and t₀.

A classifier then sorts events into single lens, **planet**, stellar binary, **free-floating
planet** (t_E < 2 d) and non-microlensing variables such as cataclysmic variables. A
light-curve embedding answers "show me events like this one".

### 7. Galaxies: similarity and anomalies

On the simulated wide survey:

- 64×64 cutouts are embedded with a CNN trained with self-supervision, with the dependence on
  signal-to-noise removed and multi-band colours added.
- Exact k-nearest-neighbour search ([FAISS](https://github.com/facebookresearch/faiss)) answers
  "find similar".
- A peer-normalised local-density score answers "find anomalies", with artifacts filtered.
- A dependency-free static web viewer serves everything through HTTP range requests.

<p align="center">
  <img src="docs/images/viewer-anomalies.png" width="800"
       alt="The web viewer's anomaly tab">
  <br><em>The static web viewer: the most anomalous galaxies in the simulated wide survey.</em>
</p>

Full command reference, store layout and every scored result:
**[docs/REFERENCE.md](docs/REFERENCE.md)**.

---

## Results so far

### Real Roman data (commissioning programs on MAST)

| Program | Field | Images | Result |
|---|---|---|---|
| **1018** | LMC crowded field, WFI01 | 864 over 13 days | **All 54 OGLE-IV RR Lyrae measured in both blocks recovered.** Maxima match OGLE's ephemeris extrapolated ~5,000 days (phase +0.05 ± 0.06). Our periods are within 5% of OGLE's for 45 of 54. Two variables are resolved out of OGLE blends. 0 of 1,540 control stars are falsely flagged as slow variables. |
| **1055** | Globular cluster M13 core, WFI14 | 740 in 17 h (1.4-min cadence) | 30 variables. Of the catalogued unsaturated variables ([Clement et al. 2001](https://ui.adsabs.harvard.edu/abs/2001AJ....122.2587C)), all 4 clear ones are recovered at their published periods (2 SX Phoenicis, 2 eclipsing binaries). The bright RR Lyrae saturate in F146. |
| **1054** | Early GBTDS, WFI01 | 45 on 2 days | Handled end to end. Day 1 was taken unguided and cannot be used. |

<p align="center">
  <img src="docs/images/m13-variables-1055.png" width="850"
       alt="Light curves of catalogued M13 variables">
  <br><em>Catalogued M13 variables in 17 hours of Roman data. Blue: flagged variable. Red: not
  flagged.</em>
</p>

### Simulations (scored against truth)

| Track | Data | Score |
|---|---|---|
| Microlensing planets | [2018 Roman Microlensing Data Challenge](https://doi.org/10.5281/zenodo.18041245), 293 light curves | Bound planets **92% precision / 79% recall** (cross-validated 88% / 80%); free-floating planets 62% / 62%; every cataclysmic variable rejected |
| Similar events | same | 5 nearest events share the true class for 67% of planets (chance: 14%) |
| Supernovae, time-domain survey | OpenUniverse2024 RomanTDS, 1,901 exposures | 72–93% precision, 58–76% recall depending on the cut |
| Galaxy similarity | OpenUniverse2024 wide survey, 460k detections | 99% star/galaxy agreement among neighbours; injected trails in the top 1% of anomalies: 95% |

### Planet properties: what the engine measures today

| Property | Microlensing (built) | Transits (planned) |
|---|---|---|
| Detection and classification | ✅ (scored on simulations) | — |
| Planet/star mass ratio *q*, separation *s* (Einstein radii) | ✅ | — |
| Planet mass, orbit in AU, distance from us | Needs θ_E and parallax: [PLAN step 3b](PLAN.md) | Radius ✅ (planned); mass ✗ (stars too faint for radial velocities) |

---

## Quick start

Requirements:

- Python 3.12 and [uv](https://github.com/astral-sh/uv).
- An NVIDIA GPU is optional; everything runs on CPU.
- It works on Linux, and natively on Windows (no WSL).

```bash
git clone https://github.com/JamesGrappe/roman-discovery-engine.git
cd roman-discovery-engine
uv sync                       # installs pinned dependencies (torch from the CUDA 12.8 index)
```

### Try it on real Roman data

This example uses the M13 time series (program 1055, detector WFI14, F146). It reads 93
template images (~19 GB) and streams the rest.

```bash
# 1. build a store from MAST's listing (headers only, a few MB)
uv run roman-mast --program 1055 --detector 14 --band F146 --field 0 --every 8 --store store-mast-1055-wfi14-F146-every8
uv run roman-mast --program 1055 --detector 14 --band F146 --field 0

# 2. run the whole chain (fetch, align, reference, positions, season pass, merge, variability)
bash scripts/run_1055.sh              # resumable: bash scripts/run_1055.sh <stage>

# 3. compare with the published variable-star catalogue
uv run python scripts/clement_m13.py
```

### Microlensing classifier on the 2018 data challenge

```bash
curl -L -o rmdc.tar https://zenodo.org/api/records/18041245/files/microlensing-data-challenge-2018-dataset.tar/content
mkdir -p data/rmdc2018 && tar -xf rmdc.tar -C data/rmdc2018
tar -xzf data/rmdc2018/microlensing-data-challenge-2018-dataset/lc.tar.gz \
    -C data/rmdc2018/microlensing-data-challenge-2018-dataset
uv run roman-microlensing --rmdc data/rmdc2018/microlensing-data-challenge-2018-dataset            # ~1 min
uv run roman-microlensing --rmdc data/rmdc2018/microlensing-data-challenge-2018-dataset --binary   # + binary-lens fits (hours)
```

### Galaxy viewer (simulated wide survey)

```bash
uv run roman-ingest --band H158 --all-visits --keep-raw   # also J129, Y106, F184
bash scripts/build_all.sh                                 # embeddings, indexes, events
uv run roman-web && uv run roman-serve                    # open http://localhost:8000/viewer/
```

Every command has `--help`, and [docs/REFERENCE.md](docs/REFERENCE.md) documents each one.

---

## Running at survey scale (free cloud compute)

The per-image pass is the only stage that touches every image, so it is the one moved to the
cloud. The laptop only builds the reference and analyses the small results.

| Platform | Cost | Measured | Use |
|---|---|---|---|
| **[Roman Research Nexus](https://roman-docs.stsci.edu/data-handbook/roman-research-nexus)** (STScI JupyterHub in AWS, next to the data) | Free credit allocations | S3 at **171 MB/s** (one stream), 293 MB/s (4 streams); **24 CPU-s per image** for the full pass | Whole-survey processing: one GBTDS season ≈ 6,000 CPU-h ≈ 4 days on a 64-core team server (~350 credits) |
| **Kaggle** notebooks | Free | S3 at 16 / 113 MB/s; 1018's 864 images in 4 parallel shards, 39–50 min each | Shards via `scripts/kaggle_run.py` |
| Laptop (8 GB GPU, campus Wi-Fi) | — | 1.0 s per image of GPU work; downloads limited to ~24 MB/s | Development, references, analysis |

```bash
# Benchmark the real per-image pass on the Nexus (see the script's docstring)
uv run python scripts/nexus_run.py pack          # laptop: one zip with the engine, metadata, reference
python nexus_run.py run --limit 40               # on the Nexus: prints CPU-seconds per image and season cost
```

---

## Repository layout

```
src/roman_engine/     the package (one module per command; entry points in pyproject.toml)
  stream.py, s3.py, mast.py   streaming from S3/MAST, stores built from MAST listings
  romanasdf.py, image.py      Roman ASDF (L2) and FITS readers
  align.py                    registration and flux scales
  refdiff.py, fastdiff.py     reference building and differencing (CPU / CUDA)
  blockref.py, psfmatch.py    per-block references, spike/halo model, PSF matching
  season.py                   the per-image season pass (freeze / run / merge / status / update)
  forcedvar.py                chunked variability statistics, periods, plots
  microlensing.py, binarylens.py, ulens.py, lcembed.py   microlensing fits, classifier, similar events
  ulinject.py, ultds.py       pixel-level injection of microlensing events
  cnn.py, embed.py, index.py, debias.py, colours.py, combine.py   galaxy embeddings and search
  web.py                      static viewer export and range-request server
scripts/              end-to-end runs (run_1018.sh, run_1055.sh), validations against OGLE and
                      Clement, Kaggle and Nexus runners, evaluations
viewer/index.html     the static web viewer (no dependencies, no backend)
manifests/            checksums of the simulated inputs used for scored results
docs/REFERENCE.md     full command reference, store layout and all scored results
PLAN.md               roadmap: what comes next and why
```

---

## Data sources

| Data | What | Access |
|---|---|---|
| Roman WFI L2 images | Real commissioning and survey images (ASDF, calibrated, DN/s) | [MAST](https://archive.stsci.edu/missions-and-data/roman); anonymous S3 `s3://stpubdata/roman/public/` |
| OpenUniverse2024 | Simulated Roman wide and time-domain surveys with full truth tables | AWS Open Data, `s3://nasa-irsa-simulations/openuniverse2024/` (anonymous) |
| 2018 Roman Microlensing Data Challenge | 293 simulated light curves with an answer key | [Zenodo 10.5281/zenodo.18041245](https://doi.org/10.5281/zenodo.18041245) |
| OGLE-IV LMC RR Lyrae | Independent periods and ephemerides ([Soszyński et al. 2016](https://ui.adsabs.harvard.edu/abs/2016AcA....66..131S)) | [OGLE](https://ogle.astrouw.edu.pl) |
| Catalogue of Variable Stars in Galactic Globular Clusters | M13 variables ([Clement et al. 2001](https://ui.adsabs.harvard.edu/abs/2001AJ....122.2587C)) | [C. Clement's catalogue](https://www.astro.utoronto.ca/~cclement/cat/) |

Downloaded data lives in `data/`, `store*/` and `out/`, none of which is tracked by git.

---

## Related projects and further reading

These projects informed this one, and the engine builds on several of them.

**Roman software and documentation**

- [romancal](https://github.com/spacetelescope/romancal): the official Roman calibration
  pipeline that produces the L2 images used here.
- [roman_datamodels](https://github.com/spacetelescope/roman_datamodels): Roman's ASDF data
  models.
- [romanisim](https://github.com/spacetelescope/romanisim): the Roman image simulator.
- [stpsf](https://github.com/spacetelescope/stpsf): Roman and JWST PSF models.
- [roman_notebooks](https://github.com/spacetelescope/roman_notebooks): STScI's tutorials for
  Roman data.
- [Roman documentation (RDox)](https://roman-docs.stsci.edu): the instrument, surveys, data
  products and the Research Nexus.

**Image processing and photometry**

- [Astropy](https://github.com/astropy/astropy) and
  [photutils](https://github.com/astropy/photutils): the core astronomy Python stack (WCS, FITS,
  Lomb–Scargle, aperture photometry).
- [SEP](https://github.com/sep-developers/sep) ([Barbary 2016](https://doi.org/10.21105/joss.00058)):
  Source Extractor ([Bertin & Arnouts 1996](https://ui.adsabs.harvard.edu/abs/1996A&AS..117..393B))
  as a library, used here for detection and apertures.
- Difference imaging:
  - [Alard & Lupton 1998](https://ui.adsabs.harvard.edu/abs/1998ApJ...503..325A) and
    [HOTPANTS](https://github.com/acbecker/hotpants) (kernel-matching DIA);
  - [ZOGY](https://ui.adsabs.harvard.edu/abs/2016ApJ...830...27Z) and
    [PyZOGY](https://github.com/dguevel/PyZOGY) (optimal subtraction);
  - [pyDIA](https://github.com/MichaelDAlbrow/pyDIA) (DIA for crowded microlensing fields).

  This engine's half-pixel reference takes a different route suited to Roman's undersampled
  pixels.
- [Rubin/LSST Science Pipelines](https://pipelines.lsst.io): a reference design for survey-scale
  differencing and alert production.

**Microlensing**

- [VBMicrolensing](https://github.com/valboz/VBMicrolensing): binary-lens magnification, used
  here ([Bozza 2010](https://ui.adsabs.harvard.edu/abs/2010MNRAS.408.2188B);
  [Bozza et al. 2018](https://ui.adsabs.harvard.edu/abs/2018MNRAS.479.5157B)).
- [MulensModel](https://github.com/rpoleski/MulensModel)
  ([Poleski & Yee 2019](https://ui.adsabs.harvard.edu/abs/2019A&C....26...35P)) and
  [pyLIMA](https://github.com/ebachelet/pyLIMA)
  ([Bachelet et al. 2017](https://ui.adsabs.harvard.edu/abs/2017AJ....154..203B)): widely used
  microlensing modelling packages, and good references for parallax and finite-source fits
  (step 3b).
- Reviews:
  - [Gaudi 2012](https://ui.adsabs.harvard.edu/abs/2012ARA&A..50..411G), "Microlensing Surveys
    for Exoplanets";
  - [Paczyński 1986](https://ui.adsabs.harvard.edu/abs/1986ApJ...304....1P), the founding paper;
  - [Mróz et al. 2017](https://ui.adsabs.harvard.edu/abs/2017Natur.548..183M) on free-floating
    planets.

**Time series and transits**

- [Lightkurve](https://github.com/lightkurve/lightkurve): Kepler and TESS light-curve tools, a
  model for the planned transit search.
- [Box Least Squares](https://ui.adsabs.harvard.edu/abs/2002A&A...391..369K) (Kovács et al.
  2002, in Astropy).

**Survey design and yields**

- [ROTAC final report](https://arxiv.org/abs/2505.10574): the adopted survey definitions.
- [Penny et al. 2019](https://ui.adsabs.harvard.edu/abs/2019ApJS..241....3P),
  [Johnson et al. 2020](https://ui.adsabs.harvard.edu/abs/2020AJ....160..123J) and
  [Wilson et al. 2023](https://arxiv.org/abs/2305.16204): predicted yields of bound,
  free-floating and transiting planets.

---

## Limitations

- **Research prototype.** Thresholds were calibrated on simulations and are being re-checked on
  real data. Results are candidates, not confirmed discoveries.
- **No real planet data yet.** No public Roman data has the days-to-weeks microlensing cadence.
  The first GBTDS season is planned for early 2027.
- **Saturation.** In program 1055's F146 exposures, stars brighter than about V ≈ 15 saturate
  (e.g. M13's RR Lyrae). Their light curves need their wings or unsaturated reads (planned).
- **Physical parameters.** Planet masses and distances need θ_E and parallax, which are not yet
  implemented. Microlensing never measures planet radii.
- **Scale.** The design processes one image at a time and in parallel. Whole-survey runs need
  cloud allocations, and survey-scale outputs need the compact-output redesign in
  [PLAN.md](PLAN.md).

See [docs/REFERENCE.md#known-limits](docs/REFERENCE.md#known-limits) for the full list.

---

## Contributing

Issues and pull requests are welcome, especially:

- validation against other catalogues, such as OGLE, KMTNet and Gaia variables;
- Roman-specific photometry improvements: undersampled PSFs and saturated stars;
- microlensing parallax and finite-source modelling.

Please keep the project's rules:

- free data and compute only;
- every new method scored against truth or an independent catalogue;
- results documented in `docs/REFERENCE.md`.

---

## Citing and acknowledgements

If this code helps your work, please cite it with [CITATION.cff](CITATION.cff) (GitHub's "Cite
this repository" button).

This work uses data from the Nancy Grace Roman Space Telescope, obtained from the Mikulski
Archive for Space Telescopes (MAST) at the Space Telescope Science Institute, which is operated
by the Association of Universities for Research in Astronomy, Inc., under NASA contract. See
STScI's
[Roman acknowledgement and citation guidelines](https://roman-docs.stsci.edu) for the wording
required in publications. It also uses:

- the OpenUniverse2024 simulations;
- the 2018 Roman Microlensing Data Challenge;
- the OGLE-IV variable-star catalogues;
- Christine Clement's catalogue of variable stars in globular clusters;
- the open-source packages listed above.

This is an independent student project. It is not affiliated with or endorsed by NASA, STScI or
the Roman project.

## License

[BSD 3-Clause](LICENSE) © 2026 James Grappe
