"""Reader for the 2018 Roman (WFIRST) Microlensing Data Challenge (Zenodo 10.5281/zenodo.18041245).

293 simulated light curves (``lc/ulwdc1_NNN_<band>.txt``: BJD, magnitude, error) and an answer
key (``Answers/master_file.txt``), whose rows carry the simulated class as a token:

    dcnormffp  single lens (the lens mass is in the planet-mass column; < 13 Jupiter masses
               is a free-floating planet)
    ombin      stellar binary lens
    omcassan   star with a bound planet
    dccv       cataclysmic variable (not microlensing)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from roman_engine.microlensing import LightCurve, mag_to_flux

CLASSES = {"dcnormffp": "single", "ombin": "binary", "omcassan": "planet", "dccv": "cv"}
FFP_MAX_MSUN = 0.0124
"""13 Jupiter masses."""
COL_U0, COL_T0, COL_TE, COL_MP, COL_Q, COL_S = 30, 32, 33, 42, 46, 47
"""0-based columns of the master file (Answers/wfirstColumnNumbers.txt) after removing the '|'
separators' effect: the file's own numbering counts them, and so does this."""
BANDS = ("W149", "Z087")


@dataclass(frozen=True)
class Truth:
    number: int
    kind: str  # single, ffp, binary, planet, cv
    t0: float
    u0: float
    te: float
    q: float
    s: float


def load_event(root: Path, number: int) -> dict[str, LightCurve]:
    bands = {}
    for b in BANDS:
        t, mag, err = np.loadtxt(root / "lc" / f"ulwdc1_{number:03d}_{b}.txt", unpack=True)
        flux, ferr = mag_to_flux(mag, err)
        bands[b] = LightCurve(t - 2_450_000.0, flux, ferr)
    return bands


def load_truth(root: Path) -> list[Truth]:
    out = []
    for line in (root / "Answers" / "master_file.txt").read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        tok = line.split()
        kind = CLASSES[next(x for x in tok if x in CLASSES)]
        if kind == "single" and float(tok[COL_MP]) < FFP_MAX_MSUN:
            kind = "ffp"
        out.append(
            Truth(
                number=int(tok[-1]),
                kind=kind,
                t0=float(tok[COL_T0]),
                u0=float(tok[COL_U0]),
                te=float(tok[COL_TE]),
                q=float(tok[COL_Q]),
                s=float(tok[COL_S]),
            )
        )
    return sorted(out, key=lambda t: t.number)
