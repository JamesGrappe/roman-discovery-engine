"""Source detection, photometry and postage stamps for one exposure."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import sep

from roman_engine.config import ExtractConfig
from roman_engine.cutouts import dilate, inside_mask, stamp
from roman_engine.image import Exposure

F16_MAX = float(np.finfo(np.float16).max)
KRON_FACTOR = 2.5
KRON_MIN_RADIUS = 3.5  # SExtractor's PHOT_AUTOPARAMS minimum, in units of (a, b)

sep.set_extract_pixstack(2_000_000)
sep.set_sub_object_limit(4096)


@dataclass(frozen=True, slots=True)
class Detections:
    columns: dict[str, np.ndarray]
    stamps: np.ndarray
    """(n, size, size) float16: background-subtracted pixels divided by ``noise_rms``."""
    neighbor_masks: np.ndarray
    """(n, size, size) bool: pixels in another detected source's (dilated) segment."""
    noise_rms: float
    n_edge: int
    """Detections dropped because their stamp would cross the image edge."""


def bright_halo_flags(
    x: np.ndarray, y: np.ndarray, flux_sn: np.ndarray, cfg: ExtractConfig
) -> tuple[np.ndarray, np.ndarray]:
    """(bright_source, near_bright) for detections in one exposure. ``near_bright`` marks
    detections within the halo radius of a bright source other than themselves: diffraction
    spikes, halo structure and objects sitting on it."""
    bright = flux_sn >= cfg.bright_flux_sn
    b = np.flatnonzero(bright)
    radius = cfg.halo_r0_px * np.sqrt(flux_sn[b] / cfg.halo_f0_sn)
    d = np.hypot(x[:, None] - x[b][None], y[:, None] - y[b][None])
    near = ((d < radius[None]) & (np.arange(len(x))[:, None] != b[None])).any(axis=1)
    return bright, near


@dataclass(frozen=True, slots=True)
class Segmentation:
    data: np.ndarray
    """Background-subtracted science pixels."""
    mask: np.ndarray
    rms: float
    objs: np.ndarray
    """Every sep detection, including those too near the edge to keep."""
    seg: np.ndarray
    keep: np.ndarray
    """Detections whose stamp lies inside the image: the catalogue rows, in order."""

    @property
    def own_label(self) -> np.ndarray:
        """Segment label of each kept detection (sep labels segments 1..n in catalogue order)."""
        return np.flatnonzero(self.keep) + 1


def segment(exp: Exposure, cfg: ExtractConfig) -> Segmentation:
    """Background, detection and segmentation map. Deterministic: rerunning it on the same
    image reproduces the catalogue rows exactly (``roman-widestamps`` relies on this)."""
    mask = exp.dq != 0
    bkg = sep.Background(exp.sci, mask=mask)
    data = exp.sci - bkg.back()
    rms = float(bkg.globalrms)
    objs, seg = sep.extract(
        data, cfg.thresh_sigma, err=rms, mask=mask, minarea=cfg.minarea, segmentation_map=True
    )
    keep = inside_mask(objs["x"], objs["y"], data.shape, cfg.stamp)
    return Segmentation(data=data, mask=mask, rms=rms, objs=objs, seg=seg, keep=keep)


def neighbour_masks(seg_stamps: np.ndarray, own_label: np.ndarray, dilate_px: int) -> np.ndarray:
    """(n, h, w) bool: pixels in another source's segment, dilated, never the source's own."""
    own = seg_stamps == own_label[:, None, None]
    return dilate((seg_stamps != 0) & ~own, dilate_px) & ~own


def detect(exp: Exposure, cfg: ExtractConfig) -> Detections:
    sg = segment(exp, cfg)
    data, mask, rms, objs, seg, keep = sg.data, sg.mask, sg.rms, sg.objs, sg.seg, sg.keep
    # Halo flags use every detection, including bright stars too near the edge to keep.
    bright, near_bright = bright_halo_flags(objs["x"], objs["y"], objs["flux"] / rms, cfg)
    o = objs[keep]
    x, y, a, b = o["x"], o["y"], o["a"], o["b"]
    # sep stores theta as float32; float32(pi/2) = 1.5707963705 exceeds float64 pi/2, and sep's
    # own aperture functions then reject it ("invalid aperture parameters"). Seen on a 1-px-wide
    # vertical detection in RomanWAS H158 visit 776 SCA 8.
    theta = np.clip(o["theta"].astype(np.float64), -np.pi / 2, np.pi / 2)

    kron, kron_flag = sep.kron_radius(data, x, y, a, b, theta, 6.0, mask=mask)
    r_auto = np.maximum(KRON_FACTOR * kron, KRON_MIN_RADIUS)
    flux_auto, flux_auto_err, auto_flag = sep.sum_ellipse(
        data, x, y, a, b, theta, r_auto, err=rms, mask=mask, subpix=1
    )

    stamps = np.empty((len(o), cfg.stamp, cfg.stamp), dtype=np.float32)
    seg_stamps = np.empty((len(o), cfg.stamp, cfg.stamp), dtype=seg.dtype)
    for i, (xi, yi) in enumerate(zip(x, y, strict=True)):
        stamps[i] = stamp(data, float(xi), float(yi), cfg.stamp)
        seg_stamps[i] = stamp(seg, float(xi), float(yi), cfg.stamp)
    stamps /= rms
    neighbor_masks = neighbour_masks(seg_stamps, sg.own_label, cfg.mask_dilate_px)
    clipped = np.abs(stamps).max(axis=(1, 2), initial=0.0) > F16_MAX

    ra, dec = exp.wcs.pixel_to_world_values(x, y)
    columns = {
        "x": x,
        "y": y,
        "ra": np.asarray(ra),
        "dec": np.asarray(dec),
        "a": a,
        "b": b,
        "theta": theta,
        "npix": o["npix"].astype(np.int32),
        "peak_sn": o["peak"] / rms,
        "flux_iso": o["flux"],
        "flux_auto": flux_auto,
        "flux_auto_err": flux_auto_err,
        "snr_auto": flux_auto / flux_auto_err,
        "kron_radius": kron,
        "sep_flags": (o["flag"] | kron_flag | auto_flag).astype(np.int16),
        "truncated": r_auto * a > cfg.stamp / 2,
        "stamp_clipped": clipped,
        "neighbor_mask_frac": neighbor_masks.mean(axis=(1, 2)),
        "bright_source": bright[keep],
        "near_bright": near_bright[keep],
    }
    return Detections(
        columns=columns,
        stamps=np.clip(stamps, -F16_MAX, F16_MAX).astype(np.float16),
        neighbor_masks=neighbor_masks,
        noise_rms=rms,
        n_edge=int((~keep).sum()),
    )
