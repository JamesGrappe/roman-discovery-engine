"""Pipeline parameters. Anything that changes a store's content is recorded in its manifest."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ExtractConfig:
    thresh_sigma: float = 3.0
    minarea: int = 5
    stamp: int = 64
    match_radius_px: float = 2.0
    mask_dilate_px: int = 2
    bright_flux_sn: float = 1e5
    """Isophotal flux (noise units) above which a source counts as bright: on the
    OpenUniverse H158 sims, only saturated stars this bright throw spike detections."""
    halo_r0_px: float = 130.0
    halo_f0_sn: float = 6.7e5
    """Halo radius R = halo_r0_px * sqrt(flux / halo_f0_sn): calibrated on visits 4907+4908,
    where it flags 3.8% of detections and 79% of truth-unmatched (spurious) ones."""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
