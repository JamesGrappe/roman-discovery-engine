"""Train / held-out split for learned embeddings: a contiguous sky region, so that held-out
objects and their repeat observations are never seen in training."""

from __future__ import annotations

import numpy as np

HOLDOUT_FRACTION = 0.3


def holdout_mask(dec_deg: np.ndarray, fraction: float = HOLDOUT_FRACTION) -> np.ndarray:
    """The lowest-declination ``fraction`` of detections."""
    return dec_deg < np.quantile(dec_deg, fraction)
