"""Anomaly scores relative to an object's peers in S/N and size.

``anomaly_rel`` (index.py) compares an object with its embedding neighbourhood, but the bright,
large end of the population is thin everywhere in embedding space, so ordinary big bright
galaxies rank as outliers: on the wide store 72% of the top 100 ``anomaly_rel`` galaxies
(S/N >= 20) are in the brightest 10%. ``anomaly_peer`` instead asks how unusual the score is
*for an object of that S/N and size*: objects are split into PEER_SNR_BINS equal-count S/N bins,
each into PEER_SIZE_BINS equal-count bins of sqrt(a b), and the score is the robust z of
log ``anomaly_rel`` within its bin:

    anomaly_peer = (log rel - median_bin) / (1.4826 MAD_bin)

``roman-index`` writes it into ``scores.parquet`` (``--peers-only`` adds it to existing scores).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from roman_engine.store import Store

PEER_SNR_BINS = 10
PEER_SIZE_BINS = 10
MAD_TO_SIGMA = 1.4826
REL_FLOOR = 1e-3
"""Lower clip for anomaly_rel before the log. A few dozen objects have (float32) zero or slightly
negative neighbour distances (near-duplicate vectors), so their ratio is meaningless; they are
the least anomalous objects there are."""


def log_rel(rel: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(rel, REL_FLOOR))


@dataclass(frozen=True)
class PeerModel:
    """Bin edges and per-bin location/scale of log anomaly_rel."""

    snr_edges: np.ndarray  # (PEER_SNR_BINS - 1,)
    size_edges: np.ndarray  # (PEER_SNR_BINS, PEER_SIZE_BINS - 1)
    centre: np.ndarray  # (n_bins,)
    scale: np.ndarray  # (n_bins,)

    def bins(self, snr: np.ndarray, size: np.ndarray) -> np.ndarray:
        s = np.searchsorted(self.snr_edges, snr, side="right")
        z = np.empty(len(snr), dtype=np.int64)
        for b in range(PEER_SNR_BINS):
            sel = s == b
            z[sel] = np.searchsorted(self.size_edges[b], size[sel], side="right")
        return s * PEER_SIZE_BINS + z

    def score(self, rel: np.ndarray, snr: np.ndarray, size: np.ndarray) -> np.ndarray:
        b = self.bins(snr, size)
        return (log_rel(rel) - self.centre[b]) / self.scale[b]


def fit(rel: np.ndarray, snr: np.ndarray, size: np.ndarray) -> PeerModel:
    q = np.linspace(0.0, 1.0, PEER_SNR_BINS + 1)[1:-1]
    snr_edges = np.quantile(snr, q)
    s = np.searchsorted(snr_edges, snr, side="right")
    qz = np.linspace(0.0, 1.0, PEER_SIZE_BINS + 1)[1:-1]
    size_edges = np.stack([np.quantile(size[s == b], qz) for b in range(PEER_SNR_BINS)])
    model = PeerModel(snr_edges, size_edges, np.empty(0), np.empty(0))
    b = model.bins(snr, size)
    lr = log_rel(rel)
    n_bins = PEER_SNR_BINS * PEER_SIZE_BINS
    centre, scale = np.empty(n_bins), np.empty(n_bins)
    for k in range(n_bins):
        v = lr[b == k]
        centre[k] = np.median(v)
        scale[k] = MAD_TO_SIGMA * np.median(np.abs(v - centre[k]))
    return PeerModel(snr_edges, size_edges, centre, scale)


def peer_inputs(store: Store, band: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(det_id, snr_auto, sqrt(a b)) for one band, in det_id order."""
    objs = store.band_objects(band, ["snr_auto", "a", "b"])
    size = np.sqrt(objs["a"].to_numpy() * objs["b"].to_numpy())
    return objs["det_id"].to_numpy(), objs["snr_auto"].to_numpy(), size
