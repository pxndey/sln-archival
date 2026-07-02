"""H5-backed bin-indexed dataset for SLN ↔ DREDGE iterative training.

Loads the full H5 into RAM at __init__ (mirroring 05_thiago-e2e/dataset.py;
~8.4 GB for cropped waveforms + ~100 MB for metadata). Pre-computes the
spike→bin index so a sampler can yield contiguous spans of B time bins and
the bin-mate spike indices in O(1).

The bin grid is fixed at BIN_S seconds (=1 s for the canonical pipeline).
Bin split (train/val) is over BINS, not spikes — the loss is self-supervised
so the train/val partition is a time partition.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch

import config as cfg


@dataclass
class BinGrouping:
    n_bins: int
    bin_s: float
    spikes_per_bin: list[np.ndarray]  # length n_bins; each is (k_t,) int64
    spike_to_bin: np.ndarray          # (N,) int64
    valid_bins: np.ndarray            # (n_bins,) bool — ≥ MIN_BIN_SPIKES


class H5InMemory:
    """Holds all in-RAM arrays we need to drive SLN training and DREDGE."""

    def __init__(self, h5_path: Path, input_field: str = "waveforms"):
        self.h5_path = Path(h5_path)
        self.input_field = input_field
        self._load()

    def _load(self):
        with h5py.File(self.h5_path, "r") as f:
            self.fs = float(f.attrs["fs"])
            sample_index_full = f["sample_index"][:].astype(np.int64)
            shank_full        = f["shank"][:].astype(np.int8)
            cutoff = int(cfg.MAX_TIME_S * self.fs)
            keep = np.where((sample_index_full < cutoff) &
                            (shank_full == cfg.SHANK))[0]
            self.sample_index    = sample_index_full[keep]
            self.peak_channel    = f["peak_channel"][:][keep].astype(np.int64)
            self.amplitude       = f["amplitude"][:][keep].astype(np.float32)
            self.centroid        = f["centroid"][:][keep].astype(np.float32)
            self.xyz_local_tpca  = f["xyz_local_tpca"][:][keep].astype(np.float32)
            self.xyz_global_tpca = f["xyz_global_tpca"][:][keep].astype(np.float32)
            # Cropped waveforms — (N, 10, 90), dropping the unused 70 % of bytes.
            self.waveforms = f[self.input_field][:, :, cfg.CROP_LO:cfg.CROP_HI] \
                              [keep].astype(np.float32, copy=True)
            self.n_spikes = int(keep.size)

        self.time_s = self.sample_index.astype(np.float64) / self.fs
        self.duration_s = float(self.sample_index.max() + 1) / self.fs \
                          if self.n_spikes else 0.0

    # ---------------------------------------------------------------- bin grid
    def group_by_bin(self, bin_s: float = cfg.BIN_S,
                     min_spikes: int = cfg.MIN_BIN_SPIKES) -> BinGrouping:
        n_bins = int(np.ceil(self.duration_s / bin_s))
        spike_to_bin = np.floor(self.time_s / bin_s).astype(np.int64)
        spike_to_bin = np.clip(spike_to_bin, 0, n_bins - 1)

        # Group spikes by bin via argsort + run-length encoding on sorted bin_id.
        order = np.argsort(spike_to_bin, kind="stable")
        sorted_b = spike_to_bin[order]
        change = np.concatenate(([0],
                                 np.where(np.diff(sorted_b) != 0)[0] + 1,
                                 [len(sorted_b)])).astype(np.int64)
        spikes_per_bin: list[np.ndarray] = [np.empty(0, dtype=np.int64)] * n_bins
        for a, b in zip(change[:-1], change[1:]):
            bin_id = int(sorted_b[a])
            spikes_per_bin[bin_id] = order[a:b].copy()

        valid = np.array([len(spikes_per_bin[b]) >= min_spikes
                          for b in range(n_bins)], dtype=bool)
        return BinGrouping(n_bins=n_bins, bin_s=bin_s,
                           spikes_per_bin=spikes_per_bin,
                           spike_to_bin=spike_to_bin,
                           valid_bins=valid)


# ---------------------------------------------------------------------------
# Bin-level train/val split (time-based, random)
# ---------------------------------------------------------------------------
def bin_split(n_bins: int, val_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (train_bins, val_bins) as int64 arrays, randomly sampled."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_bins)
    n_val = int(round(val_frac * n_bins))
    val = np.sort(perm[:n_val]).astype(np.int64)
    train = np.sort(perm[n_val:]).astype(np.int64)
    return train, val


# ---------------------------------------------------------------------------
# Batch sampler: yield contiguous spans of B bins from a candidate pool.
# Contiguous spans keep all in-batch pair separations within W=30 (default).
# ---------------------------------------------------------------------------
def iter_contiguous_bin_batches(candidate_bins: np.ndarray,
                                batch_bins: int,
                                shuffle: bool, seed: int):
    """Yield int64 arrays of length `batch_bins`, each a contiguous run."""
    cand = np.asarray(candidate_bins, dtype=np.int64)
    if cand.size < batch_bins:
        return
    # Use absolute bin indices; check that the span in original-time is also
    # contiguous-enough (no gap > batch_bins between sampled bins). We just
    # take batch_bins consecutive entries in the sorted candidate list.
    n_starts = cand.size - batch_bins + 1
    starts = np.arange(n_starts)
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(starts)
    for s in starts:
        yield cand[s:s + batch_bins]


# ---------------------------------------------------------------------------
# Build a single batch tensor dict from spike indices
# ---------------------------------------------------------------------------
def build_batch(mem: H5InMemory,
                grouping: BinGrouping,
                bin_indices: np.ndarray,
                centroid_mean: np.ndarray,
                centroid_std: np.ndarray,
                gl_baseline: np.ndarray | None,
                device: torch.device) -> dict:
    """Gather all spikes from `bin_indices`. Returns tensors on `device`.

    bin_indices: (B,) absolute bin ids in [0, n_bins).
    Returns dict with:
      waveforms   (N, 10, 90)  float32
      centroid_xy_normed  (N, 2) float32
      centroid_xyz (N, 3)  float32  for GL = local + centroid
      time_s      (N,)     float32
      bin_local   (N,)     int64    — index in 0..B-1
      bin_abs     (N,)     int64    — absolute bin id
      n_spikes_per_bin (B,) int64
      gl_baseline (N, 3)   float32 or None
    """
    spike_lists = [grouping.spikes_per_bin[int(b)] for b in bin_indices]
    counts = np.array([len(s) for s in spike_lists], dtype=np.int64)
    if counts.sum() == 0:
        return {"empty": True, "n_spikes_per_bin": counts}
    spike_idx = np.concatenate(spike_lists)
    bin_local = np.repeat(np.arange(len(bin_indices), dtype=np.int64), counts)
    bin_abs   = np.repeat(np.asarray(bin_indices, dtype=np.int64), counts)

    waves = mem.waveforms[spike_idx]
    cen   = mem.centroid[spike_idx]
    t     = mem.time_s[spike_idx].astype(np.float32)

    cen_xy_norm = (cen[:, :2] - centroid_mean.astype(np.float32)) \
                  / centroid_std.astype(np.float32)

    out = {
        "waveforms":   torch.from_numpy(waves).to(device, non_blocking=True),
        "centroid_xy_normed": torch.from_numpy(cen_xy_norm).to(device, non_blocking=True),
        "centroid_xyz": torch.from_numpy(cen).to(device, non_blocking=True),
        "time_s":      torch.from_numpy(t).to(device, non_blocking=True),
        "bin_local":   torch.from_numpy(bin_local).to(device, non_blocking=True),
        "bin_abs":     torch.from_numpy(bin_abs).to(device, non_blocking=True),
        "spike_idx":   torch.from_numpy(spike_idx).to(device, non_blocking=True),
        "n_spikes_per_bin": torch.from_numpy(counts).to(device, non_blocking=True),
        "empty": False,
    }
    if gl_baseline is not None:
        out["gl_baseline"] = torch.from_numpy(gl_baseline[spike_idx]) \
                                  .to(device, non_blocking=True)
    return out
