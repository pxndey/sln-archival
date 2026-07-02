"""Build a split-half pseudo-2-session dataset from one iblsorter sort.

Splits ONE Steinmetz session's KS+bombcell sort into two pseudo-sessions
("half1" and "half2") at the recording midpoint, so the existing UnitMatchPy
pipeline can be run across them as a sanity check (same units split by time
should be 1-to-1 matchable).

For each unit (indexed by phy_clusterID, which equals the cluster_group.tsv
row index in our bombcell-py output), this script:
  - filters the unit's spikes into half1 / half2 by sample-time midpoint,
  - within each half, splits the unit's spikes into two equal-time quarters,
    averages the raw waveforms in each quarter, and writes a per-unit
    Unit{N}_RawSpikes.npy of shape (n_time=82, n_channels=384, 2) — matching
    the per-unit format MATLAB bombcell emitted for AL036, which UnitMatchPy
    consumes via ``custom_raw_waveform_paths``.

Output layout per half (mirrors a fresh KS+bombcell sort):
    {out_root}/half{1,2}/
      ├── spike_times.npy             (filtered to that half, 0-based within-half)
      ├── spike_clusters.npy          (filtered, ints 0..n_units-1)
      ├── templates.npy               (symlink — same templates for both halves)
      ├── channel_positions.npy       (symlink)
      ├── channel_map.npy             (symlink)
      ├── params.py                   (symlink)
      ├── cluster_group.tsv           (symlink — same per-unit good/mua label)
      └── qMetrics/RawWaveforms/Unit{N}_RawSpikes.npy   (newly extracted)

Usage
-----
    python build_split_half.py --session dataset1_p1 \
        [--n-spikes-per-quarter 500] [--n-time 82] [--n-pre 20]
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT.parent / "01_localization" / "code"))

import config as cfg

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--session", default="dataset1_p1", choices=cfg.SESSIONS)
    p.add_argument("--n-time", type=int, default=82,
                   help="Spike window length in samples (matches bombcell spike_width=82).")
    p.add_argument("--n-pre", type=int, default=20,
                   help="Samples before peak (bombcell waveform_baseline_window_start ≈ 21).")
    p.add_argument("--n-spikes-per-quarter", type=int, default=500,
                   help="Cap spikes used per (unit, quarter) when averaging.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-root", default=None,
                   help="Default: 03_preloc-unitmatch/{session}_splithalf/")
    return p.parse_args()


def _symlink(src: Path, dst: Path):
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src)


def _avg_waveform(memmap, sample_indices: np.ndarray, n_pre: int, n_time: int,
                  n_chan_total: int, n_chan_keep: int) -> np.ndarray:
    """Average raw waveforms (int16) at the given sample_indices.

    Returns shape (n_time, n_chan_keep) float32. Drops the last (sync) channel.
    """
    if len(sample_indices) == 0:
        return np.zeros((n_time, n_chan_keep), dtype=np.float32)
    acc = np.zeros((n_time, n_chan_keep), dtype=np.float64)
    n_used = 0
    for s in sample_indices:
        s_start = int(s) - n_pre
        s_end = s_start + n_time
        if s_start < 0 or s_end > memmap.shape[0]:
            continue
        chunk = memmap[s_start:s_end, :n_chan_keep]   # (n_time, n_chan_keep), int16
        acc += chunk
        n_used += 1
    if n_used == 0:
        return np.zeros((n_time, n_chan_keep), dtype=np.float32)
    return (acc / n_used).astype(np.float32)


def main():
    args = parse_args()
    session = args.session

    ks_dir = cfg.iblsorter_ks_dir(session)
    bin_path = cfg.raw_bin_path(session)
    if args.out_root is None:
        out_root = ROOT / f"{session}_splithalf"
    else:
        out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    log.info("=" * 60)
    log.info("build_split_half  |  %s", session)
    log.info("  ks_dir   = %s", ks_dir)
    log.info("  bin      = %s", bin_path)
    log.info("  out_root = %s", out_root)
    log.info("=" * 60)

    spike_times = np.load(ks_dir / "spike_times.npy").reshape(-1).astype(np.int64)
    spike_clusters = np.load(ks_dir / "spike_clusters.npy").reshape(-1).astype(np.int64)
    n_spikes = len(spike_times)
    n_units = int(spike_clusters.max()) + 1
    log.info("KS: %d spikes, %d units (max cluster id = %d)", n_spikes, n_units, n_units - 1)

    # Recording shape — SpikeGLX int16 row-major, 385 channels (384 AP + 1 sync).
    n_chan_bin = cfg.N_CHAN_BIN          # 385
    n_chan_keep = cfg.N_CHAN_TOTAL       # 384 AP only
    fsize = bin_path.stat().st_size
    n_total_samples = fsize // (n_chan_bin * 2)
    log.info("Recording: %d total samples (%.1f s @ %.0f Hz)  |  %d AP ch + 1 sync",
             n_total_samples, n_total_samples / cfg.FS, cfg.FS, n_chan_keep)
    midpoint = n_total_samples // 2
    log.info("Midpoint sample = %d  (half1: 0..%d   half2: %d..%d)",
             midpoint, midpoint, midpoint, n_total_samples)

    rng = np.random.default_rng(args.seed)

    # Memory-map the raw .bin
    log.info("Memory-mapping bin (will not load into RAM)…")
    memmap = np.memmap(bin_path, dtype=np.int16, mode="r",
                       shape=(n_total_samples, n_chan_bin))

    # ---- assemble half1 / half2 dirs ----
    for half_idx, (lo, hi) in enumerate([(0, midpoint), (midpoint, n_total_samples)], start=1):
        half_dir = out_root / f"half{half_idx}"
        wf_dir = half_dir / "qMetrics" / "RawWaveforms"
        wf_dir.mkdir(parents=True, exist_ok=True)

        log.info("--- half%d  samples [%d, %d) ---", half_idx, lo, hi)

        # Symlink shared session-level files into the half dir.
        for name in ("templates.npy", "channel_positions.npy", "channel_map.npy",
                     "params.py", "cluster_group.tsv"):
            src = ks_dir / name
            if src.exists():
                _symlink(src, half_dir / name)
            else:
                log.warning("  missing %s in ks_dir", name)

        # Filtered + offset-shifted spike arrays (so each half starts at sample 0).
        in_half = (spike_times >= lo) & (spike_times < hi)
        st_half = (spike_times[in_half] - lo).astype(np.uint64)
        sc_half = spike_clusters[in_half].astype(np.uint32)
        np.save(half_dir / "spike_times.npy", st_half)
        np.save(half_dir / "spike_clusters.npy", sc_half)
        log.info("  spikes in half: %d  (%.1f%% of total)",
                 len(st_half), 100 * len(st_half) / n_spikes)

        # Per-unit split-half-of-half waveform extraction.
        # Within this half, split each unit's spikes into two equal-time
        # quarters and average each quarter → (n_time, n_chan, 2).
        t0 = time.time()
        n_units_with_spikes = 0
        for u in range(n_units):
            u_spikes = spike_times[in_half & (spike_clusters == u)]
            if len(u_spikes) > 0:
                n_units_with_spikes += 1
            # split this unit's spikes by their median time within the half
            if len(u_spikes) >= 2:
                med = np.median(u_spikes)
                q1 = u_spikes[u_spikes < med]
                q2 = u_spikes[u_spikes >= med]
            else:
                q1 = u_spikes
                q2 = u_spikes  # degenerate case — same waveform twice
            # subsample
            if len(q1) > args.n_spikes_per_quarter:
                q1 = rng.choice(q1, args.n_spikes_per_quarter, replace=False)
            if len(q2) > args.n_spikes_per_quarter:
                q2 = rng.choice(q2, args.n_spikes_per_quarter, replace=False)
            w1 = _avg_waveform(memmap, q1, args.n_pre, args.n_time, n_chan_bin, n_chan_keep)
            w2 = _avg_waveform(memmap, q2, args.n_pre, args.n_time, n_chan_bin, n_chan_keep)
            wf = np.stack([w1, w2], axis=-1).astype(np.float32)   # (n_time, n_chan, 2)
            np.save(wf_dir / f"Unit{u}_RawSpikes.npy", wf)
            if (u + 1) % 200 == 0:
                log.info("  unit %4d / %d   (%.1f s elapsed)", u + 1, n_units, time.time() - t0)
        log.info("  wrote %d Unit*_RawSpikes.npy  |  units with spikes in half: %d  |  wall=%.1f s",
                 n_units, n_units_with_spikes, time.time() - t0)

    log.info("DONE  |  %s  →  %s", session, out_root)


if __name__ == "__main__":
    main()
