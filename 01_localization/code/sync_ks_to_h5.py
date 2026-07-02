"""Sync iblsorter KS cluster IDs into the per-session H5 files.

For each completed iblsorter sort, fill the H5's existing ``ks_cluster_id``
dataset (currently uniformly ``-1`` from ``build_session_h5_detect.py``) by
matching each H5 spike's ``sample_index`` (from SI ``detect_peaks``) to the
nearest KS ``spike_times`` within a tolerance window. Spikes outside the
window stay at ``-1``.

Schema unchanged: only the existing ``ks_cluster_id`` values are overwritten.

Usage
-----
    python sync_ks_to_h5.py                              # all complete sessions
    python sync_ks_to_h5.py --session dataset1_p1
    python sync_ks_to_h5.py --tolerance-samples 30       # default 1 ms @ 30 kHz
    python sync_ks_to_h5.py --dry-run
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import config as cfg

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--session", default=None,
                   help="One session (default = every session with a complete iblsorter sort).")
    p.add_argument("--tolerance-samples", type=int, default=30,
                   help="Max sample offset between detect_peaks spike and KS spike (default 30 = 1 ms @ 30 kHz).")
    p.add_argument("--dry-run", action="store_true",
                   help="Compute the join but don't write back to the H5.")
    return p.parse_args()


def is_sort_complete(session: str) -> bool:
    ks = cfg.iblsorter_ks_dir(session)
    return ks.exists() and (ks / "spike_times.npy").exists() and (ks / "spike_clusters.npy").exists()


def load_ks(ks_dir: Path):
    """Return (spike_times, spike_clusters), sorted by time."""
    times = np.load(ks_dir / "spike_times.npy").astype(np.int64).reshape(-1)
    clusters = np.load(ks_dir / "spike_clusters.npy").astype(np.int64).reshape(-1)
    if not np.all(np.diff(times) >= 0):
        order = np.argsort(times, kind="stable")
        times = times[order]
        clusters = clusters[order]
    return times, clusters


def match_h5_to_ks(h5_si: np.ndarray, ks_times: np.ndarray,
                   ks_clusters: np.ndarray, tol: int) -> np.ndarray:
    """For each H5 sample_index, find the closest KS spike within ±tol samples.
    Returns an int64 array with the matched cluster id (or -1 if no match)."""
    n = len(h5_si)
    out = np.full(n, -1, dtype=np.int64)
    if len(ks_times) == 0:
        return out
    pos = np.searchsorted(ks_times, h5_si)
    pos_left = np.clip(pos - 1, 0, len(ks_times) - 1)
    pos_right = np.clip(pos, 0, len(ks_times) - 1)
    d_left = np.abs(h5_si.astype(np.int64) - ks_times[pos_left])
    d_right = np.abs(h5_si.astype(np.int64) - ks_times[pos_right])
    use_left = d_left <= d_right
    best_pos = np.where(use_left, pos_left, pos_right)
    best_d = np.where(use_left, d_left, d_right)
    matched_mask = best_d <= tol
    out[matched_mask] = ks_clusters[best_pos[matched_mask]]
    return out


def sync_one(session: str, tol: int, dry_run: bool):
    h5_path = cfg.session_h5_path(session)
    ks_dir = cfg.iblsorter_ks_dir(session)
    log.info("=" * 60)
    log.info("sync_ks_to_h5  |  %s", session)
    log.info("  ks_dir = %s", ks_dir)
    log.info("  h5     = %s", h5_path)
    if not h5_path.exists():
        log.warning("  H5 missing — skip"); return
    if not is_sort_complete(session):
        log.warning("  iblsorter sort incomplete — skip"); return

    t0 = time.time()
    ks_times, ks_clusters = load_ks(ks_dir)
    log.info("  KS: %d spikes, %d unique clusters",
             len(ks_times), len(np.unique(ks_clusters)))

    mode = "r" if dry_run else "r+"
    with h5py.File(h5_path, mode) as h:
        if "ks_cluster_id" not in h:
            log.error("  ks_cluster_id dataset missing from H5 — abort"); return
        if "sample_index" not in h:
            log.error("  sample_index dataset missing from H5 — abort"); return
        si = h["sample_index"][:]
        n_h5 = len(si)
        log.info("  H5: %d spikes (sample_index range %d…%d)",
                 n_h5, int(si.min()), int(si.max()))

        matched = match_h5_to_ks(si, ks_times, ks_clusters, tol)
        n_matched = int((matched >= 0).sum())
        log.info("  matched %d / %d H5 spikes (%.2f%%)  unmatched=%d",
                 n_matched, n_h5, 100 * n_matched / n_h5, n_h5 - n_matched)

        if dry_run:
            log.info("  --dry-run: skipping write")
            return

        ds = h["ks_cluster_id"]
        if ds.shape != matched.shape:
            log.error("  ks_cluster_id shape %s ≠ matched %s — abort",
                      ds.shape, matched.shape); return
        ds[:] = matched

    log.info("  wrote ks_cluster_id  |  wall=%.1fs", time.time() - t0)


def main():
    args = parse_args()
    candidates = [args.session] if args.session else cfg.SESSIONS
    sessions = [s for s in candidates if is_sort_complete(s)]
    skipped = [s for s in candidates if s not in sessions]
    log.info("Will sync %d session(s); skipping %d (no complete sort): %s",
             len(sessions), len(skipped), skipped)
    for s in sessions:
        sync_one(s, args.tolerance_samples, args.dry_run)


if __name__ == "__main__":
    main()
