"""Pre-warm the per-run prediction cache.

For a given (run_name, H5_PATH), runs the model over all spikes and
saves `runs/<run>/predictions__<stem>.npy` (full corrected GLOBAL xyz,
shape (N, 3) float32). Subsequent calls to `model_corrected_y` (used
by every comparison plot script) skip inference and load the cache —
saves ~5 min GPU per script invocation.

The cache write is also done automatically by `model_corrected_y` on
first inference, so calling this is only useful when you want to
batch-warm caches up front (e.g. before fanning out plots).
"""
from __future__ import annotations
import argparse, os, sys, time
from pathlib import Path

import torch
import numpy as np
import h5py

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

THIS = Path(__file__).resolve().parent
ROOT = THIS.parent
sys.path.insert(0, str(THIS))
sys.path.insert(0, str(ROOT))

import config as cfg                                                    # noqa
from plot_anchor_tracks_e2e import (model_corrected_y,                  # noqa
                                     all_spikes_index_npy)


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True,
                    help="run dir under runs/ to cache "
                         "(e.g. exp03a_head_plus_last_dataset1_p1_50ep)")
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--force", action="store_true",
                    help="re-run inference even if cache exists")
    args = ap.parse_args()

    rdir = ROOT / "runs" / args.run_name
    if not (rdir / "best_model.pt").exists():
        raise SystemExit(f"missing checkpoint: {rdir/'best_model.pt'}")

    cache = rdir / f"predictions__{cfg.H5_PATH.stem}.npy"
    if cache.exists() and not args.force:
        arr = np.load(cache, mmap_mode="r")
        log(f"cache exists: {cache} shape={arr.shape}; pass --force to redo")
        return
    if args.force and cache.exists():
        cache.unlink()
        log(f"removed existing cache: {cache}")

    with h5py.File(cfg.H5_PATH, "r") as f:
        N = int(f["sample_index"].shape[0])
    log(f"H5={cfg.H5_PATH.name}  N={N:,}  run={args.run_name}")

    scratch_idx = cfg.SPLITS_DIR / "_all_for_e2e_plot.npy"
    all_spikes_index_npy(scratch_idx, N)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device={device}")
    xyz, anchor_bin, ep = model_corrected_y(
        rdir, N, args.batch_size, args.num_workers, device, scratch_idx,
        return_full=True)
    log(f"DONE  anchor={anchor_bin} ep={ep} shape={xyz.shape} "
        f"size={xyz.nbytes/1e6:.1f} MB")


if __name__ == "__main__":
    main()
