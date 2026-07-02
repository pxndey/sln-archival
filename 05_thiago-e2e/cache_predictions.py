"""Cache per-run model predictions to .npy so plot scripts don't need GPU.

For each --run, runs the trained model over all spikes in cfg.H5_PATH and
saves the corrected GLOBAL xyz (B, 3) float32 to:

    runs/<run_name>/predictions__<stem>.npy

`comparison/plot_anchor_tracks_e2e.py:model_corrected_y` checks for this
file first; if present, it loads the npy instead of re-running inference.
This collapses every downstream plot job from GPU-needing-with-inference
to CPU-only-with-matplotlib.

Submit per stem (one job runs all matching e2e runs for that stem):

    sbatch --export=ALL,H5_PATH=$H5_DIR/dataset1_p1.h5,\\
           RUNS="e2e_a0_head_plus_last_dataset1_p1 exp01_a0_head_plus_last_dataset1_p1 exp03a_head_plus_last_dataset1_p1" \\
           slurm/cache_predictions.sbatch

Build cost: ~3 min per (model, H5) on a100. After that all plots run on cpu_short.
"""
from __future__ import annotations
import argparse, os, sys, time
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "comparison"))

import config as cfg                                                      # noqa
from plot_anchor_tracks_e2e import (model_corrected_y,                    # noqa
                                     all_spikes_index_npy)


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def predictions_path(run_dir: Path) -> Path:
    return run_dir / f"predictions__{cfg.H5_PATH.stem}.npy"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True,
                    help="run names under runs/ to cache predictions for")
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--force", action="store_true",
                    help="overwrite existing prediction caches")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"H5={cfg.H5_PATH}  device={device}  runs={args.runs}")

    # Total N from the H5 (need it before loop).
    import h5py
    with h5py.File(cfg.H5_PATH, "r") as f:
        N = f["sample_index"].shape[0]
    log(f"N spikes: {N:,}")

    scratch_idx = cfg.SPLITS_DIR / "_all_for_e2e_plot.npy"
    all_spikes_index_npy(scratch_idx, N)

    runs_dir = ROOT / "runs"
    for run_name in args.runs:
        rdir = runs_dir / run_name
        if not (rdir / "best_model.pt").exists():
            log(f"  SKIP {run_name}: missing best_model.pt"); continue
        out = predictions_path(rdir)
        if out.exists() and not args.force:
            log(f"  SKIP {run_name}: cache exists ({out.name}). --force to overwrite.")
            continue
        t0 = time.time()
        xyz, anchor_bin, ep = model_corrected_y(
            rdir, N, args.batch_size, args.num_workers, device, scratch_idx,
            return_full=True)
        np.save(out, xyz.astype(np.float32))
        log(f"  wrote {out}  ({xyz.nbytes/1e6:.1f} MB)  "
            f"anchor={anchor_bin}  ep={ep}  in {time.time()-t0:.1f}s")
    log("done")


if __name__ == "__main__":
    main()
