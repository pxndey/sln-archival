"""TPCA-cleaned depth-vs-time scatter, one panel per recording.

Port of /scratch/ap7151/tjv235-paths/zigzag/run_plots.py lines 44-63,
generalized from 2 hard-coded files to an arbitrary --h5 list, laid out
as a single column of N rows (so the time axis stays wide).
"""
from __future__ import annotations

import argparse, os, time
from pathlib import Path

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

DPI = 800
SUBSAMPLE = 300_000


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--h5", required=True, nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--subsample", type=int, default=SUBSAMPLE)
    return p.parse_args()


def main():
    args = parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    n = len(args.h5)
    fig, axes = plt.subplots(n, 1, figsize=(14, 3.0 * n), sharex=False)
    axes_flat = np.atleast_1d(axes).ravel()

    last_sc = None
    for i, h5_path in enumerate(args.h5):
        ax = axes_flat[i]
        t0 = time.time()
        with h5py.File(h5_path, "r") as f:
            si = f["sample_index"][:]
            fs = float(f.attrs.get("fs", 30000.0))
            y = f["xyz_global_tpca"][:, 1]
            alpha = np.abs(f["alpha_tpca"][:])
        t = (si - si.min()) / fs
        rng = np.random.default_rng(0)
        n_pts = t.shape[0]
        idx = rng.choice(n_pts, size=min(args.subsample, n_pts),
                         replace=False)
        sc = ax.scatter(t[idx], y[idx],
                        c=np.log10(alpha[idx] + 1), s=0.3, alpha=0.4,
                        cmap="viridis")
        ax.set_title(f"{h5_path.stem}   n={n_pts:,}   "
                     f"dur={t.max()/60:.1f} min", fontsize=9)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("depth y (µm)")
        last_sc = sc
        print(f"  {h5_path.name}  {time.time()-t0:.1f}s", flush=True)

    if last_sc is not None:
        fig.colorbar(last_sc, ax=axes_flat.tolist(),
                     shrink=0.6, label="log10(|α|+1)")
    fig.suptitle("Depth-vs-time (TPCA-cleaned)")
    fig.savefig(args.out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
