"""TPCA-cleaned (x, y) scatter, one panel per recording.

Port of /scratch/ap7151/tjv235-paths/zigzag/run_plots.py lines 22-42,
generalized from 2 hard-coded files to an arbitrary --h5 list and laid out
as a grid (default 3 cols × ceil(N/3) rows).
"""
from __future__ import annotations

import argparse, math, os, time
from pathlib import Path

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

DPI = 800
SUBSAMPLE = 200_000


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--h5", required=True, nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--ncols", type=int, default=3)
    p.add_argument("--subsample", type=int, default=SUBSAMPLE)
    return p.parse_args()


def main():
    args = parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    n = len(args.h5)
    ncols = args.ncols
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(4.5 * ncols, 6.0 * nrows),
                             sharey=True)
    axes_flat = np.atleast_1d(axes).ravel()

    last_sc = None
    for i, h5_path in enumerate(args.h5):
        ax = axes_flat[i]
        t0 = time.time()
        with h5py.File(h5_path, "r") as f:
            xyz = f["xyz_global_tpca"][:]
            alpha = np.abs(f["alpha_tpca"][:])
        x = xyz[:, 0]; y = xyz[:, 1]
        rng = np.random.default_rng(0)
        n_pts = x.shape[0]
        idx = rng.choice(n_pts, size=min(args.subsample, n_pts),
                         replace=False)
        sc = ax.scatter(x[idx], y[idx],
                        c=np.log10(alpha[idx] + 1), s=0.5, alpha=0.3,
                        cmap="viridis")
        ax.set_title(f"{h5_path.stem}  n={n_pts:,}",
                     fontsize=9)
        ax.set_xlabel("x (µm)")
        if i % ncols == 0:
            ax.set_ylabel("y / depth (µm)")
        last_sc = sc
        print(f"  {h5_path.name}  {time.time()-t0:.1f}s", flush=True)

    for j in range(n, len(axes_flat)):
        axes_flat[j].axis("off")

    if last_sc is not None:
        cbar = fig.colorbar(last_sc, ax=axes_flat[:n].tolist(),
                            shrink=0.6, label="log10(|α|+1)")
    fig.suptitle("XY scatter (TPCA-cleaned), "
                 f"{args.subsample:,} subsample per recording")
    fig.savefig(args.out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
