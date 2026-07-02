"""
Compare am15577's xyz_cache to the patched H5 — random 200k subsample.

Same plot as before the bug fix; meant to be queued via sbatch with an
afterok dependency on the 12 per-session H5 builders.

Usage
-----
    python plot_xy_compare.py --session AL032_2020-06-03 [--n-sample 200000]
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import config as cfg


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True, choices=cfg.SESSIONS)
    p.add_argument("--n-sample", type=int, default=200_000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    session = args.session

    cache_path = (
        f"/scratch/ap7151/am15577-paths/UnitMatch/Clean run/Transformations/"
        f"Monopola/inputs/xyz_cache/{session}_good_spikes_xyz.parquet"
    )
    new_path  = str(cfg.session_h5_path(session))
    cp_path   = cfg.ks_dir(session) / "channel_positions.npy"
    out_dir   = Path("/scratch/ap7151/neurips-week/99_figures/localization/xy_scatter")
    out_path  = out_dir / f"{session}_sample200k.png"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[plot_xy_compare] session={session}  n_sample={args.n_sample}")

    rng = np.random.default_rng(args.seed)
    df = pd.read_parquet(cache_path)
    n_old = min(args.n_sample, len(df))
    idx_old = rng.choice(len(df), size=n_old, replace=False)
    idx_old.sort()
    x_old   = df["x"].to_numpy()[idx_old]
    y_old   = df["y"].to_numpy()[idx_old]
    amp_old = df["amplitude"].to_numpy()[idx_old]

    with h5py.File(new_path, "r") as h:
        N = h["sample_index"].shape[0]
        n_new = min(args.n_sample, N)
        idx_new = rng.choice(N, size=n_new, replace=False)
        idx_new.sort()
        xyz   = h["xyz_global"][:]
        amp_n = h["amplitude"][:]
    x_new   = xyz[idx_new, 0]
    y_new   = xyz[idx_new, 1]
    amp_new = amp_n[idx_new]

    cp = np.load(cp_path).astype(np.float64)

    x_lo = min(x_old.min(), x_new.min(), cp[:, 0].min()) - 30
    x_hi = max(x_old.max(), x_new.max(), cp[:, 0].max()) + 30
    y_lo = min(y_old.min(), y_new.min(), cp[:, 1].min()) - 30
    y_hi = max(y_old.max(), y_new.max(), cp[:, 1].max()) + 30

    amp_all = np.concatenate([amp_old, amp_new])
    vmin = float(np.percentile(amp_all, 2))
    vmax = float(np.percentile(amp_all, 98))

    fig, axes = plt.subplots(1, 2, figsize=(14, 8), sharex=True, sharey=True)
    for ax, (xv, yv, av, title) in zip(axes, [
        (x_old, y_old, amp_old, f"am15577 xyz_cache  (N={n_old:,} sampled)"),
        (x_new, y_new, amp_new, f"NEW 01_localization H5  (N={n_new:,} sampled)"),
    ]):
        sc = ax.scatter(xv, yv, c=av, cmap="viridis", vmin=vmin, vmax=vmax,
                         s=1.5, alpha=0.5, linewidths=0)
        ax.scatter(cp[:, 0], cp[:, 1], s=4, c="red", alpha=0.6, marker="s",
                    label="probe channels", zorder=10)
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlabel("x (µm)")
        ax.set_title(title)
        ax.set_aspect("equal", adjustable="box")
        plt.colorbar(sc, ax=ax, label="amplitude")
        ax.legend(loc="upper right", framealpha=0.85)

    axes[0].set_ylabel("y (µm)")
    fig.suptitle(f"Monopolar (x, y) — random 200k subsample, {session}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=800, bbox_inches="tight")
    print(f"[plot_xy_compare] wrote {out_path}")


if __name__ == "__main__":
    main()
