"""4-row spike localization comparison for one session.

Layout: 4 rows x 1 col, one row per method (monopolar, com,
grid_convolution, ours). Each row plots a sampled subset of spikes with
depth on x and lateral on y (probe rotated 90 deg) so the panels are
short-and-wide. Color is a green->red gradient on spike time within the
recording (green = early, red = late).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize

METHODS = ("ours", "monopolar", "com", "grid_convolution")
METHOD_LABEL = {
    "monopolar": "monopolar",
    "com": "center of mass",
    "grid_convolution": "grid convolution",
    "ours": "SLN",
}
GREEN_RED = LinearSegmentedColormap.from_list(
    "green_red", ["#1a9850", "#d73027"]
)


def load_method(out_dir: Path, method: str):
    base = out_dir / method
    loc = np.load(base / "peak_locations.npy", mmap_mode="r")
    si = np.load(base / "peak_sample_index.npy", mmap_mode="r")
    return loc, si


def sample_indices(n: int, k: int, seed: int) -> np.ndarray:
    if k >= n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return rng.choice(n, size=k, replace=False)


def panel(ax, x_depth, y_lat, t_norm, title):
    ax.scatter(
        x_depth,
        y_lat,
        c=t_norm,
        cmap=GREEN_RED,
        norm=Normalize(0.0, 1.0),
        s=0.5,
        alpha=0.35,
        linewidths=0,
        rasterized=False,
    )
    ax.set_title(title, fontsize=14, loc="left")
    ax.set_ylabel("lateral x [um]", fontsize=14)
    ax.tick_params(labelsize=11)
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def render(
    out_dir: Path,
    plots_dir: Path,
    stem: str,
    n_sample: int,
    seed: int,
    fs: float,
):
    fig, axes = plt.subplots(
        nrows=4,
        ncols=1,
        figsize=(12, 9),
        sharex=False,
        constrained_layout=True,
    )

    per_method_axes = {}

    for ax, method in zip(axes, METHODS):
        loc, si = load_method(out_dir, method)
        n = loc.shape[0]
        idx = sample_indices(n, n_sample, seed)
        loc_s = np.asarray(loc[idx], dtype=np.float32)
        si_s = np.asarray(si[idx], dtype=np.int64)

        t = si_s.astype(np.float64) / fs  # seconds
        t_norm = (t - t.min()) / max(t.max() - t.min(), 1e-9)

        # depth (probe long axis) on x, lateral on y -> rotated probe.
        x_depth = loc_s[:, 1]
        y_lat = loc_s[:, 0]

        panel(ax, x_depth, y_lat, t_norm, METHOD_LABEL[method])
        per_method_axes[method] = (x_depth, y_lat, t_norm)

    axes[-1].set_xlabel("depth y [um]", fontsize=14)

    # shared green->red colorbar
    sm = plt.cm.ScalarMappable(cmap=GREEN_RED, norm=Normalize(0.0, 1.0))
    sm.set_array([])
    cbar = fig.colorbar(
        sm, ax=axes, orientation="vertical", shrink=0.6, pad=0.01
    )
    cbar.set_label("time in recording (early -> late)", fontsize=13)
    cbar.ax.tick_params(labelsize=11)

    fig.suptitle(
        f"{stem}: spike localization across methods "
        f"({n_sample:,} spikes, color = time)",
        fontsize=14,
    )

    combined_svg = plots_dir / f"{stem}_localization_4x1.svg"
    combined_png = plots_dir / f"{stem}_localization_4x1.png"
    fig.savefig(combined_svg, format="svg")
    fig.savefig(combined_png, dpi=800, format="png")
    plt.close(fig)

    # per-method standalone SVGs
    for method, (x_depth, y_lat, t_norm) in per_method_axes.items():
        f1, a1 = plt.subplots(figsize=(12, 2.4), constrained_layout=True)
        panel(a1, x_depth, y_lat, t_norm, METHOD_LABEL[method])
        a1.set_xlabel("depth y [um]", fontsize=14)
        f1.savefig(plots_dir / f"{stem}_{method}.svg", format="svg")
        plt.close(f1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out-root",
        default="/scratch/ap7151/neurips-week/09_compares/out",
    )
    ap.add_argument(
        "--plots-dir",
        default="/scratch/ap7151/neurips-week/09_compares/plots/localization-horizontal",
    )
    ap.add_argument("--stem", default="dataset1_p1")
    ap.add_argument("--n-sample", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fs", type=float, default=30_000.0)
    args = ap.parse_args()

    out_dir = Path(args.out_root) / args.stem
    plots_dir = Path(args.plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    render(
        out_dir=out_dir,
        plots_dir=plots_dir,
        stem=args.stem,
        n_sample=args.n_sample,
        seed=args.seed,
        fs=args.fs,
    )


if __name__ == "__main__":
    main()
