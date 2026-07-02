"""Vertical (1x4) spike localization comparison for one session.

Layout: 1 row x 4 cols, one column per method (SLN, monopolar, com,
grid_convolution). Each column plots a sampled subset of spikes with
depth on y and lateral on x (probe in its natural orientation), so the
panels are tall-and-narrow. Color is a green->red gradient on spike time
within the recording (green = early, red = late). The shared colorbar
is bare — no label, no tick labels, only the gradient.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize

sys.path.insert(0, str(Path(__file__).parent))
from channel_map import (  # noqa: E402
    channel_positions_for_stem,
    draw_channel_map,
)

METHODS = ("ours", "monopolar", "com", "grid_convolution")
METHOD_LABEL = {
    "monopolar": "MP",
    "com": "CoM",
    "grid_convolution": "grid conv",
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


def panel(ax, x_lat, y_depth, t_norm, title, probe_xy):
    # Horizontal panel: depth on x-axis, lateral on y-axis (probe lying
    # on its side). Rotate the channel map to match.
    probe_rot = np.column_stack([probe_xy[:, 1], probe_xy[:, 0]])
    draw_channel_map(ax, probe_rot)
    ax.scatter(
        y_depth,
        x_lat,
        c=t_norm,
        cmap=GREEN_RED,
        norm=Normalize(0.0, 1.0),
        s=0.5,
        alpha=0.35,
        linewidths=0,
        zorder=2,
        rasterized=True,
    )
    ax.set_title(title, fontsize=20, loc="left", fontweight="bold")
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
        figsize=(15, 7.5),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    fig.get_layout_engine().set(h_pad=0.02, hspace=0.0)

    probe_xy = channel_positions_for_stem(stem)

    per_method_axes = {}

    for ax, method in zip(axes, METHODS):
        loc, si = load_method(out_dir, method)
        n = loc.shape[0]
        idx = sample_indices(n, n_sample, seed)
        loc_s = np.asarray(loc[idx], dtype=np.float32)
        si_s = np.asarray(si[idx], dtype=np.int64)

        t = si_s.astype(np.float64) / fs
        t_norm = (t - t.min()) / max(t.max() - t.min(), 1e-9)

        x_lat = loc_s[:, 0]
        y_depth = loc_s[:, 1]

        panel(ax, x_lat, y_depth, t_norm, METHOD_LABEL[method], probe_xy)
        per_method_axes[method] = (x_lat, y_depth, t_norm)

    all_depth = np.concatenate([v[1] for v in per_method_axes.values()])
    depth_lo = float(all_depth.min()) - 10.0
    depth_hi = float(all_depth.max()) + 10.0
    for ax in axes:
        ax.set_xlim(depth_lo, depth_hi)
        ax.set_ylim(-50.0, 80.0)

    sm = plt.cm.ScalarMappable(cmap=GREEN_RED, norm=Normalize(0.0, 1.0))
    sm.set_array([])
    cbar = fig.colorbar(
        sm, ax=axes, orientation="vertical", shrink=0.6, pad=0.01
    )
    cbar.set_ticks([])
    cbar.outline.set_visible(False)

    combined_svg = plots_dir / f"{stem}_localization_vertical.svg"
    combined_png = plots_dir / f"{stem}_localization_vertical.png"
    fig.savefig(combined_svg, format="svg", dpi=150)
    fig.savefig(combined_png, dpi=800, format="png")
    plt.close(fig)

    for method, (x_lat, y_depth, t_norm) in per_method_axes.items():
        f1, a1 = plt.subplots(figsize=(15.0, 2.0), constrained_layout=True)
        panel(a1, x_lat, y_depth, t_norm, METHOD_LABEL[method], probe_xy)
        a1.set_xlim(depth_lo, depth_hi)
        a1.set_ylim(-50.0, 50.0)
        f1.savefig(plots_dir / f"{stem}_{method}.svg", format="svg", dpi=150)
        plt.close(f1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out-root",
        default="/scratch/ap7151/neurips-week/09_compares/out",
    )
    ap.add_argument(
        "--plots-dir",
        default="/scratch/ap7151/neurips-week/09_compares/plots/localization-vertical",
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
