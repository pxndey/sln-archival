"""3-col x 2-row grid of pairwise mean entropy (mutual information) bar plots.

Same layout as `plot_corr_heatmaps_grid`: cols = dataset {1,2,3},
rows = probe {p1, p2}. Each cell is the per-session horizontal bar plot
(canonical pair order, canonical pair colors, rounded thicker error
bars showing std across spatial bins). xlim is shared across the grid
so every cell sits on the same scale.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from _corr_style import PAIR_COLOR, PAIR_ORDER, pair_label  # noqa: E402

DATASETS = (1, 2, 3)
PROBES = ("p1", "p2")
PROBE_LABEL = {"p1": "NP1.0 (p1)", "p2": "NP2.0 (p2)"}


def load_entropy(computed_dir: Path, stem: str):
    data = np.load(computed_dir / f"{stem}_entropy.npz", allow_pickle=False)
    methods = [str(m) for m in data["methods"]]
    return methods, data["mi_matrix"], data["mi_per_bin"]


def panel(
    ax,
    methods,
    M,
    Mb,
    *,
    xlim: tuple[float, float],
    show_xlabels: bool,
):
    idx = {m: i for i, m in enumerate(methods)}
    means = np.array([M[idx[a], idx[b]] for a, b in PAIR_ORDER])
    stds = np.array([np.nanstd(Mb[idx[a], idx[b]]) for a, b in PAIR_ORDER])
    colors = [PAIR_COLOR[(a, b)] for a, b in PAIR_ORDER]
    labels = [pair_label(a, b) for a, b in PAIR_ORDER]

    y = np.arange(len(PAIR_ORDER))
    bars = ax.barh(
        y, means,
        xerr=stds,
        color=colors, edgecolor="black", linewidth=0.4,
        error_kw=dict(ecolor="black", capsize=0, lw=2.0),
    )
    if bars.errorbar is not None:
        _data_line, _caplines, barlinecols = bars.errorbar.lines
        for lc in barlinecols:
            lc.set_capstyle("round")

    ax.invert_yaxis()
    ax.set_yticks(y)
    ax.set_yticklabels([""] * len(y))
    ax.tick_params(axis="y", length=0)

    ax.set_xlim(*xlim)
    ax.axvline(0.0, color="black", lw=0.6)
    ax.tick_params(labelsize=10, labelbottom=show_xlabels)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def render(computed_dir: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    # Discover global xlim across all 6 sessions for shared scaling.
    all_means, all_stds = [], []
    cache = {}
    for probe in PROBES:
        for ds in DATASETS:
            stem = f"dataset{ds}_{probe}"
            methods, M, Mb = load_entropy(computed_dir, stem)
            cache[stem] = (methods, M, Mb)
            idx = {m: i for i, m in enumerate(methods)}
            for a, b in PAIR_ORDER:
                all_means.append(M[idx[a], idx[b]])
                all_stds.append(np.nanstd(Mb[idx[a], idx[b]]))
    all_means = np.array(all_means)
    all_stds = np.array(all_stds)
    lo = float(np.nanmin(all_means - all_stds))
    hi = float(np.nanmax(all_means + all_stds))
    pad = max(0.02, 0.05 * (hi - lo))
    xlim = (max(0.0, lo - pad), hi + pad)

    fig, axes = plt.subplots(
        nrows=len(PROBES),
        ncols=len(DATASETS),
        figsize=(15.0, 7.5),
        constrained_layout=True,
        sharex=True,
    )

    for r, probe in enumerate(PROBES):
        for c, ds in enumerate(DATASETS):
            stem = f"dataset{ds}_{probe}"
            methods, M, Mb = cache[stem]
            ax = axes[r, c]
            panel(
                ax, methods, M, Mb,
                xlim=xlim,
                show_xlabels=(r == len(PROBES) - 1),
            )
            if r == 0:
                ax.set_title(f"dataset {ds}", fontsize=14, pad=8)

    fig.savefig(out_dir / "grid_3x2_entropy_bars.png", dpi=800, format="png")
    fig.savefig(out_dir / "grid_3x2_entropy_bars.svg", format="svg")
    plt.close(fig)

    render_pair_legend(out_dir)


def render_pair_legend(out_dir: Path):
    """Standalone legend mapping each pair color to its pair label."""
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(figsize=(4.5, 3.0), constrained_layout=True)
    ax.set_axis_off()
    n = len(PAIR_ORDER)
    swatch_w, swatch_h = 0.18, 0.7
    for k, (a, b) in enumerate(PAIR_ORDER):
        y = (n - 1 - k)
        ax.add_patch(Rectangle(
            (0.0, y - swatch_h / 2), swatch_w, swatch_h,
            facecolor=PAIR_COLOR[(a, b)], edgecolor="black", linewidth=0.4,
        ))
        ax.text(
            swatch_w + 0.05, y, pair_label(a, b),
            va="center", ha="left", fontsize=12,
        )
    ax.set_xlim(0.0, 1.6)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_aspect("auto")
    fig.savefig(out_dir / "pair_color_legend.png", dpi=800, format="png")
    fig.savefig(out_dir / "pair_color_legend.svg", format="svg")
    plt.close(fig)


if __name__ == "__main__":
    render(
        computed_dir=Path("/scratch/ap7151/neurips-week/09_compares/plots/corr/computed-vals"),
        out_dir=Path("/scratch/ap7151/neurips-week/09_compares/plots/corr/bars"),
    )
