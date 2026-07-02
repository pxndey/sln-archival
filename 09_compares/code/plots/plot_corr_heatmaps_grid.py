"""3-col x 2-row grid of cross-method correlation heatmaps (simple version).

Columns = dataset {1, 2, 3}; rows = probe {p1 = NP1.0, p2 = NP2.0}.
This grid intentionally uses a plain monotone scale (magma_r) with a
linear Normalize(vmin=0.5, vmax=1.0) so it's readable at a glance,
independent of the per-session heatmap's piecewise norm.

Cells use the same staircase mask + invert_yaxis as the per-session
heatmap so every panel reads as

    X . . .   <- top row of each panel (grid conv)
    X X . .
    X X X .
    X X X X   <- bottom row of each panel (SLN)
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

sys.path.insert(0, str(Path(__file__).parent))
from _corr_style import DISPLAY_LABEL  # noqa: E402

DATASETS = (1, 2, 3)
PROBES = ("p1", "p2")
PROBE_LABEL = {"p1": "NP1.0 (p1)", "p2": "NP2.0 (p2)"}

GRID_VMIN = 0.5
GRID_VCENTER = 0.9
GRID_VMAX = 1.0
GRID_CMAP = "magma_r"
GRID_CBAR_TICKS = (0.5, 0.7, 0.9, 0.95, 1.0)


def load_corr(computed_dir: Path, stem: str):
    data = np.load(computed_dir / f"{stem}_corr.npz", allow_pickle=False)
    methods = [str(m) for m in data["methods"]]
    return methods, data["corr_matrix"]


def panel(ax, methods, M, cmap, norm, *, show_xlabels: bool, show_ylabels: bool):
    n = len(methods)
    labels = [DISPLAY_LABEL[m] for m in methods]

    ii, jj = np.indices((n, n))
    mask = (ii + jj) >= n
    M_show = np.ma.masked_array(M, mask=mask)

    ax.set_facecolor("white")
    im = ax.imshow(M_show, cmap=cmap, norm=norm, origin="upper")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    if show_xlabels:
        ax.set_xticklabels(labels, fontsize=11, rotation=30, ha="right")
    else:
        ax.set_xticklabels([""] * n)
    if show_ylabels:
        ax.set_yticklabels(labels, fontsize=11)
    else:
        ax.set_yticklabels([""] * n)
    ax.invert_yaxis()
    ax.tick_params(length=0)
    for s in ("top", "right", "bottom", "left"):
        ax.spines[s].set_visible(False)

    return im


def render(computed_dir: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    cmap = plt.get_cmap(GRID_CMAP).copy()
    cmap.set_bad(color="white", alpha=1.0)
    norm = TwoSlopeNorm(vmin=GRID_VMIN, vcenter=GRID_VCENTER, vmax=GRID_VMAX)

    fig, axes = plt.subplots(
        nrows=len(PROBES),
        ncols=len(DATASETS),
        figsize=(13.0, 8.0),
        constrained_layout=True,
    )

    im = None
    for r, probe in enumerate(PROBES):
        for c, ds in enumerate(DATASETS):
            stem = f"dataset{ds}_{probe}"
            methods, M = load_corr(computed_dir, stem)
            ax = axes[r, c]
            im = panel(
                ax, methods, M, cmap, norm,
                show_xlabels=(r == len(PROBES) - 1),
                show_ylabels=(c == 0),
            )
            if r == 0:
                ax.set_title(f"dataset {ds}", fontsize=14, pad=8)
            if c == 0:
                ax.set_ylabel(PROBE_LABEL[probe], fontsize=14, labelpad=10)

    cbar = fig.colorbar(
        im,
        ax=axes[:, :],
        location="right",
        shrink=0.85,
        pad=0.02,
        aspect=28,
        ticks=list(GRID_CBAR_TICKS),
    )
    cbar.set_label("Pearson r (mean over spatial bins)", fontsize=13)
    cbar.ax.tick_params(labelsize=11)

    fig.suptitle(
        "cross-method drift correlation across all 6 ZigZag sessions",
        fontsize=15,
    )

    fig.savefig(out_dir / "grid_3x2_heatmap.png", dpi=800, format="png")
    fig.savefig(out_dir / "grid_3x2_heatmap.svg", format="svg")
    plt.close(fig)


if __name__ == "__main__":
    render(
        computed_dir=Path("/scratch/ap7151/neurips-week/09_compares/plots/corr/computed-vals"),
        out_dir=Path("/scratch/ap7151/neurips-week/09_compares/plots/corr/heatmaps"),
    )
