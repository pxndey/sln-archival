"""4x4 cross-method correlation heatmap (RdBu_r) per session.

Cells are filled by Pearson r with a continuous colormap; the six
upper-triangle cells are framed in their per-pair color from
_corr_style so the heatmap and the bar plot share a visual code.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from _corr_style import (  # noqa: E402
    DISPLAY_LABEL,
    heatmap_cbar_ticks,
    heatmap_cmap,
    heatmap_norm,
)


def render_one(npz_path: Path, out_dir: Path):
    data = np.load(npz_path, allow_pickle=False)
    methods = [str(m) for m in data["methods"]]
    M = data["corr_matrix"]
    n = len(methods)
    labels = [DISPLAY_LABEL[m] for m in methods]

    fig, ax = plt.subplots(figsize=(5.8, 5.2), constrained_layout=True)
    # With invert_yaxis the SLN row sits at the bottom; mask the anti-diagonal
    # upper-right triangle so the visible cells form
    #   X . . .
    #   X X . .
    #   X X X .
    #   X X X X
    # in display order from top to bottom.
    ii, jj = np.indices((n, n))
    mask = (ii + jj) >= n
    M_show = np.ma.masked_array(M, mask=mask)
    cmap = heatmap_cmap()
    cmap.set_bad(color="white", alpha=1.0)
    ax.set_facecolor("white")
    im = ax.imshow(M_show, cmap=cmap, norm=heatmap_norm(), origin="upper")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, fontsize=12, rotation=30, ha="right")
    ax.set_yticklabels(labels, fontsize=12)
    ax.invert_yaxis()

    cbar = fig.colorbar(im, ax=ax, shrink=0.85, ticks=heatmap_cbar_ticks())
    cbar.set_label("Pearson r (mean over spatial bins)", fontsize=12)
    cbar.ax.tick_params(labelsize=10)

    stem = npz_path.stem.replace("_corr", "")
    ax.set_title(f"{stem}: cross-method drift correlation", fontsize=13)
    fig.savefig(out_dir / f"{stem}_heatmap.png", dpi=800, format="png")
    fig.savefig(out_dir / f"{stem}_heatmap.svg", format="svg")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--computed-dir",
        default="/scratch/ap7151/neurips-week/09_compares/plots/corr/computed-vals",
    )
    ap.add_argument(
        "--out-dir",
        default="/scratch/ap7151/neurips-week/09_compares/plots/corr/heatmaps",
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for npz in sorted(Path(args.computed_dir).glob("*_corr.npz")):
        render_one(npz, out_dir)


if __name__ == "__main__":
    main()
