"""Per-session horizontal bar plot of the 6 unique pairwise drift correlations.

Each bar carries its canonical per-pair color from _corr_style so the
ordering (and thus the color) is consistent across every dataset.
Horizontal error bars show the std of Pearson r across DREDGE spatial
bins. xlim adapts per session so high-agreement sessions zoom in.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from _corr_style import (  # noqa: E402
    PAIR_COLOR,
    PAIR_ORDER,
    pair_label,
)


def render_one(npz_path: Path, out_dir: Path):
    data = np.load(npz_path, allow_pickle=False)
    methods = [str(m) for m in data["methods"]]
    idx = {m: i for i, m in enumerate(methods)}
    M = data["corr_matrix"]
    Mb = data["corr_per_bin"]  # (4, 4, n_bins)

    means = np.array([M[idx[a], idx[b]] for a, b in PAIR_ORDER])
    stds = np.array([np.nanstd(Mb[idx[a], idx[b]]) for a, b in PAIR_ORDER])
    colors = [PAIR_COLOR[(a, b)] for a, b in PAIR_ORDER]
    labels = [pair_label(a, b) for a, b in PAIR_ORDER]

    fig, ax = plt.subplots(figsize=(8.0, 4.4), constrained_layout=True)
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

    # bottom-up reading order: place pair[0] at the top.
    ax.invert_yaxis()
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=12)

    lo = float(np.nanmin(means - stds))
    hi = float(np.nanmax(means + stds))
    pad = max(0.01, 0.05 * (hi - lo))
    xmin = max(-1.0, lo - pad)
    xmax = min(1.005, hi + pad)
    ax.set_xlim(xmin, xmax)
    ax.axvline(0.0, color="black", lw=0.6)

    ax.set_xlabel("Pearson r (mean +/- std across spatial bins)", fontsize=13)
    ax.tick_params(labelsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    stem = npz_path.stem.replace("_corr", "")
    ax.set_title(f"{stem}: pairwise drift correlation", fontsize=13)
    fig.savefig(out_dir / f"{stem}_bars.png", dpi=800, format="png")
    fig.savefig(out_dir / f"{stem}_bars.svg", format="svg")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--computed-dir",
        default="/scratch/ap7151/neurips-week/09_compares/plots/corr/computed-vals",
    )
    ap.add_argument(
        "--out-dir",
        default="/scratch/ap7151/neurips-week/09_compares/plots/corr/bars",
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for npz in sorted(Path(args.computed_dir).glob("*_corr.npz")):
        render_one(npz, out_dir)


if __name__ == "__main__":
    main()
