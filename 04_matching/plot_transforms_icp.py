"""Per-family summary plots for one recording's transforms_icp output.

Reads pairwise_transform_summary.csv and produces:
  family_distributions.png  — 5-family box plots of rmse_after and
                              improvement_percent
  family_success_counts.png — bar chart of well-conditioned / improved /
                              invalid counts per family
  per_bin_improvement.png   — per-bin improvement_percent traces, one line
                              per family

Run inline via singularity (see CLAUDE.md), e.g.:
  singularity exec --overlay /scratch/ap7151/envs/pytorch.ext3:ro <img> \
      bash -c "source /ext3/env.sh && \
               python3 plot_transforms_icp.py \
                   --summary results/transforms_icp/<stem>/pairwise_transform_summary.csv \
                   --out-dir results/transforms_icp/<stem>/figures"
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DPI = 800
FAMILIES = ["translation", "rigid", "similarity", "affine", "projective"]
FAM_COLORS = {"translation": "C0", "rigid": "C1", "similarity": "C2",
              "affine": "C3", "projective": "C4"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary", required=True, type=Path,
                   help="path to pairwise_transform_summary.csv")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--title-prefix", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.summary)
    title_prefix = (args.title_prefix
                    or (df["source"].iloc[0] if len(df) else args.summary.stem))

    fit = df[df["skipped"] == False].copy()  # noqa: E712
    if len(fit) == 0:
        raise SystemExit("no fitted (non-skipped) rows in summary CSV")

    # === plot 1: family distributions ===
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    rmse_data = [fit[fit["family"] == f]["rmse_after"].to_numpy()
                 for f in FAMILIES]
    imp_data = [fit[fit["family"] == f]["improvement_percent"].to_numpy()
                for f in FAMILIES]
    bp1 = axes[0].boxplot(rmse_data, tick_labels=FAMILIES, showfliers=False)
    axes[0].set_ylabel("rmse_after (µm)")
    axes[0].set_title(f"{title_prefix} — rmse_after by family")
    axes[0].grid(alpha=0.3, axis="y")
    rmse_before_med = float(fit["rmse_before"].median())
    axes[0].axhline(rmse_before_med, color="k", lw=0.7, ls="--",
                    label=f"median rmse_before = {rmse_before_med:.2f} µm")
    axes[0].legend(fontsize=8)
    bp2 = axes[1].boxplot(imp_data, tick_labels=FAMILIES, showfliers=False)
    axes[1].set_ylabel("improvement_percent")
    axes[1].axhline(0, color="k", lw=0.5)
    axes[1].set_title(f"{title_prefix} — improvement % by family")
    axes[1].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(args.out_dir / "family_distributions.png", dpi=DPI)
    plt.close(fig)
    print(f"wrote {args.out_dir/'family_distributions.png'}")

    # === plot 2: per-family success counts ===
    counts = {f: dict(n=0, well=0, improved=0, invalid=0) for f in FAMILIES}
    for f in FAMILIES:
        sub = fit[fit["family"] == f]
        counts[f]["n"] = len(sub)
        counts[f]["well"] = int(sub["well_conditioned"].sum())
        counts[f]["improved"] = int(sub["improved"].sum())
        counts[f]["invalid"] = int(sub["invalid"].sum())
    n_total = counts[FAMILIES[0]]["n"]
    width = 0.25
    x = np.arange(len(FAMILIES))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width, [counts[f]["well"] for f in FAMILIES], width,
           label="well_conditioned", color="C2")
    ax.bar(x, [counts[f]["improved"] for f in FAMILIES], width,
           label="improved", color="C0")
    ax.bar(x + width, [counts[f]["invalid"] for f in FAMILIES], width,
           label="invalid", color="C3")
    ax.set_xticks(x)
    ax.set_xticklabels(FAMILIES)
    ax.axhline(n_total, color="k", lw=0.5, ls="--",
               label=f"total fitted bins = {n_total}")
    ax.set_ylabel("# bins")
    ax.set_title(f"{title_prefix} — per-family success counts")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(args.out_dir / "family_success_counts.png", dpi=DPI)
    plt.close(fig)
    print(f"wrote {args.out_dir/'family_success_counts.png'}")

    # === plot 3: per-bin improvement traces ===
    fig, ax = plt.subplots(figsize=(13, 5))
    for f in FAMILIES:
        sub = fit[fit["family"] == f].sort_values("source_idx")
        ax.plot(sub["source_idx"].to_numpy(),
                sub["improvement_percent"].to_numpy(),
                lw=0.5, color=FAM_COLORS[f], alpha=0.85, label=f)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("bin (source_idx)")
    ax.set_ylabel("improvement_percent")
    ax.set_title(f"{title_prefix} — per-bin improvement_percent by family")
    ax.legend(fontsize=8, ncol=5, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out_dir / "per_bin_improvement.png", dpi=DPI)
    plt.close(fig)
    print(f"wrote {args.out_dir/'per_bin_improvement.png'}")


if __name__ == "__main__":
    main()
