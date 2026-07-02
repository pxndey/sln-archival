"""Plot smoke-test loss curves for exp03b's three variants.

Reads `runs/exp03b_<variant>_smoke_<unfreeze>_<stem>/metrics_per_step.csv`
for variant in {baseline, sw3d_pure, sw3d_dual} and writes a 2x2 PNG showing
L_total / L_dredge / L_sw3d / tr_cov over global step.

Run inline in singularity:
    singularity exec --overlay /scratch/ap7151/envs/pytorch.ext3:ro \\
        /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \\
        /bin/bash -c "source /ext3/env.sh && \\
            cd /scratch/ap7151/neurips-week/05_thiago-e2e && \\
            python3 experiments/03b_sw3d/plot_smoke.py --stem dataset1_p1"
"""
from __future__ import annotations
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/scratch/ap7151/neurips-week/05_thiago-e2e")
VARIANTS = [
    ("baseline",  "C0", "α=1, λ=0, β=0  (= exp03a)"),
    ("sw3d_pure", "C1", "α=0, λ=1, β=1  (pure SW3D + hinge)"),
    ("sw3d_dual", "C2", "α=1, λ=1, β=0  (dual)"),
]


def load_csv(path: Path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append(r)
    if not rows:
        return None
    out = {k: np.array([float(r[k]) for r in rows]) for k in rows[0].keys()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", default="dataset1_p1")
    ap.add_argument("--unfreeze", default="head_plus_last")
    ap.add_argument("--out",  default=None,
                    help="output PNG path; defaults to "
                         "experiments/03b_sw3d/figures/smoke_<stem>.png")
    args = ap.parse_args()

    runs = {}
    for variant, color, label in VARIANTS:
        run = ROOT / "runs" / f"exp03b_{variant}_smoke_{args.unfreeze}_{args.stem}"
        csv_path = run / "metrics_per_step.csv"
        cfg_path = run / "config.json"
        if not csv_path.exists():
            print(f"[plot_smoke] missing: {csv_path}", file=sys.stderr)
            runs[variant] = None
            continue
        rows = load_csv(csv_path)
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        runs[variant] = (rows, cfg, color, label)
        print(f"[plot_smoke] loaded {variant}: {len(rows['global_step']) if rows else 0} steps")

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    panels = [
        ("loss",     "L_total"),
        ("L_dredge", "L_dredge (SmoothL1 on Δy)"),
        ("L_sw3d",   "L_sw3d  (3D Sliced Wasserstein)"),
        ("tr_cov",   "tr(Cov(y_pred_abs))  (anti-collapse diagnostic)"),
    ]
    tau_value = None
    for ax, (col, title) in zip(axes.flat, panels):
        for variant, _, _ in VARIANTS:
            if runs[variant] is None:
                continue
            rows, cfg, color, label = runs[variant]
            if col not in rows:
                continue
            ax.plot(rows["global_step"], rows[col], color=color, lw=1.0,
                    alpha=0.85, label=label)
            if col == "tr_cov":
                tv = cfg.get("var_tau", None)
                if tv is not None and tv > 0 and tau_value is None:
                    tau_value = float(tv)
        ax.set_title(title)
        ax.set_xlabel("global step")
        ax.grid(True, alpha=0.3)
        if col == "tr_cov" and tau_value is not None:
            ax.axhline(tau_value, color="gray", ls="--", lw=0.8,
                       label=f"τ ≈ {tau_value:.1f}")
            ax.axhline(tau_value * 0.5, color="red", ls=":", lw=0.8,
                       label=f"τ/2 (collapse line)")
        if col == "L_total":
            ax.set_yscale("log")
        ax.legend(fontsize=8, loc="best")

    fig.suptitle(f"exp03b smoke — stem={args.stem}, unfreeze={args.unfreeze}",
                 fontsize=12)
    fig.tight_layout()
    out_path = Path(args.out) if args.out else (
        ROOT / "experiments" / "03b_sw3d" / "figures"
        / f"smoke_{args.stem}.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=800, bbox_inches="tight")
    print(f"[plot_smoke] wrote {out_path}")


if __name__ == "__main__":
    main()
