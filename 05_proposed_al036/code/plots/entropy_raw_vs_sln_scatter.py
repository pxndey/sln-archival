"""Scatter: raw entropy vs SLN+DREDGE entropy, one dot per session.

Reads `figs/sln_dredge_<stem>/comparison/acceptance.json` for each of the six
partitions and plots:
    x = entropy_mean of "raw" method
    y = entropy_mean of "sln_iter" method
    diagonal y = x as a black reference line
A point on the diagonal means C2 (entropy maintenance) holds exactly; below
the diagonal means SLN entropy dropped relative to raw (our case).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config as cfg

DATASETS = [f"dataset{d}_p{p}" for d in (1, 2, 3) for p in (1, 2)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path,
                   default=Path("/scratch/ap7151/neurips-week/99_figures/fig2/"
                                "entropy_raw_vs_sln_scatter.png"))
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for stem in DATASETS:
        f = cfg.FIGS_DIR / f"sln_dredge_{stem}" / "comparison" / "acceptance.json"
        if not f.exists():
            print(f"[plot] WARN: missing {f}; skipping {stem}", flush=True); continue
        m = json.loads(f.read_text())["per_method"]
        rows.append((stem, m["raw"]["entropy_mean"], m["sln_iter"]["entropy_mean"]))
    if not rows:
        raise RuntimeError("no acceptance.json files found")

    stems = [r[0] for r in rows]
    x = np.array([r[1] for r in rows], dtype=float)
    y = np.array([r[2] for r in rows], dtype=float)

    fig, ax = plt.subplots(figsize=(7, 6))

    # Wider axes so the data clusters near the y = x line.
    lo, hi = 6.0, 10.0
    ax.plot([lo, hi], [lo, hi], color="black", lw=1.0, ls="--", zorder=1)

    DOT = "#1f77b4"
    ax.scatter(x, y, s=80, color=DOT, edgecolors="white", linewidths=0.8,
               zorder=3, label="Steinmetz et al.")

    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.set_xlabel("Ē — raw monopolar (nats)")
    ax.set_ylabel("Ē — SLN+DREDGE (nats)")
    ax.set_title("Per-session mean entropy: raw vs SLN+DREDGE")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0,
              frameon=False)

    fig.tight_layout()
    fig.savefig(args.out, dpi=800, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] wrote {args.out}", flush=True)
    for stem, xi, yi in rows:
        print(f"  {stem}:  raw={xi:.3f}  sln={yi:.3f}  Δ={yi - xi:+.3f}")


if __name__ == "__main__":
    main()
