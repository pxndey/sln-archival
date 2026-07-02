"""
Pairwise UnitMatch-overlap heatmap per mouse.

For each pair of sessions (i, j):
  cell[i, j] = |unique(um_uid_liberal[session_i]) ∩ unique(um_uid_liberal[session_j])|

Diagonal (i == j) is the number of unique UIDs in that session.

One PNG per mouse:
  /scratch/ap7151/neurips-week/99_figures/localization/um_pairwise_heatmap/{mouse}.png

Usage
-----
    python plot_um_pairwise_heatmap.py --mouse AL032
    python plot_um_pairwise_heatmap.py --mouse AL036
    python plot_um_pairwise_heatmap.py --all
"""
from __future__ import annotations
import argparse
import logging
import sys
from pathlib import Path

import h5py
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import config as cfg

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

OUT_DIR = Path("/scratch/ap7151/neurips-week/99_figures/localization/um_pairwise_heatmap")


def per_session_uid_set(session: str) -> set[int]:
    h5 = cfg.session_h5_path(session)
    with h5py.File(h5, "r") as h:
        if "um_uid_liberal" not in h:
            return set()
        uid = h["um_uid_liberal"][:]
    present = uid[uid >= 0]
    return set(np.unique(present).tolist())


def plot_heatmap(sessions: list[str], out_path: Path, mouse: str):
    n = len(sessions)
    log.info("Computing UID sets for %d sessions of %s…", n, mouse)
    uid_sets = [per_session_uid_set(s) for s in sessions]
    sizes = [len(u) for u in uid_sets]
    log.info("  per-session unique UIDs: %s", sizes)

    M = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        for j in range(n):
            M[i, j] = len(uid_sets[i] & uid_sets[j])

    fig, ax = plt.subplots(figsize=(max(8, n * 0.55), max(7, n * 0.55)))
    # Use diagonal as vmax — that's the largest possible value (within-session).
    vmax = int(M.diagonal().max())
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=vmax, aspect="auto")
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("# UnitMatch IDs in common")

    # Cell annotations
    for i in range(n):
        for j in range(n):
            v = int(M[i, j])
            color = "white" if v < vmax * 0.55 else "black"
            ax.text(j, i, str(v), ha="center", va="center",
                    fontsize=6 if n >= 14 else 7, color=color)

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(sessions, rotation=70, ha="right", fontsize=7)
    ax.set_yticklabels(sessions, fontsize=7)
    ax.set_title(f"{mouse} — pairwise UnitMatch overlap "
                  f"(|UID Liberal ∩|; diagonal = unique UIDs in session)\n"
                  f"all-{n}-sessions intersection: "
                  f"{len(set.intersection(*uid_sets)) if uid_sets else 0}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=400, bbox_inches="tight")
    plt.close(fig)
    log.info("wrote %s", out_path)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mouse", choices=["AL032", "AL036"], default=None)
    p.add_argument("--all", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if args.all or args.mouse == "AL032":
        plot_heatmap(cfg.SESSIONS_AL032, OUT_DIR / "AL032.png", "AL032")
    if args.all or args.mouse == "AL036":
        plot_heatmap(cfg.SESSIONS_AL036, OUT_DIR / "AL036.png", "AL036")


if __name__ == "__main__":
    main()
