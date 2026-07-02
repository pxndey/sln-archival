"""
Per-mouse depth-vs-time scatter, sessions concatenated end-to-end.

For AL032 / AL036: single PNG with all sessions concatenated chronologically
along the x-axis. Vertical dashed lines mark session boundaries.

For extra-motion: one PNG per probe (no concat — single recording each).

Color encoding:
  - unmatched spikes (`um_uid_liberal == -1` or column missing): grey, α=1.0
  - matched spikes  (`um_uid_liberal != -1`): tab20 by `uid % 20`, α=0.5

Outputs:
  /scratch/ap7151/neurips-week/99_figures/localization/depth_vs_time/{TARGET}.png

Usage
-----
    python plot_depth_vs_time.py --target AL032
    python plot_depth_vs_time.py --target AL036
    python plot_depth_vs_time.py --target dataset1_p1
    python plot_depth_vs_time.py --target all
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

OUT_DIR = Path("/scratch/ap7151/neurips-week/99_figures/localization/depth_vs_time")
N_SAMPLE_PER_SESSION = 250_000


def _load_session(session: str, n_take: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float] | None:
    """Returns (t_session_relative, depth, uid_lib_or_minus_one, fs, duration_s)."""
    h5 = cfg.session_h5_path(session)
    if not h5.exists():
        log.warning("missing %s", h5); return None
    with h5py.File(h5, "r") as h:
        N = int(h.attrs["n_spikes"])
        fs = float(h.attrs["fs"])
        xyz_key = "xyz_global_tpca" if "xyz_global_tpca" in h else "xyz_global"
        n_actual = min(n_take, N)
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(N, size=n_actual, replace=False))
        sample_index = h["sample_index"][idx]
        depth        = h[xyz_key][idx, 1]
        if "um_uid_liberal" in h:
            uid = h["um_uid_liberal"][idx].astype(np.int64)
        else:
            uid = np.full(n_actual, -1, dtype=np.int64)
        # session duration: max sample_index across the *full* dataset (not subsample)
        max_sample = int(h["sample_index"][-1]) if N else 0
    t_rel = sample_index.astype(np.float64) / fs
    duration = max_sample / fs
    return t_rel, depth.astype(np.float64), uid, fs, duration


def _scatter(ax, t, depth, uid_lib, highlighted: dict[int, int] | None = None):
    """Color encoding:
      - highlighted UIDs (top-K cross-session-tracked) → distinct tab10 color, α=0.5
      - everything else → grey, α=1.0
    `highlighted` maps uid → color-index (0..K-1). If None or empty, all spikes are grey.
    """
    if highlighted:
        is_hl = np.isin(uid_lib, list(highlighted.keys()))
    else:
        is_hl = np.zeros(len(uid_lib), dtype=bool)

    if (~is_hl).any():
        ax.scatter(t[~is_hl], depth[~is_hl],
                    s=0.5, c="grey", alpha=1.0, linewidths=0)
    if is_hl.any():
        cmap = plt.get_cmap("tab10")
        idx_lookup = np.array([highlighted.get(int(u), -1) for u in uid_lib[is_hl]])
        colors = cmap(idx_lookup)
        ax.scatter(t[is_hl], depth[is_hl],
                    s=1.2, c=colors, alpha=0.5, linewidths=0)
    return int(is_hl.sum()), int((~is_hl).sum())


def compute_highlighted_uids(sessions: list[str], top_k: int = 10) -> dict[int, int]:
    """Return uid → color-index for the top-K UIDs that appear in EVERY session,
    ranked by total spike count across the mouse."""
    from collections import Counter
    set_per = []
    counter: Counter = Counter()
    for s in sessions:
        h5 = cfg.session_h5_path(s)
        if not h5.exists():
            return {}
        with h5py.File(h5, "r") as h:
            uid = h["um_uid_liberal"][:] if "um_uid_liberal" in h else None
        if uid is None:
            return {}
        present = uid[uid >= 0]
        set_per.append(set(np.unique(present).tolist()))
        u, c = np.unique(present, return_counts=True)
        for k, v in zip(u.tolist(), c.tolist()):
            counter[k] += v
    inter = set_per[0].copy()
    for s in set_per[1:]:
        inter &= s
    top = sorted(inter, key=lambda u: counter[u], reverse=True)[:top_k]
    return {int(u): i for i, u in enumerate(top)}


def plot_concat(sessions: list[str], out_path: Path, title: str):
    highlighted = compute_highlighted_uids(sessions, top_k=10)
    log.info("highlighted (uid → color-idx): %s", highlighted)
    fig, ax = plt.subplots(figsize=(20, 7))
    cum = 0.0
    boundary_times = [0.0]
    total_hl = 0
    total_other = 0
    for i, s in enumerate(sessions):
        info = _load_session(s, N_SAMPLE_PER_SESSION, seed=42 + i)
        if info is None:
            continue
        t_rel, depth, uid, fs, dur = info
        m, u = _scatter(ax, t_rel + cum, depth, uid, highlighted)
        total_hl += m; total_other += u
        cum += dur
        boundary_times.append(cum)
        log.info("  %s: t∈[0,%.0fs]; highlighted=%d other=%d", s, dur, m, u)

    for bt in boundary_times[1:-1]:
        ax.axvline(bt, color="black", lw=0.4, alpha=0.4, ls=":")
    for j, s in enumerate(sessions):
        mid = (boundary_times[j] + boundary_times[j+1]) / 2
        ax.text(mid, 1.01, s, transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=5, rotation=45)

    # Legend showing the K highlighted UIDs and their colors
    if highlighted:
        cmap = plt.get_cmap("tab10")
        from matplotlib.lines import Line2D
        handles = [Line2D([0], [0], marker="o", color="w",
                            markerfacecolor=cmap(i), markersize=8,
                            label=f"UID {u}")
                    for u, i in sorted(highlighted.items(), key=lambda kv: kv[1])]
        ax.legend(handles=handles, loc="upper right", fontsize=7,
                    framealpha=0.85, ncol=2, title=f"top {len(highlighted)} cross-session-tracked")

    ax.set_xlabel("concatenated time (s)")
    ax.set_ylabel("depth = probe y (µm)")
    ax.set_title(f"{title}  ({len(sessions)} sessions concatenated; "
                  f"highlighted-tracked={total_hl:,} (color, α=0.5) / "
                  f"others={total_other:,} (grey, α=1))")
    ax.set_xlim(0, cum)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    log.info("wrote %s", out_path)


def plot_single(session: str, out_path: Path):
    info = _load_session(session, N_SAMPLE_PER_SESSION, seed=42)
    if info is None: return
    t_rel, depth, uid, fs, dur = info
    fig, ax = plt.subplots(figsize=(14, 7))
    m, u = _scatter(ax, t_rel, depth, uid, highlighted=None)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("depth = probe y (µm)")
    ax.set_title(f"{session}  (no UM run; "
                  f"all {u:,} spikes grey α=1; sample {N_SAMPLE_PER_SESSION:,})")
    ax.set_xlim(0, dur)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    log.info("wrote %s", out_path)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--target", required=True,
                    help="AL032 | AL036 | dataset{N}_p{M} | all")
    return p.parse_args()


def main():
    args = parse_args()
    if args.target == "all":
        plot_concat(cfg.SESSIONS_AL032, OUT_DIR / "AL032.png", "AL032")
        plot_concat(cfg.SESSIONS_AL036, OUT_DIR / "AL036.png", "AL036")
        for s in cfg.SESSIONS_EXTRA_MOTION:
            if cfg.session_h5_path(s).exists():
                plot_single(s, OUT_DIR / f"{s}.png")
    elif args.target == "AL032":
        plot_concat(cfg.SESSIONS_AL032, OUT_DIR / "AL032.png", "AL032")
    elif args.target == "AL036":
        plot_concat(cfg.SESSIONS_AL036, OUT_DIR / "AL036.png", "AL036")
    elif args.target in cfg.SESSIONS_EXTRA_MOTION:
        plot_single(args.target, OUT_DIR / f"{args.target}.png")
    else:
        raise ValueError(f"unknown target: {args.target}")


if __name__ == "__main__":
    main()
