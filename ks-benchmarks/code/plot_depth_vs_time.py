"""Per-session 1×4 depth-vs-time raster comparing the 4 ks-benchmark configs.

For each session (default: all 6 extra-motion sessions) produce one PNG with
4 columns, one per config (01_stock | 02_ext_loc | 03_ext_drift |
04_full_external). Each panel is a depth-vs-time scatter of KS spikes
colored by bombcell good (green) / mua (orange) / noise (grey). Spike depth
is the cluster's template peak depth; spike time = spike_times.npy / fs.

Reads from each config's KS output dir (cfg.bench_out_dir):
    spike_times.npy        (N,)        int64, samples
    spike_clusters.npy     (N,)        int64
    templates.npy          (n_t, T, C) float32  — used to find peak channel per template
    channel_positions.npy  (C, 2)      float32  (x, y); y is depth
    cluster_group.tsv      (from bombcell, optional)

Output: outputs/figures/depth_vs_time/{session}.png at dpi=800.

Usage
-----
    python plot_depth_vs_time.py                    # all 6 sessions
    python plot_depth_vs_time.py --session dataset1_p1
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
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

# Subsample for plot legibility — 250k spikes is plenty for a depth-v-time
# scatter and keeps the saved PNG manageable.
N_SAMPLE = 250_000

GROUP_COLOR = {
    "good":  ("#2ca02c", 0.6),
    "mua":   ("#ff7f0e", 0.3),
    "noise": ("#7f7f7f", 0.15),
    "?":     ("#1f77b4", 0.3),    # un-curated
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--session", default=None,
                   choices=cfg.SESSIONS,
                   help="Session to plot. Default: all 6.")
    return p.parse_args()


def template_depths(templates: np.ndarray, channel_positions: np.ndarray) -> np.ndarray:
    """For each template, return the depth (y) of its peak-amplitude channel.

    `templates` shape: (n_templates, n_time, n_channels)
    `channel_positions` shape: (n_channels, 2)  with column 1 = y
    """
    ptp = templates.max(axis=1) - templates.min(axis=1)   # (n_templates, n_chan)
    peak_chan = ptp.argmax(axis=1)                         # (n_templates,)
    return channel_positions[peak_chan, 1]


def load_one_config(config_name: str, session: str):
    """Returns (times_s, depths, groups) or None if the KS output is
    missing/empty for this config × session."""
    ks_dir = cfg.bench_out_dir(config_name, session)
    if not ks_dir.exists():
        log.warning("[%s/%s] missing KS dir %s", config_name, session, ks_dir)
        return None

    needed = ["spike_times.npy", "spike_clusters.npy", "templates.npy",
              "channel_positions.npy"]
    for f in needed:
        if not (ks_dir / f).exists():
            log.warning("[%s/%s] missing %s in %s", config_name, session, f, ks_dir)
            return None

    spike_times    = np.load(ks_dir / "spike_times.npy").astype(np.int64).ravel()
    spike_clusters = np.load(ks_dir / "spike_clusters.npy").astype(np.int64).ravel()
    templates      = np.load(ks_dir / "templates.npy")
    chan_pos       = np.load(ks_dir / "channel_positions.npy")
    n_templates = templates.shape[0]
    tpl_depth = template_depths(templates, chan_pos)         # (n_templates,)

    cluster_group_tsv = ks_dir / "cluster_group.tsv"
    if cluster_group_tsv.exists():
        cg = pd.read_csv(cluster_group_tsv, sep="\t")
        # cluster_id column may be int or string — normalize
        cluster_to_group = dict(
            zip(cg["cluster_id"].astype(int), cg["group"].astype(str))
        )
    else:
        log.warning("[%s/%s] no cluster_group.tsv — coloring all spikes as ?",
                    config_name, session)
        cluster_to_group = {}

    times_s = spike_times.astype(np.float64) / cfg.FS
    # Spike depth = its cluster template's peak-channel depth.
    in_range = (spike_clusters >= 0) & (spike_clusters < n_templates)
    if not in_range.all():
        log.warning("[%s/%s] %d / %d spike_clusters out of templates range; dropping",
                    config_name, session, int((~in_range).sum()), len(spike_clusters))
    times_s = times_s[in_range]
    spike_clusters = spike_clusters[in_range]
    depths = tpl_depth[spike_clusters]
    groups = np.array([cluster_to_group.get(int(c), "?") for c in spike_clusters])

    if len(times_s) > N_SAMPLE:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(times_s), size=N_SAMPLE, replace=False)
        idx.sort()
        times_s = times_s[idx]
        depths  = depths[idx]
        groups  = groups[idx]

    return times_s, depths, groups


def plot_session(session: str, out_path: Path):
    fig, axes = plt.subplots(1, 4, figsize=(28, 7), sharex=True, sharey=True)
    duration_s = 0.0
    yrange = [np.inf, -np.inf]
    n_ok = 0
    for ax, config_name in zip(axes, cfg.CONFIG_NAMES):
        data = load_one_config(config_name, session)
        if data is None:
            ax.text(0.5, 0.5, f"[{config_name}]\nMISSING",
                    transform=ax.transAxes, ha="center", va="center",
                    fontsize=12, color="red")
            ax.set_title(config_name, fontsize=11)
            continue
        n_ok += 1
        t, d, g = data
        for grp, (color, alpha) in GROUP_COLOR.items():
            mask = g == grp
            if mask.any():
                ax.scatter(t[mask], d[mask], s=0.4, c=color, alpha=alpha,
                           linewidths=0, label=f"{grp} (n={int(mask.sum())})")
        counts = pd.Series(g).value_counts().to_dict()
        title = f"{config_name}\n" + "  ".join(
            f"{k}={counts.get(k, 0):,}" for k in ("good", "mua", "noise", "?")
        )
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("time (s)")
        ax.legend(loc="upper right", fontsize=7, framealpha=0.85, markerscale=4)
        duration_s = max(duration_s, float(t.max()) if len(t) else 0.0)
        if len(d):
            yrange = [min(yrange[0], float(d.min())),
                      max(yrange[1], float(d.max()))]

    if n_ok == 0:
        log.warning("[%s] no configs had usable output — skipping plot", session)
        plt.close(fig)
        return

    axes[0].set_ylabel("template peak channel depth (µm)")
    if duration_s > 0:
        axes[0].set_xlim(0, duration_s)
    if np.isfinite(yrange[0]) and np.isfinite(yrange[1]):
        axes[0].set_ylim(yrange[0] - 20, yrange[1] + 20)
    fig.suptitle(f"{session}  —  ks-benchmarks depth vs time, all 4 configs",
                 fontsize=13, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=800, bbox_inches="tight")
    plt.close(fig)
    log.info("wrote %s", out_path)


def main():
    args = parse_args()
    sessions = [args.session] if args.session else list(cfg.SESSIONS)
    out_root = cfg.FIG_ROOT / "depth_vs_time"
    for s in sessions:
        plot_session(s, out_root / f"{s}.png")


if __name__ == "__main__":
    main()
