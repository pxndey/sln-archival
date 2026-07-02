"""Generate KS+bombcell overview plots for the Steinmetz extra-motion sort.

Produces (under ``99_figures/localization/``):
  - ks_unit_count/extra_motion.png        — bar chart, good/mua/noise per session
  - depth_vs_time_ks/<session>.png        — depth-vs-time recolored by GOOD KS unit
  - split_half_match/dataset1_p1.png      — half1↔half2 unit XY positions w/ match arrows
  - amp_depth/extra_motion.png            — per-unit (depth, amplitude) scatter, all sessions

Run inline (no sbatch):
    singularity exec --overlay /scratch/ap7151/envs/pytorch.ext3:ro \\
        /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \\
        /bin/bash -c "source /ext3/env.sh && \\
            HDF5_USE_FILE_LOCKING=FALSE python3 plot_ks_overview.py [--target all]"
"""
from __future__ import annotations

import argparse
import logging
import os
import pickle
import sys
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import config as cfg

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["figure.dpi"] = 100

FIG_ROOT = Path("/scratch/ap7151/neurips-week/99_figures/localization")


def load_cluster_group(ks_dir: Path) -> pd.DataFrame:
    return pd.read_csv(ks_dir / "cluster_group.tsv", sep="\t")


def has_complete_sort(session: str) -> bool:
    ks = cfg.iblsorter_ks_dir(session)
    return all((ks / f).exists()
               for f in ("spike_times.npy", "spike_clusters.npy", "cluster_group.tsv"))


def complete_steinmetz_sessions() -> list[str]:
    return [s for s in cfg.SESSIONS_EXTRA_MOTION if has_complete_sort(s)]


# ---------------------------------------------------------------------------
# Plot 1: ks_unit_count
# ---------------------------------------------------------------------------
def plot_ks_unit_count(sessions: list[str]):
    log.info("plot_ks_unit_count: %d session(s)", len(sessions))
    out_dir = FIG_ROOT / "ks_unit_count"; out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in sessions:
        cg = load_cluster_group(cfg.iblsorter_ks_dir(s))
        counts = cg["group"].value_counts().to_dict()
        rows.append({"session": s,
                     "good": counts.get("good", 0),
                     "mua": counts.get("mua", 0),
                     "noise": counts.get("noise", 0)})
    df = pd.DataFrame(rows).set_index("session")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.7
    x = np.arange(len(df))
    bot = np.zeros(len(df))
    palette = {"good": "#2ca02c", "mua": "#ff7f0e", "noise": "#7f7f7f"}
    for col in ("good", "mua", "noise"):
        ax.bar(x, df[col].values, width, bottom=bot, label=col, color=palette[col])
        bot += df[col].values
    for i, total in enumerate(bot):
        ax.text(i, total + 20, f"{int(df.iloc[i]['good'])} good",
                ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(df.index.tolist(), rotation=30, ha="right")
    ax.set_ylabel("# clusters")
    ax.set_title(f"iblsorter + bombcell: cluster counts per Steinmetz session "
                 f"(thresholds = AL032/AL036 canonical)")
    ax.legend()
    fig.tight_layout()
    out = out_dir / "extra_motion.png"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    log.info("  → %s", out)


# ---------------------------------------------------------------------------
# Plot 2: depth_vs_time_ks
# ---------------------------------------------------------------------------
def plot_depth_vs_time_ks(sessions: list[str]):
    log.info("plot_depth_vs_time_ks: %d session(s)", len(sessions))
    out_dir = FIG_ROOT / "depth_vs_time_ks"; out_dir.mkdir(parents=True, exist_ok=True)
    for s in sessions:
        cg = load_cluster_group(cfg.iblsorter_ks_dir(s))
        good_ids = set(cg.loc[cg["group"] == "good", "cluster_id"].astype(int).tolist())

        h5_path = cfg.session_h5_path(s)
        with h5py.File(h5_path, "r") as h:
            t = h["sample_index"][:] / cfg.FS
            kscid = h["ks_cluster_id"][:]
            # Try TPCA-cleaned depth first, fall back to raw
            if "xyz_global_tpca" in h:
                y = h["xyz_global_tpca"][:, 1]
            else:
                y = h["xyz_global"][:, 1]

        is_good = np.isin(kscid, list(good_ids))
        is_unmatched = kscid < 0

        fig, ax = plt.subplots(figsize=(11, 5))
        # MUA / noise / unmatched: small grey background
        bg = ~is_good
        ax.scatter(t[bg], y[bg], s=0.3, c="#bbbbbb", alpha=0.3,
                   rasterized=True, label=f"mua/-1 (n={int(bg.sum())})")
        # GOOD: colored by cluster ID
        n_good_spikes = int(is_good.sum())
        if n_good_spikes:
            ax.scatter(t[is_good], y[is_good], s=0.6,
                       c=kscid[is_good] % 20, cmap="tab20",
                       alpha=0.6, rasterized=True,
                       label=f"good (n={n_good_spikes}, {len(good_ids)} units)")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("y (depth, µm)")
        ax.set_title(f"{s}  |  depth vs time, KS-good highlighted  "
                     f"(N={len(t)} H5 spikes, {n_good_spikes} good)")
        ax.legend(loc="upper right", framealpha=0.85, fontsize=9)
        ax.set_ylim(y.min() - 50, y.max() + 50)
        fig.tight_layout()
        out = out_dir / f"{s}.png"
        fig.savefig(out, bbox_inches="tight"); plt.close(fig)
        log.info("  → %s   %d good / %d total H5 spikes", out, n_good_spikes, len(t))


# ---------------------------------------------------------------------------
# Plot 3: split_half_match (dataset1_p1)
# ---------------------------------------------------------------------------
def _peak_xy_from_per_unit_waveforms(half_dir: Path, unit_ids: list[int]):
    """For each KS unit id in unit_ids, return (x, y) of the channel with the
    largest peak-to-peak amplitude in that unit's bombcell-extracted average
    waveform Unit{id}_RawSpikes.npy of shape (n_time, n_chan, 2)."""
    chan_pos = np.load(half_dir / "channel_positions.npy")  # (n_chan, 2)
    out = np.full((len(unit_ids), 2), np.nan)
    wf_dir = half_dir / "qMetrics" / "RawWaveforms"
    for k, uid in enumerate(unit_ids):
        f = wf_dir / f"Unit{uid}_RawSpikes.npy"
        if not f.exists():
            continue
        wf = np.load(f).mean(axis=-1)        # avg over the 2 quarters → (n_time, n_chan)
        ptp = wf.max(axis=0) - wf.min(axis=0)  # (n_chan,)
        ch = int(np.argmax(ptp))
        out[k] = chan_pos[ch]
    return out


def plot_split_half_match():
    splithalf_root = Path("/scratch/ap7151/neurips-week/03_preloc-unitmatch/dataset1_p1_splithalf")
    if not (splithalf_root / "MatchTable.csv").exists():
        log.warning("split_half_match: MatchTable.csv missing — skip")
        return
    out_dir = FIG_ROOT / "split_half_match"; out_dir.mkdir(parents=True, exist_ok=True)

    ci = pickle.load(open(splithalf_root / "ClusInfo.pickle", "rb"))
    good_h1 = np.asarray(ci["good_units"][0]).reshape(-1).astype(int).tolist()
    good_h2 = np.asarray(ci["good_units"][1]).reshape(-1).astype(int).tolist()

    xy_h1 = _peak_xy_from_per_unit_waveforms(splithalf_root / "half1", good_h1)
    xy_h2 = _peak_xy_from_per_unit_waveforms(splithalf_root / "half2", good_h2)
    log.info("  half1 good=%d  half2 good=%d", len(good_h1), len(good_h2))

    mt = pd.read_csv(splithalf_root / "MatchTable.csv")
    cross = mt[(mt["RecSes 1"] == 1) & (mt["RecSes 2"] == 2) & (mt["Matches"] == 1)]
    log.info("  thresholded cross-half matches (h1→h2): %d", len(cross))

    # Build dicts: ks_id -> position (good_h1 entries are KS cluster ids)
    pos1 = {uid: xy_h1[i] for i, uid in enumerate(good_h1)}
    pos2 = {uid: xy_h2[i] for i, uid in enumerate(good_h2)}

    # For each match row: connect (RecSes1 ID1) → (RecSes2 ID2). IDs in MatchTable
    # are the raw KS cluster ids (1-based in the CSV — verified empirically).
    fig, ax = plt.subplots(figsize=(8, 10))
    ax.scatter(xy_h1[:, 0], xy_h1[:, 1], s=80, c="#1f77b4",
               edgecolors="white", linewidth=0.5, zorder=3, label=f"half1 good (n={len(good_h1)})")
    ax.scatter(xy_h2[:, 0] + 70, xy_h2[:, 1], s=80, c="#d62728",
               edgecolors="white", linewidth=0.5, zorder=3, label=f"half2 good (n={len(good_h2)})")
    drawn = 0
    for _, row in cross.iterrows():
        u1 = int(row["ID1"]); u2 = int(row["ID2"])
        if u1 not in pos1 or u2 not in pos2:
            continue
        x1, y1 = pos1[u1]
        x2, y2 = pos2[u2]
        ax.plot([x1, x2 + 70], [y1, y2], "-", c="#444444", alpha=0.4, lw=0.7, zorder=2)
        drawn += 1
    ax.set_xlabel("x (µm) — half2 offset by +70 µm for clarity")
    ax.set_ylabel("y (depth, µm)")
    ax.set_title(f"dataset1_p1 split-half UnitMatch  |  "
                 f"{drawn} cross-half thresholded matches  |  47 good units / half")
    ax.legend(loc="lower right", fontsize=10)
    fig.tight_layout()
    out = out_dir / "dataset1_p1.png"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    log.info("  → %s   %d arrows drawn", out, drawn)


# ---------------------------------------------------------------------------
# Plot 4: amp_depth (per session amplitude vs depth, good units only)
# ---------------------------------------------------------------------------
def plot_amp_depth(sessions: list[str]):
    log.info("plot_amp_depth: %d session(s)", len(sessions))
    out_dir = FIG_ROOT / "amp_depth"; out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, len(sessions), figsize=(3.5 * len(sessions), 6),
                             sharey=True)
    if len(sessions) == 1:
        axes = [axes]
    for ax, s in zip(axes, sessions):
        cg = load_cluster_group(cfg.iblsorter_ks_dir(s))
        good_ids = set(cg.loc[cg["group"] == "good", "cluster_id"].astype(int).tolist())
        with h5py.File(cfg.session_h5_path(s), "r") as h:
            kscid = h["ks_cluster_id"][:]
            amp = h["amplitude"][:]
            if "xyz_global_tpca" in h:
                y = h["xyz_global_tpca"][:, 1]
            else:
                y = h["xyz_global"][:, 1]
        # per-unit aggregates (good only)
        if not good_ids:
            ax.text(0.5, 0.5, "no good units", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(s, fontsize=9)
            continue
        sel = np.isin(kscid, list(good_ids))
        u_ids = kscid[sel]
        u_amp = amp[sel]
        u_y = y[sel]
        # detect_peaks emits negative amplitudes (peak_sign="neg") — abs for log
        df = pd.DataFrame({"u": u_ids, "amp": np.abs(u_amp), "y": u_y})
        per_u = df.groupby("u").agg(amp_mean=("amp", "mean"),
                                    y_mean=("y", "mean"),
                                    n=("amp", "size")).reset_index()
        ax.scatter(per_u["amp_mean"], per_u["y_mean"],
                   s=np.clip(per_u["n"] / 50, 5, 80),
                   c=per_u["u"] % 20, cmap="tab20", alpha=0.85, edgecolors="black", lw=0.3)
        ax.set_title(f"{s}\n{len(per_u)} good units", fontsize=9)
        ax.set_xlabel("|mean amplitude|")
        ax.set_xscale("log")
    axes[0].set_ylabel("y (depth, µm)")
    fig.suptitle("Steinmetz iblsorter+bombcell: GOOD-unit (depth × mean amplitude), size ~ n spikes",
                 fontsize=10)
    fig.tight_layout()
    out = out_dir / "extra_motion.png"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    log.info("  → %s", out)


# ---------------------------------------------------------------------------
# Plot 5: detect_peaks raster colored by KS-match
# detect_peaks (NOT KS) spike times, subsampled to 100k per session;
# colored by the synced ks_cluster_id (good=color by cluster, mua=grey,
# unmatched=red).
# ---------------------------------------------------------------------------
def plot_detect_peaks_ks_colored(sessions: list[str], n_subsample: int = 100_000,
                                 seed: int = 0):
    log.info("plot_detect_peaks_ks_colored: %d session(s), subsample=%d",
             len(sessions), n_subsample)
    out_dir = FIG_ROOT / "detect_peaks_ks_colored"; out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    for s in sessions:
        cg = load_cluster_group(cfg.iblsorter_ks_dir(s))
        good_ids = set(cg.loc[cg["group"] == "good", "cluster_id"].astype(int).tolist())

        with h5py.File(cfg.session_h5_path(s), "r") as h:
            n_total = h["sample_index"].shape[0]
            idx = rng.choice(n_total, size=min(n_subsample, n_total), replace=False)
            idx.sort()
            t = h["sample_index"][idx] / cfg.FS
            kscid = h["ks_cluster_id"][idx]
            if "xyz_global_tpca" in h:
                y = h["xyz_global_tpca"][idx, 1]
            else:
                y = h["xyz_global"][idx, 1]

        is_unmatched = kscid < 0
        is_good = np.isin(kscid, list(good_ids))
        is_mua = (~is_unmatched) & (~is_good)

        fig, ax = plt.subplots(figsize=(11, 5))
        # MUA — grey background
        ax.scatter(t[is_mua], y[is_mua], s=1.0, c="#bbbbbb", alpha=0.35,
                   rasterized=True, label=f"matched→mua ({int(is_mua.sum())})")
        # Unmatched (no KS within 1 ms) — light red
        ax.scatter(t[is_unmatched], y[is_unmatched], s=1.4, c="#ff6363", alpha=0.5,
                   rasterized=True, label=f"unmatched ({int(is_unmatched.sum())})")
        # GOOD — colored by cluster
        if is_good.any():
            ax.scatter(t[is_good], y[is_good], s=1.6,
                       c=kscid[is_good] % 20, cmap="tab20",
                       alpha=0.85, rasterized=True,
                       label=f"matched→good ({int(is_good.sum())}, "
                             f"{len(good_ids)} units)")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("y (depth, µm)")
        ax.set_title(f"{s}  |  detect_peaks raster colored by synced KS cluster  "
                     f"(N_subsample={len(idx)} / {n_total} total spikes)")
        ax.legend(loc="upper right", framealpha=0.85, fontsize=9)
        ax.set_ylim(y.min() - 50, y.max() + 50)
        fig.tight_layout()
        out = out_dir / f"{s}.png"
        fig.savefig(out, bbox_inches="tight"); plt.close(fig)
        log.info("  → %s   good=%d  mua=%d  unmatched=%d (out of %d subsample)",
                 out, int(is_good.sum()), int(is_mua.sum()),
                 int(is_unmatched.sum()), len(idx))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target", default="all",
                   choices=["all", "ks_unit_count", "depth_vs_time_ks",
                            "split_half_match", "amp_depth",
                            "detect_peaks_ks_colored"])
    p.add_argument("--n-subsample", type=int, default=100_000,
                   help="Subsample size for detect_peaks_ks_colored (default 100k).")
    args = p.parse_args()

    sessions = complete_steinmetz_sessions()
    log.info("Found %d completed Steinmetz sorts: %s", len(sessions), sessions)

    if args.target in ("all", "ks_unit_count"):
        plot_ks_unit_count(sessions)
    if args.target in ("all", "depth_vs_time_ks"):
        plot_depth_vs_time_ks(sessions)
    if args.target in ("all", "split_half_match"):
        plot_split_half_match()
    if args.target in ("all", "amp_depth"):
        plot_amp_depth(sessions)
    if args.target in ("all", "detect_peaks_ks_colored"):
        plot_detect_peaks_ks_colored(sessions, n_subsample=args.n_subsample)


if __name__ == "__main__":
    main()
