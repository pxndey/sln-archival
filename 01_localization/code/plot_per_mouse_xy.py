"""
Per-mouse spike-localization XY scatter plots, with the probe geometry in the
background. Uses `xyz_global_tpca` from the per-session H5s.

Three modes:
  - mouse-overlay (AL032, AL036): all sessions overlaid on the same probe
    geometry, color-coded by session.
  - per-probe (extra-motion): one PNG per probe H5, single color, with that
    probe's own SpikeGLX-derived geometry.

Outputs land in /scratch/ap7151/neurips-week/99_figures/localization/per_mouse_xy/.

Usage
-----
    python plot_per_mouse_xy.py --target AL032
    python plot_per_mouse_xy.py --target AL036
    python plot_per_mouse_xy.py --target dataset1_p1
"""
from __future__ import annotations
import argparse
import logging
import os
import sys
import tempfile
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

OUT_DIR = Path("/scratch/ap7151/neurips-week/99_figures/localization/per_mouse_xy")
N_SAMPLE_PER_SESSION = 200_000


def load_channel_positions(any_session: str) -> np.ndarray:
    """For AL032/AL036: load from KS dir. For extra-motion: read SpikeGLX
    via SI (with the symlink-tmpdir trick to avoid stream collisions)."""
    if cfg.is_no_ks_session(any_session):
        import spikeinterface.extractors as se
        dataset_dir, basename = cfg.extra_motion_paths(any_session)
        with tempfile.TemporaryDirectory(prefix=f"plot_xy_{any_session}_") as td:
            tmpdir = Path(td)
            for ext in ("bin", "meta"):
                src = dataset_dir / f"{basename}.imec0.ap.{ext}"
                (tmpdir / f"{basename}.imec0.ap.{ext}").symlink_to(src)
            rec = se.read_spikeglx(str(tmpdir), stream_id="imec0.ap",
                                    load_sync_channel=False)
            return rec.get_channel_locations().astype(np.float64)
    else:
        return np.load(cfg.ks_dir(any_session) / "channel_positions.npy").astype(np.float64)


def sample_spikes(h5_path: Path, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (xy: (n, 2), amplitude: (n,))."""
    with h5py.File(h5_path, "r") as h:
        if "xyz_global_tpca" not in h:
            raise FileNotFoundError(f"{h5_path} has no xyz_global_tpca yet")
        N = h["xyz_global_tpca"].shape[0]
        n_take = min(n, N)
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(N, size=n_take, replace=False))
        xy  = h["xyz_global_tpca"][idx, :2]
        amp = h["amplitude"][idx]
    return xy, amp


def plot_overlay(sessions: list[str], out_path: Path, title: str):
    """Multi-session overlay (AL032 / AL036): one color per session."""
    cp = load_channel_positions(sessions[0])
    cmap = plt.get_cmap("tab20")
    fig, ax = plt.subplots(figsize=(11, 14))

    all_xy = []
    for i, s in enumerate(sessions):
        h5 = cfg.session_h5_path(s)
        if not h5.exists():
            log.warning("missing %s — skipping", h5); continue
        try:
            xy, _ = sample_spikes(h5, N_SAMPLE_PER_SESSION, seed=42 + i)
        except FileNotFoundError as e:
            log.warning("%s — skipping", e); continue
        c = cmap(i % 20)
        ax.scatter(xy[:, 0], xy[:, 1], s=0.6, alpha=0.25,
                   color=c, linewidths=0, label=s)
        all_xy.append(xy)
        log.info("  %s: plotted %d spikes  c=%s", s, len(xy), c[:3])

    ax.scatter(cp[:, 0], cp[:, 1], s=10, c="red", alpha=0.7, marker="s",
               linewidths=0.3, edgecolor="black", zorder=10, label="probe channels")
    ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    leg = ax.legend(loc="upper left", fontsize=6, framealpha=0.85, ncol=2,
                    markerscale=4)
    for h in leg.legend_handles:
        h.set_alpha(1.0)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=800, bbox_inches="tight")
    plt.close(fig)
    log.info("wrote %s", out_path)


def plot_single(session: str, out_path: Path):
    """Single-probe extra-motion plot."""
    cp = load_channel_positions(session)
    h5 = cfg.session_h5_path(session)
    xy, amp = sample_spikes(h5, N_SAMPLE_PER_SESSION, seed=42)
    fig, ax = plt.subplots(figsize=(7, 12))
    sc = ax.scatter(xy[:, 0], xy[:, 1], c=amp, cmap="viridis",
                    s=1.5, alpha=0.5, linewidths=0,
                    vmin=np.percentile(amp, 2), vmax=np.percentile(amp, 98))
    ax.scatter(cp[:, 0], cp[:, 1], s=10, c="red", alpha=0.7, marker="s",
               linewidths=0.3, edgecolor="black", zorder=10, label="probe channels")
    ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)")
    ax.set_title(f"{session}  ({N_SAMPLE_PER_SESSION:,} spikes; xyz_global_tpca; amplitude colormap)")
    ax.set_aspect("equal", adjustable="box")
    plt.colorbar(sc, ax=ax, label="amplitude")
    ax.legend(loc="upper left", fontsize=8)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=800, bbox_inches="tight")
    plt.close(fig)
    log.info("wrote %s", out_path)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--target", required=True,
                   help="AL032 | AL036 | dataset{N}_p{M}")
    return p.parse_args()


def main():
    args = parse_args()
    t = args.target
    out = OUT_DIR / f"{t}.png"
    if t == "AL032":
        plot_overlay(cfg.SESSIONS_AL032, out,
                     f"AL032 — {len(cfg.SESSIONS_AL032)} sessions overlaid (xyz_global_tpca, "
                     f"{N_SAMPLE_PER_SESSION:,}/session sample)")
    elif t == "AL036":
        plot_overlay(cfg.SESSIONS_AL036, out,
                     f"AL036 — {len(cfg.SESSIONS_AL036)} sessions overlaid (xyz_global_tpca, "
                     f"{N_SAMPLE_PER_SESSION:,}/session sample)")
    elif t in cfg.SESSIONS_EXTRA_MOTION:
        plot_single(t, out)
    else:
        raise ValueError(f"unknown target: {t}")


if __name__ == "__main__":
    main()
