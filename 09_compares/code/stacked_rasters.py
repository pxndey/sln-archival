"""Stacked spike rasters for ZigZag sessions: rows = raw, raw+DREDGE, ours.

Reads ap7151's inference caches + cached DREDGE motion packages.

Per session, writes two PNGs into /scratch/tjv235/zigzag_compare/rasters/:
  <stem>_stacked_full.png   full probe y range
  <stem>_stacked_zoom.png   y restricted to --y-lo/--y-hi (default 1500-2500 µm)

The raw and SLN+DREDGE rows reuse the cache's gl_raw and gl_sln_corrected
columns (column index 1 = y/depth). The middle "raw+DREDGE" row applies
the cached mp DREDGE motion package to gl_raw.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

AP7151 = Path("/scratch/ap7151/neurips-week/05_proposed")
sys.path.insert(0, str(AP7151 / "code"))

import dredge_wrapper as dw  # noqa: E402

OUT_DIR = Path("/scratch/tjv235/zigzag_compare/rasters")
OUT_DIR.mkdir(parents=True, exist_ok=True)

ROW_LABELS = ["raw  (monopolar)", "raw + DREDGE", "ours  (SLN + DREDGE)"]


def _load(stem: str):
    inf = AP7151 / "inference" / stem
    return dict(
        time_s            = np.load(inf / "time_s.npy", mmap_mode="r"),
        amplitude         = np.load(inf / "amplitude.npy", mmap_mode="r"),
        gl_raw            = np.load(inf / "gl_raw.npy", mmap_mode="r"),
        gl_sln_corrected  = np.load(inf / "gl_sln_corrected.npy", mmap_mode="r"),
    )


def _gl_mp(stem: str, gl_raw: np.ndarray, time_s: np.ndarray) -> np.ndarray:
    pkg = dw.MotionPackage.load(AP7151 / "misc" / "dredge" / f"{stem}_mp.npz")
    return dw.apply_motion_from_package(pkg, np.asarray(gl_raw), np.asarray(time_s))


def _row(ax, t, y, log_amp, title, ylim, ms, alpha):
    sc = ax.scatter(t, y, c=log_amp, s=ms, alpha=alpha,
                    cmap="viridis", rasterized=True, linewidths=0)
    ax.set_ylabel("y (µm)", fontsize=11)
    ax.set_ylim(*ylim)
    ax.text(0.005, 0.96, title, transform=ax.transAxes,
            fontsize=11, weight="bold", va="top",
            bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=2))
    return sc


def _stacked(stem: str, ylim, out: Path, ms: float, alpha: float,
             xlim=None):
    c = _load(stem)
    t  = np.asarray(c["time_s"])
    a  = np.asarray(c["amplitude"])
    log_amp = np.log10(np.abs(a) + 1e-9)

    raw_y = np.asarray(c["gl_raw"])[:, 1]
    mp    = _gl_mp(stem, np.asarray(c["gl_raw"]), t)[:, 1]
    sln   = np.asarray(c["gl_sln_corrected"])[:, 1]

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True,
                             gridspec_kw={"hspace": 0.05})
    sc = None
    for ax, y, label in zip(axes, [raw_y, mp, sln], ROW_LABELS):
        sc = _row(ax, t, y, log_amp, label, ylim, ms, alpha)
    axes[-1].set_xlabel("time (s)", fontsize=11)
    if xlim is not None:
        axes[-1].set_xlim(*xlim)
    title = f"{stem}  —  y = {ylim[0]:.0f}–{ylim[1]:.0f} µm"
    if xlim is not None:
        title += f"  —  t = {xlim[0]:.0f}–{xlim[1]:.0f} s"
    fig.suptitle(title, fontsize=12)
    cbar = fig.colorbar(sc, ax=axes, fraction=0.025, pad=0.01,
                        label="log10(|amp|)")
    cbar.ax.tick_params(labelsize=8)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stems", nargs="+",
                   default=["dataset1_p1", "dataset2_p1", "dataset3_p1"])
    p.add_argument("--y-lo", type=float, default=1500.0)
    p.add_argument("--y-hi", type=float, default=2500.0)
    p.add_argument("--t-lo", type=float, default=500.0)
    p.add_argument("--t-hi", type=float, default=1750.0)
    p.add_argument("--ms", type=float, default=0.35)
    p.add_argument("--alpha", type=float, default=0.35)
    args = p.parse_args()

    # Both versions keep the full probe y range. They differ only in the
    # time axis: `_full` shows the entire recording, `_zoom` is restricted
    # to (t_lo, t_hi).
    for stem in args.stems:
        c = _load(stem)
        full_y_lo = float(np.asarray(c["gl_raw"])[:, 1].min())
        full_y_hi = float(np.asarray(c["gl_raw"])[:, 1].max())
        ylim = (full_y_lo, full_y_hi)
        t = np.asarray(c["time_s"])
        full_xlim = (float(t.min()), float(t.max()))
        _stacked(stem, ylim,
                 OUT_DIR / f"{stem}_stacked_full.png",
                 args.ms, args.alpha, xlim=full_xlim)
        _stacked(stem, ylim,
                 OUT_DIR / f"{stem}_stacked_zoom.png",
                 args.ms, args.alpha, xlim=(args.t_lo, args.t_hi))


if __name__ == "__main__":
    main()
