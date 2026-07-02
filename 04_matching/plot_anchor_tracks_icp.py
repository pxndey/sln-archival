"""3-panel anchor-tracks plot: pre vs rigid vs affine ICP correction.

Port of /scratch/ap7151/tjv235-paths/zigzag/motion_estimation/plot_anchor_tracks_icp.py
generalized to consume a source H5, the within-recording 2D-ICP CSV
(for the per-bin Δy used to predict each anchor's location), and one
matrices JSON (used for both rigid and affine families).

  panel 1: pre — no correction
  panel 2: rigid, anchor bin 0   — applied to all spikes
  panel 3: affine, anchor bin 0  — applied to all spikes

Anchor selection: 8 depth peaks of bin-0's α-weighted depth profile.
Tracking: per-bin window of ±25 µm around `anchor_y - ty_um[bin]`,
restricted to top-30% |α| spikes. Same tab10 color across all panels
so you can follow each anchor through pre → rigid → affine.
"""
from __future__ import annotations

import argparse, os, sys, time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from h5_index import compute_session_index  # noqa: E402
from icp_apply import load_matrices, apply_per_bin  # noqa: E402

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

DPI = 800
N_ANCHORS = 4
ALPHA_PCT = 70
WINDOW_UM = 25.0
Y_BIN_UM = 5.0
PEAK_DIST_BINS = int(40.0 / Y_BIN_UM)
SAMPLE_N = 200_000


def _log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--h5", required=True, type=Path)
    p.add_argument("--anchor-csv", required=True, type=Path,
                   help="icp_anchor_metrics.csv from icp_within_recording.py "
                        "(used for ty_um per bin → tracking)")
    p.add_argument("--matrices-json", required=True, type=Path,
                   help="pairwise_transform_matrices.json from "
                        "transforms_icp.py")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--out-zoomed", default=None, type=Path,
                   help="optional zoomed-window output path")
    p.add_argument("--zoom-y", default=None,
                   help="'lo,hi' µm (default: auto-omit zoom plot)")
    p.add_argument("--zoom-t", default=None,
                   help="'lo,hi' seconds (default: auto-omit zoom plot)")
    p.add_argument("--chunk-size-s", type=float, default=1.0)
    p.add_argument("--n-anchors", type=int, default=N_ANCHORS)
    return p.parse_args()


def main():
    args = parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    df_icp = pd.read_csv(args.anchor_csv).sort_values("session").reset_index(
        drop=True)
    ty = df_icp["ty_um"].to_numpy()

    idx = compute_session_index(args.h5, chunk_size_s=args.chunk_size_s)
    n_bins = idx["n_sessions"]
    starts = idx["session_starts"]
    ends = idx["session_ends"]
    sid = idx["session_id"]
    fs = idx["fs"]

    with h5py.File(args.h5, "r", rdcc_nbytes=256 * 1024 * 1024) as f:
        sample = f["sample_index"][:]
        xyz = f["xyz_global_tpca"][:].astype(np.float64)
        a_all = np.abs(f["alpha_tpca"][:]).astype(np.float64)
    y_all = xyz[:, 1]
    N = len(y_all)
    t_sec_all = (sample - sample[0]) / fs
    _log(f"loaded H5 in {time.time()-t0:.1f}s  N={N:,}  n_bins={n_bins}")

    alpha_thr = np.quantile(a_all, ALPHA_PCT / 100.0)

    s0, e0 = int(starts[0]), int(ends[0])
    y0 = y_all[s0:e0]
    a0 = a_all[s0:e0]
    sel0 = a0 >= np.quantile(a0, ALPHA_PCT / 100.0)
    edges = np.arange(y_all.min() - 5.0, y_all.max() + 5.0 + Y_BIN_UM,
                      Y_BIN_UM)
    centers = 0.5 * (edges[:-1] + edges[1:])
    h0, _ = np.histogram(y0[sel0], bins=edges, weights=a0[sel0])
    h0s = np.convolve(h0, np.ones(5) / 5, mode="same")
    peaks, props = find_peaks(h0s, distance=PEAK_DIST_BINS,
                              height=0.05 * h0s.max())
    order = np.argsort(props["peak_heights"])[::-1][:args.n_anchors]
    anchor_y = np.sort(centers[peaks[order]])
    _log(f"anchors at y (µm): {[f'{v:.0f}' for v in anchor_y]}")

    n_sessions = min(len(df_icp), n_bins)
    tracks_idx = {a: [] for a in range(len(anchor_y))}
    for k in range(n_sessions):
        s, e = int(starts[k]), int(ends[k])
        idx_session = np.arange(s, e)
        sel = a_all[s:e] >= alpha_thr
        idx_high = idx_session[sel]
        y_k = y_all[s:e][sel]
        dy = ty[k] if k < len(ty) else np.nan
        if not np.isfinite(dy):
            continue
        for a_i, y_a in enumerate(anchor_y):
            y_pred = y_a - dy
            mask = np.abs(y_k - y_pred) <= WINDOW_UM
            if mask.any():
                tracks_idx[a_i].extend(idx_high[mask].tolist())
    for a_i in range(len(anchor_y)):
        tracks_idx[a_i] = np.array(tracks_idx[a_i], dtype=np.int64)
        _log(f"  anchor {a_i}  y0≈{anchor_y[a_i]:.0f}  "
             f"n_tracked={len(tracks_idx[a_i]):,}")

    a_r, H_r = load_matrices(args.matrices_json, "rigid")
    a_a, H_a = load_matrices(args.matrices_json, "affine")
    assert a_r == a_a, "rigid and affine should share an anchor in this JSON"
    anchor = a_r
    _log(f"loaded matrices: anchor={anchor}  rigid={len(H_r)} bins  "
         f"affine={len(H_a)} bins")

    t1 = time.time()
    xyz_rigid = apply_per_bin(xyz, sid, anchor, H_r, n_bins)
    _log(f"applied rigid in {time.time()-t1:.1f}s")
    t1 = time.time()
    xyz_affine = apply_per_bin(xyz, sid, anchor, H_a, n_bins)
    _log(f"applied affine in {time.time()-t1:.1f}s")

    rng = np.random.default_rng(0)
    bg_idx = rng.choice(N, min(SAMPLE_N, N), replace=False)

    cmap = plt.get_cmap("tab10")
    fig, axes = plt.subplots(3, 1, figsize=(14, 13), sharex=True)
    panels = [
        (y_all, f"PRE — depth + tracked anchors  ({args.h5.stem})"),
        (xyz_rigid[:, 1],
         f"RIGID, anchor bin {anchor} — corrected depth + tracks"),
        (xyz_affine[:, 1],
         f"AFFINE, anchor bin {anchor} — corrected depth + tracks"),
    ]
    y_lo = min(p[0].min() for p in panels) - 20
    y_hi = max(p[0].max() for p in panels) + 20
    for ax, (ydata, ttl) in zip(axes, panels):
        ax.scatter(t_sec_all[bg_idx], ydata[bg_idx], s=0.4, c="0.25",
                   alpha=1.0, linewidths=0, rasterized=True)
        for a_i, y_a in enumerate(anchor_y):
            ix = tracks_idx[a_i]
            if len(ix) == 0:
                continue
            ax.scatter(t_sec_all[ix], ydata[ix], s=2.5,
                       c=[cmap(a_i % 10)], alpha=0.85, linewidths=0,
                       rasterized=True,
                       label=f"anchor {a_i}: y0≈{y_a:.0f} µm  "
                             f"(n={len(ix):,})")
        ax.set_ylabel("depth y (µm)")
        ax.set_title(ttl)
        ax.set_ylim(y_lo, y_hi)
    axes[-1].set_xlabel("time (s)")
    axes[0].legend(fontsize=8, loc="upper right", framealpha=0.9, ncol=2)
    fig.suptitle(f"anchor tracks pre/rigid/affine — "
                 f"n_anchors={len(anchor_y)}  "
                 f"(bg = {len(bg_idx):,} subsampled spikes, same idx in all panels)",
                 y=0.999)
    fig.tight_layout()
    fig.savefig(args.out, dpi=DPI)
    plt.close(fig)
    _log(f"wrote {args.out}  ({args.out.stat().st_size/1e6:.2f} MB)")

    if args.out_zoomed and args.zoom_y and args.zoom_t:
        zlo, zhi = (float(x) for x in args.zoom_y.split(","))
        tlo, thi = (float(x) for x in args.zoom_t.split(","))
        args.out_zoomed.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(3, 1, figsize=(14, 13), sharex=True)
        for ax, (ydata, ttl) in zip(axes, panels):
            ax.scatter(t_sec_all[bg_idx], ydata[bg_idx], s=0.6, c="0.25",
                       alpha=1.0, linewidths=0, rasterized=True)
            for a_i, y_a in enumerate(anchor_y):
                ix = tracks_idx[a_i]
                if len(ix) == 0:
                    continue
                ax.scatter(t_sec_all[ix], ydata[ix], s=4.0,
                           c=[cmap(a_i % 10)], alpha=0.9, linewidths=0,
                           rasterized=True,
                           label=f"anchor {a_i}: y0≈{y_a:.0f} µm")
            ax.set_ylabel("depth y (µm)")
            ax.set_title(ttl + " (zoomed)")
            ax.set_ylim(zlo, zhi)
            ax.set_xlim(tlo, thi)
        axes[-1].set_xlabel("time (s)")
        axes[0].legend(fontsize=8, loc="upper right", framealpha=0.9,
                       ncol=2)
        fig.tight_layout()
        fig.savefig(args.out_zoomed, dpi=DPI)
        plt.close(fig)
        _log(f"wrote {args.out_zoomed}  "
             f"({args.out_zoomed.stat().st_size/1e6:.2f} MB)")

    _log(f"DONE  elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
