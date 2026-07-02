"""Follow N depth anchors from bin 0 across all bins of one recording.

Refactor of /scratch/ap7151/tjv235-paths/zigzag/anchor_tracks.py:
  - Source bin boundaries from h5_index instead of pre-baked datasets.
  - Reads xyz_global_tpca, alpha_tpca, sample_index, fs from the source H5.
  - Reads per-bin Δy from the within-recording icp_anchor_metrics.csv that
    was produced by icp_within_recording.py.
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

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

DPI = 800
ALPHA_PCT = 70
WINDOW_UM = 25.0
Y_BIN_UM = 5.0
PEAK_DIST_BINS = int(40.0 / Y_BIN_UM)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--h5", required=True, type=Path)
    p.add_argument("--anchor-csv", required=True, type=Path,
                   help="path to icp_anchor_metrics.csv from icp_within_recording.py")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--chunk-size-s", type=float, default=1.0)
    p.add_argument("--n-anchors", type=int, default=8)
    p.add_argument("--y-min", type=float, default=None)
    p.add_argument("--y-max", type=float, default=None)
    p.add_argument("--x-min", type=float, default=None)
    p.add_argument("--x-max", type=float, default=None)
    p.add_argument("--out-name", default="anchor_tracks",
                   help="filename stem (no .png)")
    return p.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    df = pd.read_csv(args.anchor_csv).sort_values("session").reset_index(drop=True)
    ty = df["ty_um"].to_numpy()

    idx = compute_session_index(args.h5, chunk_size_s=args.chunk_size_s)
    starts = idx["session_starts"]
    ends = idx["session_ends"]
    n_sessions = idx["n_sessions"]
    fs = idx["fs"]

    if len(df) != n_sessions:
        print(f"WARN: anchor csv has {len(df)} rows but H5 has "
              f"{n_sessions} bins; truncating to min", flush=True)

    with h5py.File(args.h5, "r") as f:
        sample_index = f["sample_index"][:]
        y_all = f["xyz_global_tpca"][:, 1].astype(np.float64)
        a_all = np.abs(f["alpha_tpca"][:]).astype(np.float64)
    print(f"loaded h5 in {time.time()-t0:.1f}s  N={len(y_all):,}  "
          f"n_sessions={n_sessions}", flush=True)

    alpha_thr = np.quantile(a_all, ALPHA_PCT / 100.0)
    t_sec_all = (sample_index - sample_index[0]) / fs

    s0, e0 = int(starts[0]), int(ends[0])
    y0 = y_all[s0:e0]
    a0 = a_all[s0:e0]
    sel0 = a0 >= np.quantile(a0, ALPHA_PCT / 100.0)
    y0_h = y0[sel0]
    a0_h = a0[sel0]
    y_min, y_max = float(y_all.min()) - 5.0, float(y_all.max()) + 5.0
    edges = np.arange(y_min, y_max + Y_BIN_UM, Y_BIN_UM)
    centers = 0.5 * (edges[:-1] + edges[1:])
    h0, _ = np.histogram(y0_h, bins=edges, weights=a0_h)
    k = 5
    box = np.ones(k) / k
    h0s = np.convolve(h0, box, mode="same")

    peaks, props = find_peaks(h0s, distance=PEAK_DIST_BINS,
                              height=0.05 * h0s.max())
    peak_y = centers[peaks]
    peak_h = props["peak_heights"]
    if args.y_min is not None or args.y_max is not None:
        ylo = -np.inf if args.y_min is None else args.y_min
        yhi = +np.inf if args.y_max is None else args.y_max
        keep = (peak_y >= ylo) & (peak_y <= yhi)
        peak_y, peak_h = peak_y[keep], peak_h[keep]
    order = np.argsort(peak_h)[::-1][:args.n_anchors]
    anchor_y = np.sort(peak_y[order])
    print(f"selected {len(anchor_y)} anchors at y (µm): "
          f"{[f'{v:.0f}' for v in anchor_y]}", flush=True)

    cmap = plt.get_cmap("tab10")
    tracks = {a: ([], []) for a in range(len(anchor_y))}

    n_iter = min(n_sessions, len(ty))
    for k in range(n_iter):
        s, e = int(starts[k]), int(ends[k])
        y_k = y_all[s:e]
        a_k = a_all[s:e]
        t_k = t_sec_all[s:e]
        sel = a_k >= alpha_thr
        y_k = y_k[sel]
        t_k = t_k[sel]
        dy = ty[k]
        if not np.isfinite(dy):
            continue
        for a_i, y_a in enumerate(anchor_y):
            y_pred = y_a - dy
            mask = np.abs(y_k - y_pred) <= WINDOW_UM
            if mask.any():
                tracks[a_i][0].extend(t_k[mask].tolist())
                tracks[a_i][1].extend(y_k[mask].tolist())

    N_total = y_all.shape[0]
    bg_n = min(250_000, N_total)
    bg_idx = np.random.default_rng(0).choice(N_total, bg_n, replace=False)
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.scatter(t_sec_all[bg_idx], y_all[bg_idx], s=0.4, c="0.25",
               alpha=1.0, linewidths=0, rasterized=True,
               label=f"all spikes (n={bg_n:,} of {N_total:,})")
    for a_i, y_a in enumerate(anchor_y):
        ts, ys = tracks[a_i]
        ts = np.asarray(ts)
        ys = np.asarray(ys)
        col = cmap(a_i % 10)
        ax.scatter(ts, ys, s=2.5, c=[col], alpha=0.85,
                   linewidths=0, rasterized=True,
                   label=f"anchor {a_i}: y0≈{y_a:.0f} µm  (n={len(ts):,})")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("y / depth (µm)")
    ax.set_title(f"{args.h5.name} — {len(anchor_y)} bin-0 anchors followed "
                 f"via ICP-Δy (window=±{WINDOW_UM:.0f} µm)")
    ax.legend(fontsize=8, loc="upper right", framealpha=0.9, ncol=2)
    if args.y_min is not None or args.y_max is not None:
        ax.set_ylim(args.y_min, args.y_max)
    if args.x_min is not None or args.x_max is not None:
        ax.set_xlim(args.x_min, args.x_max)
    fig.tight_layout()
    out_path = args.out_dir / f"{args.out_name}.png"
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    print(f"wrote {out_path}", flush=True)
    print(f"elapsed {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
