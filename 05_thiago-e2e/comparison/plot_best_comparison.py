"""Focused comparison of raw vs DREDge nonrigid vs best e2e model.

Produces two figures:
  best_comparison_raster.png            — 3-panel anchor-tracks raster
  best_comparison_pearson_to_mean.png   — 3 per-frame Pearson r vs MEAN curves
"""
from __future__ import annotations

import argparse, os, sys, time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from scipy.signal import find_peaks
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT     = Path(__file__).resolve().parent.parent
COMP_DIR = Path(__file__).resolve().parent
# H5 is read via cfg.H5_PATH (env-overridable); per-dataset retargets:
ICP_CSV  = Path("/scratch/ap7151/neurips-week/04_matching/results/within/"
                "dataset1_p1/icp_anchor_metrics.csv")
DRED_NR  = COMP_DIR / "dredge_outputs/dataset1_p1/nonrigid/motion.npz"
TXD      = Path("/scratch/ap7151/neurips-week/04_matching/results/transforms_icp")

sys.path.insert(0, str(COMP_DIR))
sys.path.insert(0, str(ROOT))
import config as cfg                                                     # noqa
from benchmark import interp_dredge, make_raster                        # noqa
from benchmark_icp import per_frame_corr_to_mean, all_pairs_corr_matrix  # noqa
from plot_anchor_tracks_e2e import (model_corrected_y,                   # noqa
                                     all_spikes_index_npy,
                                     select_anchors_and_tracks)

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

N_ANCHORS  = 8
SAMPLE_N   = 250_000
T_BIN_S    = 1.0
Y_BIN_UM   = 5.0


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e2e-run", action="append", default=None,
                    help="run name under encoder_pretrain/runs/. May be "
                         "repeated to plot multiple e2e models on the same "
                         "axes. Default = ['e2e_a0_head_plus_last'].")
    ap.add_argument("--start-frame", type=int, default=0,
                    help="restrict the Pearson-vs-mean curve to frames ≥ N. "
                         "The mean frame is also recomputed over only these "
                         "frames (so it represents the drift-window's "
                         "average, not contaminated by early stable frames). "
                         "Emits an extra '_fromN<start>.png' figure.")
    ap.add_argument("--zoom-y", default="1500,2500",
                    help="y-axis limits 'lo,hi' for the zoomed raster figure")
    ap.add_argument("--zoom-t", default="750,1500",
                    help="t-axis limits 'lo,hi' for the zoomed raster figure")
    ap.add_argument("--no-zoom", action="store_true",
                    help="skip the zoomed-raster figure")
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args()
    if not args.e2e_run:
        args.e2e_run = ["e2e_a0_head_plus_last"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device={device}  e2e_runs={args.e2e_run}")

    # ---- load H5 + ICP ty for anchor tracking ----
    t0 = time.time()
    df_icp = pd.read_csv(ICP_CSV).sort_values("session").reset_index(drop=True)
    ty_2d = df_icp["ty_um"].to_numpy()
    from h5_index import compute_session_index                       # noqa
    sidx = compute_session_index(cfg.H5_PATH, chunk_size_s=1.0,
                                 keep_gaps=False)
    n_bins = sidx["n_sessions"]
    fs     = sidx["fs"]
    starts = sidx["session_starts"]
    ends   = sidx["session_ends"]
    with h5py.File(cfg.H5_PATH, "r", rdcc_nbytes=256 * 1024 * 1024) as f:
        sample = f["sample_index"][:]
        xyz    = f["xyz_global_tpca"][:].astype(np.float64)
        a_all  = np.abs(f["alpha_tpca"][:]).astype(np.float64)
    y_raw = xyz[:, 1].astype(np.float32)
    N = len(y_raw)
    t_sec = (sample - sample[0]).astype(np.float64) / fs
    log(f"loaded H5 in {time.time()-t0:.1f}s  N={N:,}  n_bins={n_bins}")

    # ---- DREDge nonrigid corrected y ----
    z = np.load(DRED_NR)
    dred = dict(displacement=z["displacement"], t=z["temporal_bins_s"],
                y=z["spatial_bins_um"])
    dy = interp_dredge(dred, t_sec, y_raw)
    y_dredge = (y_raw - dy).astype(np.float32)
    log(f"applied DREDge nonrigid")

    # ---- e2e models corrected y (one per --e2e-run) ----
    scratch_idx = cfg.SPLITS_DIR / "_all_for_e2e_plot.npy"
    all_spikes_index_npy(scratch_idx, N)
    e2e_results = []   # list of (run_name, y_e2e, anchor_bin, ep)
    for run_name in args.e2e_run:
        rdir = ROOT / "runs" / run_name
        y_e2e, anchor_bin, ep = model_corrected_y(
            rdir, N, args.batch_size, args.num_workers, device, scratch_idx)
        e2e_results.append((run_name, y_e2e, anchor_bin, ep))
        log(f"e2e {run_name}: anchor={anchor_bin}, best_ep={ep}")

    # ---- anchor-tracks selection (same as plot_anchor_tracks_e2e) ----
    n_sessions = min(len(df_icp), n_bins)
    anchor_y, tracks_idx = select_anchors_and_tracks(
        starts, ends, xyz[:, 0], y_raw, a_all, ty_2d,
        n_sessions, N_ANCHORS)
    log(f"anchors at y (µm): {[f'{v:.0f}' for v in anchor_y]}")

    rng = np.random.default_rng(0)
    bg_idx = rng.choice(N, min(SAMPLE_N, N), replace=False)
    cmap = plt.get_cmap("tab10")

    panels = [
        (y_raw,    "RAW depth raster"),
        (y_dredge, "DREDge nonrigid"),
    ] + [
        (y, f"e2e model: {n} (anchor={a}, ep {e})")
        for n, y, a, e in e2e_results
    ]

    # ---- raster figure ----
    n_panels = len(panels)
    fig, axes = plt.subplots(n_panels, 1, figsize=(14, 3.6 * n_panels + 1),
                              sharex=True)
    if n_panels == 1:
        axes = [axes]
    y_lo = min(p[0].min() for p in panels) - 20
    y_hi = max(p[0].max() for p in panels) + 20
    for ax, (ydata, ttl) in zip(axes, panels):
        ax.scatter(t_sec[bg_idx], ydata[bg_idx], s=0.4, c="0.25",
                   alpha=1.0, linewidths=0, rasterized=True)
        for a_i, y_a in enumerate(anchor_y):
            idx = tracks_idx[a_i]
            if len(idx) == 0:
                continue
            ax.scatter(t_sec[idx], ydata[idx], s=2.5,
                       c=[cmap(a_i % 10)], alpha=0.85, linewidths=0,
                       rasterized=True,
                       label=f"anchor {a_i}: y0≈{y_a:.0f} µm")
        ax.set_ylabel("depth y (µm)")
        ax.set_title(ttl, fontsize=11)
        ax.set_ylim(y_lo, y_hi)
    axes[-1].set_xlabel("time (s)")
    axes[0].legend(fontsize=8, loc="upper right", framealpha=0.9, ncol=2)
    fig.tight_layout()
    out_dir = COMP_DIR / "results" / cfg.H5_PATH.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    out_raster = out_dir / "best_comparison_raster.png"
    fig.savefig(out_raster, dpi=800, bbox_inches="tight"); plt.close(fig)
    log(f"wrote {out_raster}  ({out_raster.stat().st_size/1e6:.2f} MB)")

    # ---- per-frame Pearson r vs MEAN figure ----
    t_max = float(t_sec.max())
    all_ys = [y_raw, y_dredge] + [r[1] for r in e2e_results]
    y_min_r = float(np.floor(min(y.min() for y in all_ys))) - 5.0
    y_max_r = float(np.ceil(max(y.max() for y in all_ys)))  + 5.0
    palette = {"raw": "0.4", "dredge_nonrigid": "C3"}
    e2e_colors = ["C5", "C2", "C1", "C4", "C6", "C7", "C8", "C9"]
    methods_for_curve = [("raw", y_raw), ("dredge_nonrigid", y_dredge)]
    for i, (name, y, _, _) in enumerate(e2e_results):
        palette[name] = e2e_colors[i % len(e2e_colors)]
        methods_for_curve.append((name, y))
    fig, ax = plt.subplots(figsize=(13, 4.5))
    for name, ydata in methods_for_curve:
        R, _, _ = make_raster(t_sec, ydata, t_max, y_min_r, y_max_r)
        c = per_frame_corr_to_mean(R)
        ax.plot(c, lw=0.8, color=palette[name], alpha=0.9,
                label=f"{name}  (mean={float(np.mean(c)):.4f})")
    ax.set_xlabel("frame index (1-s bin)")
    ax.set_ylabel("Pearson r to mean frame")
    ax.set_title("per-frame Pearson r vs each method's MEAN frame "
                 "(symmetric — no privileged ref)")
    ax.grid(alpha=0.3); ax.legend(fontsize=10, loc="lower left")
    fig.tight_layout()
    out_curve = out_dir / "best_comparison_pearson_to_mean.png"
    fig.savefig(out_curve, dpi=800); plt.close(fig)
    log(f"wrote {out_curve}")

    # ---- Pearson-vs-mean restricted to frames >= start_frame ----
    if args.start_frame > 0:
        s = int(args.start_frame)
        fig, ax = plt.subplots(figsize=(13, 4.5))
        for name, ydata in methods_for_curve:
            R_full, _, _ = make_raster(t_sec, ydata, t_max, y_min_r, y_max_r)
            R_sub = R_full[:, s:]                         # frames ≥ start
            c = per_frame_corr_to_mean(R_sub)             # mean recomputed on R_sub
            ax.plot(np.arange(s, s + len(c)), c, lw=0.8,
                    color=palette[name], alpha=0.9,
                    label=f"{name}  (mean={float(np.mean(c)):.4f})")
        ax.axvline(s, color="grey", ls="--", lw=0.6,
                   label=f"start frame = {s}")
        ax.set_xlabel("frame index (1-s bin)")
        ax.set_ylabel("Pearson r to mean frame (over frames ≥ start)")
        ax.set_title(f"per-frame Pearson r vs MEAN frame, "
                     f"computed only over frames ≥ {s}")
        ax.grid(alpha=0.3); ax.legend(fontsize=10, loc="lower left")
        fig.tight_layout()
        out_curve_s = out_dir / f"best_comparison_pearson_to_mean_from{s}.png"
        fig.savefig(out_curve_s, dpi=800); plt.close(fig)
        log(f"wrote {out_curve_s}")

    # ---- T×T all-pairs correlation matrices (one panel per method) ----
    corr_mats = {}
    for name, ydata in methods_for_curve:
        R, _, _ = make_raster(t_sec, ydata, t_max, y_min_r, y_max_r)
        C, mean_off = all_pairs_corr_matrix(R)
        corr_mats[name] = (C, mean_off)
    n_meth = len(corr_mats)
    fig, axes = plt.subplots(1, n_meth, figsize=(3.6 * n_meth, 4),
                              sharex=True, sharey=True)
    if n_meth == 1:
        axes = [axes]
    vmin = min(C.min() for C, _ in corr_mats.values())
    vmax = 1.0
    T_disp = next(iter(corr_mats.values()))[0].shape[0]
    for ax, (name, (C, mean_off)) in zip(axes, corr_mats.items()):
        im = ax.imshow(C, cmap="viridis", vmin=vmin, vmax=vmax,
                        origin="lower", aspect="equal",
                        extent=[0, T_disp, 0, T_disp])
        ax.set_title(f"{name}\nupper-tri mean = {mean_off:.4f}", fontsize=9)
        ax.set_xlabel("frame j"); ax.set_ylabel("frame i")
    fig.suptitle("All-pairs Pearson correlation between raster columns",
                 y=1.02)
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, label="Pearson r")
    out_corrmat = out_dir / "best_comparison_corr_matrices.png"
    fig.savefig(out_corrmat, dpi=800, bbox_inches="tight"); plt.close(fig)
    log(f"wrote {out_corrmat}  ({out_corrmat.stat().st_size/1e6:.2f} MB)")

    # ---- zoomed raster (matches anchor_tracks_*_zoomed style) ----
    if not args.no_zoom:
        zy_lo, zy_hi = (float(v) for v in args.zoom_y.split(","))
        zt_lo, zt_hi = (float(v) for v in args.zoom_t.split(","))
        fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=True)
        for ax, (ydata, ttl) in zip(axes, panels):
            ax.scatter(t_sec[bg_idx], ydata[bg_idx], s=0.6, c="0.25",
                       alpha=1.0, linewidths=0, rasterized=True)
            for a_i, y_a in enumerate(anchor_y):
                idx = tracks_idx[a_i]
                if len(idx) == 0:
                    continue
                ax.scatter(t_sec[idx], ydata[idx], s=4.0,
                           c=[cmap(a_i % 10)], alpha=0.9, linewidths=0,
                           rasterized=True,
                           label=f"anchor {a_i}: y0≈{y_a:.0f} µm")
            ax.set_ylabel("depth y (µm)")
            ax.set_title(ttl + " (zoomed)", fontsize=11)
            ax.set_ylim(zy_lo, zy_hi); ax.set_xlim(zt_lo, zt_hi)
        axes[-1].set_xlabel("time (s)")
        axes[0].legend(fontsize=8, loc="upper right", framealpha=0.9, ncol=2)
        fig.tight_layout()
        out_zoom = out_dir / "best_comparison_raster_zoomed.png"
        fig.savefig(out_zoom, dpi=800, bbox_inches="tight"); plt.close(fig)
        log(f"wrote {out_zoom}  ({out_zoom.stat().st_size/1e6:.2f} MB)")

    log(f"DONE  total elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
