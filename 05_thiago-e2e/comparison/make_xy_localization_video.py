"""3-panel localization video: monopole / DREDge-corrected / exp03a e2e.

Sliding time window (default 5s wide, stepping 1s), one frame per step.
Each panel plots high-α spikes' projection on the chosen probe-face plane
(--axes xy or yz) within the current window. Title shows the current time.
Output: comparison/results/<stem>/localization_<axes>_video.mp4

Inputs (per stem; resolved via cfg.H5_PATH):
  H5:                   01_localization/h5/<stem>.h5
  DREDge:               comparison/dredge_outputs/<stem>/nonrigid/motion.npz
  exp03a checkpoint:    runs/<E2E_RUN>/best_model.pt
                          (auto-caches predictions__<stem>.npy on first call)

Submit:
  sbatch --export=ALL,H5_PATH=$H5_DIR/dataset1_p1.h5,AXES=xy \
         comparison/slurm/make_localization_video.sbatch
  sbatch --export=ALL,H5_PATH=$H5_DIR/dataset1_p1.h5,AXES=yz \
         comparison/slurm/make_localization_video.sbatch
"""
from __future__ import annotations
import argparse, os, sys, time
from pathlib import Path

import h5py
import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as manim

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

ROOT      = Path(__file__).resolve().parent.parent
COMP_DIR  = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(COMP_DIR))

import config as cfg                                                      # noqa: E402
from benchmark import interp_dredge                                       # noqa: E402
from plot_anchor_tracks_e2e import (model_corrected_y,                    # noqa: E402
                                     all_spikes_index_npy)


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--axes", default="xy", choices=["xy", "yz"],
                   help="probe-face projection: xy = (x, y), yz = (y, z)")
    p.add_argument("--e2e-run", default=None,
                   help="exp03a run name under runs/. "
                        "Default: exp03a_head_plus_last_<stem>_50ep "
                        "(falls back to ..._head_plus_last_<stem> if 50ep missing)")
    p.add_argument("--dredge-mode", default="nonrigid",
                   choices=["rigid", "nonrigid"])
    p.add_argument("--window-s", type=float, default=5.0,
                   help="time window width per frame (seconds)")
    p.add_argument("--step-s", type=float, default=1.0,
                   help="step between frames (seconds)")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--alpha-pct", type=float, default=70.0,
                   help="percentile threshold on alpha; spikes below dropped")
    p.add_argument("--max-points", type=int, default=20_000,
                   help="cap on spikes drawn per panel per frame "
                        "(random subsample if exceeded)")
    p.add_argument("--point-size", type=float, default=2.0)
    p.add_argument("--out", default=None,
                   help="output mp4 path. Default: "
                        "comparison/results/<stem>/localization_<axes>_video.mp4")
    p.add_argument("--dpi", type=int, default=120,
                   help="lower than 800 because video frames; 120 is plenty")
    p.add_argument("--batch-size", type=int, default=8192)
    p.add_argument("--num-workers", type=int, default=4)
    args = p.parse_args()

    stem = cfg.H5_PATH.stem
    if args.e2e_run is None:
        cand_50 = ROOT / "runs" / f"exp03a_head_plus_last_{stem}_50ep"
        cand_20 = ROOT / "runs" / f"exp03a_head_plus_last_{stem}"
        if (cand_50 / "best_model.pt").exists():
            args.e2e_run = cand_50.name
        elif (cand_20 / "best_model.pt").exists():
            args.e2e_run = cand_20.name
        else:
            raise SystemExit(f"no exp03a checkpoint found for {stem}")
    log(f"H5={cfg.H5_PATH.name}  e2e_run={args.e2e_run}")

    # ---- load H5 (per-spike monopole + α + sample_index) ----
    t0 = time.time()
    with h5py.File(cfg.H5_PATH, "r", rdcc_nbytes=256 * 1024 * 1024) as f:
        sample = f["sample_index"][:].astype(np.int64)
        fs     = float(f.attrs["fs"])
        xyz    = f["xyz_global_tpca"][:].astype(np.float32)
        alpha  = np.abs(f["alpha_tpca"][:]).astype(np.float32)
    t_sec = (sample - sample[0]).astype(np.float64) / fs
    N = len(t_sec)
    t_max = float(t_sec[-1])
    log(f"  loaded H5 in {time.time()-t0:.1f}s  N={N:,}  dur={t_max:.1f}s")

    # ---- DREDge correction ----
    dredge_npz = COMP_DIR / "dredge_outputs" / stem / args.dredge_mode / "motion.npz"
    if not dredge_npz.exists():
        raise SystemExit(f"DREDge npz missing: {dredge_npz}\n"
                         f"Run experiments/02_dredge_wrap/slurm/run_dredge.sbatch.")
    z = np.load(dredge_npz)
    dred = dict(displacement=z["displacement"], t=z["temporal_bins_s"],
                y=z["spatial_bins_um"])
    dy = interp_dredge(dred, t_sec, xyz[:, 1])
    xyz_dredge = xyz.copy()
    xyz_dredge[:, 1] -= dy.astype(np.float32)
    log(f"  applied DREDge {args.dredge_mode}  disp.shape={dred['displacement'].shape}")

    # ---- exp03a model output (full xyz) — auto-caches via model_corrected_y ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scratch_idx = cfg.SPLITS_DIR / "_all_for_e2e_plot.npy"
    all_spikes_index_npy(scratch_idx, N)
    rdir = ROOT / "runs" / args.e2e_run
    if not (rdir / "best_model.pt").exists():
        raise SystemExit(f"missing checkpoint: {rdir / 'best_model.pt'}")
    xyz_e2e, anchor_bin, ep = model_corrected_y(
        rdir, N, args.batch_size, args.num_workers, device, scratch_idx,
        return_full=True)
    log(f"  e2e {args.e2e_run}: anchor={anchor_bin}  ep={ep}  "
        f"shape={xyz_e2e.shape}")

    # ---- alpha filter (canonical 70th percentile) ----
    thr = float(np.quantile(alpha, args.alpha_pct / 100.0))
    sel = alpha >= thr
    log(f"  alpha filter: pct={args.alpha_pct}  thr={thr:.3f}  "
        f"{sel.sum():,}/{N:,} spikes kept")
    t_f      = t_sec[sel]
    xyz_f    = xyz[sel]
    xyzd_f   = xyz_dredge[sel]
    xyze_f   = xyz_e2e[sel]
    a_f      = alpha[sel]
    Nf = len(t_f)

    # spikes are time-sorted in source H5; use searchsorted for fast windowing
    if not np.all(t_f[1:] >= t_f[:-1]):
        order = np.argsort(t_f)
        t_f, xyz_f, xyzd_f, xyze_f, a_f = (
            t_f[order], xyz_f[order], xyzd_f[order], xyze_f[order], a_f[order])

    # ---- shared extents (use raw monopole; ICP/DREDge don't move x/z) ----
    AX_LABEL = {"xy": ("x", "y"), "yz": ("y", "z")}
    AX_IDX   = {"xy": (0, 1),     "yz": (1, 2)}
    ax_a, ax_b = AX_IDX[args.axes]
    lab_a, lab_b = AX_LABEL[args.axes]
    a_lo_e, a_hi_e = np.percentile(xyz[:, ax_a], [0.1, 99.9])
    b_lo_e, b_hi_e = np.percentile(xyz[:, ax_b], [0.1, 99.9])
    pad = 0.02
    a_lo_e -= pad * (a_hi_e - a_lo_e); a_hi_e += pad * (a_hi_e - a_lo_e)
    b_lo_e -= pad * (b_hi_e - b_lo_e); b_hi_e += pad * (b_hi_e - b_lo_e)
    log(f"  axes={args.axes}  {lab_a}:[{a_lo_e:.1f}, {a_hi_e:.1f}]  "
        f"{lab_b}:[{b_lo_e:.1f}, {b_hi_e:.1f}]")

    # ---- frame schedule ----
    frame_centers = np.arange(args.window_s / 2.0,
                               t_max - args.window_s / 2.0 + 1e-6,
                               args.step_s)
    n_frames = len(frame_centers)
    log(f"  schedule: window={args.window_s}s step={args.step_s}s  "
        f"frames={n_frames}  est_video_dur={n_frames/args.fps:.1f}s")

    # ---- figure ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.5), sharex=True, sharey=True)
    titles = [
        f"monopole (raw)  —  {stem}",
        f"DREDge-{args.dredge_mode} (y-corrected)",
        f"exp03a residual+DREDge  ({args.e2e_run})",
    ]
    scats = []
    cmap = plt.cm.viridis
    a_lo, a_hi = float(np.quantile(a_f, 0.05)), float(np.quantile(a_f, 0.95))
    norm = matplotlib.colors.LogNorm(vmin=max(a_lo, 1e-6), vmax=a_hi)
    for ax, title in zip(axes, titles):
        sc = ax.scatter([], [], s=args.point_size, c=[], cmap=cmap, norm=norm,
                         alpha=0.6, linewidths=0)
        scats.append(sc)
        ax.set_xlim(a_lo_e, a_hi_e); ax.set_ylim(b_lo_e, b_hi_e)
        ax.set_aspect("auto")
        ax.set_xlabel(f"{lab_a} (µm)")
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel(f"{lab_b} (µm)")
    suptitle = fig.suptitle("", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    # ---- update fn ----
    rng = np.random.default_rng(0)
    sources = [xyz_f, xyzd_f, xyze_f]

    def update(i):
        tc = frame_centers[i]
        t_lo = tc - args.window_s / 2.0
        t_hi = tc + args.window_s / 2.0
        lo_idx = np.searchsorted(t_f, t_lo, side="left")
        hi_idx = np.searchsorted(t_f, t_hi, side="right")
        idx = np.arange(lo_idx, hi_idx)
        if len(idx) > args.max_points:
            idx = rng.choice(idx, args.max_points, replace=False)
        a_window = a_f[idx]
        for sc, src in zip(scats, sources):
            sc.set_offsets(np.column_stack([src[idx, ax_a], src[idx, ax_b]]))
            sc.set_array(a_window)
        suptitle.set_text(
            f"t = {tc:6.1f} s   (window {t_lo:.1f}–{t_hi:.1f} s, "
            f"{len(idx):,} spikes drawn)")
        return scats + [suptitle]

    # ---- write video ----
    out = Path(args.out) if args.out else \
          COMP_DIR / "results" / stem / f"localization_{args.axes}_video.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    log(f"  rendering {n_frames} frames → {out}")
    t0 = time.time()
    ani = manim.FuncAnimation(fig, update, frames=n_frames, blit=False)
    writer = manim.FFMpegWriter(fps=args.fps, bitrate=4000,
                                 codec="h264", extra_args=["-pix_fmt", "yuv420p"])
    ani.save(str(out), writer=writer, dpi=args.dpi)
    log(f"  wrote {out}  ({out.stat().st_size/1e6:.1f} MB)  "
        f"in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
