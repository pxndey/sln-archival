"""Aggregated x-y and y-z localization density grid for all methods.

Builds (after applying each method's correction to spike positions) a 2D
log-density histogram in two views:
  xy: x horizontal, y vertical (probe-face view)
  yz: y horizontal, z vertical (depth vs probe-axial)

Methods compared (rows of the grid):
  raw                                  unchanged xyz
  dredge_nonrigid                      x, z unchanged; y corrected by DREDge
  icp_rigid_anchor0_seeded             full 3D 4×4 (anchor 0)
  e2e_a0_head_plus_last (and others)   full 3D model output

(For raw and DREDge the xy/yz x and z dimensions are identical to raw —
expected. ICP and e2e can move x and z too.)

Output: motion_estimation/transforms_icp/localization_density_grid.png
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
from matplotlib.colors import LogNorm

ROOT     = Path(__file__).resolve().parent.parent
COMP_DIR = Path(__file__).resolve().parent
DRED_NR  = COMP_DIR / "dredge_outputs/dataset1_p1/nonrigid/motion.npz"
TXD      = Path("/scratch/ap7151/neurips-week/04_matching/results/transforms_icp")

sys.path.insert(0, str(COMP_DIR))
sys.path.insert(0, str(ROOT))
import config as cfg                                                  # noqa
from benchmark import interp_dredge                                    # noqa
from icp_apply import load_matrices, apply_per_bin                     # noqa
from plot_anchor_tracks_e2e import (model_corrected_y,                 # noqa
                                     all_spikes_index_npy)

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def panel(ax, x, y, extent, bins, cmap, title, xlabel, ylabel):
    h = ax.hist2d(x, y, bins=bins, range=[[extent[0], extent[1]],
                                          [extent[2], extent[3]]],
                  cmap=cmap, norm=LogNorm(vmin=1))
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9)
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e2e-run", action="append", default=None,
                    help="e2e run name(s) under runs/. "
                         "Default = ['e2e_a0_head_plus_last']")
    ap.add_argument("--icp-anchor0-subdir", default=None,
                    help="default = cfg.H5_PATH.stem (matches benchmark_icp.py layout)")
    ap.add_argument("--icp-anchor0-family", default="rigid",
                    help="single-family fallback when --icp-families is empty")
    ap.add_argument("--icp-families", nargs="*", default=[],
                    help="if given, render one ICP row per listed family "
                         "(e.g. --icp-families rigid affine). Overrides "
                         "--icp-anchor0-family.")
    ap.add_argument("--bins", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--no-dredge-wrap", action="store_true",
                    help="skip the e2e_dredge_wrap row even if dredge_wrap_y.npz exists")
    ap.add_argument("--no-icp", action="store_true",
                    help="skip the icp_rigid_anchor0 row")
    ap.add_argument("--out-name", default="localization_density_grid",
                    help="output PNG basename (under comparison/results/<stem>/)")
    args = ap.parse_args()
    if not args.e2e_run:
        args.e2e_run = ["e2e_a0_head_plus_last"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device={device}  e2e_runs={args.e2e_run}")

    # ---- load H5 ----
    t0 = time.time()
    from h5_index import compute_session_index                       # noqa
    sidx = compute_session_index(cfg.H5_PATH, chunk_size_s=1.0,
                                 keep_gaps=False)
    n_bins = sidx["n_sessions"]
    fs     = sidx["fs"]
    sid    = sidx["session_id"]
    with h5py.File(cfg.H5_PATH, "r", rdcc_nbytes=256 * 1024 * 1024) as f:
        sample = f["sample_index"][:].astype(np.int64)
        xyz    = f["xyz_global_tpca"][:].astype(np.float64)
    N = len(xyz)
    t_sec = sample.astype(np.float64) / fs
    log(f"loaded H5 in {time.time()-t0:.1f}s  N={N:,}")

    # ---- methods ----
    methods = []   # list of (name, xyz_corrected: (N,3) float32)
    methods.append(("raw", xyz.astype(np.float32)))

    # DREDge: only y is corrected
    z = np.load(DRED_NR)
    dred = dict(displacement=z["displacement"], t=z["temporal_bins_s"],
                y=z["spatial_bins_um"])
    dy = interp_dredge(dred, t_sec, xyz[:, 1])
    xyz_dredge = xyz.astype(np.float32).copy()
    xyz_dredge[:, 1] -= dy.astype(np.float32)
    methods.append(("dredge_nonrigid", xyz_dredge))
    log("applied DREDge nonrigid (y only)")

    # ICP per-bin 4×4 — one row per family in --icp-families (default just one)
    if not args.no_icp:
        subdir = args.icp_anchor0_subdir or cfg.H5_PATH.stem
        families = args.icp_families if args.icp_families else [args.icp_anchor0_family]
        for family in families:
            tag = f"icp_{family}_{subdir}"
            jpath = TXD / subdir / "pairwise_transform_matrices.json"
            if not jpath.exists():
                log(f"  SKIP {tag}: missing {jpath}"); continue
            anchor, Hs = load_matrices(jpath, family)
            xyz_c = apply_per_bin(xyz, sid, anchor, Hs, n_bins).astype(np.float32)
            methods.append((tag, xyz_c))
            log(f"applied {tag} (anchor={anchor}, family={family})")

    # E2E models
    scratch_idx = cfg.SPLITS_DIR / "_all_for_e2e_plot.npy"
    all_spikes_index_npy(scratch_idx, N)
    for run_name in args.e2e_run:
        rdir = ROOT / "runs" / run_name
        if not (rdir / "best_model.pt").exists():
            log(f"  SKIP {run_name}: missing best_model.pt"); continue
        xyz_e2e, anchor_bin, ep = model_corrected_y(
            rdir, N, args.batch_size, args.num_workers, device, scratch_idx,
            return_full=True)
        methods.append((f"{run_name} (anc={anchor_bin})", xyz_e2e))
        log(f"applied {run_name} (anchor={anchor_bin}, ep={ep})")

    # E2E + DREDge wrap (exp02): if comparison/results/<stem>/dredge_wrap_y.npz
    # exists, add it as a row using its corrected y; x/z fall back to monopole.
    wrap_npz = COMP_DIR / "results" / cfg.H5_PATH.stem / "dredge_wrap_y.npz"
    if args.no_dredge_wrap:
        log("skipping e2e_dredge_wrap (--no-dredge-wrap)")
    elif wrap_npz.exists():
        wz = np.load(wrap_npz)
        y_wrap = wz["y_e2e_wrap"].astype(np.float32)
        xyz_wrap = xyz.astype(np.float32).copy()
        xyz_wrap[:, 1] = y_wrap
        methods.append(("e2e_dredge_wrap", xyz_wrap))
        log(f"applied e2e_dredge_wrap from {wrap_npz.name} "
            f"(x/z = monopole; y = e2e + DREDge)")
    else:
        log(f"  SKIP e2e_dredge_wrap: missing {wrap_npz}")

    # ---- shared extents from RAW (clipped to robust percentiles) ----
    x_lo, x_hi = np.percentile(xyz[:, 0], [0.1, 99.9])
    y_lo, y_hi = np.percentile(xyz[:, 1], [0.1, 99.9])
    z_lo, z_hi = np.percentile(xyz[:, 2], [0.1, 99.9])
    pad = lambda lo, hi: 0.02 * (hi - lo + 1e-9)
    ext_xy = (x_lo - pad(x_lo, x_hi), x_hi + pad(x_lo, x_hi),
              y_lo - pad(y_lo, y_hi), y_hi + pad(y_lo, y_hi))
    ext_yz = (y_lo - pad(y_lo, y_hi), y_hi + pad(y_lo, y_hi),
              z_lo - pad(z_lo, z_hi), z_hi + pad(z_lo, z_hi))
    log(f"extents  xy: {ext_xy}   yz: {ext_yz}")

    # ---- plot grid: rows = methods, cols = (xy, yz) ----
    n_meth = len(methods)
    fig, axes = plt.subplots(n_meth, 2, figsize=(11, 4 * n_meth),
                              squeeze=False)
    last_h = None
    for r, (name, P) in enumerate(methods):
        last_h = panel(axes[r, 0], P[:, 0], P[:, 1], ext_xy, args.bins,
                       "magma",
                       f"{name}  —  XY (probe face)  n={len(P):,}",
                       "x (µm)", "y (µm)")
        last_h = panel(axes[r, 1], P[:, 1], P[:, 2], ext_yz, args.bins,
                       "magma",
                       f"{name}  —  YZ (depth vs axial)",
                       "y (µm)", "z (µm)")
    fig.suptitle("Aggregated localization density per method "
                 "(log-norm; raw extents applied to all rows)", y=1.005)
    fig.tight_layout()
    out_dir = COMP_DIR / "results" / cfg.H5_PATH.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{args.out_name}.png"
    fig.savefig(out, dpi=800, bbox_inches="tight"); plt.close(fig)
    log(f"wrote {out}  ({out.stat().st_size/1e6:.2f} MB)")
    log(f"DONE  total elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
