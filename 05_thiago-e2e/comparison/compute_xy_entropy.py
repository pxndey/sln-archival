"""2D Shannon entropy on the (x, y) localization density per method.

For each method, builds a 2D histogram p(i, j) over a fixed (x, y) bin
grid (set by the RAW spike cloud's robust extents) and computes:

    H(x, y) = -Σ_ij p(i, j) log_2 p(i, j)

where p(i, j) = n_ij / N and bins with n_ij = 0 are skipped (0 log 0 = 0).

Lower entropy = tighter / more concentrated localization. Higher
entropy = more spread / drift-smeared. For a fixed bin grid, this
gives a single comparable scalar per method.

Methods included (each contributes one row in the output CSV):
  raw, dredge_nonrigid, icp_rigid_anchor0,
  e2e_a0_head_plus_last_<stem>,
  exp01_a0_head_plus_last_<stem>,
  exp03a_head_plus_last_<stem>,
  exp03a_head_plus_last_<stem>_50ep,
  e2e_dredge_wrap (from dredge_wrap_y.npz)

Outputs (per stem, under comparison/results/<stem>/):
  xy_entropy.csv             method, n_used, n_total, H_bits
  xy_entropy.png             horizontal bar chart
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

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

THIS = Path(__file__).resolve().parent
ROOT = THIS.parent
sys.path.insert(0, str(THIS))
sys.path.insert(0, str(ROOT))

import config as cfg                                                    # noqa
from h5_index import compute_session_index                              # noqa
from benchmark import interp_dredge                                     # noqa
from icp_apply import load_matrices, apply_per_bin                      # noqa
from plot_anchor_tracks_e2e import (model_corrected_y,                  # noqa
                                     all_spikes_index_npy)


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def shannon_entropy_2d(x, y, x_edges, y_edges):
    """Fixed-grid 2D Shannon entropy in bits.

    Returns (H_bits, n_used, n_total) where n_used is the count that
    fell inside [x_edges, y_edges] (samples outside are dropped).
    """
    n_total = int(len(x))
    H, _, _ = np.histogram2d(x, y, bins=[x_edges, y_edges])
    n_used = int(H.sum())
    if n_used == 0:
        return 0.0, n_used, n_total
    p = (H / n_used).ravel()
    p = p[p > 0]
    H_bits = float(-(p * np.log2(p)).sum())
    return H_bits, n_used, n_total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bins", type=int, default=200,
                    help="number of bins per axis (square grid)")
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--e2e-runs", nargs="*", default=None,
                    help="explicit list of run names; default = auto-detect")
    ap.add_argument("--icp-anchor0-subdir", default=None,
                    help="default = cfg.H5_PATH.stem (04_matching layout)")
    ap.add_argument("--icp-anchor0-family", default="rigid",
                    help="single-family fallback when --icp-families is empty")
    ap.add_argument("--icp-families", nargs="*", default=[],
                    help="if given, render one ICP row per listed family "
                         "(e.g. --icp-families rigid affine).")
    ap.add_argument("--no-dredge-wrap", action="store_true",
                    help="skip the e2e_dredge_wrap row even if dredge_wrap_y.npz exists")
    ap.add_argument("--no-icp", action="store_true",
                    help="skip the icp_anchor0 row")
    ap.add_argument("--out-name", default="xy_entropy",
                    help="output basename (CSV+PNG) under comparison/results/<stem>/")
    args = ap.parse_args()

    stem = cfg.H5_PATH.stem
    out_dir = THIS / "results" / stem
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.icp_anchor0_subdir is None:
        args.icp_anchor0_subdir = stem

    log(f"H5={cfg.H5_PATH}  stem={stem}  bins={args.bins}")

    # ---- load H5 ----
    sidx = compute_session_index(cfg.H5_PATH, chunk_size_s=1.0,
                                 keep_gaps=False)
    n_bins = sidx["n_sessions"]; fs = sidx["fs"]; sid = sidx["session_id"]
    with h5py.File(cfg.H5_PATH, "r", rdcc_nbytes=256 * 1024 * 1024) as f:
        sample = f["sample_index"][:].astype(np.int64)
        xyz    = f["xyz_global_tpca"][:].astype(np.float64)
    t_sec = sample.astype(np.float64) / fs
    N = len(xyz)
    log(f"loaded N={N:,}  n_bins={n_bins}")

    # ---- shared bin edges from raw 1st/99th percentiles ----
    x_lo, x_hi = np.percentile(xyz[:, 0], [1, 99])
    y_lo, y_hi = np.percentile(xyz[:, 1], [1, 99])
    pad = lambda lo, hi: 0.05 * (hi - lo + 1e-9)
    x_edges = np.linspace(x_lo - pad(x_lo, x_hi), x_hi + pad(x_lo, x_hi),
                          args.bins + 1)
    y_edges = np.linspace(y_lo - pad(y_lo, y_hi), y_hi + pad(y_lo, y_hi),
                          args.bins + 1)
    log(f"x range: [{x_edges[0]:.1f}, {x_edges[-1]:.1f}]  "
        f"y range: [{y_edges[0]:.1f}, {y_edges[-1]:.1f}]  "
        f"bin areas: {(x_edges[1]-x_edges[0]):.2f} × "
        f"{(y_edges[1]-y_edges[0]):.2f} µm²")

    # ---- collect (name, xyz) per method ----
    methods = []
    methods.append(("raw", xyz.astype(np.float32)))

    # DREDge nonrigid
    dr_npz = THIS / "dredge_outputs" / stem / "nonrigid" / "motion.npz"
    if dr_npz.exists():
        z = np.load(dr_npz)
        dred = dict(displacement=z["displacement"], t=z["temporal_bins_s"],
                    y=z["spatial_bins_um"])
        dy = interp_dredge(dred, t_sec, xyz[:, 1])
        xyz_dr = xyz.astype(np.float32).copy()
        xyz_dr[:, 1] -= dy.astype(np.float32)
        methods.append(("dredge_nonrigid", xyz_dr))
        log("applied dredge_nonrigid")
    else:
        log(f"  SKIP dredge_nonrigid: missing {dr_npz}")

    # ICP per-bin 4×4 — one row per family in --icp-families (default just one)
    TXD = Path("/scratch/ap7151/neurips-week/04_matching/results/transforms_icp")
    if args.no_icp:
        log("skipping icp_anchor0 (--no-icp)")
    else:
        families = args.icp_families if args.icp_families else [args.icp_anchor0_family]
        jpath = TXD / args.icp_anchor0_subdir / "pairwise_transform_matrices.json"
        if not jpath.exists():
            log(f"  SKIP icp_anchor0: missing {jpath}")
        else:
            for family in families:
                anchor, Hs = load_matrices(jpath, family)
                xyz_c = apply_per_bin(xyz, sid, anchor, Hs, n_bins).astype(np.float32)
                methods.append((f"icp_{family}_{args.icp_anchor0_subdir}", xyz_c))
                log(f"applied icp_{family}_{args.icp_anchor0_subdir}")

    # E2E models — auto-detect or use --e2e-runs
    if args.e2e_runs is None:
        args.e2e_runs = []
        for prefix in ("e2e_a0_head_plus_last",
                       "exp01_a0_head_plus_last",
                       "exp03a_head_plus_last",
                       "exp03a_head_plus_last"):  # _50ep variant added below
            cand = f"{prefix}_{stem}"
            if (ROOT / "runs" / cand / "best_model.pt").exists():
                if cand not in args.e2e_runs:
                    args.e2e_runs.append(cand)
        cand_50ep = f"exp03a_head_plus_last_{stem}_50ep"
        if (ROOT / "runs" / cand_50ep / "best_model.pt").exists():
            args.e2e_runs.append(cand_50ep)

    if args.e2e_runs:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        log(f"e2e_runs ({device}): {args.e2e_runs}")
        scratch_idx = cfg.SPLITS_DIR / "_all_for_e2e_plot.npy"
        all_spikes_index_npy(scratch_idx, N)
        for run_name in args.e2e_runs:
            rdir = ROOT / "runs" / run_name
            if not (rdir / "best_model.pt").exists():
                log(f"  SKIP {run_name}: missing best_model.pt"); continue
            xyz_e2e, anchor_bin, ep = model_corrected_y(
                rdir, N, args.batch_size, args.num_workers, device, scratch_idx,
                return_full=True)
            methods.append((run_name, xyz_e2e))
            log(f"  applied {run_name} (anchor={anchor_bin}, ep={ep})")

    # E2E + DREDge wrap
    wrap_npz = THIS / "results" / stem / "dredge_wrap_y.npz"
    if args.no_dredge_wrap:
        log("skipping e2e_dredge_wrap (--no-dredge-wrap)")
    elif wrap_npz.exists():
        wz = np.load(wrap_npz)
        xyz_wrap = xyz.astype(np.float32).copy()
        xyz_wrap[:, 1] = wz["y_e2e_wrap"].astype(np.float32)
        methods.append(("e2e_dredge_wrap", xyz_wrap))
        log("applied e2e_dredge_wrap")

    # ---- compute entropy per method ----
    rows = []
    log("\n=== per-method 2D (x,y) Shannon entropy (bits) ===")
    log(f"  {'method':<55} {'H_bits':>9}  {'n_used':>10}  frac_in_grid")
    for name, P in methods:
        H_bits, n_used, n_total = shannon_entropy_2d(
            P[:, 0], P[:, 1], x_edges, y_edges)
        rows.append((name, H_bits, n_used, n_total))
        log(f"  {name:<55} {H_bits:>9.4f}  {n_used:>10,}  "
            f"{n_used/max(n_total,1):.4f}")

    # ---- save CSV ----
    csv_out = out_dir / f"{args.out_name}.csv"
    with open(csv_out, "w") as fout:
        fout.write("method,H_bits,n_used,n_total,frac_in_grid,bins_per_axis,"
                   "x_lo,x_hi,y_lo,y_hi\n")
        for name, H_bits, nu, nt in rows:
            fout.write(f"{name},{H_bits:.6f},{nu},{nt},"
                       f"{nu/max(nt,1):.6f},{args.bins},"
                       f"{x_edges[0]:.4f},{x_edges[-1]:.4f},"
                       f"{y_edges[0]:.4f},{y_edges[-1]:.4f}\n")
    log(f"wrote {csv_out}")

    # ---- bar plot ----
    fig, ax = plt.subplots(figsize=(11, 0.45 * len(rows) + 1.5))
    names = [r[0] for r in rows]
    Hs    = [r[1] for r in rows]
    raw_H = next((r[1] for r in rows if r[0] == "raw"), None)
    colors = ["0.4" if n == "raw" else
              "C2" if n == "dredge_nonrigid" else
              "C0" if "icp" in n else
              "C3" if "e2e_dredge_wrap" == n else
              "C4" if "exp03a" in n else
              "C5" if "exp01" in n else
              "C6" for n in names]
    bars = ax.barh(range(len(names)), Hs, color=colors, alpha=0.85)
    if raw_H is not None:
        ax.axvline(raw_H, color="0.4", ls="--", lw=1, alpha=0.6,
                   label=f"raw H = {raw_H:.3f}")
        ax.legend(loc="lower right", fontsize=9)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("2D (x, y) Shannon entropy (bits)")
    ax.set_title(f"{stem} — localization-density entropy "
                 f"({args.bins}×{args.bins} bins, "
                 f"shared grid from raw 1st/99th pct)")
    # Extend x-axis past max bar so the H_bits labels render OUTSIDE the
    # bar tips with clear visual margin — never inside / crowded.
    h_max = max(Hs)
    ax.set_xlim(0, h_max * 1.15)
    for bar, h in zip(bars, Hs):
        ax.text(h + h_max * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{h:.3f}", va="center", fontsize=8, clip_on=False)
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    png_out = out_dir / f"{args.out_name}.png"
    fig.savefig(png_out, dpi=800, bbox_inches="tight")
    plt.close(fig)
    log(f"wrote {png_out}")


if __name__ == "__main__":
    main()
