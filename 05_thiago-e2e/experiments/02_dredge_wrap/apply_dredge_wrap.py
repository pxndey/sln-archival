"""Wrap an existing trained e2e model with DREDge at inference.

Pipeline:
  1. Run the model over all spikes -> per-spike y_pred (and full xyz).
  2. Take DREDge motion.npz (already fit by run_dredge.py).
  3. Apply DREDge displacement to the model's predicted y:
        y_final = y_pred - dredge_dy_at(t_spike, y_pred)
  4. Save corrected positions to comparison/results/<stem>/dredge_wrap/.
  5. Quick comparison plot: per-frame Pearson r raw / dredge / model / model+DREDge.

Goal: model + DREDge should be ≥ DREDge alone by construction —
DREDge has the last word, so its alignment objective is satisfied
on top of whatever the model contributed.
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
ROOT = THIS.parent.parent       # 05_thiago-e2e/
COMP = ROOT / "comparison"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(COMP))

import config as cfg                                                    # noqa
from h5_index import compute_session_index                              # noqa
from benchmark import interp_dredge, make_raster, adjacent_ncc          # noqa
from plot_anchor_tracks_e2e import (model_corrected_y,                  # noqa
                                     all_spikes_index_npy)


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def per_frame_corr_to_mean(R):
    Rmean = R.mean(axis=1, keepdims=True)
    Rmean_z = Rmean - Rmean.mean(axis=0, keepdims=True)
    nm = np.linalg.norm(Rmean_z) + 1e-12
    Rz = R - R.mean(axis=0, keepdims=True)
    n = np.linalg.norm(Rz, axis=0) + 1e-12
    return ((Rz * Rmean_z) / (n * nm)).sum(axis=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--e2e-run", required=True,
                   help="run name under runs/, e.g. e2e_a0_head_plus_last_dataset1_p1")
    p.add_argument("--dredge-mode", default="nonrigid",
                   choices=["rigid", "nonrigid"])
    p.add_argument("--batch-size", type=int, default=8192)
    p.add_argument("--num-workers", type=int, default=4)
    args = p.parse_args()

    stem = cfg.H5_PATH.stem
    out_dir = COMP / "results" / stem
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"H5={cfg.H5_PATH}  e2e_run={args.e2e_run}  dredge={args.dredge_mode}")

    # ---- session index, raw H5 ----
    sidx = compute_session_index(cfg.H5_PATH, chunk_size_s=1.0,
                                 keep_gaps=False)
    n_bins = sidx["n_sessions"]; fs = sidx["fs"]
    with h5py.File(cfg.H5_PATH, "r", rdcc_nbytes=256 * 1024 * 1024) as f:
        sample = f["sample_index"][:].astype(np.int64)
        xyz    = f["xyz_global_tpca"][:].astype(np.float64)
        amp    = np.abs(f["alpha_tpca"][:]).astype(np.float64)
    t_sec = sample.astype(np.float64) / fs
    N = len(xyz)
    y_raw = xyz[:, 1].astype(np.float32)
    log(f"loaded H5 N={N:,} n_bins={n_bins}")

    # ---- DREDge ----
    dredge_npz = COMP / "dredge_outputs" / stem / args.dredge_mode / "motion.npz"
    if not dredge_npz.exists():
        raise SystemExit(f"DREDge npz missing: {dredge_npz}\n"
                         f"Run experiments/02_dredge_wrap/slurm/run_dredge.sbatch first.")
    z = np.load(dredge_npz)
    dred = dict(displacement=z["displacement"], t=z["temporal_bins_s"],
                y=z["spatial_bins_um"])
    log(f"loaded {dredge_npz}  disp.shape={dred['displacement'].shape}")

    # ---- Apply DREDge to RAW (baseline) ----
    dy_raw = interp_dredge(dred, t_sec, y_raw)
    y_dredge_only = (y_raw - dy_raw).astype(np.float32)
    log("applied DREDge to raw")

    # ---- Run e2e model ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scratch_idx = cfg.SPLITS_DIR / "_all_for_e2e_plot.npy"
    all_spikes_index_npy(scratch_idx, N)
    runs_dir = ROOT / "runs"
    rdir = runs_dir / args.e2e_run
    if not (rdir / "best_model.pt").exists():
        raise SystemExit(f"missing checkpoint: {rdir / 'best_model.pt'}")
    y_e2e, anchor_bin, ep = model_corrected_y(
        rdir, N, args.batch_size, args.num_workers, device, scratch_idx)
    log(f"e2e {args.e2e_run}: anchor={anchor_bin} ep={ep}")

    # ---- Apply DREDge to model output (the "wrap") ----
    dy_e2e = interp_dredge(dred, t_sec, y_e2e)
    y_e2e_wrapped = (y_e2e - dy_e2e).astype(np.float32)
    log("applied DREDge to e2e output")

    # ---- per-frame Pearson r vs each method's time-mean (high-α only) ----
    thr = np.quantile(amp, 0.5)
    sel = amp >= thr
    y_min = float(y_raw.min()) - 5.0; y_max = float(y_raw.max()) + 5.0
    t_max = float(t_sec.max())
    methods = [
        ("raw",            y_raw),
        ("dredge_alone",   y_dredge_only),
        ("e2e",            y_e2e),
        ("e2e_wrap",       y_e2e_wrapped),
    ]
    results = {}
    for name, y in methods:
        R, _, _ = make_raster(t_sec[sel], y[sel], t_max, y_min, y_max)
        ncc, _ = adjacent_ncc(R)
        r = per_frame_corr_to_mean(R)
        results[name] = dict(ncc=ncc, r_mean=float(np.nanmean(r)), r_curve=r)
        log(f"  {name}: NCC adj={ncc:.4f}  r_mean={results[name]['r_mean']:.4f}")

    # ---- save the npy + metrics ----
    np.savez(out_dir / "dredge_wrap_y.npz",
             y_raw=y_raw, y_dredge=y_dredge_only,
             y_e2e=y_e2e, y_e2e_wrap=y_e2e_wrapped,
             t_sec=t_sec)
    with open(out_dir / "dredge_wrap_metrics.csv", "w") as f:
        f.write("method,ncc_adjacent,pearson_r_to_mean\n")
        for name in ("raw", "dredge_alone", "e2e", "e2e_wrap"):
            v = results[name]
            f.write(f"{name},{v['ncc']:.6f},{v['r_mean']:.6f}\n")
    log(f"wrote dredge_wrap_metrics.csv")

    # ---- comparison plot ----
    fig, ax = plt.subplots(figsize=(13, 4.5))
    nT = len(results["raw"]["r_curve"])
    t_axis = np.linspace(0, t_max, nT)
    for name, color, ls in (
        ("raw",          "0.5", "-"),
        ("dredge_alone", "C2",  "-"),
        ("e2e",          "C3",  "-"),
        ("e2e_wrap",     "C1",  "-"),
    ):
        ax.plot(t_axis, results[name]["r_curve"], lw=0.9,
                color=color, ls=ls,
                label=f"{name}  r̄={results[name]['r_mean']:.3f}  "
                      f"NCC={results[name]['ncc']:.3f}")
    ax.set_xlabel("time (s)"); ax.set_ylabel("Pearson r to time-mean")
    ax.set_title(f"{stem} — model+DREDge wrap vs DREDge-alone vs e2e-alone vs raw")
    ax.grid(alpha=0.3); ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    out = out_dir / "dredge_wrap_pearson_to_mean.png"
    fig.savefig(out, dpi=160); plt.close(fig)
    log(f"wrote {out}")
    log("done")


if __name__ == "__main__":
    main()
