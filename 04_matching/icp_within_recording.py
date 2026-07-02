"""Per-bin 2D ICP within a single recording.

Refactor of /scratch/ap7151/tjv235-paths/zigzag/icp_session_alignment.py that
takes the source H5 directly and computes 1 s session boundaries in-memory
(via h5_index.compute_session_index), so no chunked-copy step is needed.

Output schema is byte-compatible with zigzag's:
  icp_anchor_metrics.csv:  session,n_pts,n_pairs,n_iter,tx_um,ty_um,rmse_um
  icp_sliding_metrics.csv: session,n_pts,n_pairs,n_iter,tx_um,ty_um,rmse_um,
                          cum_tx_um,cum_ty_um
"""
from __future__ import annotations

import argparse, csv, os, sys, time
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from h5_index import compute_session_index  # noqa: E402
from icp_core import (  # noqa: E402
    session_points, icp_translation,
    ALPHA_PCT, MAX_ITERS, TOL_UM, MAX_PAIR_DIST,
)

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

DPI = 800


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _load_xy_alpha(h5_path: Path):
    with h5py.File(h5_path, "r") as f:
        x_all = f["xyz_global_tpca"][:, 0].astype(np.float64)
        y_all = f["xyz_global_tpca"][:, 1].astype(np.float64)
        a_all = np.abs(f["alpha_tpca"][:]).astype(np.float64)
    return x_all, y_all, a_all


def run(mode: str, h5_path: Path, out_dir: Path,
        chunk_size_s: float, alpha_pct: float):
    assert mode in ("anchor", "sliding")
    _log(f"=== ICP mode={mode}  src={h5_path} ===")
    t0 = time.time()

    idx = compute_session_index(h5_path, chunk_size_s=chunk_size_s)
    n_sessions = idx["n_sessions"]
    starts = idx["session_starts"]
    ends = idx["session_ends"]
    _log(f"  derived n_sessions={n_sessions}  N_spikes={idx['N']:,}  "
         f"chunk_size_s={chunk_size_s}  fs={idx['fs']}  "
         f"in {time.time()-t0:.1f}s")

    t1 = time.time()
    x_all, y_all, a_all = _load_xy_alpha(h5_path)
    _log(f"  loaded x/y/alpha in {time.time()-t1:.1f}s")

    t2 = time.time()
    pts = [None] * n_sessions
    wts = [None] * n_sessions
    for k in range(n_sessions):
        P, w = session_points(y_all, x_all, a_all,
                              int(starts[k]), int(ends[k]),
                              alpha_pct=alpha_pct)
        pts[k] = P
        wts[k] = w
    _log(f"  extracted per-bin clouds in {time.time()-t2:.1f}s")

    out = []
    if mode == "anchor":
        ref_pts = pts[0]
        ref_tree = cKDTree(ref_pts)
        for k in range(n_sessions):
            t_xy, rmse, npair, niter = icp_translation(
                pts[k], wts[k], ref_tree, ref_pts)
            out.append((k, len(pts[k]), npair, niter,
                        float(t_xy[0]), float(t_xy[1]), rmse))
            if k % 250 == 0 or k == n_sessions - 1:
                _log(f"   k={k:4d}  n={len(pts[k]):5d}  pairs={npair:5d}  "
                     f"iters={niter:2d}  Δx={t_xy[0]:+6.2f}  "
                     f"Δy={t_xy[1]:+7.2f}  rmse={rmse:6.2f}")
    else:
        prev_pts = pts[0]
        prev_tree = cKDTree(prev_pts)
        cum_xy = np.zeros(2)
        for k in range(n_sessions):
            if k == 0:
                t_xy = np.zeros(2)
                rmse = 0.0
                npair = len(pts[0])
                niter = 0
            else:
                t_xy, rmse, npair, niter = icp_translation(
                    pts[k], wts[k], prev_tree, prev_pts)
            cum_xy = cum_xy + t_xy
            out.append((k, len(pts[k]), npair, niter,
                        float(t_xy[0]), float(t_xy[1]), rmse,
                        float(cum_xy[0]), float(cum_xy[1])))
            prev_pts = pts[k]
            prev_tree = cKDTree(prev_pts)
            if k % 250 == 0 or k == n_sessions - 1:
                _log(f"   k={k:4d}  Δx={t_xy[0]:+6.2f}  Δy={t_xy[1]:+7.2f}  "
                     f"cumΔx={cum_xy[0]:+7.2f}  cumΔy={cum_xy[1]:+8.2f}  "
                     f"rmse={rmse:5.2f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / f"icp_{mode}_metrics.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        if mode == "anchor":
            w.writerow(["session", "n_pts", "n_pairs", "n_iter",
                        "tx_um", "ty_um", "rmse_um"])
        else:
            w.writerow(["session", "n_pts", "n_pairs", "n_iter",
                        "tx_um", "ty_um", "rmse_um",
                        "cum_tx_um", "cum_ty_um"])
        for row in out:
            w.writerow(row)
    _log(f"  wrote {csv_path}")

    arr = np.array(out, dtype=object)
    sessions = arr[:, 0].astype(int)
    tx = arr[:, 4].astype(float)
    ty = arr[:, 5].astype(float)
    rmse = arr[:, 6].astype(float)
    fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    if mode == "anchor":
        ax[0].plot(sessions, ty, lw=0.6, color="C0")
        ax[0].set_ylabel("Δy vs session 0 (µm)")
        ax[1].plot(sessions, tx, lw=0.6, color="C1")
        ax[1].set_ylabel("Δx vs session 0 (µm)")
    else:
        cumx = arr[:, 7].astype(float)
        cumy = arr[:, 8].astype(float)
        ax[0].plot(sessions, cumy, lw=0.7, color="C0",
                   label="cumulative Δy")
        ax[0].plot(sessions, ty, lw=0.4, alpha=0.5, color="C0",
                   label="per-step Δy")
        ax[0].legend(fontsize=8)
        ax[0].set_ylabel("Δy (µm)")
        ax[1].plot(sessions, cumx, lw=0.7, color="C1",
                   label="cumulative Δx")
        ax[1].plot(sessions, tx, lw=0.4, alpha=0.5, color="C1",
                   label="per-step Δx")
        ax[1].legend(fontsize=8)
        ax[1].set_ylabel("Δx (µm)")
    ax[2].plot(sessions, rmse, lw=0.6, color="k")
    ax[2].set_ylabel("RMSE (µm)")
    ax[2].set_xlabel("session (= seconds)")
    ax[0].set_title(f"ICP per-{chunk_size_s:g}s translation — mode={mode}  "
                    f"(file: {h5_path.name})")
    fig.tight_layout()
    fig_path = fig_dir / f"icp_{mode}.png"
    fig.savefig(fig_path, dpi=DPI)
    plt.close(fig)
    _log(f"  wrote {fig_path}")

    _log(f"  -- summary ({mode}) --")
    for nm, x in [("ty_um", ty), ("tx_um", tx), ("rmse_um", rmse)]:
        _log(f"    {nm:8s}  median={np.nanmedian(x):+8.2f}  "
             f"std={np.nanstd(x):7.2f}  "
             f"|max|={np.nanmax(np.abs(x)):7.2f}  "
             f"p95={np.nanpercentile(np.abs(x), 95):7.2f}")
    if mode == "sliding":
        cumy = arr[:, 8].astype(float)
        _log(f"    cum_ty   final={cumy[-1]:+8.2f}  "
             f"min={cumy.min():+7.2f}  max={cumy.max():+7.2f}  "
             f"range={cumy.max()-cumy.min():7.2f}")
    _log(f"  elapsed {time.time()-t0:.1f}s")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--h5", required=True, type=Path,
                   help="source H5 (e.g. AL032_2019-11-21.h5)")
    p.add_argument("--chunk-size-s", type=float, default=1.0)
    p.add_argument("--mode", choices=["anchor", "sliding", "both"],
                   default="both")
    p.add_argument("--out-dir", required=True, type=Path,
                   help="output dir; CSVs and figures/ go here")
    p.add_argument("--alpha-pct", type=float, default=ALPHA_PCT)
    return p.parse_args()


def main():
    args = parse_args()
    if args.mode in ("anchor", "both"):
        run("anchor", args.h5, args.out_dir,
            args.chunk_size_s, args.alpha_pct)
    if args.mode in ("sliding", "both"):
        run("sliding", args.h5, args.out_dir,
            args.chunk_size_s, args.alpha_pct)


if __name__ == "__main__":
    main()
