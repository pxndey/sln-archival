"""Cross-recording 2D ICP at the bin-0 level.

For each `--other-h5`, register its bin 0 cloud onto the reference H5's
bin 0 cloud using translation-only weighted ICP (same primitive as the
within-recording script). The bin 0 of each recording is the user-chosen
intra-recording anchor; this step links those anchors so a single
composition (within + cross) maps any (recording, bin) back to the global
reference frame.

CSV schema:
  ref_h5, other_h5, n_pts_ref, n_pts_other, n_pairs, n_iter,
  tx_um, ty_um, rmse_um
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
from icp_core import session_points, icp_translation, ALPHA_PCT  # noqa: E402

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

DPI = 800


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _bin0_cloud(h5_path: Path, chunk_size_s: float, alpha_pct: float):
    idx = compute_session_index(h5_path, chunk_size_s=chunk_size_s)
    if idx["n_sessions"] == 0:
        return np.empty((0, 2)), np.empty((0,)), idx
    s = int(idx["session_starts"][0])
    e = int(idx["session_ends"][0])
    with h5py.File(h5_path, "r") as f:
        x = f["xyz_global_tpca"][s:e, 0].astype(np.float64)
        y = f["xyz_global_tpca"][s:e, 1].astype(np.float64)
        a = np.abs(f["alpha_tpca"][s:e]).astype(np.float64)
    P, w = session_points(y, x, a, 0, e - s, alpha_pct=alpha_pct)
    return P, w, idx


def run(ref_h5: Path, others, out_dir: Path,
        chunk_size_s: float, alpha_pct: float):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    _log(f"reference: {ref_h5}")
    P_ref, w_ref, idx_ref = _bin0_cloud(ref_h5, chunk_size_s, alpha_pct)
    if P_ref.shape[0] < 5:
        raise SystemExit(
            f"reference bin 0 has {P_ref.shape[0]} points (<5); aborting.")
    _log(f"  ref bin 0 cloud: n={P_ref.shape[0]} (chunk_size_s={chunk_size_s})")
    tree_ref = cKDTree(P_ref)

    rows = []
    rows.append({
        "ref_h5": str(ref_h5), "other_h5": str(ref_h5),
        "n_pts_ref": int(P_ref.shape[0]),
        "n_pts_other": int(P_ref.shape[0]),
        "n_pairs": int(P_ref.shape[0]),
        "n_iter": 0, "tx_um": 0.0, "ty_um": 0.0, "rmse_um": 0.0,
    })
    for other in others:
        other = Path(other)
        if other.resolve() == ref_h5.resolve():
            _log(f"  SKIP {other}: same as ref")
            continue
        P_o, w_o, _ = _bin0_cloud(other, chunk_size_s, alpha_pct)
        if P_o.shape[0] < 5:
            _log(f"  SKIP {other}: bin 0 has only {P_o.shape[0]} points")
            continue
        t_xy, rmse, npair, niter = icp_translation(
            P_o, w_o, tree_ref, P_ref)
        _log(f"  {other.name}  n_other={P_o.shape[0]}  pairs={npair}  "
             f"iters={niter}  Δx={t_xy[0]:+.2f}  Δy={t_xy[1]:+.2f}  "
             f"rmse={rmse:.2f}")
        rows.append({
            "ref_h5": str(ref_h5), "other_h5": str(other),
            "n_pts_ref": int(P_ref.shape[0]),
            "n_pts_other": int(P_o.shape[0]),
            "n_pairs": int(npair), "n_iter": int(niter),
            "tx_um": float(t_xy[0]), "ty_um": float(t_xy[1]),
            "rmse_um": float(rmse),
        })

    csv_path = out_dir / "cross_recording_alignment.csv"
    cols = ["ref_h5", "other_h5", "n_pts_ref", "n_pts_other",
            "n_pairs", "n_iter", "tx_um", "ty_um", "rmse_um"]
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    _log(f"wrote {csv_path}")

    if len(rows) > 1:
        names = [Path(r["other_h5"]).stem for r in rows]
        ty = np.array([r["ty_um"] for r in rows])
        tx = np.array([r["tx_um"] for r in rows])
        rmse = np.array([r["rmse_um"] for r in rows])
        fig, axes = plt.subplots(1, 3, figsize=(16, max(4, 0.3*len(names))),
                                 sharey=True)
        axes[0].barh(names, ty, color="C0")
        axes[0].axvline(0, color="k", lw=0.5)
        axes[0].set_xlabel("Δy to ref bin 0 (µm)")
        axes[1].barh(names, tx, color="C1")
        axes[1].axvline(0, color="k", lw=0.5)
        axes[1].set_xlabel("Δx to ref bin 0 (µm)")
        axes[2].barh(names, rmse, color="0.4")
        axes[2].set_xlabel("RMSE (µm)")
        for ax in axes:
            ax.invert_yaxis()
        fig.suptitle(f"cross-recording bin-0 ICP — ref={ref_h5.name}")
        fig.tight_layout()
        png = fig_dir / "cross_alignment.png"
        fig.savefig(png, dpi=DPI)
        plt.close(fig)
        _log(f"wrote {png}")

    _log(f"DONE  elapsed {time.time()-t0:.1f}s")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ref-h5", required=True, type=Path)
    p.add_argument("--other-h5", required=True, nargs="+", type=Path)
    p.add_argument("--chunk-size-s", type=float, default=1.0)
    p.add_argument("--alpha-pct", type=float, default=ALPHA_PCT)
    p.add_argument("--out-dir", required=True, type=Path)
    return p.parse_args()


def main():
    args = parse_args()
    run(args.ref_h5, args.other_h5, args.out_dir,
        args.chunk_size_s, args.alpha_pct)


if __name__ == "__main__":
    main()
