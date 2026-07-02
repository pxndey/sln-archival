"""Cross-recording 3D Kabsch ICP + 5-family closed-form fit at the bin-0
cluster-centroid level.

For each `--other-h5`, register its bin-0 cluster-centroid cloud onto the
reference H5's bin-0 cluster-centroid cloud:
  1. Build per-cluster centroid 3D point cloud for bin 0 of each H5
     (using ks_cluster_id; ks_cluster_id is NOT shared across recordings,
     so we use ICP NN correspondences as the cross-recording cluster
     pairing).
  2. Run rigid 3D ICP (Kabsch) to discover NN correspondences. Optionally
     seed with the 2D Δy from cross_recording_alignment.csv.
  3. Fit 5 closed-form families on the matched centroid pairs.

Outputs (under <out-dir>):
  <other_stem>/pairwise_transform_matrices.json   {anchor_h5, other_h5,
                                                   families: {fam: 4x4}}
  <other_stem>/correspondences.csv                (cluster_id_ref,
                                                   cluster_id_other,
                                                   dist_um)
  <other_stem>/transform_diagnostics.json
  cross_recording_3d_summary.csv                  one row per (other, family)
"""
from __future__ import annotations

import argparse, csv, json, os, sys, time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from h5_index import compute_session_index  # noqa: E402
from transforms_icp import (  # noqa: E402
    per_bin_cluster_centroids, kabsch, icp_correspondences, family_flags,
    _to_jsonable, _json_default,
)
from transforms_icp_lib import fit_3d, metrics  # noqa: E402

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")


def _log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _bin0_centroids(h5_path: Path, chunk_size_s: float,
                    min_spikes_per_cluster: int):
    idx = compute_session_index(h5_path, chunk_size_s=chunk_size_s)
    if idx["n_sessions"] == 0:
        return np.empty((0, 3)), np.empty((0,), dtype=np.int64)
    s = int(idx["session_starts"][0])
    e = int(idx["session_ends"][0])
    with h5py.File(h5_path, "r") as f:
        xyz = f["xyz_global_tpca"][s:e].astype(np.float64)
        cid = f["ks_cluster_id"][s:e].astype(np.int64)
    sid = np.zeros(e - s, dtype=np.int64)  # all in bin 0
    clouds = per_bin_cluster_centroids(
        xyz, cid, sid, n_bins=1,
        min_spikes_per_cluster=min_spikes_per_cluster)
    return clouds[0]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ref-h5", required=True, type=Path)
    p.add_argument("--other-h5", required=True, nargs="+", type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--chunk-size-s", type=float, default=1.0)
    p.add_argument("--min-spikes-per-cluster", type=int, default=3)
    p.add_argument("--max-pair-dist", type=float, default=80.0,
                   help="larger than within-recording default since "
                        "cross-recording clouds may start farther apart")
    p.add_argument("--icp-iters", type=int, default=30)
    p.add_argument("--icp-tol", type=float, default=0.05)
    p.add_argument("--min-pairs", type=int, default=4)
    p.add_argument("--init-from-2d-csv", default=None, type=Path,
                   help="cross_recording_alignment.csv (2D translation seed)")
    return p.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    A_pts, A_ids = _bin0_centroids(
        args.ref_h5, args.chunk_size_s, args.min_spikes_per_cluster)
    if A_pts.shape[0] < args.min_pairs:
        raise SystemExit(f"ref bin 0 has only {A_pts.shape[0]} clusters")
    _log(f"ref ({args.ref_h5.name}) bin 0: {A_pts.shape[0]} cluster centroids")
    tree_A = cKDTree(A_pts)

    seed_df = None
    if args.init_from_2d_csv and args.init_from_2d_csv.exists():
        seed_df = pd.read_csv(args.init_from_2d_csv)
        seed_df["other_stem"] = seed_df["other_h5"].apply(lambda p: Path(p).stem)
        _log(f"loaded 2D seed CSV: {len(seed_df)} rows")

    families = ("translation", "rigid", "similarity", "affine", "projective")
    summary_rows = []

    for other in args.other_h5:
        if other.resolve() == args.ref_h5.resolve():
            _log(f"SKIP {other.name}: same as ref")
            continue
        sub = args.out_dir / other.stem
        sub.mkdir(parents=True, exist_ok=True)

        B_pts, B_ids = _bin0_centroids(
            other, args.chunk_size_s, args.min_spikes_per_cluster)
        if B_pts.shape[0] < args.min_pairs:
            _log(f"SKIP {other.name}: only {B_pts.shape[0]} clusters")
            continue

        t_init = None
        if seed_df is not None:
            row = seed_df[seed_df["other_stem"] == other.stem]
            if len(row) == 1:
                t_init = np.array([float(row["tx_um"].iloc[0]),
                                   float(row["ty_um"].iloc[0]),
                                   0.0])
                _log(f"  {other.name}: seed t_init={t_init}")

        icp = icp_correspondences(
            B_pts, A_pts, tree_A,
            args.icp_iters, args.icp_tol, args.max_pair_dist, t_init=t_init)
        if icp is None or icp["n_pair"] < args.min_pairs:
            _log(f"SKIP {other.name}: ICP failed (n_pair="
                 f"{icp['n_pair'] if icp else 0})")
            continue

        idx_A_match = icp["idx_A"]
        mask_B = icp["mask_B"]
        A_corr = A_pts[idx_A_match]
        B_corr = B_pts[mask_B]
        cluster_ids_ref = A_ids[idx_A_match]
        cluster_ids_other = B_ids[mask_B]
        # NN distances at the converged frame
        moved = B_corr if t_init is None else B_corr  # already converged in icp
        # Recompute final pair distances using ORIGINAL coords + final NN
        # in icp_correspondences; we want the final converged-frame distances:
        # easier to just re-query at the end.
        # (icp_correspondences doesn't store final per-pair distances; recompute)
        # The final transform isn't returned, so use Kabsch on final pairs.
        R, t_final = kabsch(A_corr, B_corr)
        B_corr_aligned = (R @ B_corr.T).T + t_final
        pair_dists = np.linalg.norm(A_corr - B_corr_aligned, axis=1)

        fits = fit_3d.fit_all(A_corr, B_corr)
        matrices = {
            "anchor_h5": str(args.ref_h5),
            "other_h5": str(other),
            "matrix_shape": [4, 4],
            "n_matched": int(icp["n_pair"]),
            "icp_residual_rmse_um": float(icp["residual_rmse"]),
            "n_icp_iters": int(icp["n_iter"]),
            "families": {},
        }
        diagnostics = {"families": {}, "n_matched": int(icp["n_pair"])}
        for fam in families:
            fit = fits[fam]
            B_after = fit["apply"](B_corr)
            m = metrics.all_metrics(A_corr, B_corr, B_after)
            well, improved, invalid, reason = family_flags(fam, fit, m)
            matrices["families"][fam] = np.asarray(fit["H"]).tolist()
            diagnostics["families"][fam] = {
                "diagnostics": _to_jsonable(fit.get("diagnostics", {})),
                "well_conditioned": bool(well),
                "improved": bool(improved),
                "invalid": bool(invalid),
                "invalid_reason": reason,
            }
            summary_rows.append({
                "other_h5": str(other), "other_stem": other.stem,
                "family": fam,
                "n_matched": int(icp["n_pair"]),
                "icp_residual_rmse_um": float(icp["residual_rmse"]),
                "rmse_before": m["rmse_before"], "rmse_after": m["rmse_after"],
                "mae_before": m["mae_before"], "mae_after": m["mae_after"],
                "median_before": m["median_before"],
                "median_after": m["median_after"],
                "delta_rmse": m["delta_rmse"],
                "improvement_um": m["improvement_um"],
                "improvement_percent": m["improvement_percent"],
                "well_conditioned": int(well),
                "improved": int(improved),
                "invalid": int(invalid),
                "invalid_reason": reason,
            })

        with open(sub / "pairwise_transform_matrices.json", "w") as fh:
            json.dump(matrices, fh)
        with open(sub / "transform_diagnostics.json", "w") as fh:
            json.dump(diagnostics, fh, default=_json_default)
        with open(sub / "correspondences.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["cluster_id_ref", "cluster_id_other", "dist_um"])
            for ka, kb, d in zip(cluster_ids_ref, cluster_ids_other,
                                 pair_dists):
                w.writerow([int(ka), int(kb), float(d)])
        _log(f"  {other.name}: n_pair={icp['n_pair']} "
             f"icp_rmse={icp['residual_rmse']:.2f}µm  "
             f"affine_imp%={summary_rows[-2]['improvement_percent']:+.1f}")

    sum_path = args.out_dir / "cross_recording_3d_summary.csv"
    if summary_rows:
        cols = list(summary_rows[0].keys())
        with open(sum_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(summary_rows)
    _log(f"wrote {sum_path}")
    _log(f"DONE  elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
