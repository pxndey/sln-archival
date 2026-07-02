"""Per-bin 3D transforms via ICP correspondences.

Port of /scratch/ap7151/tjv235-paths/zigzag/motion_estimation/transforms_icp.py
that consumes a source H5 directly (no chunked-copy step) by sourcing per-bin
boundaries + per-spike session_id from h5_index.compute_session_index.

For each 1-s bin j in [bin_lo, bin_hi):
  1. Build a per-cluster centroid 3D point cloud (groups spikes by
     ks_cluster_id within the bin).
  2. Run rigid 3D ICP (Kabsch) against the anchor bin to discover NN
     correspondences (with optional 2D-ICP-Δy seed for the initial match).
  3. Fit five closed-form 3D transformation families (translation / rigid /
     similarity / affine / projective) on the final correspondence pairs.

Outputs (under <out-dir>):
  pairwise_transform_matrices.json  — {anchor, pairs: {bin_j: {family: 4x4}}}
  pairwise_transform_summary.csv    — one row per (bin_j, family)
  transform_diagnostics.json        — solver diagnostics per (bin_j, family)
"""
from __future__ import annotations

import argparse, csv, json, os, sys, time
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from h5_index import compute_session_index  # noqa: E402
from transforms_icp_lib import fit_3d, metrics  # noqa: E402

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def per_bin_cluster_centroids(xyz, cluster_id, session_id, n_bins,
                              min_spikes_per_cluster):
    order = np.lexsort((cluster_id, session_id))
    sid_s = session_id[order]
    cid_s = cluster_id[order]
    xyz_s = xyz[order]
    bin_starts = np.searchsorted(sid_s, np.arange(n_bins))
    bin_ends = np.searchsorted(sid_s, np.arange(n_bins) + 1)
    out = []
    for j in range(n_bins):
        s, e = bin_starts[j], bin_ends[j]
        if e == s:
            out.append((np.empty((0, 3)),
                        np.empty((0,), dtype=np.int64)))
            continue
        cid_b = cid_s[s:e]
        xyz_b = xyz_s[s:e]
        u, first = np.unique(cid_b, return_index=True)
        last = np.r_[first[1:], cid_b.size]
        counts = last - first
        keep = counts >= min_spikes_per_cluster
        if not keep.any():
            out.append((np.empty((0, 3)),
                        np.empty((0,), dtype=np.int64)))
            continue
        cents = np.empty((keep.sum(), 3))
        kept_idx = np.where(keep)[0]
        for r, ki in enumerate(kept_idx):
            cents[r] = xyz_b[first[ki]:last[ki]].mean(axis=0)
        out.append((cents, u[keep].astype(np.int64)))
    return out


def kabsch(A, B):
    cA = A.mean(axis=0)
    cB = B.mean(axis=0)
    H = (B - cB).T @ (A - cA)
    U, _S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d if d != 0 else 1.0])
    R = Vt.T @ D @ U.T
    t = cA - R @ cB
    return R, t


def icp_correspondences(B, A, tree_A, max_iters, tol_um, max_pair_dist,
                        t_init=None):
    if B.shape[0] < 3 or A.shape[0] < 3:
        return None
    Bc = B.copy()
    if t_init is not None:
        Bc = Bc + np.asarray(t_init, dtype=np.float64)
    last_t = np.zeros(3)
    rmse = np.nan
    n_iter_done = 0
    for it in range(1, max_iters + 1):
        d, idx = tree_A.query(Bc, k=1)
        keep = d < max_pair_dist
        if keep.sum() < 3:
            return None
        A_c = A[idx[keep]]
        B_c = Bc[keep]
        R, t = kabsch(A_c, B_c)
        Bc = (R @ Bc.T).T + t
        resid = A_c - ((R @ B_c.T).T + t)
        rmse = float(np.sqrt((resid ** 2).sum(axis=1).mean()))
        n_iter_done = it
        if it > 1 and np.linalg.norm(t - last_t) < tol_um:
            break
        last_t = t
    d, idx = tree_A.query(Bc, k=1)
    keep = d < max_pair_dist
    return {
        "n_pair": int(keep.sum()),
        "n_iter": n_iter_done,
        "residual_rmse": rmse,
        "idx_A": idx[keep],
        "mask_B": keep,
    }


def family_flags(family, fit, m, *, well_cond_cond_M=1e8, null_gap_min=1e-3,
                 rmse_blowup_x=5.0):
    diag = fit.get("diagnostics", {}) or {}
    invalid = False
    reason = ""
    if family == "projective":
        gap = diag.get("null_space_gap", np.inf)
        if not np.isfinite(gap) or gap < null_gap_min:
            invalid = True
            reason = f"null_space_gap={gap:.3g}<{null_gap_min}"
        elif m["rmse_after"] > rmse_blowup_x * m["rmse_before"]:
            invalid = True
            reason = (f"rmse_after={m['rmse_after']:.2f}>"
                      f"{rmse_blowup_x}×{m['rmse_before']:.2f}")
    if family == "affine":
        cond = diag.get("cond_homogeneous", np.nan)
        well = bool(np.isfinite(cond) and cond < well_cond_cond_M)
    elif family == "projective":
        cond = diag.get("cond_M", np.nan)
        well = bool(np.isfinite(cond) and cond < well_cond_cond_M
                    and not invalid)
    else:
        well = True
    improved = bool(m["improvement_percent"] > 0 and not invalid)
    return well, improved, invalid, reason


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--h5", required=True, type=Path)
    p.add_argument("--chunk-size-s", type=float, default=1.0)
    p.add_argument("--anchor-bin", type=int, default=0)
    p.add_argument("--bins", default=None,
                   help="optional 'lo:hi' (end-exclusive). Default: full range.")
    p.add_argument("--max-pair-dist", type=float, default=50.0)
    p.add_argument("--icp-iters", type=int, default=20)
    p.add_argument("--icp-tol", type=float, default=0.05)
    p.add_argument("--min-spikes-per-cluster", type=int, default=3)
    p.add_argument("--min-pairs", type=int, default=4,
                   help="skip bins with fewer than this many ICP NN pairs "
                        "(4=affine min, 5=projective min)")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--source", default=None,
                   help="tag stored in summary CSV `source` column "
                        "(default: H5 stem)")
    p.add_argument("--init-from-2d-icp", default=None, type=Path,
                   help="path to icp_anchor_metrics.csv (or compatible) — "
                        "use its per-session ty_um column to seed 3D ICP "
                        "with a coarse depth-translation, so the initial "
                        "NN matching finds the right partners.")
    p.add_argument("--init-2d-anchor", type=int, default=0,
                   help="anchor session that ty_um in --init-from-2d-icp "
                        "is referenced to (default 0).")
    return p.parse_args()


def _to_jsonable(d):
    out = {}
    for k, v in d.items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            out[k] = v
        else:
            out[k] = _json_default(v)
    return out


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (list, tuple)):
        return [_json_default(x) for x in o]
    if isinstance(o, dict):
        return {k: _json_default(v) for k, v in o.items()}
    return str(o)


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    source_tag = args.source or args.h5.stem

    t0 = time.time()
    idx = compute_session_index(args.h5, chunk_size_s=args.chunk_size_s)
    n_bins = idx["n_sessions"]
    sid = idx["session_id"]
    _log(f"derived n_bins={n_bins}  N_spikes={idx['N']:,}  "
         f"chunk_size_s={args.chunk_size_s}")

    with h5py.File(args.h5, "r") as f:
        cid = f["ks_cluster_id"][:].astype(np.int64)
        xyz = f["xyz_global_tpca"][:].astype(np.float64)
    _log(f"loaded cid+xyz in {time.time()-t0:.1f}s")

    if args.bins is not None:
        lo, hi = args.bins.split(":")
        lo = int(lo); hi = int(hi)
    else:
        lo, hi = 0, n_bins
    _log(f"bin range [{lo}, {hi})  anchor={args.anchor_bin}  out={args.out_dir}")

    t1 = time.time()
    clouds = per_bin_cluster_centroids(
        xyz, cid, sid, n_bins, args.min_spikes_per_cluster)
    _log(f"built per-bin centroids in {time.time()-t1:.1f}s "
         f"(min_spikes/cluster={args.min_spikes_per_cluster})")

    A = clouds[args.anchor_bin][0]
    if A.shape[0] < args.min_pairs:
        raise SystemExit(f"anchor bin {args.anchor_bin} has only "
                         f"{A.shape[0]} clusters (< min_pairs={args.min_pairs})")
    _log(f"anchor bin {args.anchor_bin}: {A.shape[0]} clusters")
    tree_A = cKDTree(A)

    ty_seed = None
    if args.init_from_2d_icp:
        import pandas as pd
        df_seed = pd.read_csv(args.init_from_2d_icp).sort_values("session")
        ty_full = df_seed["ty_um"].to_numpy()
        ty_seed = ty_full - ty_full[args.anchor_bin]
        _log(f"2D-ICP seed loaded from {args.init_from_2d_icp}  "
             f"(rebased onto anchor_bin={args.anchor_bin}; "
             f"original ref={args.init_2d_anchor})")
        _log(f"  ty_seed range [{np.nanmin(ty_seed):.1f}, "
             f"{np.nanmax(ty_seed):.1f}] µm  std={np.nanstd(ty_seed):.1f}")

    families = ("translation", "rigid", "similarity", "affine", "projective")

    matrices = {"anchor": int(args.anchor_bin),
                "matrix_shape": [4, 4],
                "pairs": {}}
    diagnostics = {"anchor": int(args.anchor_bin), "pairs": {}}
    summary_rows = []

    n_done = n_skipped = 0
    t2 = time.time()
    for j in range(lo, hi):
        if j == args.anchor_bin:
            continue
        B = clouds[j][0]
        t_init = None
        if ty_seed is not None and j < len(ty_seed) and np.isfinite(ty_seed[j]):
            t_init = np.array([0.0, ty_seed[j], 0.0])
        icp = icp_correspondences(
            B, A, tree_A, args.icp_iters, args.icp_tol, args.max_pair_dist,
            t_init=t_init)
        if icp is None or icp["n_pair"] < args.min_pairs:
            n_skipped += 1
            row_base = {
                "source": source_tag, "source_idx": j,
                "anchor": args.anchor_bin,
                "n_matched": 0 if icp is None else icp["n_pair"],
                "n_icp_iters": 0 if icp is None else icp["n_iter"],
                "icp_residual_rmse": "" if icp is None
                                     else f"{icp['residual_rmse']:.6f}",
                "skipped": True,
                "skip_reason": "too few clusters" if icp is None
                               else "n_pair<min_pairs",
            }
            for fam in families:
                summary_rows.append({**row_base, "family": fam})
            continue

        A_corr = A[icp["idx_A"]]
        B_corr = B[icp["mask_B"]]
        fits = fit_3d.fit_all(A_corr, B_corr)

        matrices["pairs"][str(j)] = {}
        diagnostics["pairs"][str(j)] = {
            "n_matched": int(icp["n_pair"]),
            "n_icp_iters": int(icp["n_iter"]),
            "icp_residual_rmse_um": float(icp["residual_rmse"]),
            "families": {},
        }

        for fam in families:
            fit = fits[fam]
            B_after = fit["apply"](B_corr)
            m = metrics.all_metrics(A_corr, B_corr, B_after)
            well, improved, invalid, reason = family_flags(fam, fit, m)
            matrices["pairs"][str(j)][fam] = np.asarray(fit["H"]).tolist()
            diagnostics["pairs"][str(j)]["families"][fam] = {
                "diagnostics": _to_jsonable(fit.get("diagnostics", {})),
                "well_conditioned": bool(well),
                "improved": bool(improved),
                "invalid": bool(invalid),
                "invalid_reason": reason,
            }
            summary_rows.append({
                "source": source_tag, "source_idx": j,
                "anchor": args.anchor_bin, "family": fam,
                "n_matched": int(icp["n_pair"]),
                "n_icp_iters": int(icp["n_iter"]),
                "icp_residual_rmse": f"{icp['residual_rmse']:.6f}",
                "rmse_before": m["rmse_before"], "rmse_after": m["rmse_after"],
                "mae_before": m["mae_before"], "mae_after": m["mae_after"],
                "median_before": m["median_before"],
                "median_after": m["median_after"],
                "mae_x_before": m["per_axis_mae_before"]["x"],
                "mae_y_before": m["per_axis_mae_before"]["y"],
                "mae_z_before": m["per_axis_mae_before"]["z"],
                "mae_x_after": m["per_axis_mae_after"]["x"],
                "mae_y_after": m["per_axis_mae_after"]["y"],
                "mae_z_after": m["per_axis_mae_after"]["z"],
                "delta_rmse": m["delta_rmse"],
                "improvement_um": m["improvement_um"],
                "improvement_percent": m["improvement_percent"],
                "well_conditioned": int(well),
                "improved": int(improved),
                "invalid": int(invalid),
                "invalid_reason": reason,
                "skipped": False, "skip_reason": "",
            })

        n_done += 1
        if n_done % 200 == 0:
            _log(f"  fit bin {j:4d}  n_pair={icp['n_pair']:4d}  "
                 f"n_iter={icp['n_iter']:2d}  done={n_done}  "
                 f"skipped={n_skipped}  elapsed={time.time()-t2:.1f}s")

    _log(f"fit loop: {n_done} bins done, {n_skipped} skipped, "
         f"in {time.time()-t2:.1f}s")

    mat_path = args.out_dir / "pairwise_transform_matrices.json"
    with open(mat_path, "w") as fh:
        json.dump(matrices, fh)
    _log(f"wrote {mat_path}  ({mat_path.stat().st_size/1e6:.2f} MB)")

    diag_path = args.out_dir / "transform_diagnostics.json"
    with open(diag_path, "w") as fh:
        json.dump(diagnostics, fh, default=_json_default)
    _log(f"wrote {diag_path}  ({diag_path.stat().st_size/1e6:.2f} MB)")

    csv_path = args.out_dir / "pairwise_transform_summary.csv"
    if summary_rows:
        cols = list(summary_rows[0].keys())
        with open(csv_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(summary_rows)
    _log(f"wrote {csv_path}")

    _log("\n=== per-family success counts (over fit bins) ===")
    fams_done = {f: [] for f in families}
    for r in summary_rows:
        if not r["skipped"]:
            fams_done[r["family"]].append(r)
    for f in families:
        rs = fams_done[f]
        if not rs:
            _log(f"  {f:11s} n=0")
            continue
        n = len(rs)
        n_well = sum(r["well_conditioned"] for r in rs)
        n_imp = sum(r["improved"] for r in rs)
        n_inv = sum(r["invalid"] for r in rs)
        med_imp = float(np.median([r["improvement_percent"] for r in rs]))
        med_rmse_after = float(np.median([r["rmse_after"] for r in rs]))
        _log(f"  {f:11s} n={n:5d}  well={n_well:5d} ({100*n_well/n:.1f}%)  "
             f"improved={n_imp:5d} ({100*n_imp/n:.1f}%)  "
             f"invalid={n_inv:5d} ({100*n_inv/n:.1f}%)  "
             f"median_improvement_pct={med_imp:.1f}  "
             f"median_rmse_after={med_rmse_after:.2f}µm")

    _log(f"total elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
