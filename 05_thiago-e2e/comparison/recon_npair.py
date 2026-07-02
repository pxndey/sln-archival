"""
Reconnaissance: distribution of N_pair (ICP correspondence count) per bin.

Builds per-cluster centroid 3D point clouds for each 1-s bin in
dataset1_p1_chunked.h5, runs 3D rigid ICP (Kabsch) vs bin 0, and counts the
final NN pairs surviving --max-pair-dist. The point is to answer plan.md
open question #3: do enough bins have >= 5 pairs to fit projective?

Outputs (tagged by anchor + bin range so multiple runs coexist):
  motion_estimation/transforms_icp/recon_npair_anchor<A>[_bins<lo>-<hi>].csv
  motion_estimation/transforms_icp/recon_npair_anchor<A>[_bins<lo>-<hi>]_hist.png
"""
import argparse, os, time, csv
from pathlib import Path
import h5py
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import sys                                                            # noqa: E402
ROOT       = Path(__file__).resolve().parent.parent
COMP_DIR   = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import config as cfg                                                  # noqa: E402

H5_DEFAULT = str(cfg.H5_PATH)                                         # via H5_PATH env
OUT_DIR    = str(COMP_DIR / "results" / cfg.H5_PATH.stem)
os.makedirs(OUT_DIR, exist_ok=True)


def per_bin_cluster_centroids(xyz, cluster_id, session_id, n_bins,
                              min_spikes_per_cluster):
    """Return list of (P_j, cid_j) per bin: per-cluster mean (x,y,z)."""
    order = np.lexsort((cluster_id, session_id))
    sid_s = session_id[order]; cid_s = cluster_id[order]; xyz_s = xyz[order]
    bin_starts = np.searchsorted(sid_s, np.arange(n_bins))
    bin_ends   = np.searchsorted(sid_s, np.arange(n_bins) + 1)
    out = []
    for j in range(n_bins):
        s, e = bin_starts[j], bin_ends[j]
        if e == s:
            out.append((np.empty((0, 3)), np.empty((0,), dtype=np.int64)))
            continue
        cid_b = cid_s[s:e]; xyz_b = xyz_s[s:e]
        # cluster boundaries within this bin (cid_b is sorted)
        u, first = np.unique(cid_b, return_index=True)
        last = np.r_[first[1:], cid_b.size]
        counts = last - first
        keep = counts >= min_spikes_per_cluster
        if not keep.any():
            out.append((np.empty((0, 3)), np.empty((0,), dtype=np.int64)))
            continue
        cents = np.empty((keep.sum(), 3))
        kept_idx = np.where(keep)[0]
        for r, ki in enumerate(kept_idx):
            cents[r] = xyz_b[first[ki]:last[ki]].mean(axis=0)
        out.append((cents, u[keep].astype(np.int64)))
    return out


def kabsch(A, B):
    """Rigid R, t mapping B -> A (least squares). A,B : (N,3)."""
    cA = A.mean(axis=0); cB = B.mean(axis=0)
    H = (B - cB).T @ (A - cA)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    t = cA - R @ cB
    return R, t


def icp_3d(B, A, max_iters, tol_um, max_pair_dist):
    """3D rigid ICP, B -> A. Returns (n_pairs, n_iter, residual_rmse)."""
    if B.shape[0] < 3 or A.shape[0] < 3:
        return 0, 0, np.nan
    tree = cKDTree(A)
    Bc = B.copy()
    last_t = np.zeros(3); n_pairs = 0; rmse = np.nan
    for it in range(1, max_iters + 1):
        d, idx = tree.query(Bc, k=1)
        keep = d < max_pair_dist
        n_pairs = int(keep.sum())
        if n_pairs < 3:
            return n_pairs, it, np.nan
        A_c = A[idx[keep]]; B_c = Bc[keep]
        R, t = kabsch(A_c, B_c)
        Bc = (R @ Bc.T).T + t
        # diag: residual on matched pairs after step
        resid = A_c - ((R @ B_c.T).T + t)
        rmse = float(np.sqrt((resid ** 2).sum(axis=1).mean()))
        if np.linalg.norm(t - last_t) < tol_um and it > 1:
            return n_pairs, it, rmse
        last_t = t
    return n_pairs, max_iters, rmse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", default=H5_DEFAULT)
    ap.add_argument("--anchor-bin", type=int, default=0)
    ap.add_argument("--max-pair-dist", type=float, default=50.0)
    ap.add_argument("--icp-iters", type=int, default=20)
    ap.add_argument("--icp-tol", type=float, default=0.05)
    ap.add_argument("--min-spikes-per-cluster", type=int, default=3)
    ap.add_argument("--bins", default=None,
                    help="optional j_lo:j_hi (python slice, end-exclusive)")
    args = ap.parse_args()

    t0 = time.time()
    from h5_index import compute_session_index                       # noqa
    sidx = compute_session_index(args.h5, chunk_size_s=1.0,
                                 keep_gaps=False)
    n_bins = sidx["n_sessions"]
    sid    = sidx["session_id"]
    with h5py.File(args.h5, "r") as f:
        cid    = f["ks_cluster_id"][:].astype(np.int64)
        xyz    = f["xyz_global_tpca"][:].astype(np.float64)
    print(f"loaded H5 in {time.time()-t0:.1f}s  "
          f"n_bins={n_bins}  N_spikes={len(sid):,}")

    t1 = time.time()
    clouds = per_bin_cluster_centroids(
        xyz, cid, sid, n_bins, args.min_spikes_per_cluster)
    print(f"built per-bin cluster centroids in {time.time()-t1:.1f}s  "
          f"(min_spikes_per_cluster={args.min_spikes_per_cluster})")

    A = clouds[args.anchor_bin][0]
    print(f"anchor bin {args.anchor_bin}: {A.shape[0]} clusters")

    if args.bins is not None:
        lo, hi = args.bins.split(":")
        bin_iter = range(int(lo), int(hi))
    else:
        bin_iter = range(n_bins)

    rows = []
    t2 = time.time()
    for j in bin_iter:
        B = clouds[j][0]
        n_pair, n_it, rmse = icp_3d(
            B, A, args.icp_iters, args.icp_tol, args.max_pair_dist)
        rows.append((j, B.shape[0], n_pair, n_it, rmse))
        if j % 200 == 0:
            print(f"  bin {j:4d}  n_clusters={B.shape[0]:4d}  "
                  f"n_pair={n_pair:4d}  n_iter={n_it:2d}  rmse={rmse}")
    print(f"ICP over {len(rows)} bins in {time.time()-t2:.1f}s")

    tag = f"anchor{args.anchor_bin}"
    if args.bins is not None:
        tag += f"_bins{args.bins.replace(':','-')}"
    csv_path = os.path.join(OUT_DIR, f"recon_npair_{tag}.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["bin_j", "n_clusters", "n_pair", "n_iter",
                    "icp_residual_rmse_um"])
        w.writerows(rows)
    print(f"wrote {csv_path}")

    npair = np.array([r[2] for r in rows])
    pct = np.percentile(npair, [5, 25, 50, 75, 95])
    print(f"\nN_pair  min={npair.min()}  max={npair.max()}  "
          f"mean={npair.mean():.1f}  median={int(np.median(npair))}  "
          f"p5/25/50/75/95={pct}")
    for thr, name in [(4, "affine"), (5, "projective"), (10, "comfort")]:
        n_below = int((npair < thr).sum())
        print(f"  bins with N_pair < {thr:2d} ({name}): "
              f"{n_below}/{len(npair)} ({100*n_below/len(npair):.1f}%)")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(npair, bins=60, color="C0", edgecolor="k", linewidth=0.3)
    for thr, c in [(4, "C3"), (5, "C1"), (10, "C2")]:
        ax[0].axvline(thr, color=c, ls="--", lw=1, label=f"thr={thr}")
    ax[0].set_xlabel("N_pair after ICP"); ax[0].set_ylabel("# bins")
    ax[0].set_title(f"max_pair_dist={args.max_pair_dist} µm,  "
                    f"min_spikes/cluster={args.min_spikes_per_cluster}")
    ax[0].legend(fontsize=8)
    ax[1].plot([r[0] for r in rows], npair, lw=0.4, color="C0")
    ax[1].set_xlabel("bin j (s)"); ax[1].set_ylabel("N_pair")
    ax[1].set_title("N_pair vs time")
    fig.tight_layout()
    fig_path = os.path.join(OUT_DIR, f"recon_npair_{tag}_hist.png")
    fig.savefig(fig_path, dpi=160); plt.close(fig)
    print(f"wrote {fig_path}")


if __name__ == "__main__":
    main()
