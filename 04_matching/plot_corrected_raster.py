"""3-panel depth-vs-time raster: pre vs rigid vs affine ICP correction.

Port of /scratch/ap7151/tjv235-paths/zigzag/motion_estimation/plot_corrected_raster.py
generalized to take a source H5 + matrices JSON path (one anchor; both
rigid and affine families come from the same JSON).

For each spike i with session_id j:
    [x', y', z', w'] = H_j @ [x, y, z, 1]
    (x, y, z) ← (x', y', z') / w'
The anchor bin and bins missing from the JSON use identity.

Three highlighted bins (--highlight, default 0,580,1500) get their
per-cluster centroid clouds overlaid as colored scatter, with the same
color across all three panels, so you can track each highlighted bin's
clusters through pre / rigid / affine.
"""
from __future__ import annotations

import argparse, os, sys, time
from pathlib import Path

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from h5_index import compute_session_index  # noqa: E402
from icp_apply import load_matrices, apply_per_bin, transform_points  # noqa: E402
from transforms_icp import per_bin_cluster_centroids  # noqa: E402

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

DPI = 800


def _log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def plot_panel(ax, t_s, y_um, w, t_edges, y_edges, title, vmax):
    H, _, _ = np.histogram2d(t_s, y_um, bins=(t_edges, y_edges), weights=w)
    im = ax.imshow(H.T, aspect="auto", origin="lower", cmap="magma",
                   vmin=0, vmax=vmax,
                   extent=[t_edges[0], t_edges[-1],
                           y_edges[0], y_edges[-1]])
    ax.set_ylabel("y (µm)")
    ax.set_title(title, fontsize=10)
    return im


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--h5", required=True, type=Path)
    p.add_argument("--matrices-json", required=True, type=Path,
                   help="path to pairwise_transform_matrices.json")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--chunk-size-s", type=float, default=1.0)
    p.add_argument("--highlight", default="0,580,1500",
                   help="comma-separated bin indices to overlay as "
                        "colored centroid clouds")
    p.add_argument("--min-spikes-per-cluster", type=int, default=3)
    return p.parse_args()


def main():
    args = parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    highlight_bins = [int(x) for x in args.highlight.split(",") if x.strip()]
    _log(f"highlight bins: {highlight_bins}")

    t0 = time.time()
    idx = compute_session_index(args.h5, chunk_size_s=args.chunk_size_s)
    n_bins = idx["n_sessions"]
    sid = idx["session_id"]
    fs = idx["fs"]

    with h5py.File(args.h5, "r", rdcc_nbytes=256 * 1024 * 1024) as f:
        cid = f["ks_cluster_id"][:].astype(np.int64)
        xyz = f["xyz_global_tpca"][:].astype(np.float64)
        amp = f["amplitude"][:].astype(np.float32)
        sample = f["sample_index"][:].astype(np.int64)
    t_s = sample.astype(np.float64) / fs
    w = np.log1p(np.abs(amp)).astype(np.float32)
    _log(f"loaded H5 in {time.time()-t0:.1f}s  N={len(sid):,}  "
         f"n_bins={n_bins}")

    # both rigid + affine from the same JSON (one anchor)
    a_r, H_r = load_matrices(args.matrices_json, "rigid")
    a_a, H_a = load_matrices(args.matrices_json, "affine")
    assert a_r == a_a, "rigid and affine should share an anchor in this JSON"
    anchor = a_r
    _log(f"loaded matrices: anchor={anchor}  rigid={len(H_r)} bins  "
         f"affine={len(H_a)} bins")

    t1 = time.time()
    xyz_rigid = apply_per_bin(xyz, sid, anchor, H_r, n_bins)
    _log(f"applied rigid in {time.time()-t1:.1f}s")
    t1 = time.time()
    xyz_affine = apply_per_bin(xyz, sid, anchor, H_a, n_bins)
    _log(f"applied affine in {time.time()-t1:.1f}s")

    t_edges = np.arange(0.0, t_s.max() + 1.0, 1.0)
    y0 = float(np.floor(min(xyz[:, 1].min(),
                            xyz_rigid[:, 1].min(),
                            xyz_affine[:, 1].min())))
    y1 = float(np.ceil(max(xyz[:, 1].max(),
                           xyz_rigid[:, 1].max(),
                           xyz_affine[:, 1].max())))
    y_edges = np.arange(y0, y1 + 1.0, 1.0)
    _log(f"raster: T={len(t_edges)-1} bins (1s)  Y={len(y_edges)-1} bins "
         f"(1µm)  y∈[{y0:.0f},{y1:.0f}]")

    H_pre, _, _ = np.histogram2d(t_s, xyz[:, 1], bins=(t_edges, y_edges),
                                 weights=w)
    vmax = float(np.percentile(H_pre[H_pre > 0], 99.5))
    _log(f"shared vmax (pre p99.5 of nonzero) = {vmax:.3f}")

    _log("building per-bin centroid clouds for highlights...")
    clouds = per_bin_cluster_centroids(
        xyz, cid, sid, n_bins, args.min_spikes_per_cluster)
    overlay_colors = ["#00ffff", "#7CFC00", "#ff5fff", "#FFD700", "#FF7F50"]
    overlays = []
    for k, j in enumerate(highlight_bins):
        if j >= n_bins:
            _log(f"  bin {j}: out of range (n_bins={n_bins}), skip")
            continue
        P = clouds[j][0]
        if P.shape[0] == 0:
            _log(f"  bin {j}: no clusters, skip")
            continue
        H_r_j = H_r.get(j) if j != anchor else np.eye(4)
        H_a_j = H_a.get(j) if j != anchor else np.eye(4)
        P_r = transform_points(P, H_r_j) if H_r_j is not None else P.copy()
        P_a = transform_points(P, H_a_j) if H_a_j is not None else P.copy()
        col = overlay_colors[k % len(overlay_colors)]
        overlays.append((j, col, P, P_r, P_a))
        _log(f"  bin {j}: {P.shape[0]} centroids  color={col}")

    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True, sharey=True)
    plot_panel(axes[0], t_s, xyz[:, 1], w, t_edges, y_edges,
               f"PRE — no correction  ({args.h5.stem})", vmax)
    plot_panel(axes[1], t_s, xyz_rigid[:, 1], w, t_edges, y_edges,
               f"RIGID, anchor bin {anchor}", vmax)
    plot_panel(axes[2], t_s, xyz_affine[:, 1], w, t_edges, y_edges,
               f"AFFINE, anchor bin {anchor}", vmax)

    for j, col, P_pre, P_r, P_a in overlays:
        tj = j + 0.5
        axes[0].scatter(np.full(P_pre.shape[0], tj), P_pre[:, 1],
                        s=10, c=col, edgecolors="black", linewidths=0.3,
                        label=f"bin {j}", zorder=5)
        axes[1].scatter(np.full(P_r.shape[0], tj), P_r[:, 1],
                        s=10, c=col, edgecolors="black", linewidths=0.3,
                        label=f"bin {j}", zorder=5)
        axes[2].scatter(np.full(P_a.shape[0], tj), P_a[:, 1],
                        s=10, c=col, edgecolors="black", linewidths=0.3,
                        label=f"bin {j}", zorder=5)
    if overlays:
        for ax in axes:
            ax.legend(loc="upper right", fontsize=8, framealpha=0.7)

    axes[2].set_xlabel("time (s)")
    fig.suptitle("Per-bin ICP transforms — drift correction visual "
                 "(colored = per-cluster centroids of highlighted bins)",
                 y=0.995)
    fig.tight_layout()
    fig.savefig(args.out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    _log(f"wrote {args.out}  ({args.out.stat().st_size/1e6:.2f} MB)")
    _log(f"total elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
