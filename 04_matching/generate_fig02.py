"""Within-recording analogue of /scratch/ap7151/neurips/08_learn-transform/code/generate_fig02.py.

For one recording, one (anchor_bin, target_bin, family) tuple:
    Subplot 1 (pre-T):  anchor bin (left)  | target bin pre-T   (right)
    Subplot 2 (post-T): anchor bin (left)  | target bin post-T  (right)
    Subplot 3 (overlay): anchor + target post-T in shared axes,
                         triangles for anchor, circles for target post-T

Matched units = clusters with the same `ks_cluster_id` in both bins (cluster
identities ARE shared within a recording because they come from one KS run).
Unmatched clusters = grey, α=0.5.

T comes from results/transforms_icp/<stem>/pairwise_transform_matrices.json
(this script's --matrices-json arg) for the chosen `family`.

Output: <out>  (default results/transforms_icp/<stem>/figures/
                fig02_<family>_anchor<A>_other<O>.png)
"""
from __future__ import annotations

import argparse, json, os, sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.patches import ConnectionPatch

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from h5_index import compute_session_index  # noqa: E402
from icp_apply import transform_points, load_matrices  # noqa: E402

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

DPI = 800
UNMATCHED_RGB = (0.6, 0.6, 0.6)
ANCHOR_RGB = (0.122, 0.467, 0.706)
OTHER_RGB = (1.000, 0.498, 0.055)
LINE_RGB = (0.4, 0.4, 0.4)
SANE_UM = 5_000.0


def _bin_spikes(h5_path: Path, idx: dict, bin_id: int):
    s = int(idx["session_starts"][bin_id])
    e = int(idx["session_ends"][bin_id])
    if e == s:
        return None
    with h5py.File(h5_path, "r") as f:
        xyz = f["xyz_global_tpca"][s:e].astype(np.float64)
        cid = f["ks_cluster_id"][s:e].astype(np.int64)
    return pd.DataFrame({
        "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2],
        "ks_cluster_id": cid,
    })


def _shared_set(cids_a: np.ndarray, cids_o: np.ndarray) -> set[int]:
    return set(cids_a.tolist()) & set(cids_o.tolist())


def _colors_for(cid: np.ndarray, matched_set: set[int],
                matched_color: tuple):
    matched = np.fromiter((int(k) in matched_set for k in cid),
                          dtype=bool, count=len(cid))
    colors = np.empty((len(cid), 3), dtype=float)
    colors[~matched] = UNMATCHED_RGB
    if matched.any():
        colors[matched] = np.asarray(matched_color)
    return colors, matched


def _styled(ax, title, show_ylabel=True):
    ax.set_xlabel("x (µm)")
    if show_ylabel:
        ax.set_ylabel("y (µm)")
    ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.3)


def _cluster_medians(sp: pd.DataFrame, ks_set: set[int]) -> pd.DataFrame:
    if len(ks_set) == 0 or len(sp) == 0:
        return pd.DataFrame(columns=["x", "y", "z"])
    keep = sp[sp["ks_cluster_id"].isin(ks_set)]
    return keep.groupby("ks_cluster_id")[["x", "y", "z"]].median()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--h5", required=True, type=Path)
    p.add_argument("--matrices-json", required=True, type=Path)
    p.add_argument("--anchor-bin", type=int, default=0)
    p.add_argument("--other-bin", type=int, default=1500)
    p.add_argument("--family", default="affine",
                   choices=["translation", "rigid", "similarity",
                            "affine", "projective"])
    p.add_argument("--chunk-size-s", type=float, default=1.0)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--noline", action="store_true",
                   help="do NOT draw cross-axes lines between matched-cluster centroids")
    p.add_argument("--s-unmatched", type=float, default=2.0)
    p.add_argument("--s-matched", type=float, default=8.0)
    return p.parse_args()


def main():
    args = parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    idx = compute_session_index(args.h5, chunk_size_s=args.chunk_size_s)
    n_bins = idx["n_sessions"]
    if not (0 <= args.anchor_bin < n_bins):
        raise SystemExit(f"anchor_bin {args.anchor_bin} out of range [0, {n_bins})")
    if not (0 <= args.other_bin < n_bins):
        raise SystemExit(f"other_bin {args.other_bin} out of range [0, {n_bins})")

    sp_a = _bin_spikes(args.h5, idx, args.anchor_bin)
    sp_o = _bin_spikes(args.h5, idx, args.other_bin)
    if sp_a is None or sp_o is None:
        raise SystemExit("anchor or target bin is empty")
    print(f"anchor bin {args.anchor_bin}: {len(sp_a)} spikes "
          f"({sp_a['ks_cluster_id'].nunique()} clusters)")
    print(f"target bin {args.other_bin}: {len(sp_o)} spikes "
          f"({sp_o['ks_cluster_id'].nunique()} clusters)")

    anchor_T, Hs = load_matrices(args.matrices_json, args.family)
    if args.anchor_bin != anchor_T:
        print(f"  WARNING: --anchor-bin {args.anchor_bin} != JSON anchor "
              f"{anchor_T}; using JSON anchor's frame")
    H = Hs.get(args.other_bin)
    if H is None:
        raise SystemExit(f"no transform for bin {args.other_bin} in JSON")

    shared = _shared_set(sp_a["ks_cluster_id"].to_numpy(),
                         sp_o["ks_cluster_id"].to_numpy())
    print(f"matched clusters (shared ks_cluster_id): {len(shared)}")

    col_a, mask_a = _colors_for(sp_a["ks_cluster_id"].to_numpy(),
                                shared, ANCHOR_RGB)
    col_o, mask_o = _colors_for(sp_o["ks_cluster_id"].to_numpy(),
                                shared, OTHER_RGB)

    P_o = sp_o[["x", "y", "z"]].to_numpy()
    P_o_T = transform_points(P_o, H)
    bad = ~np.all(np.isfinite(P_o_T[:, :2]), axis=1) | \
          (np.max(np.abs(P_o_T[:, :2]), axis=1) > SANE_UM)
    if bad.any():
        P_o_T = P_o_T.copy()
        P_o_T[bad, :2] = np.nan

    fig = plt.figure(figsize=(18, 8))
    outer = gridspec.GridSpec(1, 3, figure=fig,
                              width_ratios=[2, 2, 1], wspace=0.22)
    ip = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 0],
                                          wspace=0.06)
    ipost = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 1],
                                             wspace=0.06)
    ax_pre_a = fig.add_subplot(ip[0, 0])
    ax_pre_o = fig.add_subplot(ip[0, 1], sharey=ax_pre_a)
    ax_post_a = fig.add_subplot(ipost[0, 0], sharey=ax_pre_a)
    ax_post_o = fig.add_subplot(ipost[0, 1], sharey=ax_pre_a)
    ax_overlay = fig.add_subplot(outer[0, 2], sharey=ax_pre_a)

    ax_pre_a.scatter(sp_a["x"], sp_a["y"], c=col_a,
                     s=np.where(mask_a, args.s_matched, args.s_unmatched),
                     alpha=0.8, linewidths=0)
    _styled(ax_pre_a, f"anchor bin {args.anchor_bin}  "
                       f"(n={len(sp_a)})")
    ax_pre_o.scatter(sp_o["x"], sp_o["y"], c=col_o,
                     s=np.where(mask_o, args.s_matched, args.s_unmatched),
                     alpha=0.8, linewidths=0)
    _styled(ax_pre_o, f"target bin {args.other_bin}  pre-T  "
                       f"(n={len(sp_o)})", show_ylabel=False)

    ax_post_a.scatter(sp_a["x"], sp_a["y"], c=col_a,
                      s=np.where(mask_a, args.s_matched, args.s_unmatched),
                      alpha=0.8, linewidths=0)
    _styled(ax_post_a, f"anchor bin {args.anchor_bin}  "
                        f"(n={len(sp_a)})")
    ax_post_o.scatter(P_o_T[:, 0], P_o_T[:, 1], c=col_o,
                      s=np.where(mask_o, args.s_matched, args.s_unmatched),
                      alpha=0.8, linewidths=0)
    _styled(ax_post_o, f"target bin {args.other_bin}  post-T  "
                        f"({args.family})", show_ylabel=False)

    a_med = _cluster_medians(sp_a, shared)
    o_med = _cluster_medians(sp_o, shared)
    metrics_rows = []
    n_drawn = 0
    n_skipped = 0
    for ka in shared:
        if ka not in a_med.index or ka not in o_med.index:
            n_skipped += 1
            continue
        pa_xyz = a_med.loc[ka, ["x", "y", "z"]].to_numpy()
        po_xyz = o_med.loc[ka, ["x", "y", "z"]].to_numpy()
        if not (np.all(np.isfinite(pa_xyz)) and np.all(np.isfinite(po_xyz))):
            n_skipped += 1
            continue
        po_T_pt = transform_points(po_xyz.reshape(1, 3), H)[0]
        if not np.all(np.isfinite(po_T_pt)) or \
           np.max(np.abs(po_T_pt[:2])) > SANE_UM:
            n_skipped += 1
            continue
        dist_pre = float(np.linalg.norm(pa_xyz - po_xyz))
        dist_post = float(np.linalg.norm(pa_xyz - po_T_pt))
        metrics_rows.append({
            "cluster_id": int(ka),
            "anchor_x": float(pa_xyz[0]), "anchor_y": float(pa_xyz[1]),
            "anchor_z": float(pa_xyz[2]),
            "other_pre_x": float(po_xyz[0]), "other_pre_y": float(po_xyz[1]),
            "other_pre_z": float(po_xyz[2]),
            "other_post_x": float(po_T_pt[0]),
            "other_post_y": float(po_T_pt[1]),
            "other_post_z": float(po_T_pt[2]),
            "dist_pre_um": dist_pre, "dist_post_um": dist_post,
        })
        if not args.noline:
            fig.add_artist(ConnectionPatch(
                xyA=(float(pa_xyz[0]), float(pa_xyz[1])),
                xyB=(float(po_xyz[0]), float(po_xyz[1])),
                coordsA="data", coordsB="data",
                axesA=ax_pre_a, axesB=ax_pre_o,
                color=LINE_RGB, linewidth=0.5, alpha=0.5, zorder=0.5,
            ))
            fig.add_artist(ConnectionPatch(
                xyA=(float(pa_xyz[0]), float(pa_xyz[1])),
                xyB=(float(po_T_pt[0]), float(po_T_pt[1])),
                coordsA="data", coordsB="data",
                axesA=ax_post_a, axesB=ax_post_o,
                color=LINE_RGB, linewidth=0.5, alpha=0.5, zorder=0.5,
            ))
        n_drawn += 1
    print(f"  drew {n_drawn} pair lines, skipped {n_skipped}")

    ax_overlay.scatter(sp_o.loc[~mask_o, "x"], sp_o.loc[~mask_o, "y"],
                       c=[UNMATCHED_RGB], s=args.s_unmatched, alpha=0.5,
                       linewidths=0, label="unmatched (target)")
    ax_overlay.scatter(sp_a.loc[~mask_a, "x"], sp_a.loc[~mask_a, "y"],
                       c=[UNMATCHED_RGB], s=args.s_unmatched, alpha=0.5,
                       linewidths=0)
    if mask_a.any():
        ax_overlay.scatter(sp_a.loc[mask_a, "x"], sp_a.loc[mask_a, "y"],
                           c=[ANCHOR_RGB], s=args.s_matched, alpha=0.9,
                           marker="^", linewidths=0,
                           label="anchor (matched)")
    if mask_o.any():
        ax_overlay.scatter(P_o_T[mask_o, 0], P_o_T[mask_o, 1],
                           c=[OTHER_RGB], s=args.s_matched, alpha=0.9,
                           marker="o", linewidths=0,
                           label="target post-T (matched)")
    _styled(ax_overlay, "overlay — anchor △ + target post-T ○",
            show_ylabel=False)
    ax_overlay.legend(loc="upper right", fontsize=8, framealpha=0.9)

    a_x = sp_a["x"].to_numpy()
    a_y = sp_a["y"].to_numpy()
    x_lo, x_hi = float(np.min(a_x)) - 30.0, float(np.max(a_x)) + 30.0
    y_lo, y_hi = float(np.min(a_y)) - 30.0, float(np.max(a_y)) + 30.0
    for ax in (ax_pre_a, ax_pre_o, ax_post_a, ax_post_o, ax_overlay):
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lo, y_hi)

    fig.suptitle(
        f"fig02 within — {args.family}  bins {args.anchor_bin}→{args.other_bin}  "
        f"({args.h5.stem})\n"
        f"matched ks clusters: {len(shared)}  "
        f"(anchor n={len(sp_a)}  target n={len(sp_o)})",
        fontsize=12,
    )
    fig.savefig(args.out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {args.out}")

    metrics_csv = args.out.with_suffix(".metrics.csv")
    if metrics_rows:
        df_m = pd.DataFrame(metrics_rows)
        df_m.to_csv(metrics_csv, index=False)
        print(f"wrote {metrics_csv}  "
              f"(median dist_pre={df_m['dist_pre_um'].median():.2f}µm  "
              f"dist_post={df_m['dist_post_um'].median():.2f}µm)")


if __name__ == "__main__":
    main()
