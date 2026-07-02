"""Cross-recording analogue of generate_fig02.py.

Anchor = ref_h5 bin 0; target = other_h5 bin 0. Cluster matches come from
ICP NN correspondences (correspondences.csv from icp_cross_recording_3d.py)
since ks_cluster_id is NOT shared across recordings.

Layout matches generate_fig02 (within-recording variant):
    Subplot 1 (pre-T):  ref bin 0 (left) | other bin 0 pre-T  (right)
    Subplot 2 (post-T): ref bin 0 (left) | other bin 0 post-T (right)
    Subplot 3 (overlay): ref + other post-T in shared axes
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
from icp_apply import transform_points  # noqa: E402

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

DPI = 800
UNMATCHED_RGB = (0.6, 0.6, 0.6)
ANCHOR_RGB = (0.122, 0.467, 0.706)   # matplotlib C0 (blue)
OTHER_RGB = (1.000, 0.498, 0.055)    # matplotlib C1 (orange)
LINE_RGB = (0.4, 0.4, 0.4)
SANE_UM = 5_000.0


def _bin0_spikes(h5_path: Path, chunk_size_s: float):
    idx = compute_session_index(h5_path, chunk_size_s=chunk_size_s)
    if idx["n_sessions"] == 0:
        return None
    s = int(idx["session_starts"][0])
    e = int(idx["session_ends"][0])
    with h5py.File(h5_path, "r") as f:
        xyz = f["xyz_global_tpca"][s:e].astype(np.float64)
        cid = f["ks_cluster_id"][s:e].astype(np.int64)
    return pd.DataFrame({
        "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2],
        "ks_cluster_id": cid,
    })


def _matched_sets(corr_df: pd.DataFrame):
    return (set(int(k) for k in corr_df["cluster_id_ref"]),
            set(int(k) for k in corr_df["cluster_id_other"]))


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


def _cluster_medians(sp: pd.DataFrame, ks_set: set[int]):
    if not ks_set or len(sp) == 0:
        return pd.DataFrame(columns=["x", "y", "z"])
    keep = sp[sp["ks_cluster_id"].isin(ks_set)]
    return keep.groupby("ks_cluster_id")[["x", "y", "z"]].median()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ref-h5", required=True, type=Path)
    p.add_argument("--other-h5", required=True, type=Path)
    p.add_argument("--matrices-json", required=True, type=Path,
                   help="cross_recording_3d/<other_stem>/pairwise_transform_matrices.json")
    p.add_argument("--correspondences-csv", required=True, type=Path,
                   help="cross_recording_3d/<other_stem>/correspondences.csv")
    p.add_argument("--family", default="affine",
                   choices=["translation", "rigid", "similarity",
                            "affine", "projective"])
    p.add_argument("--chunk-size-s", type=float, default=1.0)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--noline", action="store_true")
    p.add_argument("--s-unmatched", type=float, default=2.0)
    p.add_argument("--s-matched", type=float, default=8.0)
    return p.parse_args()


def main():
    args = parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    sp_a = _bin0_spikes(args.ref_h5, args.chunk_size_s)
    sp_o = _bin0_spikes(args.other_h5, args.chunk_size_s)
    if sp_a is None or sp_o is None:
        raise SystemExit("ref or other bin 0 is empty")
    print(f"ref ({args.ref_h5.stem}) bin 0:   {len(sp_a)} spikes "
          f"({sp_a['ks_cluster_id'].nunique()} clusters)")
    print(f"other ({args.other_h5.stem}) bin 0: {len(sp_o)} spikes "
          f"({sp_o['ks_cluster_id'].nunique()} clusters)")

    rec = json.loads(args.matrices_json.read_text())
    H = np.asarray(rec["families"][args.family], dtype=np.float64)
    print(f"loaded {args.family} 4x4  n_matched={rec.get('n_matched')}  "
          f"icp_rmse={rec.get('icp_residual_rmse_um'):.2f}µm")

    corr = pd.read_csv(args.correspondences_csv)
    ks_a_set, ks_o_set = _matched_sets(corr)
    print(f"matched cluster pairs (from ICP NN): {len(corr)}")

    col_a, mask_a = _colors_for(sp_a["ks_cluster_id"].to_numpy(),
                                ks_a_set, ANCHOR_RGB)
    col_o, mask_o = _colors_for(sp_o["ks_cluster_id"].to_numpy(),
                                ks_o_set, OTHER_RGB)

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
    _styled(ax_pre_a, f"ref  {args.ref_h5.stem}  bin 0  (n={len(sp_a)})")
    ax_pre_o.scatter(sp_o["x"], sp_o["y"], c=col_o,
                     s=np.where(mask_o, args.s_matched, args.s_unmatched),
                     alpha=0.8, linewidths=0)
    _styled(ax_pre_o, f"other {args.other_h5.stem}  bin 0  pre-T  "
                       f"(n={len(sp_o)})", show_ylabel=False)

    ax_post_a.scatter(sp_a["x"], sp_a["y"], c=col_a,
                      s=np.where(mask_a, args.s_matched, args.s_unmatched),
                      alpha=0.8, linewidths=0)
    _styled(ax_post_a, f"ref  {args.ref_h5.stem}  bin 0  (n={len(sp_a)})")
    ax_post_o.scatter(P_o_T[:, 0], P_o_T[:, 1], c=col_o,
                      s=np.where(mask_o, args.s_matched, args.s_unmatched),
                      alpha=0.8, linewidths=0)
    _styled(ax_post_o, f"other {args.other_h5.stem}  bin 0  post-T  "
                        f"({args.family})", show_ylabel=False)

    a_med = _cluster_medians(sp_a, ks_a_set)
    o_med = _cluster_medians(sp_o, ks_o_set)
    metrics_rows = []
    n_drawn = 0
    n_skipped = 0
    for _, row in corr.iterrows():
        ka = int(row["cluster_id_ref"])
        ko = int(row["cluster_id_other"])
        if ka not in a_med.index or ko not in o_med.index:
            n_skipped += 1
            continue
        pa_xyz = a_med.loc[ka, ["x", "y", "z"]].to_numpy()
        po_xyz = o_med.loc[ko, ["x", "y", "z"]].to_numpy()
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
            "cluster_id_ref": ka, "cluster_id_other": ko,
            "ref_x": float(pa_xyz[0]), "ref_y": float(pa_xyz[1]),
            "ref_z": float(pa_xyz[2]),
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
                       linewidths=0, label="unmatched")
    ax_overlay.scatter(sp_a.loc[~mask_a, "x"], sp_a.loc[~mask_a, "y"],
                       c=[UNMATCHED_RGB], s=args.s_unmatched, alpha=0.5,
                       linewidths=0)
    if mask_a.any():
        ax_overlay.scatter(sp_a.loc[mask_a, "x"], sp_a.loc[mask_a, "y"],
                           c=[ANCHOR_RGB], s=args.s_matched, alpha=0.9,
                           marker="^", linewidths=0,
                           label="ref (matched)")
    if mask_o.any():
        ax_overlay.scatter(P_o_T[mask_o, 0], P_o_T[mask_o, 1],
                           c=[OTHER_RGB], s=args.s_matched, alpha=0.9,
                           marker="o", linewidths=0,
                           label="other post-T (matched)")
    _styled(ax_overlay, "overlay — ref △ + other post-T ○",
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
        f"fig02 cross — {args.family}  ref={args.ref_h5.stem}  "
        f"other={args.other_h5.stem}\n"
        f"matched cluster pairs (ICP NN): {len(corr)}  "
        f"(ref n={len(sp_a)}  other n={len(sp_o)})",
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
