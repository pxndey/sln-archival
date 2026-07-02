"""2x2 depth-vs-time figure for two sessions side-by-side.

Layout:
    top-left:    ref raw           (no correction, all grey)
    top-right:   other raw         (no correction, all grey)
    bottom-left: ref corrected     (within-session per-bin transform applied)
    bottom-right: other corrected  (within-session + cross-session transform)

Coloring of bottom panels: matched cluster pairs from correspondences.csv
each get a distinct tab20 color. Spikes in either session whose ks_cluster_id
is in the matched set are plotted with that pair's color; unmatched spikes
stay in the grey background. The same colour is used for the same pair in
both bottom panels, so each colour traces one cluster across sessions.

Background is a grey scatter of an SUBSAMPLE-N subsample (same indices used
in top-left and bottom-left for ref; same indices used in top-right and
bottom-right for other).
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from h5_index import compute_session_index  # noqa: E402
from icp_apply import load_matrices, apply_per_bin, transform_points  # noqa: E402

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

DPI = 800
SUBSAMPLE_BG = 200_000
SUBSAMPLE_MATCHED = 200_000
UNMATCHED_RGB = (0.6, 0.6, 0.6)
MOST_RGB = (0.839, 0.153, 0.157)   # matplotlib C3 (red)
LEAST_RGB = (0.173, 0.627, 0.173)  # matplotlib C2 (green)


def _log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _load_session(h5_path: Path, chunk_size_s: float):
    idx = compute_session_index(h5_path, chunk_size_s=chunk_size_s)
    with h5py.File(h5_path, "r", rdcc_nbytes=256 * 1024 * 1024) as f:
        sample = f["sample_index"][:].astype(np.int64)
        xyz = f["xyz_global_tpca"][:].astype(np.float64)
        cid = f["ks_cluster_id"][:].astype(np.int64)
    fs = idx["fs"]
    t_s = (sample - sample.min()) / fs
    return idx, t_s, xyz, cid


def _color_map(corr: pd.DataFrame, cmap_name="tab20"):
    cmap = plt.colormaps[cmap_name]
    ks_a = {}
    ks_o = {}
    for i, r in corr.iterrows():
        ka = int(r["cluster_id_ref"])
        ko = int(r["cluster_id_other"])
        c = cmap(i % cmap.N)[:3]
        ks_a[ka] = c
        ks_o[ko] = c
    return ks_a, ks_o


def _matched_color_array(cid: np.ndarray, ks2color: dict[int, tuple]):
    matched = np.fromiter((int(k) in ks2color for k in cid),
                          dtype=bool, count=len(cid))
    if matched.any():
        col = np.empty((matched.sum(), 3))
        col[:] = np.asarray([ks2color[int(k)] for k in cid[matched]])
    else:
        col = np.empty((0, 3))
    return matched, col


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ref-h5", required=True, type=Path)
    p.add_argument("--other-h5", required=True, type=Path)
    p.add_argument("--ref-within-json", required=True, type=Path,
                   help="pairwise_transform_matrices.json for ref recording "
                        "(within-session per-bin transforms)")
    p.add_argument("--other-within-json", required=True, type=Path,
                   help="pairwise_transform_matrices.json for other recording")
    p.add_argument("--cross-json", required=True, type=Path,
                   help="cross_recording_3d/<other>/pairwise_transform_matrices.json")
    p.add_argument("--cross-correspondences-csv", required=True, type=Path)
    p.add_argument("--family", default="affine",
                   choices=["translation", "rigid", "similarity",
                            "affine", "projective"])
    p.add_argument("--chunk-size-s", type=float, default=1.0)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--bg-subsample", type=int, default=SUBSAMPLE_BG)
    p.add_argument("--matched-subsample", type=int, default=SUBSAMPLE_MATCHED)
    return p.parse_args()


def main():
    args = parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    _log(f"loading {args.ref_h5.name}")
    idx_r, t_r, xyz_r, cid_r = _load_session(args.ref_h5, args.chunk_size_s)
    _log(f"loading {args.other_h5.name}")
    idx_o, t_o, xyz_o, cid_o = _load_session(args.other_h5, args.chunk_size_s)
    _log(f"loaded in {time.time()-t0:.1f}s  ref N={len(cid_r):,}  "
         f"other N={len(cid_o):,}")

    # --- within-session transforms ---
    a_r_w, H_r_w = load_matrices(args.ref_within_json, args.family)
    a_o_w, H_o_w = load_matrices(args.other_within_json, args.family)
    xyz_r_corr = apply_per_bin(xyz_r, idx_r["session_id"],
                               a_r_w, H_r_w, idx_r["n_sessions"])
    xyz_o_within = apply_per_bin(xyz_o, idx_o["session_id"],
                                 a_o_w, H_o_w, idx_o["n_sessions"])
    _log("applied within-session transforms")

    # --- cross-session transform on other (after within) ---
    rec = json.loads(args.cross_json.read_text())
    H_cross = np.asarray(rec["families"][args.family], dtype=np.float64)
    xyz_o_corr = transform_points(xyz_o_within, H_cross)
    bad = ~np.all(np.isfinite(xyz_o_corr), axis=1) | \
          (np.max(np.abs(xyz_o_corr[:, :2]), axis=1) > 5_000.0)
    if bad.any():
        xyz_o_corr[bad] = np.nan
    _log(f"applied cross-session {args.family} transform "
         f"(rec n_matched={rec.get('n_matched')})")

    # --- correspondences -> select most/least-moved pair only ---
    corr = pd.read_csv(args.cross_correspondences_csv)
    _log(f"matched cluster pairs (ICP NN): {len(corr)}")

    # Compute per-pair pre-T distance using bin-0 cluster centroids
    s_r0 = int(idx_r["session_starts"][0])
    e_r0 = int(idx_r["session_ends"][0])
    s_o0 = int(idx_o["session_starts"][0])
    e_o0 = int(idx_o["session_ends"][0])
    df_r0 = pd.DataFrame({
        "x": xyz_r[s_r0:e_r0, 0], "y": xyz_r[s_r0:e_r0, 1],
        "z": xyz_r[s_r0:e_r0, 2], "cid": cid_r[s_r0:e_r0]})
    df_o0 = pd.DataFrame({
        "x": xyz_o[s_o0:e_o0, 0], "y": xyz_o[s_o0:e_o0, 1],
        "z": xyz_o[s_o0:e_o0, 2], "cid": cid_o[s_o0:e_o0]})
    cen_r = df_r0.groupby("cid")[["x", "y", "z"]].median()
    cen_o = df_o0.groupby("cid")[["x", "y", "z"]].median()

    dists = []
    for _, r in corr.iterrows():
        ka = int(r["cluster_id_ref"])
        ko = int(r["cluster_id_other"])
        if ka not in cen_r.index or ko not in cen_o.index:
            continue
        pa = cen_r.loc[ka].to_numpy()
        po = cen_o.loc[ko].to_numpy()
        if not (np.all(np.isfinite(pa)) and np.all(np.isfinite(po))):
            continue
        dists.append((ka, ko, float(np.linalg.norm(pa - po))))
    if not dists:
        raise SystemExit("no valid pairs to compute dist_pre")
    dists.sort(key=lambda d: d[2])
    least_ka, least_ko, least_d = dists[0]
    most_ka, most_ko, most_d = dists[-1]
    _log(f"least-moved pair: cluster_ref={least_ka}  cluster_other={least_ko}  "
         f"dist_pre={least_d:.2f}µm")
    _log(f"most-moved  pair: cluster_ref={most_ka}  cluster_other={most_ko}  "
         f"dist_pre={most_d:.2f}µm")

    ks_a = {least_ka: LEAST_RGB, most_ka: MOST_RGB}
    ks_o = {least_ko: LEAST_RGB, most_ko: MOST_RGB}

    rng = np.random.default_rng(0)
    bg_idx_r = rng.choice(len(t_r), min(args.bg_subsample, len(t_r)),
                          replace=False)
    bg_idx_o = rng.choice(len(t_o), min(args.bg_subsample, len(t_o)),
                          replace=False)

    matched_r, col_r = _matched_color_array(cid_r, ks_a)
    matched_o, col_o = _matched_color_array(cid_o, ks_o)
    _log(f"matched spikes: ref n={int(matched_r.sum()):,}  "
         f"other n={int(matched_o.sum()):,}")
    # subsample matched spikes if huge
    if matched_r.sum() > args.matched_subsample:
        keep = rng.choice(np.where(matched_r)[0], args.matched_subsample,
                          replace=False)
        m_mask_r = np.zeros_like(matched_r)
        m_mask_r[keep] = True
        col_r = np.asarray([ks_a[int(c)] for c in cid_r[m_mask_r]])
    else:
        m_mask_r = matched_r
    if matched_o.sum() > args.matched_subsample:
        keep = rng.choice(np.where(matched_o)[0], args.matched_subsample,
                          replace=False)
        m_mask_o = np.zeros_like(matched_o)
        m_mask_o[keep] = True
        col_o = np.asarray([ks_o[int(c)] for c in cid_o[m_mask_o]])
    else:
        m_mask_o = matched_o

    # --- concatenate the two sessions on a shared time axis ---
    t_r_max = float(np.max(t_r))
    gap_s = 30.0
    t_o_shift = t_r_max + gap_s
    sep_x = t_r_max + gap_s / 2.0

    fig, axes = plt.subplots(2, 1, figsize=(20, 11), sharex=True)
    ax_top, ax_bot = axes

    # ---- top: raw (both sessions concatenated) ----
    ax_top.scatter(t_r[bg_idx_r], xyz_r[bg_idx_r, 1], s=0.4,
                   c=[UNMATCHED_RGB], alpha=1.0, linewidths=0,
                   rasterized=True)
    ax_top.scatter(t_o[bg_idx_o] + t_o_shift, xyz_o[bg_idx_o, 1], s=0.4,
                   c=[UNMATCHED_RGB], alpha=1.0, linewidths=0,
                   rasterized=True)
    if m_mask_r.any():
        ax_top.scatter(t_r[m_mask_r], xyz_r[m_mask_r, 1], s=1.5,
                       c=col_r, alpha=0.7, linewidths=0, rasterized=True)
    if m_mask_o.any():
        ax_top.scatter(t_o[m_mask_o] + t_o_shift, xyz_o[m_mask_o, 1],
                       s=1.5, c=col_o, alpha=0.7, linewidths=0,
                       rasterized=True)
    ax_top.axvline(sep_x, color="k", lw=1.0, ls="-", alpha=0.8)
    ax_top.set_title(f"RAW   {args.ref_h5.stem}  |  {args.other_h5.stem}",
                     fontsize=10)
    ax_top.set_ylabel("depth y (µm)")

    # ---- bottom: corrected (both sessions concatenated) ----
    ax_bot.scatter(t_r[bg_idx_r], xyz_r_corr[bg_idx_r, 1], s=0.4,
                   c=[UNMATCHED_RGB], alpha=1.0, linewidths=0,
                   rasterized=True)
    ax_bot.scatter(t_o[bg_idx_o] + t_o_shift, xyz_o_corr[bg_idx_o, 1],
                   s=0.4, c=[UNMATCHED_RGB], alpha=1.0, linewidths=0,
                   rasterized=True)
    if m_mask_r.any():
        ax_bot.scatter(t_r[m_mask_r], xyz_r_corr[m_mask_r, 1], s=1.5,
                       c=col_r, alpha=0.7, linewidths=0, rasterized=True)
    if m_mask_o.any():
        ax_bot.scatter(t_o[m_mask_o] + t_o_shift, xyz_o_corr[m_mask_o, 1],
                       s=1.5, c=col_o, alpha=0.7, linewidths=0,
                       rasterized=True)
    ax_bot.axvline(sep_x, color="k", lw=1.0, ls="-", alpha=0.8)
    ax_bot.set_title(f"CORRECTED  (within {args.family} + cross {args.family} "
                     f"on right session)", fontsize=10)
    ax_bot.set_xlabel("time (s)  —  left of separator: ref recording  "
                      "|  right: other recording, t-shifted for concat")
    ax_bot.set_ylabel("depth y (µm)")

    y_top_lo = min(np.nanmin(xyz_r[:, 1]), np.nanmin(xyz_o[:, 1])) - 20
    y_top_hi = max(np.nanmax(xyz_r[:, 1]), np.nanmax(xyz_o[:, 1])) + 20
    y_bot_lo = min(np.nanmin(xyz_r_corr[:, 1]),
                   np.nanmin(xyz_o_corr[:, 1])) - 20
    y_bot_hi = max(np.nanmax(xyz_r_corr[:, 1]),
                   np.nanmax(xyz_o_corr[:, 1])) + 20
    ax_top.set_ylim(y_top_lo, y_top_hi)
    ax_bot.set_ylim(y_bot_lo, y_bot_hi)

    fig.suptitle(
        f"depth vs time — raw (top) vs corrected (bottom)\n"
        f"ref={args.ref_h5.stem}   other={args.other_h5.stem}   "
        f"family={args.family}   matched cluster pairs={len(corr)}\n"
        f"GREEN = least-moved pair (cluster_ref={least_ka}, "
        f"cluster_other={least_ko}, dist_pre={least_d:.1f} µm)   "
        f"RED = most-moved pair (cluster_ref={most_ka}, "
        f"cluster_other={most_ko}, dist_pre={most_d:.1f} µm)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(args.out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    _log(f"wrote {args.out}  ({args.out.stat().st_size/1e6:.2f} MB)")
    _log(f"DONE  elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
