"""Side-by-side depth raster (before / after DREDge correction) with the
same anchor-tracked units overlaid on both panels.

Uses the SAME anchor-selection + matching logic as anchor_tracks.py:
  - 8 depth peaks of session 0 (top-30 % α profile)
  - per-session ICP Δy used to predict each anchor's location and gather
    spike row indices within ±25 µm of that prediction (top-30 % α only)

The colored tracks are then plotted in BOTH panels — once at raw y, once
at DREDge-corrected y (= y − μ_dredge(t, y)).

Output: motion_estimation/benchmark/anchor_tracks_before_after.png
"""
import os, time
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import sys                                                            # noqa: E402
ROOT       = Path(__file__).resolve().parent.parent
COMP_DIR   = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import config as cfg                                                  # noqa: E402

H5         = cfg.H5_PATH                                              # via H5_PATH env
ICP_CSV    = Path("/scratch/ap7151/neurips-week/04_matching/results/within/"
                  f"{cfg.H5_PATH.stem}/icp_anchor_metrics.csv")
DRED_R_NPZ = COMP_DIR / "dredge_outputs" / cfg.H5_PATH.stem / "rigid" / "motion.npz"
DRED_NR_NPZ= COMP_DIR / "dredge_outputs" / cfg.H5_PATH.stem / "nonrigid" / "motion.npz"
OUT_DIR    = COMP_DIR / "results" / cfg.H5_PATH.stem
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_ANCHORS  = 8
ALPHA_PCT  = 70
WINDOW_UM  = 25.0
Y_BIN_UM   = 5.0
PEAK_DIST_BINS = int(40.0 / Y_BIN_UM)
SAMPLE_N   = 250_000   # background scatter sample (matches reference)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def interp_dredge(npz_path: Path, t_query, y_query):
    """Δy at each (t, y). Bilinear-ish for non-rigid; time-only for rigid."""
    z = np.load(npz_path)
    disp = z["displacement"]; t_b = z["temporal_bins_s"]; y_w = z["spatial_bins_um"]
    if disp.shape[1] == 1:
        return np.interp(t_query, t_b, disp[:, 0])
    nw = disp.shape[1]
    per_win = np.empty((len(t_query), nw))
    for i in range(nw):
        per_win[:, i] = np.interp(t_query, t_b, disp[:, i])
    out = np.empty(len(t_query))
    for i in range(len(t_query)):
        out[i] = np.interp(y_query[i], y_w, per_win[i])
    return out


def main():
    t0 = time.time()
    df_icp = pd.read_csv(ICP_CSV).sort_values("session").reset_index(drop=True)
    ty = df_icp["ty_um"].to_numpy()

    with h5py.File(H5, "r", rdcc_nbytes=256 * 1024 * 1024) as f:
        starts = f["session_starts"][:]
        ends   = f["session_ends"][:]
        sample_index = f["sample_index"][:]
        fs = float(f.attrs["fs"])
        y_all = f["xyz_global_tpca"][:, 1].astype(np.float64)
        a_all = np.abs(f["alpha_tpca"][:]).astype(np.float64)
    n_sessions = len(df_icp)
    N = len(y_all)
    log(f"loaded H5 in {time.time()-t0:.1f}s  N={N:,}  n_sessions={n_sessions}")

    t_sec_all = (sample_index - sample_index[0]) / fs
    alpha_thr = np.quantile(a_all, ALPHA_PCT / 100.0)

    # ---- session-0 depth profile + top-N peaks (same as anchor_tracks.py) ----
    s0, e0 = int(starts[0]), int(ends[0])
    y0 = y_all[s0:e0]; a0 = a_all[s0:e0]
    sel0 = a0 >= np.quantile(a0, ALPHA_PCT / 100.0)
    edges = np.arange(y_all.min() - 5.0, y_all.max() + 5.0 + Y_BIN_UM, Y_BIN_UM)
    centers = 0.5 * (edges[:-1] + edges[1:])
    h0, _ = np.histogram(y0[sel0], bins=edges, weights=a0[sel0])
    h0s = np.convolve(h0, np.ones(5) / 5, mode="same")
    peaks, props = find_peaks(h0s, distance=PEAK_DIST_BINS,
                              height=0.05 * h0s.max())
    order = np.argsort(props["peak_heights"])[::-1][:N_ANCHORS]
    anchor_y = np.sort(centers[peaks[order]])
    log(f"anchors at y (µm): {[f'{v:.0f}' for v in anchor_y]}")

    # ---- collect tracked-spike ROW INDICES per anchor (using ICP Δy) ----
    tracks_idx = {a: [] for a in range(len(anchor_y))}
    for k in range(n_sessions):
        s, e = int(starts[k]), int(ends[k])
        idx_session = np.arange(s, e)
        sel = a_all[s:e] >= alpha_thr
        idx_high = idx_session[sel]; y_k = y_all[s:e][sel]
        dy = ty[k]
        if not np.isfinite(dy):
            continue
        for a_i, y_a in enumerate(anchor_y):
            y_pred = y_a - dy
            mask = np.abs(y_k - y_pred) <= WINDOW_UM
            if mask.any():
                tracks_idx[a_i].extend(idx_high[mask].tolist())
    for a_i in range(len(anchor_y)):
        tracks_idx[a_i] = np.array(tracks_idx[a_i], dtype=np.int64)
        log(f"  anchor {a_i}  y0≈{anchor_y[a_i]:.0f}  "
            f"n_tracked={len(tracks_idx[a_i]):,}")

    # ---- DREDge correction (use non-rigid if present, else rigid) ----
    src = DRED_NR_NPZ if DRED_NR_NPZ.exists() else DRED_R_NPZ
    log(f"applying DREDge correction from {src.name}")
    dy_per_spike = interp_dredge(src, t_sec_all, y_all)
    y_corr = y_all - dy_per_spike

    # ---- background subsample ----
    rng = np.random.default_rng(0)
    bg_idx = rng.choice(N, min(SAMPLE_N, N), replace=False)

    # ---- side-by-side plot ----
    cmap = plt.get_cmap("tab10")
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

    for ax, ydata, ttl in zip(
            axes, [y_all, y_corr],
            ["RAW depth raster + tracked anchors",
             f"DREDge-{'nonrigid' if src is DRED_NR_NPZ else 'rigid'}-CORRECTED depth raster + tracked anchors"]):
        ax.scatter(t_sec_all[bg_idx], ydata[bg_idx], s=0.4, c="0.25",
                   alpha=1.0, linewidths=0, rasterized=True)
        for a_i, y_a in enumerate(anchor_y):
            idx = tracks_idx[a_i]
            if len(idx) == 0:
                continue
            ax.scatter(t_sec_all[idx], ydata[idx], s=2.5,
                       c=[cmap(a_i % 10)], alpha=0.85, linewidths=0,
                       rasterized=True,
                       label=f"anchor {a_i}: y0≈{y_a:.0f} µm  (n={len(idx):,})")
        ax.set_ylabel("depth y (µm)")
        ax.set_title(ttl)
        ax.set_ylim(min(y_all.min(), y_corr.min()) - 20,
                    max(y_all.max(), y_corr.max()) + 20)
    axes[-1].set_xlabel("time (s)")
    axes[0].legend(fontsize=8, loc="upper right", framealpha=0.9, ncol=2)
    fig.tight_layout()
    out = OUT_DIR / "anchor_tracks_before_after.png"
    fig.savefig(out, dpi=180); plt.close(fig)
    log(f"wrote {out}")

    # ---- zoom variant: y∈[1500,2500], t∈[750,1500] ----
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    for ax, ydata, ttl in zip(
            axes, [y_all, y_corr],
            ["RAW (zoomed)", "DREDge-CORRECTED (zoomed)"]):
        ax.scatter(t_sec_all[bg_idx], ydata[bg_idx], s=0.6, c="0.25",
                   alpha=1.0, linewidths=0, rasterized=True)
        for a_i, y_a in enumerate(anchor_y):
            idx = tracks_idx[a_i]
            if len(idx) == 0:
                continue
            ax.scatter(t_sec_all[idx], ydata[idx], s=4.0,
                       c=[cmap(a_i % 10)], alpha=0.9, linewidths=0,
                       rasterized=True,
                       label=f"anchor {a_i}: y0≈{y_a:.0f} µm")
        ax.set_ylabel("depth y (µm)")
        ax.set_title(ttl)
        ax.set_ylim(1500, 2500); ax.set_xlim(750, 1500)
    axes[-1].set_xlabel("time (s)")
    axes[0].legend(fontsize=8, loc="upper right", framealpha=0.9, ncol=2)
    fig.tight_layout()
    out2 = OUT_DIR / "anchor_tracks_before_after_zoomed.png"
    fig.savefig(out2, dpi=180); plt.close(fig)
    log(f"wrote {out2}")

    log(f"DONE  elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
