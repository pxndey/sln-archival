"""Benchmark drift-correction quality using DREDge as the gold-standard
estimator. Re-zeros DREDge to t=0, applies the correction to spikes,
and produces before/after rasters + numeric stability metrics.

Outputs (under motion_estimation/benchmark/):
  compare_estimators_zeroed.png    DREDge zeroed at t=0 vs ICP vs xcorr
  raster_before.png                depth-vs-time scatter, raw y
  raster_after.png                 depth-vs-time scatter, DREDge-corrected y
  raster_side_by_side.png          two-panel before+after
  metrics.json                     per-method stability metrics
  metrics.csv                      same, tabular
"""
import json, os, time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import sys                                                            # noqa: E402
ROOT       = Path(__file__).resolve().parent.parent
COMP_DIR   = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import config as cfg                                                  # noqa: E402

# Per-dataset retargeting points (defaults follow cfg.H5_PATH stem).
H5         = cfg.H5_PATH                                              # via H5_PATH env
DRED_DIR   = COMP_DIR / "dredge_outputs" / cfg.H5_PATH.stem / "rigid"
DRED_NR    = COMP_DIR / "dredge_outputs" / cfg.H5_PATH.stem / "nonrigid"
ICP_CSV    = Path("/scratch/ap7151/neurips-week/04_matching/results/within/"
                  f"{cfg.H5_PATH.stem}/icp_anchor_metrics.csv")
XCORR_CSV  = None  # xcorr-based shift est out of scope (KS4 internal drift only)
OUT_DIR    = COMP_DIR / "results" / cfg.H5_PATH.stem
OUT_DIR.mkdir(parents=True, exist_ok=True)

T_BIN_S    = 1.0
Y_BIN_UM   = 5.0
SAMPLE_N   = 250_000   # background scatter sample (matches reference style)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_dredge():
    z = np.load(DRED_DIR / "motion.npz")
    return dict(displacement=z["displacement"],
                t=z["temporal_bins_s"],
                y=z["spatial_bins_um"])


def load_dredge_nr():
    z = np.load(DRED_NR / "motion.npz")
    return dict(displacement=z["displacement"],
                t=z["temporal_bins_s"],
                y=z["spatial_bins_um"])


def load_h5_columns():
    log("loading H5 columns")
    with h5py.File(H5, "r", rdcc_nbytes=256 * 1024 * 1024) as f:
        si = f["sample_index"][:].astype(np.int64)
        fs = float(f.attrs["fs"])
        y  = f["xyz_global_tpca"][:, 1].astype(np.float64)
        a  = np.abs(f["alpha_tpca"][:]).astype(np.float64)
    t  = (si - si[0]) / fs
    return t, y, a, fs


def interp_dredge(dred, t_query, y_query=None):
    """Return Δy at each query (t, y).

    For rigid (n_windows=1): linear interp along time only.
    For non-rigid:           linear interp along time per window, then
                              linear interp across window centers in y.
    """
    disp = dred["displacement"]; t_b = dred["t"]; y_w = dred["y"]
    if disp.shape[1] == 1:
        return np.interp(t_query, t_b, disp[:, 0])
    # non-rigid: 2D bilinear-ish — interp along time per window, then y
    if y_query is None:
        raise ValueError("non-rigid needs y_query")
    # build (T, ny_w) -> (N,) by per-spike (t, y) lookup
    # 1) for each window column, time-interp to spike times
    nw = disp.shape[1]
    per_win = np.empty((len(t_query), nw))
    for i in range(nw):
        per_win[:, i] = np.interp(t_query, t_b, disp[:, i])
    # 2) for each spike, interp across windows in y
    return np.array([np.interp(yq, y_w, per_win[i])
                     for i, yq in enumerate(y_query)])


def make_raster(t, y, t_max, y_min, y_max,
                t_bin=T_BIN_S, y_bin=Y_BIN_UM, weights=None):
    nT = int(np.ceil(t_max / t_bin))
    edges_t = np.linspace(0, nT * t_bin, nT + 1)
    edges_y = np.arange(y_min, y_max + y_bin, y_bin)
    R, _, _ = np.histogram2d(y, t, bins=[edges_y, edges_t], weights=weights)
    return R, edges_y, edges_t


def adjacent_ncc(R):
    """Mean Pearson NCC between adjacent time columns of R."""
    Rz = R - R.mean(axis=0, keepdims=True)
    n  = np.linalg.norm(Rz, axis=0) + 1e-12
    Rn = Rz / n
    nc = (Rn[:, :-1] * Rn[:, 1:]).sum(axis=0)
    return float(nc.mean()), nc


def per_band_y_std(t, y, alpha, t_bin=T_BIN_S, n_bands=4, alpha_pct=70):
    """Per-depth-band median-y std over time bins (high-α only)."""
    thr = np.quantile(alpha, alpha_pct / 100.0)
    sel = alpha >= thr
    th, yh = t[sel], y[sel]
    qs = np.quantile(yh, np.linspace(0, 1, n_bands + 1))
    nT = int(np.ceil(t.max() / t_bin))
    edges_t = np.linspace(0, nT * t_bin, nT + 1)
    band_stats = []
    for b in range(n_bands):
        sb = (yh >= qs[b]) & (yh <= qs[b + 1])
        tb, yb = th[sb], yh[sb]
        bin_idx = np.clip(np.searchsorted(edges_t, tb, side="right") - 1,
                          0, nT - 1)
        med = np.full(nT, np.nan)
        for i in range(nT):
            m = bin_idx == i
            if m.sum() > 30:
                med[i] = np.median(yb[m])
        band_stats.append(dict(
            band=b,
            y_lo=float(qs[b]), y_hi=float(qs[b + 1]),
            std=float(np.nanstd(med)),
            range=float(np.nanmax(med) - np.nanmin(med)),
        ))
    return band_stats


def plot_compare_zeroed(dred):
    fig, ax = plt.subplots(figsize=(12, 4.5))
    # Re-zero DREDge to its first sample so all curves start at 0.
    dred_y = dred["displacement"][:, 0] - dred["displacement"][0, 0]
    ax.plot(dred["t"], dred_y, lw=1.4, color="C3",
            label=f"DREDge rigid (zeroed at t=0)")
    if ICP_CSV.exists():
        df = pd.read_csv(ICP_CSV).sort_values("session")
        ax.plot(df["session"], df["ty_um"] - df["ty_um"].iloc[0],
                lw=0.7, alpha=0.55, color="C0",
                label="ICP anchor (Δy, zeroed)")
    if XCORR_CSV is not None and XCORR_CSV.exists():
        df = pd.read_csv(XCORR_CSV).sort_values("session")
        ax.plot(df["session"],
                df["best_shift_y_um"] - df["best_shift_y_um"].iloc[0],
                lw=0.7, alpha=0.55, color="C1",
                label="xcorr anchor (Δy, zeroed)")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("time (s)  [≈ 1 s session]")
    ax.set_ylabel("Δy from t=0 (µm)")
    ax.set_title("dataset1_p1 — drift estimators, all anchored at session 0")
    ax.grid(alpha=0.3); ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    out = OUT_DIR / "compare_estimators_zeroed.png"
    fig.savefig(out, dpi=160); plt.close(fig)
    log(f"wrote {out}")


def plot_raster(t, y, fname, title):
    rng = np.random.default_rng(0)
    n   = min(SAMPLE_N, len(y))
    idx = rng.choice(len(y), n, replace=False)
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.scatter(t[idx], y[idx], s=0.4, c="0.25",
               alpha=1.0, linewidths=0, rasterized=True)
    ax.set_xlabel("time (s)"); ax.set_ylabel("depth y (µm)")
    ax.set_title(title)
    ax.set_ylim(y.min() - 20, y.max() + 20)
    fig.tight_layout()
    fig.savefig(OUT_DIR / fname, dpi=160); plt.close(fig)
    log(f"wrote {OUT_DIR/fname}")


def plot_raster_side_by_side(t, y_raw, y_corr):
    rng = np.random.default_rng(0)
    n   = min(SAMPLE_N, len(y_raw))
    idx = rng.choice(len(y_raw), n, replace=False)
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True, sharey=True)
    for ax, ydata, ttl in zip(
            axes, [y_raw, y_corr],
            ["raw  y_global_tpca",
             "DREDge-corrected  y_global_tpca − μ(t, y)"]):
        ax.scatter(t[idx], ydata[idx], s=0.4, c="0.25",
                   alpha=1.0, linewidths=0, rasterized=True)
        ax.set_ylabel("depth y (µm)"); ax.set_title(ttl)
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "raster_side_by_side.png", dpi=160)
    plt.close(fig)
    log(f"wrote {OUT_DIR/'raster_side_by_side.png'}")


def main():
    t0 = time.time()
    t, y, a, fs = load_h5_columns()
    dred_r  = load_dredge()
    dred_nr = load_dredge_nr() if (DRED_NR / "motion.npz").exists() else None
    log(f"DREDge rigid:    T={dred_r['displacement'].shape}  "
        f"y_w={dred_r['y']}")
    if dred_nr is not None:
        log(f"DREDge nonrigid: T={dred_nr['displacement'].shape}  "
            f"y_w={dred_nr['y']}")

    # 1) Re-zeroed comparison plot
    plot_compare_zeroed(dred_r)

    # 2) Apply DREDge correction (use non-rigid if available — handles
    #    depth-dependent motion; falls back to rigid otherwise).
    log("applying DREDge correction to all spikes")
    if dred_nr is not None:
        dy_per_spike = interp_dredge(dred_nr, t, y)
        used = "nonrigid"
    else:
        dy_per_spike = interp_dredge(dred_r, t)
        used = "rigid"
    y_corr = y - dy_per_spike
    log(f"  used: DREDge {used}   "
        f"|dy| median={np.median(np.abs(dy_per_spike)):.2f}  "
        f"max={np.max(np.abs(dy_per_spike)):.2f}")

    # 3) Rasters before/after
    plot_raster(t, y,      "raster_before.png",
                "dataset1_p1 — raw depth raster")
    plot_raster(t, y_corr, "raster_after.png",
                f"dataset1_p1 — depth raster, DREDge-{used} corrected")
    plot_raster_side_by_side(t, y, y_corr)

    # 4) Numeric metrics: adjacent-frame NCC + per-band y std
    t_max = float(t.max())
    y_min = float(min(y.min(), y_corr.min())) - 5
    y_max = float(max(y.max(), y_corr.max())) + 5

    R_raw,  _, _ = make_raster(t, y,      t_max, y_min, y_max,
                                weights=a)
    R_corr, _, _ = make_raster(t, y_corr, t_max, y_min, y_max,
                                weights=a)
    ncc_raw,  _ = adjacent_ncc(R_raw)
    ncc_corr, _ = adjacent_ncc(R_corr)
    bs_raw  = per_band_y_std(t, y,      a, n_bands=4)
    bs_corr = per_band_y_std(t, y_corr, a, n_bands=4)

    summary = {
        "dredge_method_used": used,
        "n_spikes": int(len(t)),
        "duration_s": float(t.max()),
        "ncc_adjacent_frames": {
            "raw":  ncc_raw,
            "corrected": ncc_corr,
            "delta": ncc_corr - ncc_raw,
        },
        "per_band_y_std_um": {
            "raw":  bs_raw,
            "corrected": bs_corr,
        },
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2))
    log(f"wrote {OUT_DIR/'metrics.json'}")

    # tabular
    rows = []
    for s in bs_raw:
        rows.append(dict(metric="band_y_std", state="raw", **s))
    for s in bs_corr:
        rows.append(dict(metric="band_y_std", state="corrected", **s))
    rows.append(dict(metric="ncc_adjacent", state="raw",
                     band=-1, y_lo=-1, y_hi=-1,
                     std=ncc_raw, range=np.nan))
    rows.append(dict(metric="ncc_adjacent", state="corrected",
                     band=-1, y_lo=-1, y_hi=-1,
                     std=ncc_corr, range=np.nan))
    pd.DataFrame(rows).to_csv(OUT_DIR / "metrics.csv", index=False)
    log(f"wrote {OUT_DIR/'metrics.csv'}")

    # quick console summary
    print("\n=== benchmark summary ===")
    print(f"  adjacent-frame NCC:  raw={ncc_raw:.4f}  "
          f"corr={ncc_corr:.4f}  Δ={ncc_corr-ncc_raw:+.4f}")
    print(f"  per-band median-y std (µm):")
    for r, c in zip(bs_raw, bs_corr):
        print(f"    band y∈[{r['y_lo']:7.1f},{r['y_hi']:7.1f}]  "
              f"raw={r['std']:6.2f}  corr={c['std']:6.2f}  "
              f"Δ={c['std']-r['std']:+6.2f}")
    print(f"\nelapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
