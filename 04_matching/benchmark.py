"""Per-recording raster-stability benchmark for AL032.

Ports `adjacent_ncc`, `per_band_y_std`, `per_frame_corr_to_ref`, and
`make_raster` from
/scratch/ap7151/tjv235-paths/zigzag/motion_estimation/{benchmark.py,benchmark_icp.py}
and scores the same raster-stability metrics on raw vs ICP-corrected
spike depths.

For each --h5 we build candidate corrected y-arrays:
    raw                     (no correction)
    within_rigid            within-session per-bin rigid 4×4
    within_affine           within-session per-bin affine 4×4
    within_affine+cross     within-session affine, then bin-0-to-ref-bin-0
                            cross-session affine (only when --cross-json given)

For each method we report:
    ncc_adjacent_frames     mean Pearson r between adjacent raster columns
    pearson_to_ref_mean     mean per-frame Pearson r vs frame-0 raster column
    pearson_to_ref_median   median of the same
    band_std_median         median per-band y-std (across n_bands depth bands)
    band_std_mean           mean of the same

Output:
    <out-dir>/benchmark_metrics.csv     long-form, one row per (method, metric)
    <out-dir>/benchmark_metrics.json    structured summary
    <out-dir>/benchmark_methods_compare.png   3-panel horizontal bar chart
    <out-dir>/benchmark_pearson_curves.png    one line per method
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
T_BIN_S = 1.0
Y_BIN_UM = 1.0


def _log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def make_raster(t, y, t_max, y_min, y_max,
                t_bin=T_BIN_S, y_bin=Y_BIN_UM, weights=None):
    """(Y, T) raster — same convention as tjv235's benchmark.py:91-97."""
    nT = int(np.ceil(t_max / t_bin))
    edges_t = np.linspace(0, nT * t_bin, nT + 1)
    edges_y = np.arange(y_min, y_max + y_bin, y_bin)
    R, _, _ = np.histogram2d(y, t, bins=[edges_y, edges_t], weights=weights)
    return R, edges_y, edges_t


def adjacent_ncc(R):
    """Mean Pearson NCC between adjacent time columns of R."""
    Rz = R - R.mean(axis=0, keepdims=True)
    n = np.linalg.norm(Rz, axis=0) + 1e-12
    Rn = Rz / n
    nc = (Rn[:, :-1] * Rn[:, 1:]).sum(axis=0)
    return float(nc.mean()), nc


def per_frame_corr_to_ref(R, ref_idx=0):
    """Pearson r of every column of R vs column ref_idx. Returns (T,)."""
    ref = R[:, ref_idx]
    Rz = R - R.mean(axis=0, keepdims=True)
    rz = ref - ref.mean()
    num = (Rz * rz[:, None]).sum(axis=0)
    den = np.sqrt((Rz * Rz).sum(axis=0) * (rz * rz).sum() + 1e-12)
    return num / den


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


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--h5", required=True, type=Path)
    p.add_argument("--within-json", required=True, type=Path,
                   help="pairwise_transform_matrices.json from transforms_icp.py")
    p.add_argument("--cross-json", default=None, type=Path,
                   help="cross_recording_3d/<other>/pairwise_transform_matrices.json")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--chunk-size-s", type=float, default=1.0)
    p.add_argument("--n-bands", type=int, default=4)
    p.add_argument("--alpha-pct", type=float, default=70.0)
    return p.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    idx = compute_session_index(args.h5, chunk_size_s=args.chunk_size_s)
    n_bins = idx["n_sessions"]
    sid = idx["session_id"]
    fs = idx["fs"]

    with h5py.File(args.h5, "r", rdcc_nbytes=256 * 1024 * 1024) as f:
        sample = f["sample_index"][:].astype(np.int64)
        xyz = f["xyz_global_tpca"][:].astype(np.float64)
        amp = np.abs(f["alpha_tpca"][:]).astype(np.float64)
    t_s = sample.astype(np.float64) / fs
    w = np.log1p(amp).astype(np.float32)
    _log(f"loaded H5 in {time.time()-t0:.1f}s  N={len(sid):,}  "
         f"n_bins={n_bins}")

    # candidate corrected y-arrays
    methods = {"raw": xyz[:, 1].copy()}

    a_w, H_rigid = load_matrices(args.within_json, "rigid")
    xyz_within_rigid = apply_per_bin(xyz, sid, a_w, H_rigid, n_bins)
    methods["within_rigid"] = xyz_within_rigid[:, 1]

    a_w_a, H_aff = load_matrices(args.within_json, "affine")
    xyz_within_aff = apply_per_bin(xyz, sid, a_w_a, H_aff, n_bins)
    methods["within_affine"] = xyz_within_aff[:, 1]

    if args.cross_json and args.cross_json.exists():
        rec = json.loads(args.cross_json.read_text())
        H_cross = np.asarray(rec["families"]["affine"], dtype=np.float64)
        xyz_full = transform_points(xyz_within_aff, H_cross)
        bad = ~np.all(np.isfinite(xyz_full), axis=1) | \
              (np.max(np.abs(xyz_full[:, :2]), axis=1) > 5_000.0)
        if bad.any():
            xyz_full[bad] = np.nan
        methods["within_affine+cross_affine"] = xyz_full[:, 1]
        _log(f"loaded cross-session affine (n_matched="
             f"{rec.get('n_matched')})")
    else:
        _log("no cross-json given; skipping within+cross method")

    # raster geometry — use raw y range as the reference grid
    t_max = float(t_s.max())
    y_lo = float(np.nanmin([np.nanmin(arr) for arr in methods.values()])) - 5
    y_hi = float(np.nanmax([np.nanmax(arr) for arr in methods.values()])) + 5
    _log(f"raster: t_max={t_max:.1f}s  y∈[{y_lo:.1f},{y_hi:.1f}] µm")

    rows = []
    summary = {}
    corr_curves = {}
    _log("\n=== per-method metrics ===")
    _log(f"  {'method':<32} {'NCC_adj':>9} {'pearson_to_ref':>15} "
         f"{'band_std_med':>14}")
    for name, y in methods.items():
        finite = np.isfinite(y)
        y_c = y[finite]
        t_c = t_s[finite]
        a_c = amp[finite]
        w_c = w[finite]
        R, _, _ = make_raster(t_c, y_c, t_max, y_lo, y_hi, weights=w_c)
        ncc, _ = adjacent_ncc(R)
        c = per_frame_corr_to_ref(R, ref_idx=0)
        c_others = c[1:]
        pearson_mean = float(np.nanmean(c_others))
        pearson_med = float(np.nanmedian(c_others))
        bands = per_band_y_std(t_c, y_c, a_c, n_bands=args.n_bands,
                               alpha_pct=args.alpha_pct)
        band_stds = [b["std"] for b in bands]
        summary[name] = dict(
            ncc_adjacent_frames=ncc,
            pearson_to_ref_mean=pearson_mean,
            pearson_to_ref_median=pearson_med,
            per_band_y_std_um=bands,
            band_std_median=float(np.median(band_stds)),
            band_std_mean=float(np.mean(band_stds)),
        )
        corr_curves[name] = c
        _log(f"  {name:<32} {ncc:9.4f} {pearson_mean:15.4f} "
             f"{np.median(band_stds):14.3f}")
        rows.append(dict(method=name, metric="ncc_adjacent",
                         band="all", y_lo=np.nan, y_hi=np.nan,
                         std=ncc, range=np.nan))
        rows.append(dict(method=name, metric="pearson_to_ref_mean",
                         band="all", y_lo=np.nan, y_hi=np.nan,
                         std=pearson_mean, range=np.nan))
        for b in bands:
            rows.append(dict(method=name, metric="band_y_std", **b))

    df = pd.DataFrame(rows)
    csv_out = args.out_dir / "benchmark_metrics.csv"
    df.to_csv(csv_out, index=False)
    _log(f"\nwrote {csv_out}")

    summary["_args"] = dict(h5=str(args.h5), n_bands=args.n_bands,
                            alpha_pct=args.alpha_pct,
                            within_json=str(args.within_json),
                            cross_json=str(args.cross_json)
                            if args.cross_json else None)
    json_out = args.out_dir / "benchmark_metrics.json"
    json_out.write_text(json.dumps(summary, indent=2, default=float))
    _log(f"wrote {json_out}")

    method_names = [n for n in methods.keys()]
    nccs = [summary[n]["ncc_adjacent_frames"] for n in method_names]
    pears = [summary[n]["pearson_to_ref_mean"] for n in method_names]
    bands = [summary[n]["band_std_median"] for n in method_names]
    palette = ["0.5", "C1", "C0", "C2", "C3"][:len(method_names)]

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    axes[0].barh(method_names, nccs, color=palette)
    axes[0].set_xlabel("adjacent-frame NCC (↑ better)")
    axes[0].axvline(nccs[0], color="k", lw=0.6, ls="--",
                    label=f"raw = {nccs[0]:.4f}")
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=8)
    axes[0].set_title("NCC of adjacent raster columns")

    axes[1].barh(method_names, pears, color=palette)
    axes[1].set_xlabel("mean Pearson r to ref frame 0 (↑ better)")
    axes[1].axvline(pears[0], color="k", lw=0.6, ls="--",
                    label=f"raw = {pears[0]:.4f}")
    axes[1].invert_yaxis()
    axes[1].legend(fontsize=8)
    axes[1].set_title("per-frame Pearson r to first-frame ref")

    axes[2].barh(method_names, bands, color=palette)
    axes[2].set_xlabel("median per-band y-std (µm; ↓ better)")
    axes[2].axvline(bands[0], color="k", lw=0.6, ls="--",
                    label=f"raw = {bands[0]:.2f} µm")
    axes[2].invert_yaxis()
    axes[2].legend(fontsize=8)
    axes[2].set_title(f"per-band y-std ({args.n_bands} bands, "
                      f"top {100-args.alpha_pct:.0f}% α)")

    fig.suptitle(f"benchmark — {args.h5.stem}", y=1.02)
    fig.tight_layout()
    png = args.out_dir / "benchmark_methods_compare.png"
    fig.savefig(png, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    _log(f"wrote {png}")

    fig, ax = plt.subplots(figsize=(13, 4.5))
    for k, (name, c) in enumerate(corr_curves.items()):
        m = float(np.nanmean(c[1:]))
        ax.plot(c, lw=0.7, color=palette[k], alpha=0.5,
                label=f"{name}  (mean={m:.4f})")
        ax.axhline(m, color=palette[k], lw=1.4, ls="--", alpha=1.0)
    ax.axvline(0, color="grey", ls="--", lw=0.6, label="ref frame (0)")
    ax.set_xlabel("frame index (1 s bins)")
    ax.set_ylabel("Pearson r to ref frame")
    ax.set_title(f"{args.h5.stem} — per-frame Pearson r to first-frame ref  "
                 f"(dashed = time-average per method)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    all_vals = np.concatenate([c[1:] for c in corr_curves.values()])
    ylo = float(np.nanmin(all_vals)) - 0.02
    yhi = float(np.nanmax(all_vals)) + 0.02
    ax.set_ylim(ylo, yhi)
    fig.tight_layout()
    pcurve = args.out_dir / "benchmark_pearson_curves.png"
    fig.savefig(pcurve, dpi=DPI)
    plt.close(fig)
    _log(f"wrote {pcurve}")
    _log(f"DONE  elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
