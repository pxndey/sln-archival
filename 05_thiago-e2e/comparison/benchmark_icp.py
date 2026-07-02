"""Side-by-side motion-estimation metrics for ICP transforms vs DREDge.

Scores the same two stability metrics used in motion_estimation/benchmark.py
(adjacent-frame NCC, per-band y-std) across multiple registrations:

  raw                            no correction
  dredge_nonrigid                DREDge nonrigid displacement field
  icp_rigid_anchor0_seeded       per-bin 3D rigid 4x4 (anchor=0)
  icp_affine_anchor0_seeded      per-bin 3D affine 4x4 (anchor=0)

For ICP rows, "bins not in the JSON" use identity. (Anchor 578 was
dropped from the pipeline 2026-05-04; only anchor 0 retained.)

Outputs:
  motion_estimation/transforms_icp/benchmark_metrics.csv
  motion_estimation/transforms_icp/benchmark_metrics.json
  motion_estimation/transforms_icp/benchmark_methods_compare.png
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

sys.path.insert(0, str(Path(__file__).parent))
from benchmark import per_band_y_std, make_raster, interp_dredge  # noqa: E402
from icp_apply import load_matrices, apply_per_bin  # noqa: E402


def per_frame_corr_to_ref(R, ref_idx=0):
    """Pearson r between each column of R (shape Y, T) and column ref_idx.
    Returns array of shape (T,)."""
    return _per_frame_corr_to_vector(R, R[:, ref_idx])


def per_frame_corr_to_mean(R):
    """Pearson r between each column of R and the mean column R.mean(axis=1).
    Returns array of shape (T,). Symmetric: no privileged reference frame —
    every frame is compared against the recording's average activity profile."""
    return _per_frame_corr_to_vector(R, R.mean(axis=1))


def _per_frame_corr_to_vector(R, ref):
    Rz = R - R.mean(axis=0, keepdims=True)
    rz = ref - ref.mean()
    num = (Rz * rz[:, None]).sum(axis=0)
    den = np.sqrt((Rz * Rz).sum(axis=0) * (rz * rz).sum() + 1e-12)
    return num / den


def all_pairs_corr_matrix(R):
    """Pearson correlation between every pair of raster columns.
    R: (Y, T). Returns (T, T) matrix C and the mean of its upper-triangular
    off-diagonal entries (i < j)."""
    Rc = R - R.mean(axis=0, keepdims=True)
    n  = np.linalg.norm(Rc, axis=0) + 1e-12
    Rn = Rc / n
    C  = Rn.T @ Rn        # (T, T) — Pearson r between columns
    T = C.shape[0]
    iu = np.triu_indices(T, k=1)
    return C, float(C[iu].mean())

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

ROOT       = Path(__file__).resolve().parent.parent
COMP_DIR   = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import config as cfg                                                  # noqa: E402
DRED_NR    = COMP_DIR / "dredge_outputs" / cfg.H5_PATH.stem / "nonrigid" / "motion.npz"
TXD        = Path("/scratch/ap7151/neurips-week/04_matching/results/transforms_icp")
OUT_DIR    = COMP_DIR / "results" / cfg.H5_PATH.stem
OUT_DIR.mkdir(parents=True, exist_ok=True)


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-window", default=None,
                    help="optional 't_lo:t_hi' (seconds, end-exclusive). "
                         "Restricts metric computation to spikes with "
                         "t in this window. Default: full recording.")
    ap.add_argument("--n-bands", type=int, default=4)
    ap.add_argument("--alpha-pct", type=float, default=70.0)
    ap.add_argument("--e2e-run", action="append", default=[],
                    help="run name under encoder_pretrain/runs/ to score "
                         "as an end-to-end model. May be repeated. "
                         "Requires GPU. The model is run on all spikes; "
                         "corrected global y = pred[:,1] + centroid_y.")
    ap.add_argument("--e2e-batch-size", type=int, default=8192)
    ap.add_argument("--e2e-num-workers", type=int, default=4)
    ap.add_argument("--icp-anchor0-subdir", default="anchor0_seeded",
                    help="subdir under TXD with anchor-0 ICP JSONs")
    ap.add_argument("--no-dredge-wrap", action="store_true",
                    help="skip the e2e_dredge_wrap row even if "
                         "comparison/results/<stem>/dredge_wrap_y.npz exists")
    args = ap.parse_args()

    t0 = time.time()
    from h5_index import compute_session_index                      # noqa
    idx = compute_session_index(cfg.H5_PATH, chunk_size_s=1.0,
                                keep_gaps=False)
    n_bins = idx["n_sessions"]
    fs     = idx["fs"]
    sid    = idx["session_id"]
    with h5py.File(cfg.H5_PATH, "r", rdcc_nbytes=256 * 1024 * 1024) as f:
        sample = f["sample_index"][:].astype(np.int64)
        xyz    = f["xyz_global_tpca"][:].astype(np.float64)
        amp    = np.abs(f["alpha_tpca"][:]).astype(np.float64)
    t_s = sample.astype(np.float64) / fs
    log(f"loaded H5 in {time.time()-t0:.1f}s  N={len(sid):,}  n_bins={n_bins}")

    # ---- candidate corrected y arrays ----
    methods = {}  # name -> y array (full N)
    methods["raw"] = xyz[:, 1].copy()

    # DREDge nonrigid
    if DRED_NR.exists():
        log("applying DREDge nonrigid")
        z = np.load(DRED_NR)
        dred = dict(displacement=z["displacement"], t=z["temporal_bins_s"],
                    y=z["spatial_bins_um"])
        dy = interp_dredge(dred, t_s, xyz[:, 1])
        methods["dredge_nonrigid"] = xyz[:, 1] - dy

    # ICP families (anchor 0 only — anchor 578 dropped)
    a0  = args.icp_anchor0_subdir
    icp_specs = [
        (f"icp_rigid_{a0}",   a0,   "rigid"),
        (f"icp_affine_{a0}",  a0,   "affine"),
    ]
    for name, subdir, family in icp_specs:
        path = TXD / subdir / "pairwise_transform_matrices.json"
        if not path.exists():
            log(f"  SKIP {name}: missing {path}"); continue
        anchor, Hs = load_matrices(path, family)
        t1 = time.time()
        xyz_c = apply_per_bin(xyz, sid, anchor, Hs, n_bins)
        methods[name] = xyz_c[:, 1]
        log(f"applied {name} in {time.time()-t1:.1f}s "
            f"(anchor={anchor}, {len(Hs)} bins)")

    # ---- end-to-end model corrected y (optional, requires GPU) ----
    e2e_anchor_for = {}   # name -> anchor_bin (for natural_ref_idx below)
    if args.e2e_run:
        import torch
        sys.path.insert(0, str(ROOT))
        sys.path.insert(0, str(COMP_DIR))
        from plot_anchor_tracks_e2e import (
            model_corrected_y, all_spikes_index_npy)  # noqa: E402
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        log(f"e2e device={device}")
        scratch_idx = cfg.SPLITS_DIR / "_all_for_e2e_plot.npy"
        all_spikes_index_npy(scratch_idx, len(sid))
        runs_dir = ROOT / "runs"
        for run_name in args.e2e_run:
            rdir = runs_dir / run_name
            if not (rdir / "best_model.pt").exists():
                log(f"  SKIP e2e {run_name}: missing best_model.pt"); continue
            t1 = time.time()
            y_e2e, anchor_bin, ep = model_corrected_y(
                rdir, len(sid), args.e2e_batch_size, args.e2e_num_workers,
                device, scratch_idx)
            methods[run_name] = y_e2e.astype(np.float32)
            e2e_anchor_for[run_name] = int(anchor_bin)
            log(f"applied e2e {run_name} in {time.time()-t1:.1f}s "
                f"(anchor={anchor_bin}, best_ep={ep})")

    # ---- e2e + DREDge wrap (exp02): pull pre-computed corrected y if present ----
    wrap_npz = COMP_DIR / "results" / cfg.H5_PATH.stem / "dredge_wrap_y.npz"
    if args.no_dredge_wrap:
        log("skipping e2e_dredge_wrap (--no-dredge-wrap)")
        wrap_npz = None
    if wrap_npz is not None and wrap_npz.exists():
        wz = np.load(wrap_npz)
        methods["e2e_dredge_wrap"] = wz["y_e2e_wrap"].astype(np.float32)
        e2e_anchor_for["e2e_dredge_wrap"] = 0
        log(f"loaded e2e_dredge_wrap from {wrap_npz.name}")

    # ---- optional time window ----
    if args.time_window:
        tlo, thi = args.time_window.split(":")
        tlo = float(tlo); thi = float(thi)
        mask = (t_s >= tlo) & (t_s < thi)
        log(f"time window [{tlo}, {thi}) s -> {mask.sum():,}/{len(mask):,} spikes")
        t_eval = t_s[mask] - tlo
        a_eval = amp[mask]
    else:
        mask = slice(None)
        t_eval = t_s
        a_eval = amp

    # raster geometry shared across methods (use raw y range)
    y_raw = methods["raw"][mask] if isinstance(mask, np.ndarray) else methods["raw"]
    y_min = float(np.floor(y_raw.min())) - 5.0
    y_max = float(np.ceil(y_raw.max()))  + 5.0
    t_max = float(t_eval.max())

    # Each method's "natural" reference frame (the anchor it was fit to).
    # Methods evaluated against the wrong ref will look unfairly bad.
    natural_ref_idx = {
        "raw": 0,
        "dredge_nonrigid": 0,
        "icp_rigid_anchor0_seeded":   0,
        "icp_affine_anchor0_seeded":  0,
        "e2e_dredge_wrap":             0,
    }
    # e2e runs inherit their anchor from the model's config.json
    for n, a in e2e_anchor_for.items():
        natural_ref_idx[n] = a

    # ---- compute metrics ----
    rows, summary, rasters, corr_mats = [], {}, {}, {}
    # corr_curves[ref_idx][method] = (T,) Pearson r curve at that ref
    corr_curves = {0: {}}
    corr_to_mean = {}  # method -> (T,) Pearson r of each frame vs the mean frame
    log("\n=== per-method metrics ===")
    log(f"  {'method':<32} {'ref':>4} {'allpairs_r':>11} {'pearson_to_ref':>15} {'band_std_med':>14}")
    for name, y_full in methods.items():
        y = y_full[mask] if isinstance(mask, np.ndarray) else y_full
        # raster (Y, T)
        R, _, _ = make_raster(t_eval, y, t_max, y_min, y_max)
        rasters[name] = R
        T_R = R.shape[1]
        # mean of T×T Pearson correlation matrix, upper-tri off-diagonal
        C, allpairs_mean = all_pairs_corr_matrix(R)
        corr_mats[name] = C
        # Pearson r curve at the single reference frame (anchor 0)
        for ridx in (0,):
            corr_curves[ridx][name] = per_frame_corr_to_ref(R, ref_idx=ridx)
        # Symmetric variant: each frame vs the recording's mean frame
        corr_to_mean[name] = per_frame_corr_to_mean(R)
        # Headline scalar = Pearson at the method's natural ref (excl. ref-self)
        nref = min(natural_ref_idx.get(name, 0), T_R - 1)
        c = corr_curves[nref][name]
        mask_off = np.ones(T_R, dtype=bool); mask_off[nref] = False
        pearson_mean = float(np.mean(c[mask_off]))
        # per-band y-std
        bands = per_band_y_std(t_eval, y, a_eval, n_bands=args.n_bands,
                               alpha_pct=args.alpha_pct)
        band_stds = [b["std"] for b in bands]
        summary[name] = dict(
            natural_ref_idx=nref,
            allpairs_corr_mean=allpairs_mean,
            pearson_to_ref_mean=pearson_mean,
            pearson_to_ref_median=float(np.median(c[mask_off])),
            per_band_y_std_um=bands,
            band_std_median=float(np.median(band_stds)),
            band_std_mean=float(np.mean(band_stds)),
        )
        log(f"  {name:<32} {nref:4d} {allpairs_mean:11.4f} "
            f"{pearson_mean:15.4f} {np.median(band_stds):14.3f}")
        rows.append(dict(method=name, metric="allpairs_corr_mean",
                         band="all", y_lo=np.nan, y_hi=np.nan,
                         std=allpairs_mean, range=np.nan))
        rows.append(dict(method=name, metric="pearson_to_ref_mean",
                         band="all", y_lo=float(nref), y_hi=np.nan,
                         std=pearson_mean, range=np.nan))
        for b in bands:
            rows.append(dict(method=name, metric="band_y_std", **b))

    df = pd.DataFrame(rows)
    csv_out = OUT_DIR / "benchmark_metrics.csv"
    df.to_csv(csv_out, index=False)
    log(f"\nwrote {csv_out}")

    summary["_args"] = dict(time_window=args.time_window,
                            n_bands=args.n_bands, alpha_pct=args.alpha_pct)
    json_out = OUT_DIR / "benchmark_metrics.json"
    json_out.write_text(json.dumps(summary, indent=2, default=float))
    log(f"wrote {json_out}")

    # ---- comparison bar plot ----
    method_names = [n for n in methods.keys()]
    allpairs   = [summary[n]["allpairs_corr_mean"]   for n in method_names]
    pearsons   = [summary[n]["pearson_to_ref_mean"]  for n in method_names]
    band_med   = [summary[n]["band_std_median"]      for n in method_names]
    refs       = [summary[n]["natural_ref_idx"]      for n in method_names]
    colors = ["0.5", "C3", "C0", "C2", "C1"][:len(method_names)]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].barh(method_names, allpairs, color=colors)
    axes[0].set_xlabel("mean Pearson r over all frame pairs (↑ better)")
    axes[0].axvline(allpairs[0], color="k", lw=0.6, ls="--",
                    label=f"raw = {allpairs[0]:.4f}")
    axes[0].invert_yaxis(); axes[0].legend(fontsize=8)
    axes[0].set_title("all-pairs raster-column correlation\n"
                      "(mean of upper-tri T×T Pearson matrix)")

    # Annotate per-method ref idx so the user sees which ref each bar uses.
    pearson_labels = [f"{n}  (ref={r})" for n, r in zip(method_names, refs)]
    axes[1].barh(pearson_labels, pearsons, color=colors)
    axes[1].set_xlabel("mean Pearson r to that method's natural-ref frame (↑ better)")
    axes[1].axvline(pearsons[0], color="k", lw=0.6, ls="--",
                    label=f"{method_names[0]} (ref={refs[0]}) = {pearsons[0]:.4f}")
    axes[1].invert_yaxis(); axes[1].legend(fontsize=8)
    axes[1].set_title("per-frame Pearson r to natural-ref frame\n"
                      "(ref = method's anchor; raw/DREDge use ref=0)")
    axes[1].set_title(f"per-band y-std ({args.n_bands} bands, "
                      f"top {100-args.alpha_pct:.0f}% α)")
    suptitle = "ICP vs DREDge — motion-stability metrics"
    if args.time_window:
        suptitle += f"  (t ∈ [{args.time_window}) s)"
    fig.suptitle(suptitle, y=1.02)
    fig.tight_layout()
    png = OUT_DIR / "benchmark_methods_compare.png"
    fig.savefig(png, dpi=800, bbox_inches="tight"); plt.close(fig)
    log(f"wrote {png}")

    # ---- T×T all-pairs Pearson heatmaps (one panel per method) ----
    n_meth = len(method_names)
    fig, axes = plt.subplots(1, n_meth, figsize=(3.6 * n_meth, 4),
                              sharex=True, sharey=True)
    if n_meth == 1:
        axes = [axes]
    # Common colour scale across panels for fair comparison.
    vmin = min(C.min() for C in corr_mats.values())
    vmax = 1.0
    T_disp = next(iter(corr_mats.values())).shape[0]
    for ax, name in zip(axes, method_names):
        C = corr_mats[name]
        im = ax.imshow(C, cmap="viridis", vmin=vmin, vmax=vmax,
                        origin="lower", aspect="equal",
                        extent=[0, T_disp, 0, T_disp])
        ax.set_title(f"{name}\nupper-tri mean = "
                     f"{summary[name]['allpairs_corr_mean']:.4f}",
                     fontsize=9)
        ax.set_xlabel("frame j"); ax.set_ylabel("frame i")
    fig.suptitle("All-pairs Pearson correlation between raster columns "
                 "(rows = frame i, cols = frame j)"
                 + (f"  t∈[{args.time_window})s" if args.time_window else ""),
                 y=1.02)
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, label="Pearson r")
    heatmap_png = OUT_DIR / "benchmark_corr_matrices.png"
    fig.savefig(heatmap_png, dpi=800, bbox_inches="tight"); plt.close(fig)
    log(f"wrote {heatmap_png}")

    # ---- per-frame Pearson r curves: two plots, one per reference frame ----
    # Plot A: ref = frame 0  → bin-0-anchored methods only
    # ref = frame 0 → all methods (anchor 0 only; anchor 578 dropped)
    e2e_a0 = [n for n, a in e2e_anchor_for.items() if a == 0]
    plot_specs = [
        ("ref0", 0,
         ["raw", "dredge_nonrigid",
          "icp_rigid_anchor0_seeded", "icp_affine_anchor0_seeded"] + e2e_a0,
         "ref = first 1-s bin (frame 0)"),
    ]
    palette = {"raw": "0.4", "dredge_nonrigid": "C3",
               "icp_rigid_anchor0_seeded": "C0",
               "icp_affine_anchor0_seeded": "C2"}
    # auto-assign colors for e2e runs
    e2e_colors = ["C4", "C5", "C6", "C7", "C8", "C9"]
    for i, n in enumerate(e2e_anchor_for):
        palette[n] = e2e_colors[i % len(e2e_colors)]
    for tag, ridx, names_in_plot, title_extra in plot_specs:
        names_present = [n for n in names_in_plot if n in methods]
        if not names_present:
            continue
        fig, ax = plt.subplots(figsize=(13, 4.5))
        for n in names_present:
            c = corr_curves[ridx][n]
            mask_off = np.ones(len(c), dtype=bool); mask_off[ridx] = False
            ax.plot(c, lw=0.7, color=palette.get(n, "k"), alpha=0.9,
                    label=f"{n}  (mean={np.mean(c[mask_off]):.4f})")
        ax.axvline(ridx, color="grey", ls="--", lw=0.6,
                   label=f"ref frame ({ridx})")
        ax.set_xlabel("frame index (1-s bin)")
        ax.set_ylabel("Pearson r to ref frame")
        ttl = f"per-frame Pearson r — {title_extra}"
        if args.time_window:
            ttl += f"  (t∈[{args.time_window}) s)"
        ax.set_title(ttl)
        ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower left")
        fig.tight_layout()
        out = OUT_DIR / f"benchmark_pearson_curves_{tag}.png"
        fig.savefig(out, dpi=800); plt.close(fig)
        log(f"wrote {out}")

    # ---- per-frame Pearson r to MEAN frame (one curve per method, all on one plot) ----
    fig, ax = plt.subplots(figsize=(13, 4.5))
    for n, c in corr_to_mean.items():
        ax.plot(c, lw=0.7, color=palette.get(n, "k"), alpha=0.9,
                label=f"{n}  (mean={np.mean(c):.4f})")
    ax.set_xlabel("frame index (1-s bin)")
    ax.set_ylabel("Pearson r to mean frame")
    ttl = ("per-frame Pearson r vs each method's MEAN frame "
           "(symmetric — no privileged ref)")
    if args.time_window:
        ttl += f"  (t∈[{args.time_window}) s)"
    ax.set_title(ttl)
    ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    mean_out = OUT_DIR / "benchmark_pearson_curves_refmean.png"
    fig.savefig(mean_out, dpi=800); plt.close(fig)
    log(f"wrote {mean_out}")

    log(f"DONE  elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
