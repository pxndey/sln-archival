"""Image-registration motion metrics: pre vs post DREDge on dataset1_p1.

Builds amplitude-log-weighted activity rasters R[T, Y] from spike (t, y) and
applies the DREDge displacement to get post-registration rasters. Then
reports three standard registration metrics, with the **first 1-s frame as
the reference image** (per session_shift_vs_first.py terminology, "session"
== 1-s time bin):

  1. Mean per-frame Pearson correlation to the reference frame.
  2. Mean per-frame RMSE to the mean (post-reg) frame.
  3. Shannon entropy of the mean (post-reg) frame as a sharpness proxy.

Three registrations are evaluated: pre (no correction), DREDge rigid,
DREDge non-rigid. To reproduce the "CoM has vacuously high correlation
even before alignment" sanity check, run with --source com (uses the
per-spike `centroid` y as a CoM-style stand-in).

Outputs:
  motion_estimation/metrics/motion_metrics.csv
  motion_estimation/metrics/mean_images_<source>.png
  motion_estimation/metrics/per_frame_corr_<source>.png
"""
from __future__ import annotations

import argparse, os, time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import sys                                                            # noqa: E402
ROOT      = Path(__file__).resolve().parent.parent
COMP_DIR  = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import config as cfg                                                  # noqa: E402

H5        = cfg.H5_PATH                                               # via H5_PATH env
MOT_DIR   = COMP_DIR
OUT_DIR   = COMP_DIR / "results" / cfg.H5_PATH.stem
OUT_DIR.mkdir(parents=True, exist_ok=True)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Spike loading
# ---------------------------------------------------------------------------
def load_spikes(source: str, return_xyz_sid: bool = False):
    """Return (t_s, y_um, w) — and optionally (xyz, session_id) for
    applying per-bin 4x4 ICP transforms.
    """
    with h5py.File(H5, "r", rdcc_nbytes=256 * 1024 * 1024) as f:
        fs = float(f.attrs["fs"])
        sample_index = f["sample_index"][:].astype(np.int64)
        amplitude    = f["amplitude"][:].astype(np.float32)
        if source == "tpca":
            y = f["xyz_global_tpca"][:, 1].astype(np.float32)
        elif source == "com":
            y = f["centroid"][:, 1].astype(np.float32)
        else:
            raise ValueError(source)
        xyz = f["xyz_global_tpca"][:].astype(np.float64) if return_xyz_sid else None
        sid = f["session_id"][:].astype(np.int64)        if return_xyz_sid else None
    t_s = sample_index.astype(np.float64) / fs
    w = np.log1p(np.abs(amplitude)).astype(np.float32)  # DREDge-style weight
    log(f"loaded {len(t_s):,} spikes  source={source}  "
        f"y range {y.min():.1f}..{y.max():.1f} µm  t range 0..{t_s.max():.1f} s")
    if return_xyz_sid:
        return t_s, y, w, xyz, sid
    return t_s, y, w


# ---------------------------------------------------------------------------
# Raster build & registration
# ---------------------------------------------------------------------------
def build_raster(t_s, y_um, w, t_edges, y_edges):
    R, _, _ = np.histogram2d(t_s, y_um, bins=(t_edges, y_edges), weights=w)
    return R.astype(np.float32)  # shape (T, Y)


def apply_rigid(t_s, y_um, t_bins, disp):
    """disp: (T,) or (T, 1) — single rigid trace.  Returns shifted y."""
    if disp.ndim == 2:
        disp = disp[:, 0]
    # nearest-bin lookup; disp is piecewise-constant per 1-s bin, fine.
    idx = np.clip(np.searchsorted(t_bins, t_s, side="right") - 1,
                  0, len(t_bins) - 1)
    return y_um - disp[idx].astype(np.float32)


def apply_nonrigid(t_s, y_um, t_bins, y_windows, disp):
    """disp: (T, S) over (t_bins, y_windows). Bilinear in (t, y)."""
    # RegularGridInterpolator wants strictly ascending grids — both are.
    # Extrapolate by clamping (bounds_error=False, fill at edges).
    interp = RegularGridInterpolator(
        (t_bins, y_windows), disp,
        bounds_error=False, fill_value=None, method="linear",
    )
    pts = np.column_stack([t_s, y_um])
    # Clamp to grid bounds so RGI's fill_value=None does linear extrap
    # only inside; we explicitly clamp out-of-range spikes to nearest edge.
    pts[:, 0] = np.clip(pts[:, 0], t_bins[0], t_bins[-1])
    pts[:, 1] = np.clip(pts[:, 1], y_windows[0], y_windows[-1])
    d = interp(pts).astype(np.float32)
    return y_um - d


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def per_frame_corr(R, ref_idx=0, ref=None):
    """Pearson r of each row of R against the reference.

    If `ref` is given (1D, length Y) it is used directly; otherwise the
    reference is row R[ref_idx] (single-frame ref, original behaviour).
    """
    if ref is None:
        ref = R[ref_idx]
    Rc  = R - R.mean(axis=1, keepdims=True)
    rc  = ref - ref.mean()
    num = (Rc * rc).sum(axis=1)
    den = np.sqrt((Rc * Rc).sum(axis=1) * (rc * rc).sum() + 1e-12)
    return num / den


def build_ref(R, ref_idx, window):
    """Mean of frames [ref_idx : ref_idx + window], clipped to T."""
    end = min(ref_idx + max(int(window), 1), R.shape[0])
    return R[ref_idx:end].mean(axis=0)


def per_frame_rmse_to_mean(R):
    mean_img = R.mean(axis=0, keepdims=True)
    return np.sqrt(((R - mean_img) ** 2).mean(axis=1))


def image_entropy(img, n_bins=256):
    """Shannon entropy of pixel-intensity histogram (ignoring zeros)."""
    img = img.astype(np.float64)
    if img.max() <= img.min():
        return 0.0
    # Normalize to [0, 1], then bin.
    img_n = (img - img.min()) / (img.max() - img.min() + 1e-12)
    h, _ = np.histogram(img_n.ravel(), bins=n_bins, range=(0.0, 1.0))
    p = h.astype(np.float64) / h.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["tpca", "com"], default="tpca",
                   help="spike y source: tPCA monopolar or channel centroid (CoM-style)")
    p.add_argument("--bin-s",  type=float, default=1.0)
    p.add_argument("--bin-um", type=float, default=1.0)
    p.add_argument("--ref-frame", type=int, default=0,
                   help="reference frame index (default 0 = first 1-s bin)")
    p.add_argument("--icp-spec", action="append", default=[],
                   help="extra ICP-corrected raster to score, format "
                        "'<name>:<subdir>:<family>' under transforms_icp/, "
                        "e.g. 'icp_rigid_anchor0:anchor0_seeded:rigid'. "
                        "May be repeated.")
    p.add_argument("--ref-windows", type=str, default=None,
                   help="comma-separated list of reference window sizes "
                        "(N frames) to sweep, e.g. '1,5,30,120'. "
                        "If set, builds ref = mean of frames "
                        "[ref_frame:ref_frame+N] for each N and emits "
                        "per-N corr plots + a summary 'mean r vs N' plot. "
                        "Use 'all' as a token for the full raster.")
    return p.parse_args()


def metrics_for(name, R, ref_idx, ref=None):
    corr = per_frame_corr(R, ref_idx=ref_idx, ref=ref)
    # Drop ref frame (correlation = 1.0 with itself) before averaging.
    corr_others = np.concatenate([corr[:ref_idx], corr[ref_idx + 1:]])
    rmse = per_frame_rmse_to_mean(R)
    ent  = image_entropy(R.mean(axis=0))
    return {
        "registration": name,
        "corr_to_ref_mean":  float(np.mean(corr_others)),
        "corr_to_ref_median": float(np.median(corr_others)),
        "corr_to_ref_std":   float(np.std(corr_others)),
        "rmse_to_mean_mean": float(np.mean(rmse)),
        "rmse_to_mean_median": float(np.median(rmse)),
        "mean_image_entropy": ent,
        "n_frames": int(R.shape[0]),
        "n_y_bins": int(R.shape[1]),
    }, corr


def plot_mean_images(rasters, labels, out_path, title_suffix):
    n = len(rasters)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 5), sharey=True)
    if n == 1:
        axes = [axes]
    vmax = max(r.mean(axis=0).max() for r in rasters)
    for ax, R, lbl in zip(axes, rasters, labels):
        m = R.mean(axis=0)  # (Y,)  — but we want a 2D image; show R itself
        # Show R[T,Y] transposed: y on vertical, time on horizontal.
        im = ax.imshow(R.T, aspect="auto", origin="lower", cmap="magma",
                       vmin=0, vmax=np.percentile(R, 99.5))
        ax.set_title(f"{lbl}\nentropy={image_entropy(R.mean(axis=0)):.3f}")
        ax.set_xlabel("frame (s)")
    axes[0].set_ylabel("depth bin (µm)")
    fig.suptitle(f"activity rasters R[T,Y] — {title_suffix}", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    log(f"  wrote {out_path}")


def plot_per_frame_corr(corrs, labels, out_path, title_suffix, ref_idx):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for c, lbl in zip(corrs, labels):
        ax.plot(c, lw=0.6, alpha=0.85, label=f"{lbl}  (mean={np.mean(c):.3f})")
    ax.axvline(ref_idx, color="grey", ls="--", lw=0.7,
               label=f"ref frame ({ref_idx})")
    ax.set_xlabel("frame index (1-s bin)")
    ax.set_ylabel("Pearson r to reference frame")
    ax.set_title(f"per-frame correlation to ref — {title_suffix}")
    ax.grid(alpha=0.3); ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    log(f"  wrote {out_path}")


def main():
    args = parse_args()
    need_xyz = bool(args.icp_spec)
    if need_xyz:
        t_s, y_um, w, xyz_full, sid_full = load_spikes(args.source, return_xyz_sid=True)
    else:
        t_s, y_um, w = load_spikes(args.source)

    # bin edges
    t_max = t_s.max()
    t_edges = np.arange(0.0, t_max + args.bin_s, args.bin_s)
    y_lo, y_hi = float(np.floor(y_um.min())), float(np.ceil(y_um.max()))
    y_edges = np.arange(y_lo, y_hi + args.bin_um, args.bin_um)
    log(f"raster: T={len(t_edges)-1} bins ({args.bin_s}s)  "
        f"Y={len(y_edges)-1} bins ({args.bin_um}µm)  y∈[{y_lo},{y_hi}]")

    # --- pre-registration raster ---
    R_pre = build_raster(t_s, y_um, w, t_edges, y_edges)

    # --- load DREDge motion ---
    rigid    = np.load(MOT_DIR / "rigid"    / "motion.npz")
    nonrigid = np.load(MOT_DIR / "nonrigid" / "motion.npz")
    t_r,  d_r,  _y_r  = rigid["temporal_bins_s"],    rigid["displacement"],    rigid["spatial_bins_um"]
    t_nr, d_nr, y_nr  = nonrigid["temporal_bins_s"], nonrigid["displacement"], nonrigid["spatial_bins_um"]
    log(f"rigid disp:    T={len(t_r)}  windows={d_r.shape[1]}  range={d_r.min():.2f}..{d_r.max():.2f} µm")
    log(f"nonrigid disp: T={len(t_nr)} windows={d_nr.shape[1]} range={d_nr.min():.2f}..{d_nr.max():.2f} µm")

    # --- post-registration rasters ---
    y_rigid    = apply_rigid(t_s, y_um, t_r, d_r)
    R_rigid    = build_raster(t_s, y_rigid, w, t_edges, y_edges)

    y_nonrigid = apply_nonrigid(t_s, y_um, t_nr, y_nr, d_nr)
    R_nonrigid = build_raster(t_s, y_nonrigid, w, t_edges, y_edges)

    # --- ICP rasters (optional) ---
    icp_rasters = []  # list of (name, R)
    if args.icp_spec:
        from icp_apply import load_matrices, apply_per_bin
        n_bins_icp = int(sid_full.max()) + 1
        for spec in args.icp_spec:
            try:
                name, subdir, family = spec.split(":")
            except ValueError:
                raise SystemExit(f"--icp-spec must be 'name:subdir:family', got {spec!r}")
            jpath = MOT_DIR / "transforms_icp" / subdir / "pairwise_transform_matrices.json"
            if not jpath.exists():
                log(f"  SKIP {name}: missing {jpath}"); continue
            anchor, Hs = load_matrices(jpath, family)
            xyz_c = apply_per_bin(xyz_full, sid_full, anchor, Hs, n_bins_icp)
            R_icp = build_raster(t_s, xyz_c[:, 1].astype(np.float32),
                                  w, t_edges, y_edges)
            icp_rasters.append((name, R_icp))
            log(f"  built ICP raster: {name} (anchor={anchor}, {len(Hs)} bins)")

    # --- metrics ---
    rows, corrs, labels, rasters = [], [], [], []
    method_pairs = [("pre",       R_pre),
                    ("rigid",     R_rigid),
                    ("nonrigid",  R_nonrigid)] + icp_rasters
    for name, R in method_pairs:
        m, c = metrics_for(name, R, ref_idx=args.ref_frame)
        m["source"] = args.source
        rows.append(m); corrs.append(c); labels.append(name); rasters.append(R)
        log(f"  {name:18s} corr={m['corr_to_ref_mean']:.4f} "
            f"rmse={m['rmse_to_mean_mean']:.4f} "
            f"entropy={m['mean_image_entropy']:.4f}")

    df = pd.DataFrame(rows)
    csv_out = OUT_DIR / "motion_metrics.csv"
    write_header = not csv_out.exists()
    df.to_csv(csv_out, mode="a", header=write_header, index=False)
    log(f"appended {len(rows)} rows to {csv_out}")

    suffix = f"source={args.source}  ref_frame={args.ref_frame}"
    plot_mean_images(rasters, labels,
                     OUT_DIR / f"mean_images_{args.source}.png", suffix)
    plot_per_frame_corr(corrs, labels,
                        OUT_DIR / f"per_frame_corr_{args.source}.png",
                        suffix, args.ref_frame)

    # --- optional: sweep reference window sizes ---
    if args.ref_windows:
        T = R_pre.shape[0]
        Ns = []
        for tok in args.ref_windows.split(","):
            tok = tok.strip()
            if not tok:
                continue
            Ns.append(T if tok.lower() == "all" else int(tok))
        log(f"sweeping ref-window sizes N = {Ns} (T={T})")

        # mean_r[name][k] = mean Pearson r (excluding ref frames) for
        # registration `name` at window size Ns[k]
        sweep_methods = method_pairs   # same list scored above
        mean_r = {n: [] for n, _ in sweep_methods}
        for N in Ns:
            corrs_N = []
            for name, R in sweep_methods:
                ref = build_ref(R, args.ref_frame, N)
                c = per_frame_corr(R, ref=ref)
                # Exclude frames that went into the ref (they're trivially
                # high) — drop [ref_frame : ref_frame+N].
                end = min(args.ref_frame + N, R.shape[0])
                mask = np.ones(R.shape[0], dtype=bool)
                mask[args.ref_frame:end] = False
                mean_r[name].append(float(c[mask].mean()))
                corrs_N.append(c)
                log(f"  N={N:5d}  {name:18s}  mean r (excl. ref window)"
                    f" = {mean_r[name][-1]:.4f}")
            # per-N curve plot
            plot_per_frame_corr(
                corrs_N, list(mean_r.keys()),
                OUT_DIR / f"per_frame_corr_{args.source}_refN{N}.png",
                f"{suffix}  ref=mean(frames {args.ref_frame}:{args.ref_frame + N})",
                args.ref_frame,
            )

        # summary plot: mean r vs N for each registration
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for name, vals in mean_r.items():
            ax.plot(Ns, vals, "o-", lw=1.2, label=name)
        ax.set_xscale("log")
        ax.set_xlabel("reference window size N (frames averaged)")
        ax.set_ylabel("mean Pearson r (frames outside ref window)")
        ax.set_title(f"ref-window sweep — {suffix}")
        ax.grid(alpha=0.3, which="both"); ax.legend()
        fig.tight_layout()
        sweep_path = OUT_DIR / f"per_frame_corr_{args.source}_sweep.png"
        fig.savefig(sweep_path, dpi=160); plt.close(fig)
        log(f"  wrote {sweep_path}")


if __name__ == "__main__":
    main()
