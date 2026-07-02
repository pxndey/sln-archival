"""Anchor-tracks raster for end-to-end model predictions.

Mirrors plot_anchor_tracks_icp.py but runs each model's checkpoint over
all spikes to get the model's corrected y, then plots stacked panels:

  raw  →  ICP supervision target (per-bin 4x4)  →  e2e_<head>  →  e2e_<head_plus_last>

One figure per anchor (currently anchor=0 only). Anchor-tracking
(8 colored session-0 depth peaks tracked by 2D-ICP Δy) is identical
to the plot_anchor_tracks_icp pattern so the colored bands are
directly comparable across the figures.

Output: e2e_anchor_tracks_anchor0.png
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from scipy.signal import find_peaks
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 05_thiago-e2e layout: ROOT = the encoder_pretrain dir (parent of comparison/);
# this file's parent dir holds icp_apply.py and benchmark.py.
ROOT      = Path(__file__).resolve().parent.parent
COMP_DIR  = Path(__file__).resolve().parent
H5        = None  # use cfg.H5_PATH (env-overridable via H5_PATH); kept for
                  # docs only — actual path resolved below via cfg.
# NOTE: per-dataset retargeting points. ICP_CSV is produced by
# 04_matching/icp_within_recording.py; TXD points at 04_matching's
# transforms_icp/<stem>/ output dir (one pairwise_transform_matrices.json per
# anchor). For other dataset*_p* recordings, edit these two paths.
ICP_CSV = Path("/scratch/ap7151/neurips-week/04_matching/results/within/"
               "dataset1_p1/icp_anchor_metrics.csv")
TXD     = Path("/scratch/ap7151/neurips-week/04_matching/results/transforms_icp")

sys.path.insert(0, str(ROOT))
import config as cfg                                        # noqa: E402
from dataset import ChunkedH5Dataset, collate_fn           # noqa: E402
from models import build_model                              # noqa: E402
from train import (_centroid_tensors, preprocess_waveform,
                   normalize_centroid_xy)                   # noqa: E402

sys.path.insert(0, str(COMP_DIR))
from icp_apply import load_matrices, apply_per_bin          # noqa: E402

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

N_ANCHORS  = 8
ALPHA_PCT  = 70
WINDOW_UM  = 25.0
Y_BIN_UM   = 5.0
PEAK_DIST_BINS = int(40.0 / Y_BIN_UM)
SAMPLE_N   = 250_000


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# ---------------------------------------------------------------------------
# Model inference: corrected global y for every spike
# ---------------------------------------------------------------------------
def all_spikes_index_npy(out_path: Path, total_n: int) -> Path:
    """Write [0..N) as a .npy so ChunkedH5Dataset can iterate everything."""
    if out_path.exists():
        return out_path
    np.save(out_path, np.arange(total_n, dtype=np.int64))
    return out_path


@torch.no_grad()
def model_corrected_y(run_dir: Path, total_n: int, batch_size: int,
                      num_workers: int, device, scratch_idx: Path,
                      return_full: bool = False):
    """Run a trained e2e model over all spikes and return corrected GLOBAL y
    (or full corrected GLOBAL xyz if return_full=True).

    If a prediction cache exists at run_dir/predictions__<stem>.npy it is
    loaded directly (no inference, no GPU). Cache is created by
    cache_predictions.py.
    """
    cfg_run = json.loads((run_dir / "config.json").read_text())
    input_field = cfg_run.get("input_field", "waveforms")
    anchor_bin  = int(cfg_run.get("anchor_bin", 0))
    predict_residual = bool(cfg_run.get("predict_residual", False))

    cache = run_dir / f"predictions__{cfg.H5_PATH.stem}.npy"
    if cache.exists():
        xyz_cached = np.load(cache)
        log(f"  model {run_dir.name}: loaded cache {cache.name} "
            f"shape={xyz_cached.shape}  anchor={anchor_bin}  "
            f"residual={predict_residual}")
        ckpt_ep = "?"
        try:
            ckpt = torch.load(run_dir / "best_model.pt", map_location="cpu",
                              weights_only=False)
            ckpt_ep = ckpt.get("epoch", "?")
        except Exception:
            pass
        if return_full:
            return xyz_cached.astype(np.float32), anchor_bin, ckpt_ep
        return xyz_cached[:, 1].astype(np.float32), anchor_bin, ckpt_ep

    log(f"  model {run_dir.name}: no cache — running inference. "
        f"input={input_field} anchor={anchor_bin} residual={predict_residual}")
    model = build_model("transformer_rowcol_centroidxy").to(device)
    ckpt = torch.load(run_dir / "best_model.pt", map_location=device,
                      weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    mean, std = _centroid_tensors()

    ds = ChunkedH5Dataset(index_path=scratch_idx, input_field=input_field,
                          shuffle=False, seed=0)
    loader = DataLoader(
        ds, batch_size=batch_size, num_workers=num_workers,
        pin_memory=True, collate_fn=collate_fn,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )

    # corrected_global = pred_local_anchorframe + centroid_pad
    # centroid is (cx, cy); z has no centroid offset, so global_z = local_z.
    # Always compute full xyz so we can write the cache; caller may slice y.
    out_xyz = np.empty((total_n, 3), dtype=np.float32)
    n_done = 0; t0 = time.time()
    for waves, ys, cs, _sess, spike_idx in loader:
        waves = waves.to(device, non_blocking=True)
        ys    = ys.to(device,    non_blocking=True)
        cs    = cs.to(device,    non_blocking=True)
        x     = preprocess_waveform(waves)
        c_xy  = normalize_centroid_xy(cs, mean, std)
        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
            out = model(x, c_xy)               # residual or absolute (B, 3)
            if predict_residual:
                pred = ys + out                # final = monopole + Δ
            else:
                pred = out
        gx = (pred[:, 0] + cs[:, 0]).float().cpu().numpy()
        gy = (pred[:, 1] + cs[:, 1]).float().cpu().numpy()
        gz = pred[:, 2].float().cpu().numpy()
        idx = spike_idx.numpy()
        out_xyz[idx, 0] = gx; out_xyz[idx, 1] = gy; out_xyz[idx, 2] = gz
        n_done += waves.shape[0]
    elapsed = time.time() - t0
    log(f"  inferred {n_done:,} spikes in {elapsed:.1f}s "
        f"(best_ep={ckpt.get('epoch','?')})")
    # Write cache so subsequent calls (any downstream script) skip inference.
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, out_xyz)
        log(f"  cached predictions → {cache} ({out_xyz.nbytes/1e6:.1f} MB)")
    except Exception as e:
        log(f"  WARN failed to write cache {cache}: {e}")
    if return_full:
        return out_xyz, anchor_bin, ckpt.get("epoch", "?")
    return out_xyz[:, 1].copy(), anchor_bin, ckpt.get("epoch", "?")


# ---------------------------------------------------------------------------
# Anchor tracking (same as plot_anchor_tracks_icp.py)
# ---------------------------------------------------------------------------
def select_anchors_and_tracks(starts, ends, x_all, y_all, a_all, ty_2d,
                              n_sessions, n_anchors):
    alpha_thr = np.quantile(a_all, ALPHA_PCT / 100.0)
    s0, e0 = int(starts[0]), int(ends[0])
    y0 = y_all[s0:e0]; a0 = a_all[s0:e0]
    sel0 = a0 >= np.quantile(a0, ALPHA_PCT / 100.0)
    edges   = np.arange(y_all.min() - 5.0, y_all.max() + 5.0 + Y_BIN_UM, Y_BIN_UM)
    centers = 0.5 * (edges[:-1] + edges[1:])
    h0, _ = np.histogram(y0[sel0], bins=edges, weights=a0[sel0])
    h0s = np.convolve(h0, np.ones(5) / 5, mode="same")
    peaks, props = find_peaks(h0s, distance=PEAK_DIST_BINS,
                              height=0.05 * h0s.max())
    order = np.argsort(props["peak_heights"])[::-1][:n_anchors]
    anchor_y = np.sort(centers[peaks[order]])

    tracks_idx = {a: [] for a in range(len(anchor_y))}
    for k in range(n_sessions):
        s, e = int(starts[k]), int(ends[k])
        idx_session = np.arange(s, e)
        sel = a_all[s:e] >= alpha_thr
        idx_high = idx_session[sel]; y_k = y_all[s:e][sel]
        dy = ty_2d[k] if k < len(ty_2d) else np.nan
        if not np.isfinite(dy):
            continue
        for a_i, y_a in enumerate(anchor_y):
            y_pred = y_a - dy
            mask = np.abs(y_k - y_pred) <= WINDOW_UM
            if mask.any():
                tracks_idx[a_i].extend(idx_high[mask].tolist())
    for a_i in range(len(anchor_y)):
        tracks_idx[a_i] = np.array(tracks_idx[a_i], dtype=np.int64)
    return anchor_y, tracks_idx


def plot_panels(t_sec, y_per_panel, anchor_y, tracks_idx, bg_idx,
                titles, out_path, vline_t=None):
    n = len(y_per_panel)
    cmap = plt.get_cmap("tab10")
    fig, axes = plt.subplots(n, 1, figsize=(14, 3.6 * n + 1), sharex=True)
    if n == 1:
        axes = [axes]
    y_lo = min(y.min() for y in y_per_panel) - 20
    y_hi = max(y.max() for y in y_per_panel) + 20
    for ax, ydata, ttl in zip(axes, y_per_panel, titles):
        ax.scatter(t_sec[bg_idx], ydata[bg_idx], s=0.4, c="0.25",
                   alpha=1.0, linewidths=0, rasterized=True)
        for a_i, y_a in enumerate(anchor_y):
            idx = tracks_idx[a_i]
            if len(idx) == 0:
                continue
            ax.scatter(t_sec[idx], ydata[idx], s=2.5,
                       c=[cmap(a_i % 10)], alpha=0.85, linewidths=0,
                       rasterized=True,
                       label=f"anchor {a_i}: y0≈{y_a:.0f} µm  (n={len(idx):,})")
        ax.set_ylabel("depth y (µm)")
        ax.set_title(ttl, fontsize=10)
        ax.set_ylim(y_lo, y_hi)
        if vline_t is not None:
            ax.axvline(vline_t, color="black", lw=0.6, ls="--", alpha=0.5)
    axes[-1].set_xlabel("time (s)")
    axes[0].legend(fontsize=7, loc="upper right", framealpha=0.9, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight"); plt.close(fig)
    log(f"wrote {out_path}  ({out_path.stat().st_size/1e6:.2f} MB)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor", type=int, choices=[0], default=0,
                    help="which anchor to make the figure for")
    ap.add_argument("--head-run",      default=None,
                    help="e2e run name for head-only fine-tune; default e2e_a<ANC>_head")
    ap.add_argument("--head-last-run", default=None,
                    help="e2e run name for head+last; default e2e_a<ANC>_head_plus_last")
    ap.add_argument("--icp-subdir",    default=None,
                    help="ICP transforms subdir for the supervision target panel; "
                         "default anchor<ANC>_seeded")
    ap.add_argument("--icp-family",    default=None,
                    help="ICP family for anchor 0 (default rigid)")
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args()

    if args.head_run is None:
        args.head_run = f"e2e_a{args.anchor}_head"
    if args.head_last_run is None:
        args.head_last_run = f"e2e_a{args.anchor}_head_plus_last"
    if args.icp_subdir is None:
        args.icp_subdir = f"anchor{args.anchor}_seeded"
    if args.icp_family is None:
        args.icp_family = "rigid" if args.anchor == 0 else "affine"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device={device}  anchor={args.anchor}")

    # ---- load H5 once ----
    t0 = time.time()
    df_icp = pd.read_csv(ICP_CSV).sort_values("session").reset_index(drop=True)
    ty_2d = df_icp["ty_um"].to_numpy()
    from h5_index import compute_session_index                       # noqa
    sidx = compute_session_index(cfg.H5_PATH, chunk_size_s=1.0,
                                 keep_gaps=False)
    n_bins = sidx["n_sessions"]
    fs     = sidx["fs"]
    starts = sidx["session_starts"]
    ends   = sidx["session_ends"]
    sid    = sidx["session_id"]
    with h5py.File(cfg.H5_PATH, "r", rdcc_nbytes=256 * 1024 * 1024) as f:
        sample = f["sample_index"][:]
        xyz    = f["xyz_global_tpca"][:].astype(np.float64)
        a_all  = np.abs(f["alpha_tpca"][:]).astype(np.float64)
    y_all = xyz[:, 1].astype(np.float32)
    N = len(y_all)
    t_sec_all = (sample - sample[0]) / fs
    log(f"loaded H5 in {time.time()-t0:.1f}s  N={N:,}  n_bins={n_bins}")

    # ---- anchor tracks ----
    n_sessions = min(len(df_icp), n_bins)
    anchor_y, tracks_idx = select_anchors_and_tracks(
        starts, ends, xyz[:, 0], y_all, a_all, ty_2d,
        n_sessions, N_ANCHORS)
    log(f"selected {len(anchor_y)} anchors at "
        f"{[f'{v:.0f}' for v in anchor_y]} µm")

    # ---- ICP supervision target (apply per-bin 4x4) ----
    jpath = TXD / args.icp_subdir / "pairwise_transform_matrices.json"
    icp_anchor, Hs = load_matrices(jpath, args.icp_family)
    xyz_icp = apply_per_bin(xyz, sid, icp_anchor, Hs, n_bins)
    y_icp = xyz_icp[:, 1].astype(np.float32)
    log(f"applied ICP {args.icp_family} (anchor={icp_anchor}, "
        f"{len(Hs)} bins)")

    # ---- e2e model inferences ----
    scratch_idx = cfg.SPLITS_DIR / "_all_for_e2e_plot.npy"
    all_spikes_index_npy(scratch_idx, N)
    runs_dir = ROOT / "runs"

    log(f"inference: head run = {args.head_run}")
    y_head,      _, ep_head       = model_corrected_y(
        runs_dir / args.head_run, N, args.batch_size, args.num_workers,
        device, scratch_idx)
    log(f"inference: head+last run = {args.head_last_run}")
    y_head_last, _, ep_head_last  = model_corrected_y(
        runs_dir / args.head_last_run, N, args.batch_size, args.num_workers,
        device, scratch_idx)

    # ---- compose stacked panels ----
    panels = [
        (y_all,       "RAW depth raster + tracked anchors"),
        (y_icp,       f"ICP {args.icp_family} (anchor {icp_anchor}) "
                      f"— per-bin 4×4 supervision target"),
        (y_head,      f"E2E model: {args.head_run} (head only, best ep {ep_head})"),
        (y_head_last, f"E2E model: {args.head_last_run} "
                      f"(head + last layer, best ep {ep_head_last})"),
    ]
    rng = np.random.default_rng(0)
    bg_idx = rng.choice(N, min(SAMPLE_N, N), replace=False)
    out_dir = COMP_DIR / "results" / cfg.H5_PATH.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"e2e_anchor_tracks_anchor{args.anchor}.png"
    plot_panels(
        t_sec_all,
        [p[0] for p in panels],
        anchor_y, tracks_idx, bg_idx,
        [p[1] for p in panels],
        out,
        vline_t=args.anchor if args.anchor > 0 else None,
    )

    log(f"DONE  total elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
