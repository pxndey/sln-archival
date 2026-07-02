"""Per-bin spatial entropy time series — uses the inference cache.

Trimmed copy of `05_proposed/code/compare_localization_methods.py` that
reads pre-computed GLs from `<project>/inference/<H5_STEM>/` (written by
`cache_inference.py`) instead of re-running the SLN forward pass.

Inputs (per dataset stem):
    inference/<stem>/gl_raw.npy             (N,3)  raw monopolar (xyz_global_tpca)
    inference/<stem>/gl_sln_corrected.npy   (N,3)  SLN GL minus final motion
    inference/<stem>/time_s.npy             (N,)
    misc/dredge/<stem>_mp.npz               DREDGE motion fit on raw (for mp_dredge)

Output: <out-dir>/<method>/entropy_timeseries.png  for each method.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

SRC_CODE_DIR = Path("/scratch/ap7151/neurips-week/05_proposed/code")
sys.path.insert(0, str(SRC_CODE_DIR))

import config as cfg
import dredge_wrapper as dw
from soft_histogram import soft_histogram_2d

DEFAULT_INFERENCE_ROOT = Path("/scratch/ap7151/neurips-week/05_proposed/inference")
DEFAULT_DREDGE_CACHE   = Path("/scratch/ap7151/neurips-week/05_proposed/misc/dredge")
DEFAULT_OUT_ROOT       = Path(".")     # CWD; outputs land in <out-root>/<run-name>/comparison


def build_full_histograms(gl_xyz: np.ndarray, time_s: np.ndarray,
                          n_bins: int, bin_s: float, device: torch.device,
                          chunk_bins: int = 64) -> torch.Tensor:
    bin_id = np.clip(np.floor(time_s / bin_s).astype(np.int64), 0, n_bins - 1)
    n_x = int(round((cfg.X_HI - cfg.X_LO) / cfg.VOXEL_PITCH_UM))
    n_y = int(round((cfg.Y_HI - cfg.Y_LO) / cfg.VOXEL_PITCH_UM))
    H_full = torch.zeros((n_bins, n_x, n_y), dtype=torch.float32, device=device)
    for s in range(0, n_bins, chunk_bins):
        e = min(s + chunk_bins, n_bins)
        m = (bin_id >= s) & (bin_id < e)
        if not m.any():
            continue
        pts = torch.from_numpy(gl_xyz[m, :2]).to(device)
        b_local = torch.from_numpy(bin_id[m] - s).to(device)
        H = soft_histogram_2d(
            pts, b_local, n_t=e - s,
            x_lo=cfg.X_LO, x_hi=cfg.X_HI, y_lo=cfg.Y_LO, y_hi=cfg.Y_HI,
            pitch=cfg.VOXEL_PITCH_UM,
            sigma_x=cfg.KERNEL_SIGMA_UM, sigma_y=cfg.KERNEL_SIGMA_UM,
            trunc=cfg.KERNEL_TRUNC_SIGMAS,
        )
        H_full[s:e] = H
    return H_full


def per_bin_entropy(H: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    flat = H.reshape(H.shape[0], -1)
    s = flat.sum(dim=1, keepdim=True).clamp_min(eps)
    p = flat / s
    return -(p * torch.log(p + eps)).sum(dim=1)


def plot_entropy_ts(E: np.ndarray, valid: np.ndarray, out_path: Path, title: str):
    fig, ax = plt.subplots(figsize=(12, 4))
    t = np.arange(len(E))
    ax.plot(t, E, color="lightgray", lw=0.6, label="all bins")
    ax.scatter(t[valid], E[valid], s=2, c="C0", label="valid (≥50 spikes)")
    ax.set_xlabel("Time bin"); ax.set_ylabel("Spatial entropy (nats)")
    ax.set_title(title); ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(out_path, dpi=800); plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stem", default="dataset1_p1",
                   help='H5 stem, e.g. "dataset1_p1".')
    p.add_argument("--methods", default="raw,mp_dredge,sln_iter")
    p.add_argument("--inference-root", type=Path, default=DEFAULT_INFERENCE_ROOT)
    p.add_argument("--dredge-cache",   type=Path, default=DEFAULT_DREDGE_CACHE)
    p.add_argument("--out-dir",        type=Path, default=None,
                   help=f"default: {DEFAULT_OUT_ROOT}/sln_dredge_<stem>/comparison")
    return p.parse_args()


def main():
    args = parse_args()
    stem = args.stem
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    out_dir = args.out_dir or (DEFAULT_OUT_ROOT / f"sln_dredge_{stem}" / "comparison")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[entropy] stem={stem}  out_dir={out_dir}  device={device}", flush=True)

    inf_dir = args.inference_root / stem
    gl_raw           = np.load(inf_dir / "gl_raw.npy")
    gl_sln_corrected = np.load(inf_dir / "gl_sln_corrected.npy")
    time_s           = np.load(inf_dir / "time_s.npy")
    print(f"[entropy] loaded {gl_raw.shape[0]:,} spikes from {inf_dir}", flush=True)

    n_bins = int(np.ceil(time_s.max() / cfg.BIN_S))
    bin_id = np.clip(np.floor(time_s / cfg.BIN_S).astype(np.int64), 0, n_bins - 1)
    counts = np.bincount(bin_id, minlength=n_bins)
    valid_bins = counts >= cfg.MIN_BIN_SPIKES
    print(f"[entropy] n_bins={n_bins}  valid={int(valid_bins.sum())}", flush=True)

    gls: dict[str, np.ndarray] = {}
    if "raw" in methods:
        gls["raw"] = gl_raw
        print("[entropy] raw GL  = inference/gl_raw.npy", flush=True)

    if "mp_dredge" in methods:
        mp_motion = args.dredge_cache / f"{stem}_mp.npz"
        pkg = dw.MotionPackage.load(mp_motion)
        gls["mp_dredge"] = dw.apply_motion_from_package(pkg, gl_raw, time_s)
        print(f"[entropy] mp_dredge GL = gl_raw − {mp_motion.name}", flush=True)

    if "sln_iter" in methods:
        gls["sln_iter"] = gl_sln_corrected
        print("[entropy] sln_iter GL = inference/gl_sln_corrected.npy", flush=True)

    for name, gl in gls.items():
        meth_dir = out_dir / name
        meth_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[entropy] === {name} ===", flush=True)
        H = build_full_histograms(gl, time_s, n_bins=n_bins,
                                  bin_s=cfg.BIN_S, device=device, chunk_bins=64)
        E = per_bin_entropy(H).cpu().numpy().astype(np.float32)
        out = meth_dir / "entropy_timeseries.png"
        plot_entropy_ts(E, valid_bins, out, title=f"{name} — per-bin spatial entropy")
        print(f"  wrote {out}", flush=True)


if __name__ == "__main__":
    main()
