"""Pairwise NCC matrices for the SLN ↔ DREDGE pipeline (the "DREDGE
correlation" plots): per-method T×T heatmap of ρ_{ij} between time-bin
spatial histograms of spike localizations.

Reads pre-computed GLs from the inference cache, builds soft 2-D
histograms per 1-s time bin, computes the full T×T correlation matrix,
and writes one PNG per method.

Matches `05_proposed/code/compare_localization_methods.py:full_pairwise_corr`
+ `plot_pairwise_corr` exactly — only the I/O is rerouted to the cache so
no model forward pass is needed.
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
DEFAULT_OUT_DIR        = Path(".")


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


def full_pairwise_corr(H: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    T = H.shape[0]
    flat = H.reshape(T, -1)
    centered = flat - flat.mean(dim=1, keepdim=True)
    norm = centered.norm(dim=1, keepdim=True).clamp_min(eps)
    Hn = centered / norm
    return Hn @ Hn.T


def plot_pairwise_corr(rho_mat: np.ndarray, out_png: Path, title: str):
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(rho_mat, cmap="RdBu_r", vmin=-1, vmax=1, origin="lower",
                   interpolation="nearest", aspect="auto")
    ax.set_xlabel("Time bin j"); ax.set_ylabel("Time bin i"); ax.set_title(title)
    fig.colorbar(im, ax=ax, label="ρ_{ij}")
    fig.tight_layout(); fig.savefig(out_png, dpi=800); plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stem", default="dataset1_p1")
    p.add_argument("--methods", default="raw,mp_dredge,sln_iter")
    p.add_argument("--inference-root", type=Path, default=DEFAULT_INFERENCE_ROOT)
    p.add_argument("--dredge-cache",   type=Path, default=DEFAULT_DREDGE_CACHE)
    p.add_argument("--out-dir",        type=Path, default=DEFAULT_OUT_DIR)
    return p.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[corr] stem={args.stem}  out_dir={args.out_dir}  device={device}",
          flush=True)

    inf_dir = args.inference_root / args.stem
    gl_raw           = np.load(inf_dir / "gl_raw.npy")
    gl_sln_corrected = np.load(inf_dir / "gl_sln_corrected.npy")
    time_s           = np.load(inf_dir / "time_s.npy")
    print(f"[corr] loaded {gl_raw.shape[0]:,} spikes from {inf_dir}", flush=True)

    n_bins = int(np.ceil(time_s.max() / cfg.BIN_S))

    gls: dict[str, np.ndarray] = {}
    if "raw" in methods:
        gls["raw"] = gl_raw
    if "mp_dredge" in methods:
        pkg = dw.MotionPackage.load(args.dredge_cache / f"{args.stem}_mp.npz")
        gls["mp_dredge"] = dw.apply_motion_from_package(pkg, gl_raw, time_s)
    if "sln_iter" in methods:
        gls["sln_iter"] = gl_sln_corrected

    for name, gl in gls.items():
        print(f"\n[corr] === {name} ===", flush=True)
        H = build_full_histograms(gl, time_s, n_bins=n_bins,
                                  bin_s=cfg.BIN_S, device=device, chunk_bins=64)
        rho_mat = full_pairwise_corr(H).cpu().numpy().astype(np.float32)
        out_png = args.out_dir / f"pairwise_corr_{name}.png"
        plot_pairwise_corr(rho_mat, out_png,
                           title=f"{name} — pairwise NCC ρ_{{ij}}")
        print(f"  wrote {out_png}", flush=True)


if __name__ == "__main__":
    main()
