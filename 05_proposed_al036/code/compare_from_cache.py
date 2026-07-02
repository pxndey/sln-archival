"""Cache-only 3-method comparison (raw / mp_dredge / sln_iter).

Reads the pre-computed inference/<STEM>/ cache produced by cache_inference.py
and computes per-method histograms + pairwise NCC + entropy + rasters, with
NO GPU forward pass and NO H5 re-read. Only DREDGE on raw monopolar is
recomputed (single ~1-2 min dredge_ap call).

Outputs (matching the original compare_localization_methods.py layout):
    figs/<run-name>/comparison/<method>/raster.png
    figs/<run-name>/comparison/<method>/pairwise_corr.{png,npy}
    figs/<run-name>/comparison/<method>/entropy_timeseries.png
    figs/<run-name>/comparison/acceptance.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config as cfg
import dredge_wrapper as dw
from histogram_losses import pairwise_ncc, spatial_entropy
from soft_histogram import soft_histogram_2d
from plots.inference_cache import load as load_cache


def dredge_on_cache(cache, force: bool = False) -> dw.MotionPackage:
    """Run dredge_ap on cached gl_raw (single shank, ~1-2 min CPU)."""
    cache_path = cfg.DREDGE_CACHE / f"{cfg.STEM}_mp.npz"
    if cache_path.exists() and not force:
        print(f"[compare] loaded mp_dredge motion from {cache_path}", flush=True)
        return dw.MotionPackage.load(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    fs = float(cache.manifest["fs"])
    sample_index = (np.asarray(cache.time_s) * fs).astype(np.int64)
    pc = np.asarray(cache.peak_channel, dtype=np.int64)
    _, pc_remap = np.unique(pc, return_inverse=True)
    n_unique_pc = int(pc_remap.max()) + 1
    n_ch = max(n_unique_pc, 96)

    locs = dw._np2_2col_single_shank(n_ch=n_ch, y_origin=cfg.Y_LO)

    from spikeinterface.core import NumpyRecording
    dummy = np.zeros((1, n_ch), dtype=np.int16)
    rec = NumpyRecording([dummy], sampling_frequency=fs)
    rec.set_dummy_probe_from_locations(locs)
    rec._segments[0].num_samples = int(sample_index.max()) + 1

    n = sample_index.shape[0]
    peaks = np.zeros(n, dtype=dw.PEAK_DTYPE)
    peaks["sample_index"]  = sample_index
    peaks["channel_index"] = pc_remap.astype(np.int64)
    peaks["amplitude"]     = np.abs(np.asarray(cache.amplitude, dtype=np.float64))
    peaks["segment_index"] = 0

    peak_locs = np.zeros(n, dtype=dw.LOC_DTYPE)
    peak_locs["x"] = cache.gl_raw[:, 0]
    peak_locs["y"] = cache.gl_raw[:, 1]
    peak_locs["z"] = cache.gl_raw[:, 2]

    print(f"[compare] running DREDGE on raw monopolar ({n:,} spikes, {n_ch} ch) …",
          flush=True)
    t0 = time.time()
    motion = dw.estimate_motion_y(
        rec, peaks, peak_locs,
        win_step_um=cfg.DREDGE_WIN_STEP_UM, win_scale_um=cfg.DREDGE_WIN_SCALE_UM,
        rigid=cfg.DREDGE_RIGID, bin_s=cfg.DREDGE_BIN_S,
        method=cfg.DREDGE_METHOD, progress=False,
    )
    time_bins_s     = motion.temporal_bins_s[0]
    spatial_bins_um = motion.spatial_bins_um
    time_s = peaks["sample_index"].astype(np.float64) / fs
    delta_x = dw.estimate_x_drift_rigid(
        peak_locs, time_s, time_bins_s,
        x_lo=cfg.X_LO, x_hi=cfg.X_HI, pitch_um=cfg.VOXEL_PITCH_UM,
        max_shift_um=cfg.X_DRIFT_MAX_UM,
    )
    dred = dw.DredgeOutputs(motion=motion, delta_x_per_bin=delta_x,
                            time_bins_s=time_bins_s,
                            spatial_bins_um=spatial_bins_um)
    ygrid = np.linspace(cfg.Y_LO, cfg.Y_HI, 192).astype(np.float64)
    pkg = dw.motion_package_from_dredge(dred, ygrid)
    pkg.save(cache_path)
    print(f"[compare] dredge done in {time.time() - t0:.1f}s; saved {cache_path}",
          flush=True)
    return pkg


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
        pts = torch.from_numpy(np.ascontiguousarray(gl_xyz[m, :2])).to(device)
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


def per_bin_entropy(H: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    flat = H.reshape(H.shape[0], -1)
    s = flat.sum(dim=1, keepdim=True).clamp_min(eps)
    p = flat / s
    return -(p * torch.log(p + eps)).sum(dim=1)


def plot_raster(gl: np.ndarray, time_s: np.ndarray, log_amp: np.ndarray,
                out_path: Path, title: str):
    fig, ax = plt.subplots(figsize=(12, 6))
    sc = ax.scatter(time_s, gl[:, 1], c=log_amp, s=0.4, alpha=0.4,
                    cmap="viridis", rasterized=True)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Depth y (µm)"); ax.set_title(title)
    fig.colorbar(sc, ax=ax, label="log10(|amp|)")
    fig.tight_layout(); fig.savefig(out_path, dpi=800); plt.close(fig)


def plot_pairwise_corr(rho_mat: np.ndarray, out_png: Path, out_npy: Path,
                       title: str):
    np.save(out_npy, rho_mat)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(rho_mat, cmap="RdBu_r", vmin=-1, vmax=1, origin="lower",
                   interpolation="nearest", aspect="auto")
    ax.set_xlabel("Time bin j"); ax.set_ylabel("Time bin i"); ax.set_title(title)
    fig.colorbar(im, ax=ax, label="ρ_{ij}")
    fig.tight_layout(); fig.savefig(out_png, dpi=800); plt.close(fig)


def plot_entropy_ts(E: np.ndarray, valid: np.ndarray, out_path: Path, title: str):
    fig, ax = plt.subplots(figsize=(12, 4))
    t = np.arange(len(E))
    ax.plot(t, E, color="lightgray", lw=0.6, label="all bins")
    ax.scatter(t[valid], E[valid], s=2, c="C0", label="valid (≥{} spikes)".format(
        cfg.MIN_BIN_SPIKES))
    ax.set_xlabel("Time bin"); ax.set_ylabel("Spatial entropy (nats)")
    ax.set_title(title); ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(out_path, dpi=800); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--methods", default="raw,mp_dredge,sln_iter")
    p.add_argument("--ncc-window-eval", type=int, default=cfg.NCC_WINDOW)
    args = p.parse_args()

    out_dir = cfg.FIGS_DIR / args.run_name / "comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cache = load_cache(cfg.STEM)
    duration_s = float(cache.manifest["duration_s"])
    bin_s = float(cache.manifest["bin_s"])
    n_bins = int(np.ceil(duration_s / bin_s))
    time_s = np.asarray(cache.time_s)
    bin_id = np.asarray(cache.bin_id)
    valid_bins = np.bincount(bin_id, minlength=n_bins) >= cfg.MIN_BIN_SPIKES
    print(f"[compare] STEM={cfg.STEM}  device={device}  "
          f"n_spikes={len(time_s):,}  n_bins={n_bins}  "
          f"valid={int(valid_bins.sum())}", flush=True)

    gls: dict[str, np.ndarray] = {}
    if "raw" in methods:
        gls["raw"] = np.asarray(cache.gl_raw)
    if "mp_dredge" in methods:
        pkg = dredge_on_cache(cache)
        gls["mp_dredge"] = dw.apply_motion_from_package(
            pkg, np.asarray(cache.gl_raw), time_s)
    if "sln_iter" in methods:
        gls["sln_iter"] = np.asarray(cache.gl_sln_corrected)

    log_amp = np.log10(np.maximum(np.abs(np.asarray(cache.amplitude)), 1e-3))
    summary: dict[str, dict] = {}
    for name, gl in gls.items():
        meth_dir = out_dir / name
        meth_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[compare] === {name} ===", flush=True)

        H = build_full_histograms(gl, time_s, n_bins=n_bins,
                                  bin_s=bin_s, device=device, chunk_bins=64)
        valid_t = torch.from_numpy(valid_bins).to(device)
        rho_w = float(pairwise_ncc(H, valid_t, window=args.ncc_window_eval))
        rho_f = float(pairwise_ncc(H, valid_t, window=None))
        ent_m = float(spatial_entropy(H, valid_t))
        rho_mat = full_pairwise_corr(H).cpu().numpy().astype(np.float32)
        E_per_bin = per_bin_entropy(H).cpu().numpy().astype(np.float32)

        plot_raster(gl, time_s, log_amp,
                    meth_dir / "raster.png", title=f"{cfg.STEM} {name} — depth × time")
        plot_pairwise_corr(rho_mat,
                           meth_dir / "pairwise_corr.png",
                           meth_dir / "pairwise_corr.npy",
                           title=f"{cfg.STEM} {name} — pairwise NCC ρ")
        plot_entropy_ts(E_per_bin, valid_bins,
                        meth_dir / "entropy_timeseries.png",
                        title=f"{cfg.STEM} {name} — per-bin entropy")

        summary[name] = {
            "rho_mean_windowed": rho_w,
            "rho_mean_full":     rho_f,
            "entropy_mean":      ent_m,
            "n_valid_bins":      int(valid_bins.sum()),
        }
        print(f"  ρ̄_w={rho_w:.4f}  ρ̄_full={rho_f:.4f}  Ē={ent_m:.3f}", flush=True)

    raw, mpd, sln = summary.get("raw"), summary.get("mp_dredge"), summary.get("sln_iter")
    accepted = None
    if raw and mpd and sln:
        c1 = (raw["rho_mean_windowed"] < mpd["rho_mean_windowed"]
              < sln["rho_mean_windowed"])
        c2 = sln["entropy_mean"] >= raw["entropy_mean"] - 1e-3
        accepted = bool(c1 and c2)
        verdict = {
            "criterion_1_rho_gain": c1,
            "criterion_2_entropy_maintenance": c2,
            "passed": accepted,
            "rho_raw":      raw["rho_mean_windowed"],
            "rho_mp_dredge": mpd["rho_mean_windowed"],
            "rho_sln_iter": sln["rho_mean_windowed"],
            "ent_raw":      raw["entropy_mean"],
            "ent_sln_iter": sln["entropy_mean"],
        }
    else:
        verdict = {"passed": None,
                   "note": "fewer than 3 methods compared"}

    out_json = out_dir / "acceptance.json"
    out_json.write_text(json.dumps({"per_method": summary, "verdict": verdict},
                                   indent=2))
    print(f"\n[compare] wrote {out_json}", flush=True)
    if accepted is not None:
        print(f"[compare] PASS={accepted}  ρ_raw={verdict['rho_raw']:.4f} → "
              f"ρ_mp={verdict['rho_mp_dredge']:.4f} → "
              f"ρ_sln={verdict['rho_sln_iter']:.4f}", flush=True)


if __name__ == "__main__":
    main()
