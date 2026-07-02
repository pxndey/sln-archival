"""3-method comparison harness for the SLN ↔ DREDGE pipeline.

Methods compared:
    raw:        spike GL = H5 xyz_global_tpca, no motion correction.
    mp_dredge:  raw GL minus DREDGE-1× motion estimated on those raw locs.
    sln_iter:   load `sln_best.pt`, predict GL, minus the FINAL outer-iter DREDGE
                motion (from misc/dredge/<stem>_iter<K-1>.npz, re-run if needed).

Per method, writes 4 outputs into figs/<run-name>/<method>/:
    raster.png            — depth × time scatter coloured by log(amp)
    pairwise_corr.png     — full T×T ρ_{ij} heatmap (no windowing)
    pairwise_corr.npy     — raw matrix
    entropy_timeseries.png — per-bin entropy trace

Then writes acceptance.json with ρ̄, Ē per method and the PASS/FAIL verdict.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config as cfg
import dredge_wrapper as dw
from h5_dataset import H5InMemory
from histogram_losses import pairwise_ncc, spatial_entropy
from model import (TransformerRowColCentroidXY10, chunked_forward,
                   load_pretrained, normalize_centroid_xy, preprocess_waveform)
from soft_histogram import soft_histogram_2d


# ---------------------------------------------------------------------------
# GL computation per method
# ---------------------------------------------------------------------------
@torch.no_grad()
def gl_from_sln(sln_ckpt: Path, mem: H5InMemory,
                centroid_mean, centroid_std, device, batch_size=4096) -> np.ndarray:
    model = load_pretrained(sln_ckpt, device)
    model.eval()
    waves = torch.from_numpy(mem.waveforms)
    cen   = torch.from_numpy(mem.centroid)
    cen_norm = (cen[:, :2] - centroid_mean) / centroid_std

    out = np.empty((mem.n_spikes, 3), dtype=np.float32)
    for s in range(0, mem.n_spikes, batch_size):
        e = min(s + batch_size, mem.n_spikes)
        x = preprocess_waveform(waves[s:e].to(device, non_blocking=True))
        c = cen_norm[s:e].to(device, non_blocking=True)
        cl = chunked_forward(model, x, c)
        gl = cen[s:e].to(device) + cl
        out[s:e] = gl.detach().cpu().numpy()
    return out


def gl_minus_motion(gl: np.ndarray, mem: H5InMemory,
                    pkg: dw.MotionPackage) -> np.ndarray:
    return dw.apply_motion_from_package(pkg, gl, mem.time_s)


def get_or_run_dredge(mem: H5InMemory, gl_input: np.ndarray,
                      cache_path: Path, force: bool = False) -> dw.MotionPackage:
    """Load motion from cache_path (.npz MotionPackage) if it exists, else run
    DREDGE on gl_input and save before returning. Avoids the ~5 min recompute.
    """
    if cache_path.exists() and not force:
        pkg = dw.MotionPackage.load(cache_path)
        print(f"[compare] loaded motion from cache: {cache_path}", flush=True)
        return pkg
    t0 = time.time()
    print(f"[compare] running DREDGE → {cache_path.name}", flush=True)
    dred = dw.run_dredge(
        cfg.H5_PATH, gl_input,
        win_step_um=cfg.DREDGE_WIN_STEP_UM, win_scale_um=cfg.DREDGE_WIN_SCALE_UM,
        rigid=cfg.DREDGE_RIGID, bin_s=cfg.DREDGE_BIN_S,
        x_lo=cfg.X_LO, x_hi=cfg.X_HI, x_pitch_um=cfg.VOXEL_PITCH_UM,
        x_max_shift_um=cfg.X_DRIFT_MAX_UM, method=cfg.DREDGE_METHOD,
        progress=False,
    )
    ygrid = np.linspace(cfg.Y_LO, cfg.Y_HI, 192).astype(np.float64)
    pkg = dw.motion_package_from_dredge(dred, ygrid)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    pkg.save(cache_path)
    print(f"  done in {time.time() - t0:.1f}s, saved to {cache_path}", flush=True)
    return pkg


# ---------------------------------------------------------------------------
# Per-method histograms (full T bins, all valid)
# ---------------------------------------------------------------------------
def build_full_histograms(gl_xyz: np.ndarray, time_s: np.ndarray,
                          n_bins: int, bin_s: float, device: torch.device,
                          chunk_bins: int = 64) -> torch.Tensor:
    """Soft histograms (T, X, Y) over the entire recording, in chunks."""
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
    """T×T matrix of ρ_{ij} (no windowing)."""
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


# ---------------------------------------------------------------------------
# Plots (dpi=800 per project convention)
# ---------------------------------------------------------------------------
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
    ax.scatter(t[valid], E[valid], s=2, c="C0", label="valid (≥50 spikes)")
    ax.set_xlabel("Time bin"); ax.set_ylabel("Spatial entropy (nats)")
    ax.set_title(title); ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(out_path, dpi=800); plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True,
                   help="SLN run directory under runs/ to source sln_best.pt from.")
    p.add_argument("--methods", default="raw,mp_dredge,sln_iter")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="default: figs/<run-name>/comparison/")
    p.add_argument("--input-field", default="waveforms",
                   choices=["waveforms", "waveforms_tpca"])
    p.add_argument("--ncc-window-eval", type=int, default=cfg.NCC_WINDOW)
    return p.parse_args()


def main():
    args = parse_args()
    run_dir = cfg.RUNS_DIR / args.run_name
    out_dir = args.out_dir or (cfg.FIGS_DIR / args.run_name / "comparison")
    out_dir.mkdir(parents=True, exist_ok=True)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[compare] run_dir={run_dir}  out_dir={out_dir}  device={device}", flush=True)

    # 1) Data
    mem = H5InMemory(cfg.H5_PATH, input_field=args.input_field)
    grouping = mem.group_by_bin(bin_s=cfg.BIN_S, min_spikes=cfg.MIN_BIN_SPIKES)

    # Centroid stats for normalization
    s = cfg.load_centroid_stats()
    centroid_mean = torch.tensor([s["x_mean"], s["y_mean"]], dtype=torch.float32)
    centroid_std  = torch.tensor([s["x_std"],  s["y_std"]],  dtype=torch.float32)

    # 2) Compute GL per method
    gls: dict[str, np.ndarray] = {}
    if "raw" in methods:
        gls["raw"] = mem.xyz_global_tpca.copy()
        print("[compare] raw GL  = xyz_global_tpca", flush=True)

    if "mp_dredge" in methods:
        dred = get_or_run_dredge(mem, mem.xyz_global_tpca,
                                 cache_path=cfg.DREDGE_CACHE / f"{cfg.H5_STEM}_mp.npz",
                                 force=False)
        gls["mp_dredge"] = gl_minus_motion(mem.xyz_global_tpca, mem, dred)
        print("[compare] mp_dredge GL  = xyz_global_tpca − DREDGE(monopolar)", flush=True)

    if "sln_iter" in methods:
        sln_ckpt = run_dir / "sln_best.pt"
        if not sln_ckpt.exists():
            raise FileNotFoundError(f"missing {sln_ckpt} — run train first")
        gl_sln = gl_from_sln(sln_ckpt, mem, centroid_mean, centroid_std, device)
        # Prefer the trainer's saved final motion: it's the field the network
        # was last trained against and saves a ~5-min DREDGE re-run.
        trainer_motion = run_dir / "final_motion.npz"
        if trainer_motion.exists():
            pkg_sln = dw.MotionPackage.load(trainer_motion)
            print(f"[compare] sln_iter motion: loaded {trainer_motion}", flush=True)
        else:
            pkg_sln = get_or_run_dredge(
                mem, gl_sln,
                cache_path=cfg.DREDGE_CACHE / f"{cfg.H5_STEM}_sln.npz",
            )
            print("[compare] sln_iter motion: re-ran DREDGE (no cached file)", flush=True)
        gls["sln_iter"] = gl_minus_motion(gl_sln, mem, pkg_sln)
        print("[compare] sln_iter GL = SLN(best) − motion(final)", flush=True)

    # 3) Per-method metrics + figures
    log_amp = np.log10(np.maximum(np.abs(mem.amplitude), 1e-3))
    summary = {}
    for name, gl in gls.items():
        meth_dir = out_dir / name
        meth_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[compare] === {name} ===", flush=True)

        H = build_full_histograms(gl, mem.time_s, n_bins=grouping.n_bins,
                                  bin_s=cfg.BIN_S, device=device, chunk_bins=64)
        valid = torch.from_numpy(grouping.valid_bins).to(device)
        rho_mean_window = float(pairwise_ncc(H, valid, window=args.ncc_window_eval))
        rho_mean_full   = float(pairwise_ncc(H, valid, window=None))
        ent_mean        = float(spatial_entropy(H, valid))

        # Full T×T matrix (heavy but small in elements: T²·4 bytes ~15 MB at T=1957)
        rho_mat = full_pairwise_corr(H).cpu().numpy().astype(np.float32)
        E_per_bin = per_bin_entropy(H).cpu().numpy().astype(np.float32)

        plot_raster(gl, mem.time_s, log_amp,
                    meth_dir / "raster.png", title=f"{name} — depth × time")
        plot_pairwise_corr(rho_mat,
                           meth_dir / "pairwise_corr.png",
                           meth_dir / "pairwise_corr.npy",
                           title=f"{name} — pairwise NCC ρ_{{ij}}")
        plot_entropy_ts(E_per_bin, grouping.valid_bins,
                        meth_dir / "entropy_timeseries.png",
                        title=f"{name} — per-bin spatial entropy")

        summary[name] = {
            "rho_mean_windowed": rho_mean_window,
            "rho_mean_full":     rho_mean_full,
            "entropy_mean":      ent_mean,
            "n_valid_bins":      int(grouping.valid_bins.sum()),
        }
        print(f"  ρ̄_w={rho_mean_window:.4f}  ρ̄_full={rho_mean_full:.4f}  Ē={ent_mean:.3f}",
              flush=True)

    # 4) Acceptance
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
                   "note": "fewer than 3 methods compared; cannot judge acceptance"}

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
