"""Per-bin entropy timeseries from the model checkpoint's GL output.

Reads `inference/<H5_STEM>/gl_sln_corrected.npy` (no GPU / no H5), computes the
soft 2-D histogram per bin, then plots E_t with the entropy collapse floor
(cfg.ENTROPY_COLLAPSE_FLOOR) shaded in the line's color at alpha 0.2.

A second translucent line shows the raw monopolar baseline for reference.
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config as cfg
from plots.inference_cache import load as load_cache
from soft_histogram import soft_histogram_2d


def per_bin_entropy(gl_xy: np.ndarray, bin_id: np.ndarray, n_bins: int,
                    chunk_bins: int = 64, eps: float = 1e-8) -> np.ndarray:
    """Compute (T,) entropy via the same soft-hist used in training/compare."""
    n_x = int(round((cfg.X_HI - cfg.X_LO) / cfg.VOXEL_PITCH_UM))
    n_y = int(round((cfg.Y_HI - cfg.Y_LO) / cfg.VOXEL_PITCH_UM))
    E = np.zeros(n_bins, dtype=np.float32)
    bin_id = np.asarray(bin_id, dtype=np.int64)
    for s in range(0, n_bins, chunk_bins):
        e = min(s + chunk_bins, n_bins)
        m = (bin_id >= s) & (bin_id < e)
        if not m.any():
            continue
        pts  = torch.from_numpy(np.asarray(gl_xy[m], dtype=np.float32))
        bloc = torch.from_numpy(bin_id[m] - s)
        H = soft_histogram_2d(pts, bloc, n_t=e - s,
                              x_lo=cfg.X_LO, x_hi=cfg.X_HI,
                              y_lo=cfg.Y_LO, y_hi=cfg.Y_HI,
                              pitch=cfg.VOXEL_PITCH_UM,
                              sigma_x=cfg.KERNEL_SIGMA_UM,
                              sigma_y=cfg.KERNEL_SIGMA_UM,
                              trunc=cfg.KERNEL_TRUNC_SIGMAS)
        flat = H.reshape(H.shape[0], -1)
        ssum = flat.sum(dim=1, keepdim=True).clamp_min(eps)
        p = flat / ssum
        E[s:e] = (-(p * (p + eps).log()).sum(dim=1)).numpy()
    return E


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--floor", type=float, default=cfg.ENTROPY_COLLAPSE_FLOOR,
                   help="Collapse floor (default: cfg.ENTROPY_COLLAPSE_FLOOR).")
    p.add_argument("--color", default="C0",
                   help="Line + shade colour (matplotlib spec).")
    args = p.parse_args()

    cache = load_cache(cfg.H5_STEM)
    out = args.out or (cfg.FIGS_DIR / args.run_name / "entropy_timeseries.png")
    out.parent.mkdir(parents=True, exist_ok=True)

    duration_s = float(cache.manifest["duration_s"])
    bin_s = float(cache.manifest["bin_s"])
    n_bins = int(np.ceil(duration_s / bin_s))

    print(f"[plot] computing per-bin entropy on SLN+DREDGE ({cache.gl_sln_corrected.shape[0]:,} spikes, {n_bins} bins) …",
          flush=True)
    E_sln = per_bin_entropy(cache.gl_sln_corrected[:, :2], cache.bin_id, n_bins)
    print(f"[plot] computing per-bin entropy on raw monopolar …", flush=True)
    E_raw = per_bin_entropy(cache.gl_raw[:, :2],            cache.bin_id, n_bins)

    valid = np.bincount(cache.bin_id, minlength=n_bins) >= cfg.MIN_BIN_SPIKES
    t = np.arange(n_bins)

    fig, ax = plt.subplots(figsize=(12, 4))
    # Shaded collapse zone — same colour as the SLN line, alpha 0.2.
    ax.axhspan(0.0, args.floor, color=args.color, alpha=0.2,
               label=f"collapse floor (E < {args.floor:.1f})", zorder=0)
    ax.axhline(args.floor, color=args.color, lw=0.6, ls="--", alpha=0.5, zorder=1)
    # Raw reference (lighter)
    ax.plot(t, E_raw, color="0.55", lw=0.6, alpha=0.7, label="raw monopolar",
            zorder=2)
    # SLN+DREDGE (the model checkpoint's output)
    ax.plot(t, E_sln, color=args.color, lw=0.7, label="SLN+DREDGE", zorder=3)
    ax.scatter(t[valid], E_sln[valid], s=2, c=args.color, alpha=0.5, zorder=4)

    ax.set_xlabel("Time bin (s)")
    ax.set_ylabel("Spatial entropy (nats)")
    ax.set_title(f"{cfg.H5_STEM} — per-bin entropy "
                 f"(Ē_raw={E_raw[valid].mean():.3f}, "
                 f"Ē_sln={E_sln[valid].mean():.3f})")
    # y-axis: show enough room for the floor band to be visible.
    ymax = max(float(E_raw.max()), float(E_sln.max())) + 0.5
    ax.set_ylim(0, ymax)
    ax.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out, dpi=800)
    plt.close(fig)
    print(f"[plot] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
