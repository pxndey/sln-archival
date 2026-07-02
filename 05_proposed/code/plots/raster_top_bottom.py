"""Top/bottom spike raster: top = raw monopolar, bottom = SLN+DREDGE.

All spikes drawn in grey, tightly packed (no inter-axis gap), no x-axis.
Reads from `inference/<H5_STEM>/` so this script is **CPU-only** — the
expensive SLN forward pass was done once by cache_inference.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config as cfg
from plots.inference_cache import load as load_cache


def _hide_x(ax):
    ax.set_xticks([]); ax.set_xticklabels([]); ax.set_xlabel("")
    for s in ("top", "bottom"):
        ax.spines[s].set_visible(False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True,
                   help="Used only to derive the default output path.")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--ms",    type=float, default=0.4)
    p.add_argument("--alpha", type=float, default=0.3)
    p.add_argument("--color", default="0.35")
    args = p.parse_args()

    cache = load_cache(cfg.H5_STEM)
    out_path = args.out or (cfg.FIGS_DIR / args.run_name / "raster_top_bottom.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[plot] cache={cache.root}  ckpt_val_rho={cache.manifest['ckpt_val_rho']:.4f}  "
          f"motion={cache.manifest.get('motion_used')}", flush=True)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                             gridspec_kw={"hspace": 0.0})

    axes[0].scatter(cache.time_s, cache.gl_raw[:, 1], s=args.ms, c=args.color,
                    alpha=args.alpha, rasterized=True, linewidths=0)
    axes[0].set_ylabel("y (µm) — raw")
    _hide_x(axes[0])

    axes[1].scatter(cache.time_s, cache.gl_sln_corrected[:, 1], s=args.ms,
                    c=args.color, alpha=args.alpha, rasterized=True, linewidths=0)
    axes[1].set_ylabel("y (µm) — SLN+DREDGE")
    _hide_x(axes[1])

    fig.subplots_adjust(hspace=0.0, top=0.995, bottom=0.01, left=0.07, right=0.995)
    fig.savefig(out_path, dpi=800)
    plt.close(fig)
    print(f"[plot] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
