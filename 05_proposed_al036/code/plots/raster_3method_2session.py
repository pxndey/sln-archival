"""3-method × 2-session depth-vs-time raster for AL036.

Rows = methods (raw monopolar / MP+DREDGE / SLN+DREDGE).
Cols = the two sessions passed via --session1, --session2.

All inputs are read from `inference/<STEM>/` (gl_raw, gl_sln_corrected,
time_s, amplitude) and `misc/dredge/<STEM>_mp.npz` (cached MP motion
package). No GPU forward, no DREDGE re-run — pure CPU.

Per-shank: one figure with 6 panels.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config as cfg
import dredge_wrapper as dw
from plots.inference_cache import load as load_cache


METHOD_ROWS = [
    ("raw",       "Raw monopolar"),
    ("mp_dredge", "MP + DREDGE"),
    ("sln_iter",  "SLN + DREDGE"),
]


def positions_for_method(cache, method: str, mp_pkg_path: Path) -> np.ndarray:
    if method == "raw":
        return np.asarray(cache.gl_raw)
    if method == "mp_dredge":
        pkg = dw.MotionPackage.load(mp_pkg_path)
        return dw.apply_motion_from_package(
            pkg, np.asarray(cache.gl_raw), np.asarray(cache.time_s))
    if method == "sln_iter":
        return np.asarray(cache.gl_sln_corrected)
    raise ValueError(f"unknown method {method!r}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--session1", default="AL036_2020-02-24")
    p.add_argument("--session2", default="AL036_2020-02-25")
    p.add_argument("--shanks", default="0,1,2,3")
    p.add_argument("--out-dir", type=Path,
                   default=cfg.FIGS_DIR / "raster_3method_2session")
    p.add_argument("--ms",     type=float, default=0.4)
    p.add_argument("--alpha",  type=float, default=0.35)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sessions = (args.session1, args.session2)
    shanks = [int(s) for s in args.shanks.split(",") if s.strip()]
    inference_root = cfg.ROOT / "inference"
    dredge_cache = cfg.DREDGE_CACHE

    for shank in shanks:
        stems = [f"{s}_s{shank}" for s in sessions]
        caches = [load_cache(stem, root=inference_root) for stem in stems]
        mp_paths = [dredge_cache / f"{stem}_mp.npz" for stem in stems]
        for stem, mp_path in zip(stems, mp_paths):
            if not mp_path.exists():
                raise FileNotFoundError(
                    f"missing MP+DREDGE motion cache: {mp_path}")

        positions = {}     # (method, col_ix) -> (N, 3)
        log_amps  = {}     # col_ix -> (N,)
        for ci, (cache, mp_path) in enumerate(zip(caches, mp_paths)):
            log_amps[ci] = np.log10(np.maximum(
                np.abs(np.asarray(cache.amplitude)), 1e-3))
            for mkey, _ in METHOD_ROWS:
                positions[(mkey, ci)] = positions_for_method(cache, mkey, mp_path)

        row_y_lo, row_y_hi = {}, {}
        for ri, (mkey, _) in enumerate(METHOD_ROWS):
            ys = np.concatenate([positions[(mkey, ci)][:, 1]
                                 for ci in range(len(sessions))])
            lo = float(np.percentile(ys, 0.05))
            hi = float(np.percentile(ys, 99.95))
            pad = 0.02 * (hi - lo)
            row_y_lo[ri] = lo - pad
            row_y_hi[ri] = hi + pad

        fig, axes = plt.subplots(
            len(METHOD_ROWS), len(sessions),
            figsize=(14, 9), sharex="col", sharey="row",
            gridspec_kw={"wspace": 0.05, "hspace": 0.12},
        )

        for ri, (mkey, mlabel) in enumerate(METHOD_ROWS):
            for ci, (cache, sess) in enumerate(zip(caches, sessions)):
                ax = axes[ri, ci]
                gl = positions[(mkey, ci)]
                t  = np.asarray(cache.time_s)
                la = log_amps[ci]
                sc = ax.scatter(
                    t, gl[:, 1], c=la, s=args.ms, alpha=args.alpha,
                    cmap="viridis", rasterized=True, linewidths=0,
                )
                ax.set_xlim(0, float(cache.manifest["duration_s"]))
                ax.set_ylim(row_y_lo[ri], row_y_hi[ri])
                if ri == 0:
                    ax.set_title(f"{sess}  (n={len(t):,})", fontsize=11)
                if ci == 0:
                    ax.set_ylabel(f"{mlabel}\ny (µm)", fontsize=10)
                if ri == len(METHOD_ROWS) - 1:
                    ax.set_xlabel("Time (s)")

        cbar_ax = fig.add_axes([0.92, 0.12, 0.012, 0.76])
        fig.colorbar(sc, cax=cbar_ax, label="log10(|amp|)")

        fig.suptitle(
            f"AL036 shank {shank} — {sessions[0]} vs {sessions[1]} "
            f"— depth × time across 3 methods",
            fontsize=12, y=0.995,
        )
        fig.subplots_adjust(left=0.07, right=0.905, top=0.94, bottom=0.07)

        out = args.out_dir / f"{sessions[0]}_vs_{sessions[1]}_s{shank}.png"
        fig.savefig(out, dpi=800)
        plt.close(fig)
        print(f"[plot] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
