"""Sample (session, shank)-filtered centroids and write z-score constants
plus voxel-grid bounds for cfg.

Output: ROOT/centroid_stats__<STEM>.json (read by config.py at import).
"""
from __future__ import annotations
import json, os, math, argparse
import h5py
import numpy as np

import config as cfg

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

PAD_UM     = 10.0   # symmetric padding for histogram bounds
MIN_STD_UM = 1.0    # floor std so per-shank-constant x doesn't blow up
                    # the centroid normalizer (4-shank NP2.0 has constant
                    # centroid_x within a shank).


def _round_to_pitch(v: float, pitch: float, mode: str) -> float:
    if mode == "lo":
        return float(math.floor(v / pitch) * pitch)
    if mode == "hi":
        return float(math.ceil(v / pitch) * pitch)
    raise ValueError(mode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000,
                    help="number of random spikes to sample (after filtering)")
    ap.add_argument("--write", action="store_true",
                    help="write centroid_stats__<STEM>.json (else just print)")
    ap.add_argument("--max-time-s", type=float, default=cfg.MAX_TIME_S)
    ap.add_argument("--shank", type=int, default=cfg.SHANK)
    args = ap.parse_args()

    with h5py.File(cfg.H5_PATH, "r", rdcc_nbytes=256 * 1024 * 1024) as f:
        fs = float(f.attrs["fs"])
        N = f["centroid"].shape[0]
        print(f"reading centroid (N={N:,}), xyz_local_tpca, "
              f"sample_index, shank ...", flush=True)
        cen_all = f["centroid"][:, :2].astype(np.float64)
        # Histogram bounds: use GL = centroid + xyz_local_tpca[:2] (what
        # the soft-histogram actually sees during training). Centroid alone
        # is degenerate in x for 4-shank NP2.0 (per-spike centroid_x is
        # constant within a shank).
        xyz_local = f[cfg.TARGET_FIELD][:, :2].astype(np.float64)
        sample_index = f["sample_index"][:].astype(np.int64)
        shank = f["shank"][:].astype(np.int8)
        print("  done.", flush=True)
    gl_xy_all = cen_all + xyz_local

    cutoff = int(args.max_time_s * fs)
    keep = np.where((sample_index < cutoff) & (shank == args.shank))[0]
    if keep.size == 0:
        raise RuntimeError(
            f"no spikes match shank={args.shank}, max_time_s={args.max_time_s}")
    cen_keep = cen_all[keep]
    gl_keep  = gl_xy_all[keep]
    valid_gl = ~np.isnan(gl_keep).any(axis=1)
    gl_keep_v = gl_keep[valid_gl]
    print(f"after filter: shank={args.shank}, max_time_s={args.max_time_s}, "
          f"kept {keep.size:,} of {N:,} spikes "
          f"({valid_gl.sum():,} non-NaN gl)", flush=True)

    rng = np.random.default_rng(0)
    n_take = min(args.n, keep.size)
    pick = rng.choice(keep.size, n_take, replace=False)
    cen = cen_keep[pick]

    pitch = float(cfg.VOXEL_PITCH_UM)
    x_lo = _round_to_pitch(float(gl_keep_v[:, 0].min()) - PAD_UM, pitch, "lo")
    x_hi = _round_to_pitch(float(gl_keep_v[:, 0].max()) + PAD_UM, pitch, "hi")
    y_lo = _round_to_pitch(float(gl_keep_v[:, 1].min()) - PAD_UM, pitch, "lo")
    y_hi = _round_to_pitch(float(gl_keep_v[:, 1].max()) + PAD_UM, pitch, "hi")

    stats = {
        "h5_stem":   cfg.H5_STEM,
        "shank":     int(args.shank),
        "stem":      cfg.STEM,
        "max_time_s": float(args.max_time_s),
        "n_filtered": int(keep.size),
        "n_sampled":  int(cen.shape[0]),
        "x_mean": float(cen[:, 0].mean()),
        "x_std":  float(max(cen[:, 0].std(), MIN_STD_UM)),
        "y_mean": float(cen[:, 1].mean()),
        "y_std":  float(max(cen[:, 1].std(), MIN_STD_UM)),
        "x_min":  float(cen_keep[:, 0].min()),
        "x_max":  float(cen_keep[:, 0].max()),
        "y_min":  float(cen_keep[:, 1].min()),
        "y_max":  float(cen_keep[:, 1].max()),
        "gl_x_min": float(gl_keep_v[:, 0].min()),
        "gl_x_max": float(gl_keep_v[:, 0].max()),
        "gl_y_min": float(gl_keep_v[:, 1].min()),
        "gl_y_max": float(gl_keep_v[:, 1].max()),
        "x_lo":   x_lo,
        "x_hi":   x_hi,
        "y_lo":   y_lo,
        "y_hi":   y_hi,
        "pad_um": PAD_UM,
        "pitch_um": pitch,
    }
    print(json.dumps(stats, indent=2))
    if args.write:
        out = cfg.ROOT / f"centroid_stats__{cfg.STEM}.json"
        out.write_text(json.dumps(stats, indent=2))
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
