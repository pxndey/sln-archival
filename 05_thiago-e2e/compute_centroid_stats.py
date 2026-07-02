"""Sample dataset1_p1 centroids and write z-score constants for cfg.

Output: encoder_pretrain/centroid_stats.json (read by config.py at import).
"""
import json, os, argparse
import h5py
import numpy as np

import config as cfg

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000,
                    help="number of random spikes to sample")
    ap.add_argument("--write", action="store_true",
                    help="write centroid_stats.json (else just print)")
    args = ap.parse_args()

    # Read the whole centroid array once (small: ~56 MB) then subsample.
    # Avoids the per-index decompression storm that random gathers cause
    # on the per-row gzip-chunked H5.
    with h5py.File(cfg.H5_PATH, "r",
                   rdcc_nbytes=256 * 1024 * 1024) as f:
        N = f["centroid"].shape[0]
        print(f"reading full centroid array (N={N:,}) ...", flush=True)
        cen_all = f["centroid"][:, :2].astype(np.float64)
        print("  done.", flush=True)
    rng = np.random.default_rng(0)
    idx = rng.choice(N, min(args.n, N), replace=False)
    cen = cen_all[idx]

    stats = {
        "n_sampled": int(cen.shape[0]),
        "x_mean": float(cen[:, 0].mean()),
        "x_std":  float(cen[:, 0].std() + 1e-9),
        "y_mean": float(cen[:, 1].mean()),
        "y_std":  float(cen[:, 1].std() + 1e-9),
        "x_min":  float(cen[:, 0].min()),
        "x_max":  float(cen[:, 0].max()),
        "y_min":  float(cen[:, 1].min()),
        "y_max":  float(cen[:, 1].max()),
    }
    print(json.dumps(stats, indent=2))
    if args.write:
        out = cfg.ROOT / f"centroid_stats__{cfg.H5_PATH.stem}.json"
        out.write_text(json.dumps(stats, indent=2))
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
