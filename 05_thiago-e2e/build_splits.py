"""Build 70/15/15 random pooled split over dataset1_p1's spikes.

Reads dataset1_p1_chunked.h5, finds rows where xyz_local_tpca has no NaN,
shuffles, and writes three .npy index arrays under encoder_pretrain/splits/:
  train.npy, val.npy, test.npy
"""
import os, json, argparse
import h5py
import numpy as np

import config as cfg

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20260502)
    ap.add_argument("--split", nargs=3, type=float, default=[0.70, 0.15, 0.15])
    args = ap.parse_args()
    assert abs(sum(args.split) - 1.0) < 1e-6, "split fractions must sum to 1"

    out_dir = cfg.SPLITS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(cfg.H5_PATH, "r",
                   rdcc_nbytes=256 * 1024 * 1024) as f:
        N = f["sample_index"].shape[0]
        print(f"reading {cfg.TARGET_FIELD} (N={N:,}) for NaN filter ...",
              flush=True)
        xyz = f[cfg.TARGET_FIELD][:]
        print("  done.", flush=True)
    nan_mask = np.isnan(xyz).any(axis=1)
    n_nan = int(nan_mask.sum())
    keep = np.where(~nan_mask)[0]
    print(f"N={N:,}  dropped {n_nan} rows with NaN {cfg.TARGET_FIELD}  "
          f"keeping {len(keep):,}")

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(keep)
    n = len(perm)
    n_tr = int(round(args.split[0] * n))
    n_va = int(round(args.split[1] * n))
    n_te = n - n_tr - n_va
    train = np.sort(perm[:n_tr])
    val   = np.sort(perm[n_tr:n_tr + n_va])
    test  = np.sort(perm[n_tr + n_va:])

    for name, arr in (("train", train), ("val", val), ("test", test)):
        path = out_dir / f"{name}.npy"
        np.save(path, arr.astype(np.int64))
        print(f"  {name}: {len(arr):,}  -> {path}")

    meta = {
        "h5_path": str(cfg.H5_PATH), "target_field": cfg.TARGET_FIELD,
        "n_total": int(N), "n_nan_target": n_nan,
        "n_train": int(n_tr), "n_val": int(n_va), "n_test": int(n_te),
        "seed": args.seed,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out_dir/'meta.json'}")


if __name__ == "__main__":
    main()
