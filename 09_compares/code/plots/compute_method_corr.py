"""Pearson correlation between localization methods' DREDGE motion estimates.

For each session, loads displacement(t, spatial_bin) from each method's
saved Motion folder and computes the 4x4 pairwise Pearson correlation
matrix. Per-pair correlation is the mean across spatial bins of the
per-bin Pearson r, so a uniformly drifting probe and a tilt-prone probe
contribute equally regardless of how many bins land in noisy regions.

Outputs <plots/corr/computed-vals>/<stem>_corr.npz with:
  methods            (4,)            unicode method names in order
  corr_matrix        (4, 4)          symmetric mean-over-bins Pearson r
  corr_per_bin       (4, 4, n_bins)  raw per-bin Pearson r
  spatial_bins_um    (n_bins,)
  n_temporal_bins    int
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

METHODS = ("ours", "monopolar", "com", "grid_convolution")


def load_displacement(motion_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    disp = np.load(motion_dir / "displacement_seg0.npy")
    t = np.load(motion_dir / "temporal_bins_s_seg0.npy")
    s = np.load(motion_dir / "spatial_bins_um.npy")
    return disp, t, s


def per_bin_pearson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_c = a - a.mean(axis=0, keepdims=True)
    b_c = b - b.mean(axis=0, keepdims=True)
    num = (a_c * b_c).sum(axis=0)
    den = np.sqrt((a_c**2).sum(axis=0) * (b_c**2).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = num / den
    return r


def session_correlations(out_dir: Path) -> dict:
    disps = []
    spatial = None
    n_t = None
    for m in METHODS:
        d, _, s = load_displacement(out_dir / m / "motion")
        disps.append(d)
        if spatial is None:
            spatial = s
            n_t = d.shape[0]
        else:
            assert d.shape == disps[0].shape, (m, d.shape, disps[0].shape)
            assert np.allclose(s, spatial)

    n_bins = spatial.size
    n = len(METHODS)
    corr_per_bin = np.full((n, n, n_bins), np.nan, dtype=np.float64)
    corr_matrix = np.full((n, n), np.nan, dtype=np.float64)
    for i in range(n):
        for j in range(n):
            r_bins = per_bin_pearson(disps[i], disps[j])
            corr_per_bin[i, j] = r_bins
            corr_matrix[i, j] = np.nanmean(r_bins)

    return dict(
        methods=np.array(METHODS),
        corr_matrix=corr_matrix,
        corr_per_bin=corr_per_bin,
        spatial_bins_um=spatial,
        n_temporal_bins=np.int64(n_t),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out-root",
        default="/scratch/ap7151/neurips-week/09_compares/out",
    )
    ap.add_argument(
        "--computed-dir",
        default="/scratch/ap7151/neurips-week/09_compares/plots/corr/computed-vals",
    )
    args = ap.parse_args()

    out_root = Path(args.out_root)
    computed = Path(args.computed_dir)
    computed.mkdir(parents=True, exist_ok=True)

    sessions = sorted(p.name for p in out_root.iterdir() if p.is_dir())
    for stem in sessions:
        result = session_correlations(out_root / stem)
        np.savez(computed / f"{stem}_corr.npz", **result)
        m = result["corr_matrix"]
        print(f"{stem}: bins={result['spatial_bins_um'].size} "
              f"T={int(result['n_temporal_bins'])}")
        for i, mi in enumerate(METHODS):
            for j, mj in enumerate(METHODS):
                if j > i:
                    print(f"  {mi:>16s} vs {mj:<16s} r = {m[i,j]:+.3f}")


if __name__ == "__main__":
    main()
