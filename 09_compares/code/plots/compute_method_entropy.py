"""Pairwise mutual information (entropy-based agreement) per session.

For each pair of localization methods we compute the mutual information
between their DREDGE displacement traces, per spatial bin. The summary
written to disk is the mean and std across spatial bins of the per-bin
MI in nats. Layout matches `compute_method_corr.py` so the plot scripts
can read either npz interchangeably.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

METHODS = ("ours", "monopolar", "com", "grid_convolution")
N_BINS_PER_VAR = 20


def mutual_info(a: np.ndarray, b: np.ndarray, n_bins: int) -> float:
    a_edges = np.linspace(a.min(), a.max(), n_bins + 1)
    b_edges = np.linspace(b.min(), b.max(), n_bins + 1)
    if not np.isfinite(a_edges).all() or a_edges[0] == a_edges[-1]:
        return 0.0
    if not np.isfinite(b_edges).all() or b_edges[0] == b_edges[-1]:
        return 0.0
    joint, _, _ = np.histogram2d(a, b, bins=[a_edges, b_edges])
    total = joint.sum()
    if total == 0:
        return 0.0
    P = joint / total
    Pa = P.sum(axis=1, keepdims=True)
    Pb = P.sum(axis=0, keepdims=True)
    indep = Pa * Pb
    nz = (P > 0) & (indep > 0)
    return float(np.sum(P[nz] * np.log(P[nz] / indep[nz])))


def load_displacement(motion_dir: Path):
    d = np.load(motion_dir / "displacement_seg0.npy")
    s = np.load(motion_dir / "spatial_bins_um.npy")
    return d, s


def session_entropy(out_dir: Path) -> dict:
    disps = []
    spatial = None
    for m in METHODS:
        d, s = load_displacement(out_dir / m / "motion")
        disps.append(d)
        if spatial is None:
            spatial = s
        else:
            assert d.shape == disps[0].shape
            assert np.allclose(s, spatial)

    n = len(METHODS)
    n_sb = spatial.size
    mi_per_bin = np.zeros((n, n, n_sb), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            for k in range(n_sb):
                mi_per_bin[i, j, k] = mutual_info(
                    disps[i][:, k], disps[j][:, k], N_BINS_PER_VAR
                )
    mi_matrix = mi_per_bin.mean(axis=2)

    return dict(
        methods=np.array(METHODS),
        mi_matrix=mi_matrix,
        mi_per_bin=mi_per_bin,
        spatial_bins_um=spatial,
        n_temporal_bins=np.int64(disps[0].shape[0]),
        n_value_bins=np.int64(N_BINS_PER_VAR),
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
        result = session_entropy(out_root / stem)
        np.savez(computed / f"{stem}_entropy.npz", **result)
        m = result["mi_matrix"]
        print(f"{stem}: MI matrix (mean over {result['spatial_bins_um'].size} spatial bins)")
        for i, mi_n in enumerate(METHODS):
            for j, mj_n in enumerate(METHODS):
                if j > i:
                    print(f"  {mi_n:>16s} vs {mj_n:<16s}  MI = {m[i,j]:.3f} nats")


if __name__ == "__main__":
    main()
