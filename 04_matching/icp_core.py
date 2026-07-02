"""Translation-only 2D ICP primitives.

Factored out of /scratch/ap7151/tjv235-paths/zigzag/icp_session_alignment.py
(lines 41-80) so within-recording and cross-recording scripts can share the
same per-cloud extraction and ICP loop without duplication.
"""
from __future__ import annotations

import numpy as np

ALPHA_PCT = 70        # use top 30% of |alpha_tpca|
MAX_ITERS = 20
TOL_UM = 0.05
MAX_PAIR_DIST = 50.0


def session_points(y_all, x_all, alpha_all, s, e, alpha_pct: float = ALPHA_PCT):
    """Return (P, w) for the half-open row range [s, e).

    P : (M, 2) float64    columns are (x, y)
    w : (M,) float64      |alpha_tpca| weights for the surviving points

    Selection rule: keep spikes whose |alpha_tpca| is at or above the
    `alpha_pct`-th percentile of the spikes in this range.
    """
    a = alpha_all[s:e]
    if a.size == 0:
        return np.empty((0, 2)), np.empty((0,))
    thr = np.quantile(a, alpha_pct / 100.0)
    sel = a >= thr
    P = np.column_stack([x_all[s:e][sel], y_all[s:e][sel]])
    w = a[sel].astype(np.float64)
    return P, w


def icp_translation(src, src_w, tgt_tree, tgt,
                    max_iters: int = MAX_ITERS,
                    tol: float = TOL_UM,
                    max_pair_dist: float = MAX_PAIR_DIST):
    """Translation-only weighted ICP of `src` onto `tgt`.

    Returns (t_xy, rmse, n_pairs, n_iter) where t_xy is the 2D translation
    that maps src → tgt under closed-form weighted-mean displacement.
    """
    if src.shape[0] < 5 or tgt.shape[0] < 5:
        return np.array([np.nan, np.nan]), np.nan, 0, 0
    t = np.zeros(2)
    rmse = np.nan
    n_pairs = 0
    for it in range(1, max_iters + 1):
        moved = src + t
        d, idx = tgt_tree.query(moved, k=1)
        keep = d < max_pair_dist
        if keep.sum() < 5:
            break
        diffs = tgt[idx[keep]] - moved[keep]
        w = src_w[keep]
        delta = (w[:, None] * diffs).sum(axis=0) / w.sum()
        t = t + delta
        rmse = float(np.sqrt(((diffs - delta) ** 2).sum(axis=1).mean()))
        n_pairs = int(keep.sum())
        if np.linalg.norm(delta) < tol:
            return t, rmse, n_pairs, it
    return t, rmse, n_pairs, max_iters
