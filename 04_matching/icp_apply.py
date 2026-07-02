"""Helpers for applying per-bin 3D transforms to spike xyz positions.

Verbatim port of /scratch/ap7151/tjv235-paths/zigzag/motion_estimation/icp_apply.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_matrices(path, family):
    """Load per-bin 4×4 matrices from a transforms_icp matrices JSON.

    Returns (anchor_bin: int, Hs: dict[int, ndarray(4, 4)]).
    """
    with open(path) as f:
        d = json.load(f)
    anchor = int(d["anchor"])
    Hs = {int(k): np.asarray(v[family], dtype=np.float64)
          for k, v in d["pairs"].items()}
    return anchor, Hs


def apply_per_bin(xyz, sid, anchor, Hs, n_bins):
    """Apply per-bin H_j (homogeneous 4×4) to each spike. Bins without a
    matrix (anchor itself or skipped) → identity.

    xyz: (N, 3)  sid: (N,) session_id  Hs: dict bin -> 4×4
    Returns (N, 3) corrected xyz.
    """
    out = xyz.copy()
    order = np.argsort(sid, kind="stable")
    sid_s = sid[order]
    bin_starts = np.searchsorted(sid_s, np.arange(n_bins))
    bin_ends = np.searchsorted(sid_s, np.arange(n_bins) + 1)
    for j in range(n_bins):
        s, e = bin_starts[j], bin_ends[j]
        if e == s or j == anchor or j not in Hs:
            continue
        H = Hs[j]
        idx = order[s:e]
        P = xyz[idx]
        Ph = np.c_[P, np.ones(P.shape[0])]
        Q = Ph @ H.T
        w = Q[:, 3:4]
        out[idx] = Q[:, :3] / np.where(np.abs(w) > 1e-12, w, 1.0)
    return out


def transform_points(P, H):
    """Apply 4×4 H to (k, 3) P. Returns (k, 3)."""
    if P.shape[0] == 0:
        return P.copy()
    Ph = np.c_[P, np.ones(P.shape[0])]
    Q = Ph @ H.T
    w = Q[:, 3:4]
    return Q[:, :3] / np.where(np.abs(w) > 1e-12, w, 1.0)
