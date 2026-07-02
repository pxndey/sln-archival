"""Differentiable 2D soft histogram with separable truncated Gaussian kernel.

H_t(v) = Σ_{s ∈ bin t} K_σ(v − GL_s)
      with K_σ(Δ) = exp(−Δx² / 2σx²) · exp(−Δy² / 2σy²)
      truncated at ±3σ → 7 voxels per axis (49 voxel contributions per spike).

Implementation: precompute per-spike 1-D Gaussian weight vectors for each
axis, take their outer product, scatter-add into a flat (T·X·Y) tensor via
torch.index_add_. Out-of-grid voxels get weight 0 (with a safe in-range
sentinel index so index_add_ doesn't crash).

Differentiable in `points`: gradient flows through the kernel arguments.
"""
from __future__ import annotations

import torch


def _gaussian_weights_1d(
    points: torch.Tensor,           # (N,)
    grid_lo: float,
    pitch: float,
    n_bins: int,
    sigma: float,
    trunc: int = 3,
):
    """Per-spike Gaussian weights over a regular grid.

    Returns (idx, w):
        idx: (N, K) int64 voxel indices, in-range, with sentinel 0 for masked
        w:   (N, K) float weights, masked entries are 0
    where K = 2*trunc + 1.
    """
    K = 2 * trunc + 1

    # Closest voxel index for each point: voxel i has center grid_lo + (i+0.5)*pitch.
    # c = round((p - grid_lo)/pitch - 0.5). Use floor((p - grid_lo)/pitch - 0.5 + 0.5) = floor((p-grid_lo)/pitch).
    # Actually: nearest center: i = round((p - grid_lo - 0.5*pitch) / pitch).
    #   = round((p - grid_lo)/pitch - 0.5)  → for offset [-trunc..+trunc].
    c = torch.round((points - grid_lo) / pitch - 0.5).to(torch.int64)         # (N,)

    offsets = torch.arange(-trunc, trunc + 1, device=points.device)           # (K,)
    idx_raw = c[:, None] + offsets[None, :]                                    # (N, K)

    valid = (idx_raw >= 0) & (idx_raw < n_bins)
    idx_safe = idx_raw.clamp(min=0, max=n_bins - 1)

    centers = grid_lo + 0.5 * pitch + idx_safe.to(points.dtype) * pitch        # (N, K)
    delta   = centers - points[:, None]
    w = torch.exp(-(delta * delta) / (2.0 * sigma * sigma))
    w = w * valid.to(w.dtype)                                                  # mask invalid

    return idx_safe, w


def soft_histogram_2d(
    points: torch.Tensor,           # (N, 2) — (x, y) per spike
    bin_ids: torch.Tensor,          # (N,) int64 — time-bin index in [0, n_t)
    n_t: int,
    x_lo: float, x_hi: float,
    y_lo: float, y_hi: float,
    pitch: float,
    sigma_x: float,
    sigma_y: float,
    trunc: int = 3,
) -> torch.Tensor:
    """Returns H of shape (n_t, n_x, n_y) = soft 2-D histogram per bin."""
    if points.dim() != 2 or points.shape[1] != 2:
        raise ValueError(f"points must be (N, 2), got {tuple(points.shape)}")
    n_x = int(round((x_hi - x_lo) / pitch))
    n_y = int(round((y_hi - y_lo) / pitch))

    idx_x, w_x = _gaussian_weights_1d(points[:, 0], x_lo, pitch, n_x, sigma_x, trunc)
    idx_y, w_y = _gaussian_weights_1d(points[:, 1], y_lo, pitch, n_y, sigma_y, trunc)

    # Outer product → (N, K, K) joint weights.
    w = w_x[:, :, None] * w_y[:, None, :]                                      # (N, K, K)
    # Flat index into (n_t, n_x, n_y).
    flat_idx = (
        bin_ids[:, None, None] * (n_x * n_y)
        + idx_x[:, :, None] * n_y
        + idx_y[:, None, :]
    )                                                                          # (N, K, K)

    H_flat = torch.zeros(n_t * n_x * n_y, device=points.device, dtype=points.dtype)
    H_flat.index_add_(0, flat_idx.reshape(-1), w.reshape(-1))
    return H_flat.view(n_t, n_x, n_y)


def normalize_histogram(H: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Per-bin probability normalization (sum to 1 along voxel axes)."""
    flat = H.reshape(H.shape[0], -1)
    s = flat.sum(dim=1, keepdim=True).clamp_min(eps)
    return (flat / s).view_as(H)
