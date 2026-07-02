"""Histogram-based loss components.

pairwise_ncc       — primary objective (maximize).
spatial_entropy    — collapse regularizer (maximize).
tether_loss        — stabilization vs. pretrained baseline (minimize).
"""
from __future__ import annotations

import torch


def pairwise_ncc(
    H: torch.Tensor,                 # (B, X, Y) soft histograms (one per bin)
    valid_mask: torch.Tensor,        # (B,) bool — True if bin has enough spikes
    window: int | None = None,       # |i-j| ≤ window in batch-index space; None = full upper-triangle
    eps: float = 1e-8,
) -> torch.Tensor:
    """Mean Pearson cross-correlation over valid pairs (i < j).

    Histograms are flattened, mean-centered, normalized, then the Gram matrix
    H_n @ H_nᵀ gives ρ_{ij}. We average over upper-triangular valid pairs.
    """
    B = H.shape[0]
    flat = H.reshape(B, -1)                                  # (B, V)
    mean = flat.mean(dim=1, keepdim=True)                    # (B, 1)
    centered = flat - mean
    norm = centered.norm(dim=1, keepdim=True).clamp_min(eps)
    H_n = centered / norm                                    # (B, V)

    rho = H_n @ H_n.T                                        # (B, B)

    iu = torch.triu_indices(B, B, offset=1, device=H.device)  # upper-tri excl diag
    pairs_i = iu[0]; pairs_j = iu[1]

    pair_valid = valid_mask[pairs_i] & valid_mask[pairs_j]
    if window is not None:
        pair_valid = pair_valid & ((pairs_j - pairs_i) <= window)

    if pair_valid.sum() == 0:
        return rho.new_zeros(())

    return rho[pairs_i[pair_valid], pairs_j[pair_valid]].mean()


def spatial_entropy(
    H: torch.Tensor,                 # (B, X, Y)
    valid_mask: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Mean entropy (nats) over valid bins. E_t = −Σ p log(p + ε)."""
    B = H.shape[0]
    flat = H.reshape(B, -1)
    s = flat.sum(dim=1, keepdim=True).clamp_min(eps)
    p = flat / s                                              # (B, V) probabilities
    E = -(p * torch.log(p + eps)).sum(dim=1)                  # (B,)

    if valid_mask is None:
        return E.mean()
    if valid_mask.sum() == 0:
        return E.new_zeros(())
    return E[valid_mask].mean()


def tether_loss(
    gl: torch.Tensor,                # (N, 3) current global localization
    gl_baseline: torch.Tensor,       # (N, 3) cached pretrained GL
) -> torch.Tensor:
    """MSE in µm² between current and baseline 3D localization."""
    return ((gl - gl_baseline) ** 2).mean()


def combined_loss(
    rho: torch.Tensor,
    entropy: torch.Tensor,
    tether: torch.Tensor,
    lambda_corr: float,
    lambda_ent:  float,
    lambda_teth: float,
):
    """L = −λ_corr·ρ̄ − λ_ent·Ē + λ_teth·tether (max ρ, max E, min tether)."""
    return -lambda_corr * rho - lambda_ent * entropy + lambda_teth * tether
