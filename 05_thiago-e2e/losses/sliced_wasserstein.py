"""Sliced Wasserstein 3D loss between per-time-bin spike clouds.

If drift is corrected, the empirical distribution of predicted xyz should be
the same in any two time windows. We measure the discrepancy between time-bin
clouds via the Sliced Wasserstein distance (project onto random 1D directions,
sort, take L^p between sorted projections, average over directions).

Two functions are exposed:
- sliced_wasserstein_3d(A, B, n_slices, p) — pairwise SW between two clouds.
- sw3d_temporal(pred_xyz, spike_times, ...) — bin spikes by time inside a
  batch, then average pairwise SW over bin pairs (adjacent or all-pairs).
"""
from __future__ import annotations
from typing import Tuple

import torch
from torch import Tensor


def _sample_directions(n_slices: int, dim: int, device, dtype) -> Tensor:
    g = torch.randn(n_slices, dim, device=device, dtype=dtype)
    return g / g.norm(dim=1, keepdim=True).clamp(min=1e-12)


def sliced_wasserstein_3d(cloud_a: Tensor, cloud_b: Tensor,
                          n_slices: int = 64, p: int = 2) -> Tensor:
    """Sliced Wasserstein between two (N_a, 3) and (N_b, 3) point clouds.

    Equal-size formulation: subsample the larger cloud uniformly to
    min(N_a, N_b), sort the projections of both clouds, and take the
    L^p-mean between sorted values across slices.

    Returns a scalar tensor that requires grad iff the inputs do.
    """
    if cloud_a.dim() != 2 or cloud_b.dim() != 2 or cloud_a.size(1) != cloud_b.size(1):
        raise ValueError(f"shape mismatch: A={tuple(cloud_a.shape)} B={tuple(cloud_b.shape)}")
    n = min(cloud_a.size(0), cloud_b.size(0))
    if n == 0:
        return cloud_a.new_zeros(())
    dim = cloud_a.size(1)
    if cloud_a.size(0) > n:
        idx = torch.randperm(cloud_a.size(0), device=cloud_a.device)[:n]
        cloud_a = cloud_a.index_select(0, idx)
    if cloud_b.size(0) > n:
        idx = torch.randperm(cloud_b.size(0), device=cloud_b.device)[:n]
        cloud_b = cloud_b.index_select(0, idx)

    g = _sample_directions(n_slices, dim, cloud_a.device, cloud_a.dtype)  # (K, 3)
    a_proj = cloud_a @ g.T   # (n, K)
    b_proj = cloud_b @ g.T   # (n, K)
    a_sorted, _ = a_proj.sort(dim=0)
    b_sorted, _ = b_proj.sort(dim=0)
    diff = a_sorted - b_sorted
    if p == 2:
        return diff.pow(2).mean()
    return diff.abs().pow(p).mean()


def sw3d_temporal(pred_xyz: Tensor, spike_times: Tensor,
                  n_bins: int = 30, n_slices: int = 64, p: int = 2,
                  mode: str = "adjacent",
                  min_spikes_per_bin: int = 16) -> Tuple[Tensor, int]:
    """Compute mean pairwise SW3D between time-binned spike clouds.

    Bin edges are uniform on [t_min, t_max] of the batch. Bins with fewer than
    min_spikes_per_bin spikes are dropped from the pairing. Two pairing modes:
    - "adjacent": pairs of consecutive valid bins.
    - "all_pairs": all unordered pairs of valid bins.

    Returns (mean_sw_loss, n_bins_dropped). If fewer than 2 valid bins are
    available the loss is a zero tensor (still on the input device/dtype) and
    n_bins_dropped reflects what got filtered out.
    """
    if pred_xyz.dim() != 2 or pred_xyz.size(1) != 3:
        raise ValueError(f"pred_xyz must be (N, 3), got {tuple(pred_xyz.shape)}")
    if spike_times.dim() != 1 or spike_times.size(0) != pred_xyz.size(0):
        raise ValueError(
            f"spike_times must be (N,) matching pred_xyz; got "
            f"{tuple(spike_times.shape)} vs {tuple(pred_xyz.shape)}")
    n = pred_xyz.size(0)
    if n < 2 * min_spikes_per_bin:
        return pred_xyz.new_zeros(()), n_bins

    t_min = spike_times.min()
    t_max = spike_times.max()
    span = (t_max - t_min).clamp(min=1e-6)
    # bins on [t_min, t_max]; clamp to [0, n_bins-1] so spikes at t_max land in last bin
    bin_idx = ((spike_times - t_min) / span * n_bins).long().clamp(0, n_bins - 1)

    valid_clouds = []
    n_dropped = 0
    for k in range(n_bins):
        mask = bin_idx == k
        cnt = int(mask.sum().item())
        if cnt < min_spikes_per_bin:
            n_dropped += 1
            continue
        valid_clouds.append(pred_xyz[mask])

    if len(valid_clouds) < 2:
        return pred_xyz.new_zeros(()), n_dropped

    if mode == "adjacent":
        pairs = [(i, i + 1) for i in range(len(valid_clouds) - 1)]
    elif mode == "all_pairs":
        pairs = [(i, j) for i in range(len(valid_clouds))
                 for j in range(i + 1, len(valid_clouds))]
    else:
        raise ValueError(f"unknown mode: {mode!r}")

    losses = [sliced_wasserstein_3d(valid_clouds[i], valid_clouds[j],
                                    n_slices=n_slices, p=p)
              for (i, j) in pairs]
    return torch.stack(losses).mean(), n_dropped
