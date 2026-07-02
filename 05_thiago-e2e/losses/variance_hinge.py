"""Variance-hinge anti-collapse penalty.

If pure SW3D is the only signal, the model can trivially minimize it by
collapsing every spike to one point. To prevent that we floor the
trace-of-covariance of predicted xyz at a target tau (set from the monopole
cloud's spread on the first batch). The hinge penalizes only the side where
the prediction is too tight.
"""
from __future__ import annotations
import torch
from torch import Tensor


def trace_cov(pred_xyz: Tensor) -> Tensor:
    """Sum of per-dim variances of an (N, D) cloud — a scalar tensor."""
    if pred_xyz.dim() != 2:
        raise ValueError(f"pred_xyz must be 2D, got {tuple(pred_xyz.shape)}")
    if pred_xyz.size(0) < 2:
        return pred_xyz.new_zeros(())
    return pred_xyz.var(dim=0, unbiased=True).sum()


def variance_hinge(pred_xyz: Tensor, tau: float) -> Tensor:
    """L = max(0, tau - tr(Cov(pred_xyz)))."""
    return torch.clamp(tau - trace_cov(pred_xyz), min=0.0)
