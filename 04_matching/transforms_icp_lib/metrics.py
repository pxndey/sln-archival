"""Geometric metrics for 3D before/after evaluation."""
from __future__ import annotations

import numpy as np


def _err_norm(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.sqrt(((A - B) ** 2).sum(axis=1))


def rmse(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.sqrt(((A - B) ** 2).sum(axis=1).mean()))


def mae(A: np.ndarray, B: np.ndarray) -> float:
    return float(_err_norm(A, B).mean())


def median_err(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.median(_err_norm(A, B)))


def per_axis_mae(A: np.ndarray, B: np.ndarray) -> dict[str, float]:
    e = np.abs(A - B)
    return dict(
        x=float(e[:, 0].mean()),
        y=float(e[:, 1].mean()),
        z=float(e[:, 2].mean()),
    )


def all_metrics(A: np.ndarray,
                 B_before: np.ndarray,
                 B_after: np.ndarray) -> dict:
    """Compute the full before/after suite the user asked for."""
    rmse_b = rmse(A, B_before)
    rmse_a = rmse(A, B_after)
    return dict(
        n_points=int(A.shape[0]),
        rmse_before=rmse_b,
        rmse_after=rmse_a,
        mae_before=mae(A, B_before),
        mae_after=mae(A, B_after),
        median_before=median_err(A, B_before),
        median_after=median_err(A, B_after),
        per_axis_mae_before=per_axis_mae(A, B_before),
        per_axis_mae_after=per_axis_mae(A, B_after),
        delta_rmse=rmse_a - rmse_b,
        improvement_um=rmse_b - rmse_a,
        improvement_percent=(100.0 * (rmse_b - rmse_a) / rmse_b) if rmse_b > 0 else 0.0,
    )
