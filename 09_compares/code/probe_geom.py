"""Probe-geometry recovery, copied/trimmed from ap7151's dredge_wrapper.

Convention:
  *_p1 -> NP 1.0 single-shank (4 cols, 20 µm row pitch)
  *_p2 -> NP 2.0 single-shank (2 cols, 15 µm row pitch)
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np


def _np1_4col_checkerboard(n_ch: int = 384, y_pitch: float = 20.0,
                            x_pitch: float = 16.0) -> np.ndarray:
    c = np.arange(n_ch, dtype=np.int64)
    row = c // 2
    even_row = (row % 2) == 0
    even_col = (c % 2) == 0
    y = row.astype(np.float32) * y_pitch
    x = np.where(even_row,
                 np.where(even_col, x_pitch,    3 * x_pitch),
                 np.where(even_col, 0.0,        2 * x_pitch)).astype(np.float32)
    return np.stack([x, y], axis=1)


def _np2_2col_single_shank(n_ch: int = 384, y_pitch: float = 15.0) -> np.ndarray:
    c = np.arange(n_ch, dtype=np.int64)
    y = (c // 2).astype(np.float32) * y_pitch
    x = np.where(c % 2 == 0, 0.0, 32.0).astype(np.float32)
    return np.stack([x, y], axis=1)


def derive_channel_locations(h5_path: Path) -> np.ndarray:
    h5_path = Path(h5_path)
    stem = h5_path.stem
    if stem.endswith("_p1"):
        return _np1_4col_checkerboard()
    if stem.endswith("_p2"):
        return _np2_2col_single_shank()
    raise ValueError(f"Unknown probe convention for stem '{stem}'; "
                     f"expected suffix _p1 or _p2.")
