"""Channel-map drawing helpers for the localization plots.

Two pieces, kept together so any future plot can reuse them:

  channel_positions_for_stem(stem)
      Pick the right (N, 2) (x, y) array of channel positions for a
      session, dispatching off the trailing _p1 / _p2 suffix to the
      project's canonical NP1.0 4-col-checkerboard or NP2.0 2-col
      geometry generator.

  draw_channel_map(ax, probe_xy, ...)
      Underlay the channels as small yellow squares at zorder=0 so
      they read as the probe footprint behind whatever the caller
      plots on top.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

CODE_DIR = Path("/scratch/ap7151/neurips-week/09_compares/code")
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
from probe_geom import (  # noqa: E402
    _np1_4col_checkerboard,
    _np2_2col_single_shank,
)

CHANNEL_FACECOLOR = "#ffd700"  # gold
CHANNEL_EDGECOLOR = "black"
CHANNEL_DEFAULT_SIZE = 10
CHANNEL_DEFAULT_ALPHA = 0.5
CHANNEL_DEFAULT_LINEWIDTH = 0.15


def channel_positions_for_stem(stem: str) -> np.ndarray:
    """Return (n_ch, 2) array of (x, y) channel positions in µm.

    Dispatches off the session-stem suffix:
        *_p1 -> NP1.0 single-shank 4-col checkerboard (384 ch)
        *_p2 -> NP2.0 single-shank 2-col              (384 ch)
    """
    if stem.endswith("_p1"):
        return _np1_4col_checkerboard()
    if stem.endswith("_p2"):
        return _np2_2col_single_shank()
    raise ValueError(f"Unknown probe convention for stem '{stem}'")


def draw_channel_map(
    ax,
    probe_xy: np.ndarray,
    *,
    size: float = CHANNEL_DEFAULT_SIZE,
    alpha: float = CHANNEL_DEFAULT_ALPHA,
    facecolor: str = CHANNEL_FACECOLOR,
    edgecolor: str = CHANNEL_EDGECOLOR,
    linewidth: float = CHANNEL_DEFAULT_LINEWIDTH,
    zorder: int = 0,
    rasterized: bool = True,
):
    """Underlay the probe channels as small yellow squares on `ax`.

    Returns the matplotlib `PathCollection` so callers can re-style it.
    """
    return ax.scatter(
        probe_xy[:, 0],
        probe_xy[:, 1],
        marker="s",
        s=size,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidths=linewidth,
        alpha=alpha,
        zorder=zorder,
        rasterized=rasterized,
    )
