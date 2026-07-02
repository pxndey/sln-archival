"""
Shank-aware neighborhood lookup for NP 2.0 4-shank probes.

Originally lifted from /scratch/ap7151/neurips/01_extracted/code/utils/neighbors.py.
Extended with band-awareness for multi-bank recordings (e.g. mishi-dataset),
where a single shank's active channels are pulled from disjoint y-bands.

Neighborhood builder:
  - build_neighbor_table_sliding   : window slides off-center at edges; always
                                     full; constrained to the channel's
                                     (shank, band).

Backward compatibility: probes with a single contiguous y-band per shank
(AL032/AL036, Steinmetz NP1.0, Steinmetz NP2.0 single-shank) yield exactly
one band per shank, so the band split is a no-op and the output is identical
to the pre-band code.
"""

from __future__ import annotations
import numpy as np


def build_shank_layout(
    channel_x: np.ndarray,
    channel_y: np.ndarray,
    shank_x_threshold: float = 100.0,
    band_y_threshold: float = 50.0,
):
    """Return per-shank channel groupings, plus per-band sub-groupings.

    Returns a tuple:
      shank_of                : (n_ch,) int32   — shank id per channel
      shank_rows              : list[shank][row][channels]  rows sorted by y, channels by x
      shank_unique_ys         : list[shank][np.ndarray of unique y values]
      channel_row_in_shank    : (n_ch,) int32   — row index within shank
      shank_bands             : list[shank][band][row][channels]  rows split into bands
      channel_band_in_shank   : (n_ch,) int32   — band id within the channel's shank
      channel_row_in_band     : (n_ch,) int32   — row index within the channel's band

    Band detection: within a shank, consecutive unique_ys with gap >
    `band_y_threshold` start a new band. For probes with one contiguous strip
    per shank (15/20 µm row pitch, ≤ band_y_threshold), each shank has a single
    band and the band-aware fields collapse to the row-aware ones.
    """
    n_ch = len(channel_x)

    unique_xs   = np.sort(np.unique(channel_x))
    x_gaps      = np.diff(unique_xs)
    boundaries  = np.where(x_gaps > shank_x_threshold)[0] + 1
    shank_x_groups = np.split(unique_xs, boundaries)
    n_shanks    = len(shank_x_groups)

    shank_of = np.full(n_ch, -1, dtype=np.int32)
    for sid, x_group in enumerate(shank_x_groups):
        for xv in x_group:
            shank_of[np.isclose(channel_x, xv)] = sid
    assert (shank_of >= 0).all(), "some channels were not assigned to a shank"

    shank_rows:      list[list[list[int]]]      = []
    shank_unique_ys: list[np.ndarray]           = []
    shank_bands:     list[list[list[list[int]]]] = []
    shank_band_lens: list[list[int]]            = []   # rows-per-band, per shank

    for sid in range(n_shanks):
        ch_idx = np.where(shank_of == sid)[0]
        ys     = np.unique(channel_y[ch_idx])
        rows: list[list[int]] = []
        for y in ys:
            in_row = ch_idx[np.isclose(channel_y[ch_idx], y)]
            in_row = in_row[np.argsort(channel_x[in_row])]
            rows.append(in_row.tolist())
        shank_rows.append(rows)
        shank_unique_ys.append(ys)

        if len(ys) <= 1:
            band_splits: list[int] = []
        else:
            y_gaps      = np.diff(ys)
            band_splits = (np.where(y_gaps > band_y_threshold)[0] + 1).tolist()

        bands: list[list[list[int]]] = []
        band_lens: list[int] = []
        prev = 0
        for sp in band_splits:
            bands.append(rows[prev:sp])
            band_lens.append(sp - prev)
            prev = sp
        bands.append(rows[prev:])
        band_lens.append(len(rows) - prev)
        shank_bands.append(bands)
        shank_band_lens.append(band_lens)

    channel_row_in_shank  = np.full(n_ch, -1, dtype=np.int32)
    channel_band_in_shank = np.full(n_ch, -1, dtype=np.int32)
    channel_row_in_band   = np.full(n_ch, -1, dtype=np.int32)

    for sid in range(n_shanks):
        ys        = shank_unique_ys[sid]
        band_lens = shank_band_lens[sid]
        # band_of_row[r] = which band row r belongs to (within this shank)
        band_of_row = np.empty(len(ys), dtype=np.int32)
        row_in_band = np.empty(len(ys), dtype=np.int32)
        cursor = 0
        for bid, blen in enumerate(band_lens):
            band_of_row[cursor:cursor + blen] = bid
            row_in_band[cursor:cursor + blen] = np.arange(blen, dtype=np.int32)
            cursor += blen
        for c in np.where(shank_of == sid)[0]:
            r = int(np.searchsorted(ys, channel_y[c]))
            channel_row_in_shank[c]  = r
            channel_band_in_shank[c] = int(band_of_row[r])
            channel_row_in_band[c]   = int(row_in_band[r])

    return (shank_of, shank_rows, shank_unique_ys, channel_row_in_shank,
            shank_bands, channel_band_in_shank, channel_row_in_band)


def describe_band_layout(
    channel_x: np.ndarray,
    channel_y: np.ndarray,
    shank_x_threshold: float = 100.0,
    band_y_threshold: float = 50.0,
) -> str:
    """Human-readable summary of per-shank band structure.
    Useful at H5-build time to capture each session's layout in the log."""
    (shank_of, shank_rows, shank_unique_ys, _,
     shank_bands, _, _) = build_shank_layout(
        channel_x, channel_y, shank_x_threshold, band_y_threshold
    )
    lines: list[str] = []
    for sid, bands in enumerate(shank_bands):
        ys = shank_unique_ys[sid]
        cursor = 0
        bdescs: list[str] = []
        for b in bands:
            n_rows = len(b)
            y_lo, y_hi = float(ys[cursor]), float(ys[cursor + n_rows - 1])
            bdescs.append(f"y∈[{y_lo:.0f},{y_hi:.0f}] µm (rows={n_rows})")
            cursor += n_rows
        lines.append(f"  shank {sid}: {len(bands)} band(s) — {', '.join(bdescs)}")
    return "\n".join(lines)


def build_neighbor_table_sliding(
    channel_x: np.ndarray,
    channel_y: np.ndarray,
    n_rows_each_side: int = 10,
    shank_x_threshold: float = 100.0,
    band_y_threshold: float = 50.0,
) -> np.ndarray:
    """
    Sliding-window neighborhood within each (shank, band). Every channel gets
    the same number of real neighbors: 2*(2*n_rows_each_side + 1). At
    band tip/back the window slides toward the band interior so it always
    spans (2*n_rows_each_side + 1) rows from the same band.

    For probes with a single band per shank (AL032/AL036, Steinmetz), this is
    identical to the pre-band code.
    """
    n_ch        = len(channel_x)
    n_neighbors = (2 * n_rows_each_side + 1) * 2
    win_rows    = 2 * n_rows_each_side + 1

    (shank_of, _, _, _,
     shank_bands, channel_band_in_shank, channel_row_in_band) = build_shank_layout(
        channel_x, channel_y, shank_x_threshold, band_y_threshold
    )

    neighbor_ids = np.full((n_ch, n_neighbors), -1, dtype=np.int32)

    for c in range(n_ch):
        sid    = int(shank_of[c])
        bid    = int(channel_band_in_shank[c])
        r      = int(channel_row_in_band[c])
        rows   = shank_bands[sid][bid]
        n_rows = len(rows)
        assert n_rows >= win_rows, (
            f"shank {sid} band {bid} has only {n_rows} rows; need at least "
            f"{win_rows}. Channel {c} at y={float(channel_y[c]):.1f} cannot "
            f"build a {win_rows}-row neighborhood."
        )

        r_lo = r - n_rows_each_side
        r_hi = r + n_rows_each_side
        if r_lo < 0:
            r_lo, r_hi = 0, win_rows - 1
        elif r_hi > n_rows - 1:
            r_lo, r_hi = n_rows - win_rows, n_rows - 1

        neighbors: list[int] = []
        for ri in range(r_lo, r_hi + 1):
            neighbors.extend(rows[ri])

        assert len(neighbors) == n_neighbors, (
            f"ch {c}: got {len(neighbors)} neighbors, expected {n_neighbors}. "
            f"Likely a row with the wrong column count in shank {sid} band {bid}."
        )
        neighbor_ids[c] = np.array(neighbors, dtype=np.int32)

    return neighbor_ids
