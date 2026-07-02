"""Verbatim port of the plot_spike body in
/scratch/ap7151/neurips/01_extracted/code/plot_waveforms_on_probe.py
with waveforms / centroid / monopole markers dropped, and a Gaussian
alpha falloff applied to the lightgray shank dots so channels far from
the highlighted neighbour window fade out. NP1.0 vertical orientation.
"""
from pathlib import Path
import h5py
import numpy as np
import matplotlib.pyplot as plt

H5  = Path("/scratch/ap7151/neurips-week/01_localization/h5/dataset1_p1.h5")
OUT = Path("/scratch/ap7151/neurips-week/99_figures/fig1/part-b/b-2/d1p1_probe_window.png")
EARLY_RANK = 500
N_AP = 384

# ---------------------------------------------------------------------------
# pick the same spike used by part-a / part-b
# ---------------------------------------------------------------------------
with h5py.File(H5, "r") as f:
    si  = f["sample_index"][:]
    amp = f["amplitude"][:]
    pk  = f["peak_channel"][:]
    fs  = float(f.attrs["fs"])
    early = np.where(si / fs < 30.0)[0]
    i_e   = int(early[np.argsort(amp[early])[EARLY_RANK]])
    peak_ch = int(pk[i_e])
    nbr     = np.array(f["neighbor_channels"][i_e])
print(f"peak_ch={peak_ch}  neighbours={list(nbr)}")

# ---------------------------------------------------------------------------
# NP1.0 (Phase 3B) checkerboard positions: 4 columns at x ∈ {11,27,43,59} µm,
# row pitch 20 µm, 2 sites per row alternating between (col 1, col 3) on
# even rows and (col 0, col 2) on odd rows.
# ---------------------------------------------------------------------------
def np1_positions() -> np.ndarray:
    pos = np.empty((N_AP, 2), dtype=np.float64)
    for c in range(N_AP):
        row = c // 2
        col = c % 2
        even = (row % 2) == 0
        x = (27 if col == 0 else 59) if even else (11 if col == 0 else 43)
        pos[c] = (x, row * 20.0)
    return pos


positions = np1_positions()
channel_x = positions[:, 0]
channel_y = positions[:, 1]

# ---------------------------------------------------------------------------
# verbatim plot_spike (waveforms / centroid / monopole removed; alpha added)
# ---------------------------------------------------------------------------
peak_x = channel_x[peak_ch]
peak_y = channel_y[peak_ch]
shank_mask = np.abs(channel_x - peak_x) < 100

# Gaussian depth-alpha falloff: 1.0 at peak channel, decays with |y - peak_y|
SIGMA = 80.0   # µm
alpha = np.exp(-((channel_y - peak_y) ** 2) / (2 * SIGMA ** 2))
ALPHA_MIN = 0.02

fig, ax = plt.subplots(figsize=(4, 10))

# lightgray shank squares — drawn one at a time so each gets its own alpha
for c in np.where(shank_mask)[0]:
    a = float(alpha[c])
    if a < ALPHA_MIN:
        continue
    ax.scatter(channel_x[c], channel_y[c], c="lightgray", s=260,
               marker="s", alpha=a, linewidths=0, zorder=1)

# Yellow squares behind neighbour channels (verbatim style)
nids_real = nbr[nbr >= 0]
ax.scatter(channel_x[nids_real], channel_y[nids_real],
           c="gold", s=260, zorder=2, marker="s", alpha=0.4,
           linewidths=0)

# Bounds: include neighbours with generous depth padding so the alpha
# falloff actually has room to fade visibly
all_x = channel_x[nids_real]
all_y = channel_y[nids_real]
pad_x = 40
pad_y = 250
ax.set_xlim(all_x.min() - pad_x, all_x.max() + pad_x)
ax.set_ylim(all_y.min() - pad_y, all_y.max() + pad_y)

ax.set_xlabel("x (µm)", fontsize=8)
ax.set_ylabel("y (µm)", fontsize=8)
ax.set_title(f"dataset1_p1 — peak ch {peak_ch} (rank-500 early spike)",
             fontsize=8)
ax.set_aspect("equal")

fig.tight_layout()
fig.savefig(OUT, dpi=800)
preview = OUT.with_name(OUT.stem + "_preview.png")
fig.savefig(preview, dpi=150)
plt.close(fig)
print(f"wrote {OUT}")
print(f"wrote {preview}")
