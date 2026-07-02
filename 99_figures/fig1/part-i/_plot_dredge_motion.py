"""Δy vs time — SLN+DREDGE non-rigid motion correction for D1P1.

Reads `inference/dataset1_p1/final_motion.npz` (the motion package the
SLN trainer locked in on the final outer iteration) and plots
displacement_y as 192 thin traces, one per depth bin, coloured by depth.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

NPZ = Path("/scratch/ap7151/neurips-week/05_proposed/inference/dataset1_p1/final_motion.npz")
OUT = Path("/scratch/ap7151/neurips-week/99_figures/fig1/part-i/d1p1_dredge_dy_vs_time.png")

m = np.load(NPZ)
t  = m["time_bins_s"]                     # (1958,)
y  = m["spatial_bins_um"]                 # (192,)
dy = m["displacement_y"]                  # (1958, 192)
print(f"time bins: {t.size}   depth bins: {y.size}   dy ∈ [{dy.min():.1f}, {dy.max():.1f}] µm")

cmap = cm.get_cmap("viridis")
norm = Normalize(vmin=y.min(), vmax=y.max())

fig, ax = plt.subplots(figsize=(13, 4.2))

# 192 traces, one per depth bin, drawn as a single LineCollection for speed
segs = np.empty((y.size, t.size, 2))
segs[:, :, 0] = t[None, :]
segs[:, :, 1] = dy.T                       # (n_depth, n_t)
colors = cmap(norm(y))
lc = LineCollection(segs, colors=colors, linewidths=0.6, alpha=0.55,
                    antialiased=True)
ax.add_collection(lc)

ax.set_xlim(t.min(), t.max())
pad = 0.05 * (dy.max() - dy.min())
ax.set_ylim(dy.min() - pad, dy.max() + pad)
ax.axhline(0, color="0.5", lw=0.5, ls=":", zorder=0)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Δy  (µm)")
ax.set_title("dataset1_p1 — SLN+DREDGE motion correction  (Δy per depth bin vs time)",
             fontsize=11)

sm = cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
cbar = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.01)
cbar.set_label("depth y (µm)")

fig.tight_layout()
fig.savefig(OUT, dpi=800, bbox_inches="tight")
preview = OUT.with_name(OUT.stem + "_preview.png")
fig.savefig(preview, dpi=150, bbox_inches="tight")
print(f"wrote {OUT}")
print(f"wrote {preview}")
