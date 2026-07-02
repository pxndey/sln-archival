"""3-column plot of motion-estimated spike localization (SLN model + DREDGE).

Reads the cached SLN-corrected GL from
`05_proposed/inference/dataset1_p1/gl_sln_corrected.npy` (output of "our
model" — the SLN transformer with motion correction applied).

Panels:
  left   — early window centred on T = 11  s   (green)
  center — late  window centred on T = 1930 s   (red)
  right  — both overlaid on the same axes
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

INF = Path("/scratch/ap7151/neurips-week/05_proposed/inference/dataset1_p1")
OUT = Path("/scratch/ap7151/neurips-week/99_figures/fig1/part-h/d1p1_sln_early_late_overlay.png")

GREEN = "#2ca02c"
RED   = "#d62728"
WIN_S = 3.0   # window width centred on each integer time anchor (±1.5 s)

xyz    = np.load(INF / "gl_sln_corrected.npy")
time_s = np.load(INF / "time_s.npy")
print(f"loaded {xyz.shape[0]:,} spikes  ·  recording {time_s.max():.1f} s")

T_EARLY = 11
T_LATE  = 1930
half = WIN_S / 2.0

mask_early = (time_s >= T_EARLY - half) & (time_s <= T_EARLY + half)
mask_late  = (time_s >= T_LATE  - half) & (time_s <= T_LATE  + half)
print(f"early window n={int(mask_early.sum())}   "
      f"late window n={int(mask_late.sum())}")


def _tight_lim(arr, low=1.0, high=99.0, margin=0.05):
    lo, hi = np.percentile(arr, [low, high])
    span = max(hi - lo, 1e-3)
    return lo - margin * span, hi + margin * span


# shared axis limits across all 3 panels (fair comparison)
xs = np.concatenate([xyz[mask_early, 0], xyz[mask_late, 0]])
ys = np.concatenate([xyz[mask_early, 1], xyz[mask_late, 1]])
xlim = _tight_lim(xs, low=5.0, high=95.0, margin=0.0)   # tight on x
ylim = _tight_lim(ys)

fig, axes = plt.subplots(1, 3, figsize=(6, 11), sharey=True)

axes[0].scatter(xyz[mask_early, 0], xyz[mask_early, 1],
                s=4, c=GREEN, alpha=0.5, linewidths=0)
axes[0].set_title(f"T = {T_EARLY}", color=GREEN, fontsize=12)

axes[1].scatter(xyz[mask_late, 0], xyz[mask_late, 1],
                s=4, c=RED, alpha=0.5, linewidths=0)
axes[1].set_title(f"T = {T_LATE}", color=RED, fontsize=12)

axes[2].scatter(xyz[mask_early, 0], xyz[mask_early, 1],
                s=4, c=GREEN, alpha=0.5, linewidths=0,
                label=f"T = {T_EARLY}")
axes[2].scatter(xyz[mask_late, 0], xyz[mask_late, 1],
                s=4, c=RED, alpha=0.5, linewidths=0,
                label=f"T = {T_LATE}")
axes[2].set_title(f"T = {T_EARLY}  &  T = {T_LATE}", fontsize=12)
axes[2].legend(loc="upper right", fontsize=9, framealpha=0.9, markerscale=2)

for ax in axes:
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("x (µm)")
axes[0].set_ylabel("y (µm) — depth along shank")

fig.suptitle("SLN-corrected localization (our model) — D1P1", fontsize=13, y=0.995)
fig.tight_layout()
fig.savefig(OUT, dpi=800, bbox_inches="tight")
preview = OUT.with_name(OUT.stem + "_preview.png")
fig.savefig(preview, dpi=150, bbox_inches="tight")
print(f"wrote {OUT}")
print(f"wrote {preview}")
