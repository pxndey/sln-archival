"""Plot localization scatter from H5 raw data - each view with proper aspect ratio.

Generates 3 separate files: XY, YZ, ZX with scatter points colored by amplitude.
Saves extents to shared file for other plots to use.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import h5py
import json

H5_PATH = Path("/scratch/ap7151/neurips-week/01_localization/h5/dataset3_p2.h5")
OUT_DIR = Path("/scratch/ap7151/neurips-week/99_figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_SAMPLE = 200_000
DPI = 800
SEED = 42

print(f"Loading H5 data from {H5_PATH}...")
with h5py.File(H5_PATH, 'r') as f:
    xyz = f['xyz_global'][:].astype(np.float32)
    amp = f['amplitude'][:].astype(np.float32)
    N = len(xyz)

rng = np.random.default_rng(SEED)
n_take = min(N_SAMPLE, N)
idx = rng.choice(N, size=n_take, replace=False)
xyz = xyz[idx]
amp = amp[idx]

x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
print(f"Sampled {n_take} spikes")

# Save extents for other plots to use
extents = {
    "x": {"min": float(x.min()), "max": float(x.max())},
    "y": {"min": float(y.min()), "max": float(y.max())},
    "z": {"min": float(z.min()), "max": float(z.max())},
}
extents_file = OUT_DIR / "dataset3_p2_extents.json"
with open(extents_file, 'w') as f:
    json.dump(extents, f)
print(f"Saved extents to {extents_file}")

vmin, vmax = np.percentile(amp, [2, 98])

def make_fig_size(x_range, y_range, base_width=6):
    aspect = (y_range) / (x_range) if x_range > 0 else 1
    return (base_width, base_width * aspect)

# XY
x_range = extents["x"]["max"] - extents["x"]["min"]
y_range = extents["y"]["max"] - extents["y"]["min"]
figsize_xy = make_fig_size(x_range, y_range, base_width=4)
fig, ax = plt.subplots(figsize=figsize_xy, facecolor='black')
ax.set_facecolor('black')
scatter = ax.scatter(x, y, c=amp, cmap='inferno', s=0.5, alpha=0.6, vmin=vmin, vmax=vmax)
ax.set_xlabel('X (µm)', color='white', fontsize=12)
ax.set_ylabel('Y (µm)', color='white', fontsize=12)
ax.set_title('XY Localization (Raw H5)', color='white', fontsize=14)
ax.tick_params(colors='white')
for spine in ax.spines.values():
    spine.set_color('white')
cbar = plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.02)
cbar.set_label('amplitude', color='white')
cbar.ax.yaxis.set_tick_params(color='white')
plt.setp(cbar.ax.yaxis.get_ticklabels(), color='white')
plt.tight_layout()
plt.savefig(OUT_DIR / "dataset3_p2_raw_xy.png", dpi=DPI, facecolor='black', bbox_inches='tight')
plt.close()
print("Saved: dataset3_p2_raw_xy.png")

# YZ
y_range = extents["y"]["max"] - extents["y"]["min"]
z_range = extents["z"]["max"] - extents["z"]["min"]
figsize_yz = make_fig_size(y_range, z_range, base_width=4)
fig, ax = plt.subplots(figsize=figsize_yz, facecolor='black')
ax.set_facecolor('black')
scatter = ax.scatter(y, z, c=amp, cmap='inferno', s=0.5, alpha=0.6, vmin=vmin, vmax=vmax)
ax.set_xlabel('Y (µm)', color='white', fontsize=12)
ax.set_ylabel('Z (µm)', color='white', fontsize=12)
ax.set_title('YZ Localization (Raw H5)', color='white', fontsize=14)
ax.tick_params(colors='white')
for spine in ax.spines.values():
    spine.set_color('white')
cbar = plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.02)
cbar.set_label('amplitude', color='white')
cbar.ax.yaxis.set_tick_params(color='white')
plt.setp(cbar.ax.yaxis.get_ticklabels(), color='white')
plt.tight_layout()
plt.savefig(OUT_DIR / "dataset3_p2_raw_yz.png", dpi=DPI, facecolor='black', bbox_inches='tight')
plt.close()
print("Saved: dataset3_p2_raw_yz.png")

# ZX
z_range = extents["z"]["max"] - extents["z"]["min"]
x_range = extents["x"]["max"] - extents["x"]["min"]
figsize_zx = make_fig_size(z_range, x_range, base_width=5)
fig, ax = plt.subplots(figsize=figsize_zx, facecolor='black')
ax.set_facecolor('black')
scatter = ax.scatter(z, x, c=amp, cmap='inferno', s=0.5, alpha=0.6, vmin=vmin, vmax=vmax)
ax.set_xlabel('Z (µm)', color='white', fontsize=12)
ax.set_ylabel('X (µm)', color='white', fontsize=12)
ax.set_title('ZX Localization (Raw H5)', color='white', fontsize=14)
ax.tick_params(colors='white')
for spine in ax.spines.values():
    spine.set_color('white')
cbar = plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.02)
cbar.set_label('amplitude', color='white')
cbar.ax.yaxis.set_tick_params(color='white')
plt.setp(cbar.ax.yaxis.get_ticklabels(), color='white')
plt.tight_layout()
plt.savefig(OUT_DIR / "dataset3_p2_raw_zx.png", dpi=DPI, facecolor='black', bbox_inches='tight')
plt.close()
print("Saved: dataset3_p2_raw_zx.png")

print("Done")
