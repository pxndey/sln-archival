"""Plot localization scatter from fully trained model - each view with proper aspect ratio.

Uses shared extents from raw plot for consistent aspect ratios across all methods.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json

INFERENCE_DIR = Path("/scratch/ap7151/neurips-week/05_proposed/inference/dataset3_p2")
OUT_DIR = Path("/scratch/ap7151/neurips-week/99_figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_SAMPLE = 200_000
DPI = 800
SEED = 42

# Load shared extents
extents_file = OUT_DIR / "dataset3_p2_extents.json"
with open(extents_file) as f:
    extents = json.load(f)
print(f"Loaded extents: x=[{extents['x']['min']:.1f}, {extents['x']['max']:.1f}], y=[{extents['y']['min']:.1f}, {extents['y']['max']:.1f}], z=[{extents['z']['min']:.1f}, {extents['z']['max']:.1f}]")

print(f"Loading cached inference from {INFERENCE_DIR}...")
gl_sln = np.load(INFERENCE_DIR / "gl_sln.npy")
amp = np.load(INFERENCE_DIR / "amplitude.npy")
N = len(gl_sln)

rng = np.random.default_rng(SEED)
n_take = min(N_SAMPLE, N)
idx = rng.choice(N, size=n_take, replace=False)
gl_sln = gl_sln[idx]
amp = amp[idx]

x, y, z = gl_sln[:, 0], gl_sln[:, 1], gl_sln[:, 2]
print(f"Sampled {n_take} spikes")

vmin, vmax = np.percentile(amp, [2, 98])

def make_fig_size(x_range, y_range, base_width=6):
    aspect = (y_range) / (x_range) if x_range > 0 else 1
    return (base_width, base_width * aspect)

# XY - use raw data extents
x_range = extents["x"]["max"] - extents["x"]["min"]
y_range = extents["y"]["max"] - extents["y"]["min"]
figsize_xy = make_fig_size(x_range, y_range, base_width=4)
fig, ax = plt.subplots(figsize=figsize_xy, facecolor='black')
ax.set_facecolor('black')
scatter = ax.scatter(x, y, c=amp, cmap='inferno', s=0.5, alpha=0.6, vmin=vmin, vmax=vmax)
ax.set_xlabel('X (µm)', color='white', fontsize=12)
ax.set_ylabel('Y (µm)', color='white', fontsize=12)
ax.set_title('XY Localization (Fully Trained)', color='white', fontsize=14)
ax.tick_params(colors='white')
for spine in ax.spines.values():
    spine.set_color('white')
cbar = plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.02)
cbar.set_label('amplitude', color='white')
cbar.ax.yaxis.set_tick_params(color='white')
plt.setp(cbar.ax.yaxis.get_ticklabels(), color='white')
plt.tight_layout()
plt.savefig(OUT_DIR / "dataset3_p2_fully_trained_xy.png", dpi=DPI, facecolor='black', bbox_inches='tight')
plt.close()
print("Saved: dataset3_p2_fully_trained_xy.png")

# YZ - use raw data extents
y_range = extents["y"]["max"] - extents["y"]["min"]
z_range = extents["z"]["max"] - extents["z"]["min"]
figsize_yz = make_fig_size(y_range, z_range, base_width=4)
fig, ax = plt.subplots(figsize=figsize_yz, facecolor='black')
ax.set_facecolor('black')
scatter = ax.scatter(y, z, c=amp, cmap='inferno', s=0.5, alpha=0.6, vmin=vmin, vmax=vmax)
ax.set_xlabel('Y (µm)', color='white', fontsize=12)
ax.set_ylabel('Z (µm)', color='white', fontsize=12)
ax.set_title('YZ Localization (Fully Trained)', color='white', fontsize=14)
ax.tick_params(colors='white')
for spine in ax.spines.values():
    spine.set_color('white')
cbar = plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.02)
cbar.set_label('amplitude', color='white')
cbar.ax.yaxis.set_tick_params(color='white')
plt.setp(cbar.ax.yaxis.get_ticklabels(), color='white')
plt.tight_layout()
plt.savefig(OUT_DIR / "dataset3_p2_fully_trained_yz.png", dpi=DPI, facecolor='black', bbox_inches='tight')
plt.close()
print("Saved: dataset3_p2_fully_trained_yz.png")

# ZX - use raw data extents
z_range = extents["z"]["max"] - extents["z"]["min"]
x_range = extents["x"]["max"] - extents["x"]["min"]
figsize_zx = make_fig_size(z_range, x_range, base_width=5)
fig, ax = plt.subplots(figsize=figsize_zx, facecolor='black')
ax.set_facecolor('black')
scatter = ax.scatter(z, x, c=amp, cmap='inferno', s=0.5, alpha=0.6, vmin=vmin, vmax=vmax)
ax.set_xlabel('Z (µm)', color='white', fontsize=12)
ax.set_ylabel('X (µm)', color='white', fontsize=12)
ax.set_title('ZX Localization (Fully Trained)', color='white', fontsize=14)
ax.tick_params(colors='white')
for spine in ax.spines.values():
    spine.set_color('white')
cbar = plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.02)
cbar.set_label('amplitude', color='white')
cbar.ax.yaxis.set_tick_params(color='white')
plt.setp(cbar.ax.yaxis.get_ticklabels(), color='white')
plt.tight_layout()
plt.savefig(OUT_DIR / "dataset3_p2_fully_trained_zx.png", dpi=DPI, facecolor='black', bbox_inches='tight')
plt.close()
print("Saved: dataset3_p2_fully_trained_zx.png")

print("Done")
