"""Plot localization scatter from pretrained model - each view with proper aspect ratio.

Uses shared extents from raw plot for consistent aspect ratios across all methods.
"""
from __future__ import annotations

import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import torch
import json

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from h5_dataset import H5InMemory
from model import chunked_forward, load_pretrained, preprocess_waveform
import config as cfg

PRETRAINED_CKPT = Path("/scratch/ap7151/neurips-week/05_thiago-e2e/runs/raw2tpca_dataset3_p2/best_model.pt")
H5_PATH = Path("/scratch/ap7151/neurips-week/01_localization/h5/dataset3_p2.h5")
OUT_DIR = Path("/scratch/ap7151/neurips-week/99_figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_SAMPLE = 200_000
DPI = 800
SEED = 42
INFERENCE_BATCH_SIZE = 4096

# Load shared extents
extents_file = OUT_DIR / "dataset3_p2_extents.json"
with open(extents_file) as f:
    extents = json.load(f)
print(f"Loaded extents: x=[{extents['x']['min']:.1f}, {extents['x']['max']:.1f}], y=[{extents['y']['min']:.1f}, {extents['y']['max']:.1f}], z=[{extents['z']['min']:.1f}, {extents['z']['max']:.1f}]")

print(f"Loading H5 data from {H5_PATH}...")
mem = H5InMemory(H5_PATH, input_field="waveforms")
N = mem.n_spikes

rng = np.random.default_rng(SEED)
n_take = min(N_SAMPLE, N)
idx = rng.choice(N, size=n_take, replace=False)
idx = np.sort(idx)
amp = mem.amplitude[idx]

s = cfg.load_centroid_stats("dataset3_p2")
cmean = np.array([s["x_mean"], s["y_mean"]], dtype=np.float32)
cstd = np.array([s["x_std"], s["y_std"]], dtype=np.float32)

print(f"Loading pretrained model from {PRETRAINED_CKPT}...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

model = load_pretrained(PRETRAINED_CKPT, device)
model.eval()

waves = torch.from_numpy(mem.waveforms[idx])
cen = torch.from_numpy(mem.centroid[idx])
cm = torch.tensor(cmean, dtype=torch.float32)
cs = torch.tensor(cstd, dtype=torch.float32)
cen_norm = (cen[:, :2] - cm) / cs

print(f"Running inference on {n_take} sampled spikes...")
gl_sln = np.empty((n_take, 3), dtype=np.float32)

with torch.no_grad():
    for s_i in range(0, n_take, INFERENCE_BATCH_SIZE):
        e = min(s_i + INFERENCE_BATCH_SIZE, n_take)
        x = preprocess_waveform(waves[s_i:e].to(device, non_blocking=True))
        c = cen_norm[s_i:e].to(device, non_blocking=True)
        cl = chunked_forward(model, x, c)
        gl = cen[s_i:e].to(device) + cl
        gl_sln[s_i:e] = gl.detach().cpu().numpy()

print("Inference complete!")

x, y, z = gl_sln[:, 0], gl_sln[:, 1], gl_sln[:, 2]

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
ax.set_title('XY Localization (Pretrained)', color='white', fontsize=14)
ax.tick_params(colors='white')
for spine in ax.spines.values():
    spine.set_color('white')
cbar = plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.02)
cbar.set_label('amplitude', color='white')
cbar.ax.yaxis.set_tick_params(color='white')
plt.setp(cbar.ax.yaxis.get_ticklabels(), color='white')
plt.tight_layout()
plt.savefig(OUT_DIR / "dataset3_p2_pretrained_xy.png", dpi=DPI, facecolor='black', bbox_inches='tight')
plt.close()
print("Saved: dataset3_p2_pretrained_xy.png")

# YZ - use raw data extents
y_range = extents["y"]["max"] - extents["y"]["min"]
z_range = extents["z"]["max"] - extents["z"]["min"]
figsize_yz = make_fig_size(y_range, z_range, base_width=4)
fig, ax = plt.subplots(figsize=figsize_yz, facecolor='black')
ax.set_facecolor('black')
scatter = ax.scatter(y, z, c=amp, cmap='inferno', s=0.5, alpha=0.6, vmin=vmin, vmax=vmax)
ax.set_xlabel('Y (µm)', color='white', fontsize=12)
ax.set_ylabel('Z (µm)', color='white', fontsize=12)
ax.set_title('YZ Localization (Pretrained)', color='white', fontsize=14)
ax.tick_params(colors='white')
for spine in ax.spines.values():
    spine.set_color('white')
cbar = plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.02)
cbar.set_label('amplitude', color='white')
cbar.ax.yaxis.set_tick_params(color='white')
plt.setp(cbar.ax.yaxis.get_ticklabels(), color='white')
plt.tight_layout()
plt.savefig(OUT_DIR / "dataset3_p2_pretrained_yz.png", dpi=DPI, facecolor='black', bbox_inches='tight')
plt.close()
print("Saved: dataset3_p2_pretrained_yz.png")

# ZX - use raw data extents
z_range = extents["z"]["max"] - extents["z"]["min"]
x_range = extents["x"]["max"] - extents["x"]["min"]
figsize_zx = make_fig_size(z_range, x_range, base_width=5)
fig, ax = plt.subplots(figsize=figsize_zx, facecolor='black')
ax.set_facecolor('black')
scatter = ax.scatter(z, x, c=amp, cmap='inferno', s=0.5, alpha=0.6, vmin=vmin, vmax=vmax)
ax.set_xlabel('Z (µm)', color='white', fontsize=12)
ax.set_ylabel('X (µm)', color='white', fontsize=12)
ax.set_title('ZX Localization (Pretrained)', color='white', fontsize=14)
ax.tick_params(colors='white')
for spine in ax.spines.values():
    spine.set_color('white')
cbar = plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.02)
cbar.set_label('amplitude', color='white')
cbar.ax.yaxis.set_tick_params(color='white')
plt.setp(cbar.ax.yaxis.get_ticklabels(), color='white')
plt.tight_layout()
plt.savefig(OUT_DIR / "dataset3_p2_pretrained_zx.png", dpi=DPI, facecolor='black', bbox_inches='tight')
plt.close()
print("Saved: dataset3_p2_pretrained_zx.png")

print("Done")
