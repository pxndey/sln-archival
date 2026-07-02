"""Channel × time waveform plot for dataset1_p1.

Loads waveforms from the localization H5 (shape: n_spikes × 10 neighbor channels
× 300 timepoints), averages across a high-amplitude subset, and plots:
  (a) heatmap of mean waveform (channel index × time)
  (b) channel-stacked traces overlay
"""
from pathlib import Path
import h5py
import numpy as np
import matplotlib.pyplot as plt

H5 = Path("/scratch/ap7151/neurips-week/01_localization/h5/dataset1_p1.h5")
OUT_DIR = Path(".")

N_SUBSET = 20_000

with h5py.File(H5, "r") as f:
    n_spikes = f["waveforms"].shape[0]
    fs = float(f.attrs["fs"])
    ms_before = float(f.attrs["ms_before"])
    ms_after = float(f.attrs["ms_after"])
    n_t = int(f.attrs["n_t"])
    n_chan = int(f.attrs["n_chan"])

    # rank by amplitude, pick top N for a clean mean
    amps = f["amplitude"][:]
    order = np.argsort(-amps)[:N_SUBSET]
    order_sorted = np.sort(order)  # h5py needs increasing index for fancy indexing
    wfs = f["waveforms"][order_sorted, :, :]  # (N, 10, 300)

mean_wf = wfs.mean(axis=0)  # (10, 300)

t_ms = np.linspace(-ms_before, ms_after, n_t)
chans = np.arange(n_chan)

fig, axes = plt.subplots(
    1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1.1, 1.0]}
)

# (a) heatmap
vmax = np.max(np.abs(mean_wf))
im = axes[0].imshow(
    mean_wf,
    aspect="auto",
    origin="lower",
    extent=[t_ms[0], t_ms[-1], -0.5, n_chan - 0.5],
    cmap="RdBu_r",
    vmin=-vmax,
    vmax=vmax,
    interpolation="nearest",
)
axes[0].set_xlabel("Time relative to peak (ms)")
axes[0].set_ylabel("Neighbor-channel index (peak = 0)")
axes[0].set_title(
    f"D1P1 mean waveform — top-{N_SUBSET}/{n_spikes:,} spikes by amplitude"
)
axes[0].axvline(0, color="k", lw=0.6, alpha=0.5)
cbar = fig.colorbar(im, ax=axes[0])
cbar.set_label("Voltage (a.u.)")

# (b) channel-stacked traces
peak_to_peak = mean_wf.max(axis=1) - mean_wf.min(axis=1)
offset = peak_to_peak.max() * 1.05
for c in chans:
    axes[1].plot(t_ms, mean_wf[c] + c * offset, lw=1.2, color="C0")
    axes[1].text(
        t_ms[0] - 0.2, c * offset, f"ch{c}", ha="right", va="center", fontsize=8
    )
axes[1].axvline(0, color="k", lw=0.6, alpha=0.5)
axes[1].set_xlabel("Time relative to peak (ms)")
axes[1].set_yticks([])
axes[1].set_title("Stacked traces (peak-channel-aligned)")
axes[1].set_xlim(t_ms[0] - 0.5, t_ms[-1])

fig.suptitle(
    f"dataset1_p1 — channel × time waveform   (fs={fs/1000:.0f} kHz, "
    f"window {ms_before}+{ms_after} ms)",
    y=1.02,
)
fig.tight_layout()

out = OUT_DIR / "d1p1_channel_time_waveform.png"
fig.savefig(out, dpi=800, bbox_inches="tight")
print(f"wrote {out}")
