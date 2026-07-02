"""300-sample raw-trace window around a moderate-amplitude spike — D1P1.

Pulls 300 samples (10 ms @ 30 kHz) from the .ap.bin centred on a
moderately noisy early spike (rank 500 by amplitude in the first 30 s),
clipped to peak channel ± 10 (21 channels total). Bandpasses 300–6000 Hz,
plain single-colour stacked traces.
"""
from pathlib import Path
import h5py
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt

BIN = Path("/scratch/ap7151/data/neurips-26-extra-motion/dataset1/p1_g0_t0.imec0.ap.bin")
H5  = Path("/scratch/ap7151/neurips-week/01_localization/h5/dataset1_p1.h5")
OUT = Path("/scratch/ap7151/neurips-week/99_figures/fig1/part-a/d1p1_raw_channel_time.png")

FS = 30000.0
N_CH_TOTAL = 385
N_AP = 384
N_SAMPLES = 300
N_NEIGHBORS = 10           # channels above/below peak (2*N+1 total)
EARLY_RANK = 500           # rank in (most-negative) early-spike amplitude order
HP_HZ, LP_HZ = 300.0, 6000.0
GAIN_UV_PER_BIT = 0.6e6 / 512 / 80

# pick a moderately noisy early spike (shared with part-b)
with h5py.File(H5, "r") as f:
    si  = f["sample_index"][:]
    amp = f["amplitude"][:]
    pk  = f["peak_channel"][:]
    fs  = float(f.attrs["fs"])
    t_s = si / fs
    early = np.where(t_s < 30.0)[0]
    order_e = np.argsort(amp[early])  # ascending → most-negative first
    i_e = int(early[order_e[EARLY_RANK]])
    anchor_sample = int(si[i_e])
    anchor_t = anchor_sample / fs
    peak_ch = int(pk[i_e])
    # H5 waveform of the chosen spike, used both to calibrate the bin-derived
    # data into H5 units and to set a per-spike offset shared with part-b.
    h5_wf  = f["waveforms"][i_e]            # (10, 300)
    h5_nbr = f["neighbor_channels"][i_e]
print(f"anchor: rank={EARLY_RANK}  idx={i_e}  sample={anchor_sample}  "
      f"t={anchor_t:.3f}s  amp={amp[i_e]:.0f}  peak_ch={peak_ch}")

ch_lo = max(0, peak_ch - N_NEIGHBORS)
ch_hi = min(N_AP, peak_ch + N_NEIGHBORS + 1)
ch_range = np.arange(ch_lo, ch_hi)
print(f"channels: [{ch_lo}, {ch_hi})   ({ch_range.size} total)")

start = anchor_sample - N_SAMPLES // 2
stop  = start + N_SAMPLES

raw = np.memmap(BIN, dtype=np.int16, mode="r").reshape(-1, N_CH_TOTAL)
block = raw[start:stop, ch_range].astype(np.float32)
sos = butter(3, [HP_HZ, LP_HZ], btype="bandpass", fs=FS, output="sos")
filt = sosfiltfilt(sos, block, axis=0)  # bin-int16 BP, no µV gain

t_ms = (np.arange(N_SAMPLES) - N_SAMPLES // 2) / FS * 1000.0  # centred at 0

# Calibrate bin-derived data into H5 units using the same spike's H5 waveform.
# The H5 stores the BP-filtered waveform with a constant gain factor applied;
# we recover that factor by matching per-channel PTP on the 10 H5-neighbour
# channels (median ratio across them is the most robust estimate).
h5_ptp_per_ch  = h5_wf.max(axis=1) - h5_wf.min(axis=1)
nbr_local_idx  = np.array([int(np.where(ch_range == c)[0][0]) for c in h5_nbr])
bin_ptp_nbr    = (filt[:, nbr_local_idx].max(axis=0)
                  - filt[:, nbr_local_idx].min(axis=0))
calib = float(np.median(h5_ptp_per_ch / bin_ptp_nbr))
filt *= calib
print(f"calibration  bin → H5  (median PTP ratio on 10 neighbour ch) = {calib:.3f}")

# Shared per-spike offset based on the H5 waveform PTP — identical to the
# offset used by part-b's early plots, so the two plots line up vertically.
offset = float((h5_wf.max(axis=1) - h5_wf.min(axis=1)).max() * 1.05)
print(f"offset/ch = {offset:.1f}  (early-spike H5 PTP × 1.05)")

fig, ax = plt.subplots(figsize=(5, 9))
n_ch = ch_range.size
peak_idx = int(np.where(ch_range == peak_ch)[0][0])
# alpha fades linearly from 1.0 at the peak channel to ALPHA_EDGE at the
# top / bottom edge of the displayed window
ALPHA_EDGE = 0.25
max_dist = max(peak_idx, n_ch - 1 - peak_idx)
for i, ch in enumerate(ch_range):
    rel = abs(i - peak_idx) / max(max_dist, 1)
    alpha = 1.0 - (1.0 - ALPHA_EDGE) * rel
    color = "C3" if ch == peak_ch else "black"
    lw = 1.0 if ch == peak_ch else 0.7
    ax.plot(t_ms, filt[:, i] + i * offset, color=color, lw=lw,
            alpha=alpha, antialiased=True)

ax.set_xlim(t_ms[0], t_ms[-1])
ax.set_ylim(-offset, n_ch * offset)
ax.set_xlabel("Time relative to spike peak (ms)")
ax.set_ylabel("AP channel")
ax.set_yticks([i * offset for i in range(n_ch)])
tick_alphas = [1.0 - (1.0 - ALPHA_EDGE) * abs(i - peak_idx) / max(max_dist, 1)
               for i in range(n_ch)]
labels = ax.set_yticklabels([f"ch{c}" + ("*" if c == peak_ch else "")
                             for c in ch_range], fontsize=8)
for lab, a in zip(labels, tick_alphas):
    lab.set_alpha(a)
ax.tick_params(axis="y", length=0)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.set_title(
    f"dataset1_p1 — 300-sample raw window\n"
    f"spike at t = {anchor_t:.3f} s  (peak ch{peak_ch}*, amp = {amp[i_e]:.0f})"
)

fig.tight_layout()
fig.savefig(OUT, dpi=800, bbox_inches="tight")
preview = OUT.with_name(OUT.stem + "_preview.png")
fig.savefig(preview, dpi=150, bbox_inches="tight")
print(f"wrote {OUT}")
print(f"wrote {preview}")
