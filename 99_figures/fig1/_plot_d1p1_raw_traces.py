"""Channel × time raw-trace plot for dataset1_p1.

Memmaps the SpikeGLX .ap.bin file, takes a 1-second window starting at
START_S, highpass-filters each channel, and stacks all 384 AP channels
as horizontal traces (channel index on y, time on x).
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt

BIN = Path("/scratch/ap7151/data/neurips-26-extra-motion/dataset1/p1_g0_t0.imec0.ap.bin")
OUT = Path("d1p1_raw_channel_time.png")

FS = 30000.0
N_CH_TOTAL = 385       # 384 AP + 1 sync
N_AP = 384
START_S = 100.0        # start 100 s in (skip transient)
DUR_S = 5.0            # 5 s window
HP_HZ = 300.0          # highpass cutoff
LP_HZ = 6000.0         # lowpass cutoff (matches H5 attrs)
GAIN_UV_PER_BIT = 0.6e6 / 512 / 80   # NP2 LSB → µV (range ±0.6 V, 10-bit per ADC, gain 80)

start_sample = int(START_S * FS)
n_samples = int(DUR_S * FS)

# memmap whole file as int16, then slice
raw = np.memmap(BIN, dtype=np.int16, mode="r")
raw = raw.reshape(-1, N_CH_TOTAL)
print(f"file shape (samples, channels) = {raw.shape}, total {raw.shape[0]/FS:.1f} s")

block = raw[start_sample : start_sample + n_samples, :N_AP].astype(np.float32)
block = block * GAIN_UV_PER_BIT  # → µV
print(f"block shape {block.shape}, range {block.min():.0f}..{block.max():.0f} µV (raw)")

sos = butter(3, [HP_HZ, LP_HZ], btype="bandpass", fs=FS, output="sos")
filt = sosfiltfilt(sos, block, axis=0)  # (n_samples, n_ap)
print(f"filtered std (median across ch) = {np.median(filt.std(axis=0)):.1f} µV")

t_ms = np.arange(n_samples) / FS * 1000.0

# vertical offset per channel — use a robust scale so spikes visually pop
mad = np.median(np.abs(filt - np.median(filt, axis=0, keepdims=True)), axis=0)
unit_uv = np.median(mad) * 1.4826
offset = unit_uv * 6.0  # ~6× noise std between channels
print(f"unit noise = {unit_uv:.1f} µV   offset/ch = {offset:.1f} µV")

fig, ax = plt.subplots(figsize=(22, 18))
for ch in range(N_AP):
    y = filt[:, ch] + ch * offset
    ax.plot(t_ms, y, color="black", lw=0.25, antialiased=True)

ax.set_xlim(t_ms[0], t_ms[-1])
ax.set_ylim(-offset, N_AP * offset)
ax.set_xlabel("Time (ms)")
ax.set_ylabel("AP channel index (0 = tip)")
ax.set_yticks(np.arange(0, N_AP, 32) * offset)
ax.set_yticklabels(np.arange(0, N_AP, 32))

ax.set_title(
    f"dataset1_p1 — raw AP traces, {N_AP} channels × {DUR_S:.2f} s "
    f"(start = {START_S:.0f} s, BP {HP_HZ:.0f}–{LP_HZ:.0f} Hz)"
)

# scale bar: 100 µV vertical, 100 ms horizontal, bottom-right
sb_x0 = t_ms[-1] - 200
sb_y0 = -0.5 * offset
ax.plot([sb_x0, sb_x0 + 100], [sb_y0, sb_y0], color="red", lw=2)
ax.plot([sb_x0, sb_x0], [sb_y0, sb_y0 + 100], color="red", lw=2)
ax.text(sb_x0 + 50, sb_y0 - 0.2 * offset, "100 ms", color="red", ha="center", va="top", fontsize=9)
ax.text(sb_x0 - 5, sb_y0 + 50, "100 µV", color="red", ha="right", va="center", fontsize=9)

fig.tight_layout()
fig.savefig(OUT, dpi=800, bbox_inches="tight")
print(f"wrote {OUT}")
preview = OUT.with_name(OUT.stem + "_preview.png")
fig.savefig(preview, dpi=150, bbox_inches="tight")
print(f"wrote {preview}")
