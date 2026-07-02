"""Channel × time plot — D1P1, 5 s window, all 384 AP channels, green→red
gradient over time. SVG output, big axis labels, no ticks.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from scipy.signal import butter, sosfiltfilt

BIN = Path("/scratch/ap7151/data/neurips-26-extra-motion/dataset1/p1_g0_t0.imec0.ap.bin")
OUT = Path("/scratch/ap7151/neurips-week/99_figures/fig1/part-a/d1p1_raw_5s_gradient.svg")

FS = 30000.0
N_CH_TOTAL = 385
N_AP = 384
START_S = 100.0
DUR_S = 5.0
HP_HZ, LP_HZ = 300.0, 6000.0
GAIN_UV_PER_BIT = 0.6e6 / 512 / 80

start_sample = int(START_S * FS)
n_samples = int(DUR_S * FS)

raw = np.memmap(BIN, dtype=np.int16, mode="r").reshape(-1, N_CH_TOTAL)
block = raw[start_sample : start_sample + n_samples, :N_AP].astype(np.float32) * GAIN_UV_PER_BIT
sos = butter(3, [HP_HZ, LP_HZ], btype="bandpass", fs=FS, output="sos")
filt = sosfiltfilt(sos, block, axis=0)

t_ms = np.arange(n_samples) / FS * 1000.0
mad = np.median(np.abs(filt - np.median(filt, axis=0, keepdims=True)), axis=0)
unit_uv = float(np.median(mad) * 1.4826)
offset = unit_uv * 6.0
print(f"unit noise = {unit_uv:.1f} µV   offset/ch = {offset:.1f} µV")

cmap = LinearSegmentedColormap.from_list("g2r", ["#2ca02c", "#d62728"])
DECIM = 5
t_seg = t_ms[::DECIM]
seg_t_mid = 0.5 * (t_seg[:-1] + t_seg[1:])
norm = plt.Normalize(t_ms[0], t_ms[-1])
seg_colors = cmap(norm(seg_t_mid))

fig, ax = plt.subplots(figsize=(22, 18))
for ch in range(N_AP):
    y = filt[::DECIM, ch] + ch * offset
    pts = np.column_stack([t_seg, y])
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, colors=seg_colors, linewidths=0.25,
                        antialiased=True, capstyle="butt")
    ax.add_collection(lc)

ax.set_xlim(t_ms[0], t_ms[-1])
ax.set_ylim(-offset, N_AP * offset)
ax.set_xlabel("Time (ms)", fontsize=22)
ax.set_ylabel("AP channel index (0 = tip)", fontsize=22)
ax.set_xticks([])
ax.set_yticks([])
ax.set_title(
    f"dataset1_p1 — 384 AP channels × {DUR_S:.1f} s "
    f"(start {START_S:.0f} s, BP {HP_HZ:.0f}–{LP_HZ:.0f} Hz, green→red)",
    fontsize=14,
)

sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
cbar = fig.colorbar(sm, ax=ax, fraction=0.015, pad=0.01)
cbar.set_label("Time (ms)")

# scale bar
sb_x0 = t_ms[-1] - 200
sb_y0 = -0.5 * offset
ax.plot([sb_x0, sb_x0 + 100], [sb_y0, sb_y0], color="k", lw=2)
ax.plot([sb_x0, sb_x0], [sb_y0, sb_y0 + 100], color="k", lw=2)
ax.text(sb_x0 + 50, sb_y0 - 0.2 * offset, "100 ms", ha="center", va="top", fontsize=9)
ax.text(sb_x0 - 5, sb_y0 + 50, "100 µV", ha="right", va="center", fontsize=9)

fig.tight_layout()
fig.savefig(OUT, bbox_inches="tight")           # vector SVG
preview = OUT.with_suffix(".png")
fig.savefig(preview, dpi=150, bbox_inches="tight")  # small preview PNG
print(f"wrote {OUT}")
print(f"wrote {preview}")
