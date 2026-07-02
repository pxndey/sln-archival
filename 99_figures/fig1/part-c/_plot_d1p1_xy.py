"""xy localizations of D1P1 spikes in 1-s windows around the part-b anchors.

Positions come from `baseline_GL__dataset1_p1.npy` (one (x, y, z) row per
spike, aligned to the H5 row order). Sample indices and amplitudes are
still pulled from the H5 to define the windows and anchor picks.

Four panels around the early/late anchors:
  t_0    — [t_e - 0.5,  t_e + 0.5]    green
  t_1    — [t_e + 0.5,  t_e + 1.5]    slightly lighter green
  t_T    — [t_l - 0.5,  t_l + 0.5]    red
  t_T-1  — [t_l - 1.5,  t_l - 0.5]    slightly lighter red

(t_e ≈ 11.46 s, t_l ≈ 1930.22 s — same anchors as part-b.)
"""
from pathlib import Path
import h5py
import numpy as np
import matplotlib.pyplot as plt

H5 = Path("/scratch/ap7151/neurips-week/01_localization/h5/dataset1_p1.h5")
XYZ_NPY = Path("/scratch/ap7151/neurips-week/05_proposed/misc/cache/baseline_GL__dataset1_p1.npy")
OUT_DIR = Path("/scratch/ap7151/neurips-week/99_figures/fig1/part-c")

GREEN_T0 = "#2ca02c"
GREEN_T1 = "#52bf52"   # a smidge lighter
RED_TT = "#d62728"
RED_TTm1 = "#e85a5b"   # a smidge lighter
WIN_S = 1.0

with h5py.File(H5, "r") as f:
    fs = float(f.attrs["fs"])
    si = f["sample_index"][:]
    amp = f["amplitude"][:]

xyz = np.load(XYZ_NPY)
assert xyz.shape[0] == si.shape[0], (
    f"row count mismatch: npy {xyz.shape[0]} vs H5 {si.shape[0]}"
)

t_s = si / fs
early_pool = np.where(t_s < 30.0)[0]
late_pool = np.where(t_s > t_s.max() - 30.0)[0]
i_e = int(early_pool[np.argmin(amp[early_pool])])
i_l = int(late_pool[np.argmin(amp[late_pool])])
te, tl = t_s[i_e], t_s[i_l]

half = WIN_S / 2.0
WINDOWS = [
    ("t_0",   te - half,         te + half,         GREEN_T0),
    ("t_1",   te + half,         te + half + WIN_S, GREEN_T1),
    ("t_T",   tl - half,         tl + half,         RED_TT),
    ("t_T-1", tl - half - WIN_S, tl - half,         RED_TTm1),
]

# shared limits across all four panels
all_x, all_y = [], []
for _, t0, t1, _ in WINDOWS:
    m = (t_s >= t0) & (t_s <= t1)
    all_x.append(xyz[m, 0]); all_y.append(xyz[m, 1])
xs, ys = np.concatenate(all_x), np.concatenate(all_y)
xlim = (xs.min() - 10, xs.max() + 10)
ylim = (ys.min() - 30, ys.max() + 30)


def render(label, t0, t1, color):
    m = (t_s >= t0) & (t_s <= t1)
    fig, ax = plt.subplots(figsize=(4, 10))
    ax.scatter(xyz[m, 0], xyz[m, 1], s=4, c=color, alpha=0.4, linewidths=0)
    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm) — depth along shank")
    ax.set_title(f"{label}   [{t0:.2f}, {t1:.2f}] s   n = {m.sum()}",
                 color=color, fontsize=10)
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    out = OUT_DIR / f"d1p1_xy_{label}.png"
    fig.savefig(out, dpi=800, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}   n={m.sum()}")


for label, t0, t1, color in WINDOWS:
    render(label, t0, t1, color)
