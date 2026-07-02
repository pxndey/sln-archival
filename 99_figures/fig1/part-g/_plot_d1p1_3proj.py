"""xy, yz, zx spike-localization scatters for one 1-s time bin — D1P1.

Generates two sets of plots in the same 1 s window (part-c t_0):
  •  d1p1_{xy,yz,zx}.png         — RowCol model GL
                                    (`05_proposed/misc/cache/baseline_GL__*.npy`)
  •  true_d1p1_{xy,yz,zx}.png    — H5 monopolar  (`xyz_global`)
"""
from pathlib import Path
import h5py
import numpy as np
import matplotlib.pyplot as plt

H5      = Path("/scratch/ap7151/neurips-week/01_localization/h5/dataset1_p1.h5")
GL_NPY  = Path("/scratch/ap7151/neurips-week/05_proposed/misc/cache/baseline_GL__dataset1_p1.npy")
OUT_DIR = Path("/scratch/ap7151/neurips-week/99_figures/fig1/part-g")

DOT_COLOR = "black"

with h5py.File(H5, "r") as f:
    fs  = float(f.attrs["fs"])
    si  = f["sample_index"][:]
    amp = f["amplitude"][:]
    xyz_true = f["xyz_global"][:]   # closed-form monopolar fit

xyz_rowcol = np.load(GL_NPY)
assert xyz_rowcol.shape[0] == si.shape[0] == xyz_true.shape[0], \
    "row count mismatch between H5 and cache"

t_s = si / fs

# t_0 window: 1 s centred on the highest-amplitude early spike (same as part-c).
early_pool = np.where(t_s < 30.0)[0]
i_e = int(early_pool[np.argmin(amp[early_pool])])
te = t_s[i_e]
WIN_S = 1.0
half = WIN_S / 2.0
mask = (t_s >= te - half) & (t_s <= te + half)
print(f"window [{te-half:.2f}, {te+half:.2f}] s   n={int(mask.sum())} spikes")


def _tight_lim(arr, low=1.0, high=99.0, margin=0.05):
    lo, hi = np.percentile(arr, [low, high])
    span = max(hi - lo, 1e-3)
    return lo - margin * span, hi + margin * span


def render(a, b, name_a, name_b, src_label, out_path, figsize):
    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(a, b, s=4, c=DOT_COLOR, alpha=0.55, linewidths=0)
    ax.set_xlabel(f"{name_a} (µm)")
    ax.set_ylabel(f"{name_b} (µm)")
    ax.set_title(f"{name_a}-{name_b}   {src_label}   "
                 f"[{te-half:.2f}, {te+half:.2f}] s   n = {int(mask.sum())}",
                 fontsize=10)
    ax.set_xlim(*_tight_lim(a))
    ax.set_ylim(*_tight_lim(b))
    fig.tight_layout()
    fig.savefig(out_path, dpi=800, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


def render_set(xyz, prefix, src_label):
    x, y, z = xyz[mask, 0], xyz[mask, 1], xyz[mask, 2]
    render(x, y, "x", "y", src_label, OUT_DIR / f"{prefix}d1p1_xy.png", (4, 10))
    render(y, z, "y", "z", src_label, OUT_DIR / f"{prefix}d1p1_yz.png", (10, 4))
    render(z, x, "z", "x", src_label, OUT_DIR / f"{prefix}d1p1_zx.png", (5, 5))


render_set(xyz_rowcol, prefix="",      src_label="RowCol GL")
render_set(xyz_true,   prefix="true_", src_label="H5 monopolar")
