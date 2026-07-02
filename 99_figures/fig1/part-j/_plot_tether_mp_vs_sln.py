"""SLN vs MP tether scatter — D1P1.

Three plots (one per axis x/y/z): scatter of SLN-predicted GL against the
monopole (MP) baseline from the H5, with the y = x diagonal and the
per-axis RMSE in the title. Points are colour-coded by spike time
(green = start of recording → red = end), matching the rest of fig1.

  MP   = H5 'xyz_global'                         (closed-form monopole fit)
  SLN  = inference/dataset1_p1/gl_sln.npy        (RowCol model forward output)
"""
from pathlib import Path
import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib import cm

H5       = Path("/scratch/ap7151/neurips-week/01_localization/h5/dataset1_p1.h5")
SLN_NPY  = Path("/scratch/ap7151/neurips-week/05_proposed/inference/dataset1_p1/gl_sln.npy")
TIME_NPY = Path("/scratch/ap7151/neurips-week/05_proposed/inference/dataset1_p1/time_s.npy")
OUT_DIR  = Path("/scratch/ap7151/neurips-week/99_figures/fig1/part-j")

with h5py.File(H5, "r") as f:
    mp = f["xyz_global"][:]                     # (N, 3) monopole
sln    = np.load(SLN_NPY)                       # (N, 3) SLN
time_s = np.load(TIME_NPY)                      # (N,)
assert mp.shape == sln.shape, (mp.shape, sln.shape)
assert time_s.shape[0] == mp.shape[0]
print(f"loaded {mp.shape[0]:,} spikes  t ∈ [{time_s.min():.1f}, {time_s.max():.1f}] s")

CMAP = LinearSegmentedColormap.from_list("g2r", ["#2ca02c", "#d62728"])
NORM = Normalize(vmin=time_s.min(), vmax=time_s.max())

# subsample for clean rendering
rng = np.random.default_rng(0)
N_SUB = min(500_000, mp.shape[0])
idx = rng.choice(mp.shape[0], size=N_SUB, replace=False)


def _tight_lim(arr, low=0.5, high=99.5, margin=0.03):
    lo, hi = np.percentile(arr, [low, high])
    span = max(hi - lo, 1e-3)
    return lo - margin * span, hi + margin * span


def render(axis_idx, name, out_path):
    a = mp[idx,  axis_idx]
    b = sln[idx, axis_idx]
    t = time_s[idx]

    # plot in time order so later (red) points draw on top of earlier (green)
    order = np.argsort(t)
    a, b, t = a[order], b[order], t[order]

    rmse_full = float(np.sqrt(np.mean((sln[:, axis_idx] - mp[:, axis_idx]) ** 2)))

    lo = min(_tight_lim(a)[0], _tight_lim(b)[0])
    hi = max(_tight_lim(a)[1], _tight_lim(b)[1])

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    sc = ax.scatter(a, b, s=0.6, c=t, cmap=CMAP, norm=NORM,
                    alpha=0.2, linewidths=0, rasterized=True)
    ax.plot([lo, hi], [lo, hi], color="black", lw=1.0, ls="--",
            label="y = x", zorder=3)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"MP  {name}  (µm)", fontsize=22)
    ax.set_ylabel(f"SLN  {name}  (µm)", fontsize=22)
    ax.legend(loc="upper left", fontsize=9, framealpha=0.9)

    cbar = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("Time (s)")
    cbar.set_alpha(1.0)

    fig.tight_layout()
    fig.savefig(out_path, dpi=800, bbox_inches="tight")
    svg_path = out_path.with_suffix(".svg")
    fig.savefig(svg_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}   RMSE = {rmse_full:.2f}")
    print(f"wrote {svg_path}")


render(0, "x", OUT_DIR / "d1p1_tether_x.png")
render(1, "y", OUT_DIR / "d1p1_tether_y.png")
render(2, "z", OUT_DIR / "d1p1_tether_z.png")
