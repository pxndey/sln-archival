"""Shared display style for cross-method correlation plots.

Single source of truth so the heatmaps and bar plots stay in sync —
in particular so the per-pair color dict is identical across every
plot the user looks at.
"""

from __future__ import annotations

# Internal method ids match what is stored in the npz `methods` array.
INTERNAL_METHODS = ("ours", "monopolar", "com", "grid_convolution")

# Display labels (what shows up on every plot).
DISPLAY_LABEL = {
    "ours": "SLN",
    "monopolar": "monopolar",
    "com": "CoM",
    "grid_convolution": "grid conv",
}

# Canonical comparison order. Bars are drawn in this order on every plot
# so colors line up visually across datasets.
PAIR_ORDER = (
    ("ours", "monopolar"),
    ("ours", "com"),
    ("ours", "grid_convolution"),
    ("monopolar", "com"),
    ("monopolar", "grid_convolution"),
    ("com", "grid_convolution"),
)

# Per-comparison color dict. First two pairs are anchored to red / blue
# per the user's examples; the rest are well-separated tab10 picks.
PAIR_COLOR = {
    ("ours", "monopolar"):           "#d62728",  # red
    ("ours", "com"):                 "#1f77b4",  # blue
    ("ours", "grid_convolution"):    "#2ca02c",  # green
    ("monopolar", "com"):            "#ff7f0e",  # orange
    ("monopolar", "grid_convolution"): "#9467bd",  # purple
    ("com", "grid_convolution"):     "#8c564b",  # brown
}


def pair_label(a: str, b: str) -> str:
    return f"{DISPLAY_LABEL[a]}  vs  {DISPLAY_LABEL[b]}"


# Heatmap color norm: piecewise-linear with multiple stops so we can
# spend most of the (darker) cmap on the dense [0.95, 1.0] cluster while
# still giving the rare low-r outliers (e.g. d3_p1 down to ~0.53) their
# own visible band. Each entry is (data_value, cmap_position).
HEATMAP_NORM_STOPS = (
    (0.50, 0.00),
    (0.60, 0.25),
    (0.95, 0.50),
    (1.00, 1.00),
)
HEATMAP_VMIN = HEATMAP_NORM_STOPS[0][0]
HEATMAP_VMAX = HEATMAP_NORM_STOPS[-1][0]

HEATMAP_CMAP_BASE = "magma_r"
# Skip the lightest 25% of magma_r so even mid-r cells read as colored.
HEATMAP_CMAP_LO = 0.25
HEATMAP_CMAP_HI = 1.0


def heatmap_cmap():
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    base = plt.get_cmap(HEATMAP_CMAP_BASE)
    return LinearSegmentedColormap.from_list(
        f"{HEATMAP_CMAP_BASE}_trunc",
        base(np.linspace(HEATMAP_CMAP_LO, HEATMAP_CMAP_HI, 256)),
    )


# Backwards-compat alias used by older imports.
HEATMAP_CMAP = HEATMAP_CMAP_BASE


def heatmap_norm():
    import numpy as np
    from matplotlib.colors import FuncNorm
    vs = np.array([s[0] for s in HEATMAP_NORM_STOPS])
    cs = np.array([s[1] for s in HEATMAP_NORM_STOPS])

    def fwd(x):
        return np.interp(x, vs, cs)

    def inv(y):
        return np.interp(y, cs, vs)

    return FuncNorm((fwd, inv), vmin=HEATMAP_VMIN, vmax=HEATMAP_VMAX)


def heatmap_cbar_ticks():
    # Anchor a tick at every breakpoint so the piecewise structure is
    # legible from the colorbar alone.
    return [v for v, _ in HEATMAP_NORM_STOPS]
