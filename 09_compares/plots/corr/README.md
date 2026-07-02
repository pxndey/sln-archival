# plots/corr — cross-method drift agreement

Quantifies how much the four localization methods (`SLN`,
`monopolar`, `CoM`, `grid conv`) agree on the DREDGE motion
estimate they each produce. All four methods feed an identical SI
DREDGE pass, so any disagreement is attributable to the localization
front-end alone.

The internal id `ours` in the npz files maps to the display label
`SLN` everywhere on the plots.

## Two metrics

### 1. Pairwise Pearson r

For one session and one pair of methods (A, B):

1. Load `Motion` displacement arrays of shape
   `(n_temporal_bins, n_spatial_bins)` from
   `09_compares/out/<stem>/<method>/motion/displacement_seg0.npy`.
2. Per spatial bin, Pearson r between the `(n_temporal_bins,)` time
   series of A and B.
3. Score = mean across spatial bins; spread = std across spatial bins.

### 2. Pairwise mean entropy (mutual information)

Same skeleton, but per spatial bin we estimate

    I(A; B) = H(A) + H(B) - H(A, B)

via 20-bin equal-width histograms over the displacement values.
Reported in nats. Score = mean across spatial bins; spread = std
across spatial bins.

Use Pearson when you want a scale-free linear-agreement number;
use MI when nonlinear or rank-only relationships matter.

## Per-pair color dict (single source of truth)

Defined in `09_compares/code/plots/_corr_style.py`, applied identically
on every bar plot and as cell-border accent on the heatmaps where
relevant.

| comparison              | color  | hex      |
|-------------------------|--------|----------|
| SLN  vs  monopolar      | red    | #d62728  |
| SLN  vs  CoM            | blue   | #1f77b4  |
| SLN  vs  grid conv      | green  | #2ca02c  |
| monopolar  vs  CoM      | orange | #ff7f0e  |
| monopolar  vs  grid conv| purple | #9467bd  |
| CoM  vs  grid conv      | brown  | #8c564b  |

Bar plots iterate the pairs in this exact order so the color of any
given comparison is the same across every dataset.

## Heatmap colormap & norm (single source of truth)

Also in `_corr_style.py`. The heatmaps use `magma_r` truncated to skip
the lightest 25% (so even mid-r cells read as colored), with a
piecewise-linear `FuncNorm` defined by `HEATMAP_NORM_STOPS`. Current
stops:

| r    | cmap pos | band of cmap |
|------|----------|--------------|
| 0.50 | 0.00     |              |
| 0.60 | 0.25     | 25% (light)  |
| 0.95 | 0.50     | 25% (mid)    |
| 1.00 | 1.00     | **50% (dark)** |

So the dense `[0.95, 1.0]` cluster spans the bottom-half... err the
*upper* half (darkest 50%) of the cmap, the rare outliers
(d3_p1 down to ~0.53) get the lighter band. To re-tune, edit one
tuple in `_corr_style.py` and re-run the two heatmap scripts; the
plot scripts only read the npz files.

## Files

```
plots/corr/
├── README.md
├── computed-vals/
│   ├── <stem>_corr.npz                  # 4x4 Pearson r + per-bin
│   └── <stem>_entropy.npz               # 4x4 MI + per-bin (nats)
├── heatmaps/
│   ├── <stem>_heatmap.{png,svg}         # per-session 4x4
│   └── grid_3x2_heatmap.{png,svg}       # 2x3 (rows=probes, cols=datasets)
└── bars/
    ├── <stem>_bars.{png,svg}            # per-session, 6 unique pairs (Pearson r)
    ├── grid_3x2_entropy_bars.{png,svg}  # 2x3 grid of pairwise MI bars
    └── pair_color_legend.{png,svg}      # standalone color legend
```

`<stem>` ∈ `{dataset1_p1, dataset1_p2, dataset2_p1, dataset2_p2,
dataset3_p1, dataset3_p2}`.

The 3×2 grid bar plot has only `dataset N` column titles by design —
no suptitle, axis labels, or y-tick labels — paired with the
standalone color legend.

## npz keys

### `<stem>_corr.npz`

| key               | dtype   | shape           |                                            |
|-------------------|---------|-----------------|--------------------------------------------|
| `methods`         | str     | `(4,)`          | order: ours, monopolar, com, grid_conv     |
| `corr_matrix`     | float64 | `(4, 4)`        | mean-over-spatial-bins Pearson r           |
| `corr_per_bin`    | float64 | `(4, 4, n_bin)` | per-spatial-bin Pearson r                  |
| `spatial_bins_um` | float64 | `(n_bin,)`      | DREDGE spatial bin centers, um             |
| `n_temporal_bins` | int64   | scalar          |                                            |

### `<stem>_entropy.npz`

| key               | dtype   | shape           |                                            |
|-------------------|---------|-----------------|--------------------------------------------|
| `methods`         | str     | `(4,)`          | order: ours, monopolar, com, grid_conv     |
| `mi_matrix`       | float64 | `(4, 4)`        | mean-over-spatial-bins MI [nats]           |
| `mi_per_bin`      | float64 | `(4, 4, n_bin)` | per-spatial-bin MI                          |
| `spatial_bins_um` | float64 | `(n_bin,)`      |                                            |
| `n_temporal_bins` | int64   | scalar          |                                            |
| `n_value_bins`    | int64   | scalar          | histogram bins per variable (default 20)   |

`methods[0]` is the internal id `ours`; the display label is `SLN`.

## Scripts (`09_compares/code/plots/`)

| script                          | purpose                                  |
|---------------------------------|------------------------------------------|
| `_corr_style.py`                | shared label + color + norm + cmap dict  |
| `compute_method_corr.py`        | populate `<stem>_corr.npz`               |
| `compute_method_entropy.py`     | populate `<stem>_entropy.npz`            |
| `plot_corr_heatmaps.py`         | per-session 4x4 heatmaps                 |
| `plot_corr_heatmaps_grid.py`    | 2x3 heatmap grid                         |
| `plot_corr_bars.py`             | per-session Pearson r horizontal bars    |
| `plot_entropy_bars_grid.py`     | 2x3 grid of MI bars + color legend       |

Run inside the singularity overlay:

```bash
singularity exec --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        python3 code/plots/compute_method_corr.py && \
        python3 code/plots/compute_method_entropy.py && \
        python3 code/plots/plot_corr_heatmaps.py && \
        python3 code/plots/plot_corr_heatmaps_grid.py && \
        python3 code/plots/plot_corr_bars.py && \
        python3 code/plots/plot_entropy_bars_grid.py"
```

The compute scripts are the only ones that touch `out/`; everything
else only reads `computed-vals/`, so re-styling plots is cheap.
