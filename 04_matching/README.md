# 04_matching — point-cloud ICP drift correction for AL032

Within-recording (per-second) and cross-recording (between H5s) ICP drift
correction on the AL032 H5s in `/scratch/ap7151/neurips-week/01_localization/h5/`.
Lifted from tjv235's `zigzag/` pipeline at
`/scratch/ap7151/tjv235-paths/zigzag/` and refactored to consume the source
H5s directly — no chunked-copy step, no DREDge dependency.

## Inputs

12 plain `AL032_*.h5` files (chronological), reference = `AL032_2019-11-21`
(session 0). Per the project convention, the `manual_AL032_*.h5` curated
variants are **not** consumed by this pipeline — only the plain auto-curated
files. Per-recording spike counts and durations:

| # | recording_stem | N spikes | duration (s) |
|---|---|---|---|
| 0 | AL032_2019-11-21 (ref) | 2,939,317 | 1,760 |
| 1 | AL032_2019-11-22 | 3,070,868 | 1,917 |
| 2 | AL032_2019-12-03 | — | 2,420 |
| 3 | AL032_2019-12-13 | — | 2,272 |
| 4 | AL032_2020-01-07 | — | 2,285 |
| 5 | AL032_2020-01-16 | — | 2,121 |
| 6 | AL032_2020-02-04 | — | 2,381 |
| 7 | AL032_2020-02-19 | 4,384,653 | 2,367 |
| 8 | AL032_2020-03-06 | — | 2,415 |
| 9 | AL032_2020-03-19 | — | 2,713 |
| 10 | AL032_2020-03-31 | — | 2,285 |
| 11 | AL032_2020-06-03 | — | 2,205 |

`fs = 30 kHz`. Bin size for ICP / per-bin transforms = 1 s (configurable
via `--chunk-size-s`).

## Why no `make_chunked_copy.py`

tjv235's pipeline pre-builds a sorted-by-time copy of the H5 with extra
`session_id` / `session_starts` / `session_ends` datasets — a 50 GB rewrite
per recording. Our AL032 H5s are **already sorted by `sample_index`** and
have every required field, so we compute `session_id` / starts / ends in
memory each run from `sample_index // (fs * chunk_s)`. See `h5_index.py`.

Memory budget per recording: <250 MB regardless of source-file size, because
we only ever load the small per-spike scalar fields (`xyz_global_tpca`,
`alpha_tpca`, `sample_index`, `ks_cluster_id`, `amplitude`).

## Pipeline overview

```
within-recording 2D ICP             → per-second Δy traces (anchor + sliding)
within-recording 3D 5-family fit    → per-bin 4×4 transforms (5 families)
cross-recording 2D translation      → bin-0 → ref bin-0 (Δx, Δy)
cross-recording 3D 5-family fit     → bin-0 → ref bin-0 (4×4, 5 families)
compose_transforms                  → bin-to-global 2D translation per spike
benchmark                           → raster-stability metrics per method
```

Each stage's outputs are consumed downstream — within-recording 2D feeds
within-recording 3D as a seed, and cross-recording 2D feeds cross-recording
3D as a seed.

## Code

### Shared modules

| file | purpose |
|---|---|
| `h5_index.py` | `compute_session_index(h5, chunk_size_s)` → `{session_starts, session_ends, n_sessions, fs, chunk_samples, N, session_id}`. Computed in-memory from `sample_index`; asserts monotonicity. |
| `icp_core.py` | `session_points`, `icp_translation` — 2D weighted-mean translation ICP primitives factored from tjv235's `icp_session_alignment.py`. |
| `icp_apply.py` | `load_matrices(json, family)`, `apply_per_bin(xyz, sid, anchor, Hs, n_bins)`, `transform_points(P, H)` — applies 4×4 per-bin transforms to spike xyz. Verbatim port of tjv235's `motion_estimation/icp_apply.py`. |
| `transforms_icp_lib/fit_3d.py` | Closed-form solvers for 5 transformation families (translation / rigid / similarity / affine / projective), each returning a 4×4 homogeneous matrix. Vendored from tjv235. |
| `transforms_icp_lib/metrics.py` | `all_metrics(A, B, B_after)` → rmse_before/after, mae, improvement_percent, per-axis breakdowns. Vendored from tjv235. |

### Within-recording

| file | purpose | inputs | outputs |
|---|---|---|---|
| `icp_within_recording.py` | Per-second 2D ICP, anchor + sliding modes. Replicates tjv235's `icp_session_alignment.py`. | `--h5`, `--mode {anchor,sliding,both}`, `--chunk-size-s`, `--out-dir`, `--alpha-pct` | `icp_anchor_metrics.csv`, `icp_sliding_metrics.csv`, `figures/icp_{anchor,sliding}.png` |
| `transforms_icp.py` | Per-bin 3D Kabsch ICP + 5-family closed-form fit on cluster centroids. Optionally seeds with within-recording 2D `ty_um`. | `--h5`, `--anchor-bin`, `--out-dir`, `--init-from-2d-icp`, `--family` (all 5 fitted) | `pairwise_transform_matrices.json`, `pairwise_transform_summary.csv`, `transform_diagnostics.json` |
| `anchor_tracks.py` | Pick N depth peaks of bin-0 alpha-weighted profile, follow them across bins via 2D ICP `ty_um`. | `--h5`, `--anchor-csv`, `--out-dir`, `--n-anchors` | `anchor_tracks.png` |

### Cross-recording

| file | purpose | inputs | outputs |
|---|---|---|---|
| `icp_cross_recording.py` | 2D translation ICP between bin-0 spike clouds of ref and each other H5. | `--ref-h5`, `--other-h5 [...]`, `--out-dir` | `cross_recording_alignment.csv` (one row per other) |
| `icp_cross_recording_3d.py` | 3D Kabsch ICP + 5-family fit between bin-0 cluster-centroid clouds. ICP NN correspondences become the cross-recording cluster pairing (since `ks_cluster_id` is NOT shared between H5s). Optionally seeded by `cross_recording_alignment.csv`. | `--ref-h5`, `--other-h5 [...]`, `--out-dir`, `--init-from-2d-csv` | `<other>/pairwise_transform_matrices.json`, `<other>/correspondences.csv`, `<other>/transform_diagnostics.json`, `cross_recording_3d_summary.csv` |
| `compose_transforms.py` | Sums within-recording per-bin 2D translation + cross-recording bin-0 2D translation into a single bin-to-global translation per (recording, bin). Valid because both legs are pure translations. | `--within-root`, `--cross-csv`, `--out` | `bin_to_global.csv` |

### Benchmark

| file | purpose | inputs | outputs |
|---|---|---|---|
| `benchmark.py` | Per-recording raster-stability benchmark. Ports `adjacent_ncc`, `per_band_y_std`, `per_frame_corr_to_ref`, `make_raster` from tjv235's `motion_estimation/{benchmark.py,benchmark_icp.py}`. Scores raw / within_rigid / within_affine / within_affine+cross_affine on (Y, T) raster of α-log-weighted spike depths. | `--h5`, `--within-json`, `--cross-json` (optional), `--out-dir`, `--n-bands`, `--alpha-pct` | `benchmark_metrics.csv`, `benchmark_metrics.json`, `benchmark_methods_compare.png`, `benchmark_pearson_curves.png` |

Aggregate at `results/benchmark/overview.csv` (long-form: one row per
`(recording, method)` with `ncc_adjacent_frames`, `pearson_to_ref_mean`,
`pearson_to_ref_median`, `band_std_median`, `band_std_mean`).

### Plot scripts

| file | purpose |
|---|---|
| `plot_xy_scatter.py` | 4×3 grid of TPCA (x, y) scatter, one panel per recording, colored by `log10(|α|+1)`. |
| `plot_depth_vs_time.py` | 12-panel column of TPCA depth-vs-time scatter, one row per recording. |
| `plot_corrected_raster.py` | 3-panel pre / rigid / affine depth-vs-time raster heatmap with per-cluster centroid overlays at highlighted bins. Port of tjv235's `motion_estimation/plot_corrected_raster.py`. |
| `plot_anchor_tracks_icp.py` | 3-panel pre / rigid / affine anchor-tracks plot with same-color tracks across panels. 4 anchors by default, 200k subsample, n_anchors in title. Port of tjv235's `motion_estimation/plot_anchor_tracks_icp.py`. |
| `generate_fig02.py` | Within-recording analogue of `/scratch/ap7151/neurips/08_learn-transform/code/generate_fig02.py`. 1×3 grid: pre-T / post-T / overlay for one (anchor_bin, other_bin, family). Matched clusters via shared `ks_cluster_id`. Single-color scheme (anchor blue, target orange, unmatched grey). Emits `<plot>.metrics.csv`. |
| `generate_fig02_cross.py` | Cross-recording variant of fig02. Matched clusters via ICP NN correspondences (no UnitMatch). Same single-color scheme. Emits `<plot>.metrics.csv`. |
| `plot_2x2_depth_v_time.py` | Concatenated 2-panel depth-vs-time figure: top = raw rasters of two recordings side-by-side (vertical separator); bottom = same after within + cross corrections. Highlights only the **most-moved** and **least-moved** matched cluster pairs (red / green) by `dist_pre_um` between bin-0 cluster centroids; rest grey. |
| `plot_transforms_icp.py` | (legacy / abandoned) Per-family box plots and bar charts of `transforms_icp.py` summary CSV. User found these "useless" — kept on disk for reference but not part of the active workflow. |

### SLURM wrappers

All under `slurm/`. Each `--export`s `H5` and `OUT_DIR` (and other knobs)
and `mkdir -p`s `/scratch/ap7151/neurips-week/slurm_logs/` for `.out` /
`.err`. Account: `torch_pr_60_general` by default; pass
`--account=torch_pr_62_tandon_priority` to use the priority queue.

| sbatch | runs | typical wall |
|---|---|---|
| `icp_within_recording.sbatch` | `icp_within_recording.py` | ~25–40 s |
| `icp_cross_recording.sbatch` | `icp_cross_recording.py` (all 11 others in one job) | ~5–15 s |
| `compose_transforms.sbatch` | `compose_transforms.py` | ~5 s |
| `transforms_icp.sbatch` | `transforms_icp.py` | ~15 s per recording |
| `anchor_tracks.sbatch` | `anchor_tracks.py` | ~5 min |
| `anchor_tracks_icp.sbatch` | `plot_anchor_tracks_icp.py` only | ~25 s per recording |
| `correction_plots.sbatch` | `plot_corrected_raster.py` + `plot_anchor_tracks_icp.py` | ~60–500 s per recording |

`icp_cross_recording_3d.py`, `benchmark.py`, `compose_transforms.py`, and
the fig02 / 2×2 / overview plot scripts run inline via singularity (per
project convention for plain plots / fast scripts).

## Plots produced

All figures live under `results/`. Saved at `dpi=800`. Counts indicate
how many copies exist on disk (one per recording unless noted).

### Per-recording within-session

| path | what | count |
|---|---|---|
| `within/<stem>/figures/icp_anchor.png` | 3-panel: per-second Δy, Δx, RMSE vs session 0 | 12 |
| `within/<stem>/figures/icp_sliding.png` | same panels for sliding mode (per-step + cumulative) | 12 |
| `anchors/<stem>/anchor_tracks.png` | 8 depth-anchor tracks (250k bg subsample) followed across bins via 2D ICP Δy | 12 |

### Per-recording 3D-transform diagnostics

| path | what | count |
|---|---|---|
| `transforms_icp/<stem>/figures/raster_pre_rigid_affine.png` | 3-panel pre / rigid / affine depth-vs-time **raster heatmap** with per-cluster centroid overlays at bins 0, 580, 1500 | 12 |
| `transforms_icp/<stem>/figures/anchor_tracks_pre_rigid_affine.png` | 3-panel pre / rigid / affine anchor-tracks scatter (4 anchors, 200k subsample) | 12 |
| `transforms_icp/<stem>/figures/fig02_affine_anchor0_other1500.png` | fig02 within (bin 0 → bin 1500), `--family affine`, single-color scheme; matched ks clusters connected by lines | 12 |
| `transforms_icp/<stem>/figures/fig02_affine_anchor0_other1500.metrics.csv` | per-cluster pre/post 3D positions + dist_pre/post µm | 12 |
| `transforms_icp/AL032_2019-11-21/figures/family_{distributions,success_counts}.png`, `per_bin_improvement.png` | (legacy boxplots — abandoned) | 1 each |

### Per-recording benchmark

| path | what | count |
|---|---|---|
| `benchmark/<stem>/benchmark_methods_compare.png` | 3-panel horizontal bar chart: NCC adjacent / Pearson r to ref / band y-std median, raw vs within_rigid vs within_affine vs within_affine+cross_affine | 12 |
| `benchmark/<stem>/benchmark_pearson_curves.png` | per-frame Pearson r curves (α=0.5) per method + dashed horizontal time-average line per method (α=1.0); ylim auto-zoomed to data range ± 0.02 | 12 |

### Cross-recording

| path | what | count |
|---|---|---|
| `cross/figures/cross_alignment.png` | 3-panel horizontal bar chart of Δy / Δx / RMSE per recording vs ref bin-0 (2D translation only) | 1 |
| `cross_recording_3d/<other>/fig02_affine.png` | fig02 cross — ref bin 0 vs other bin 0 pre/post affine, matched clusters via ICP NN correspondences | 11 |
| `cross_recording_3d/<other>/fig02_affine.metrics.csv` | per-cluster pre/post 3D positions + dist_pre/post µm (using ICP NN pairing) | 11 |
| `cross_recording_3d/figures_2x2/depth_v_time_2x2_AL032_2019-11-21_vs_<other>.png` | concatenated 2-panel raster: top raw\|raw, bottom corrected\|corrected; most-moved (red) and least-moved (green) cluster pairs highlighted | 2 (sessions 0 vs 1, 0 vs 7) |

### Cross-recording / multi-recording overview

| path | what | count |
|---|---|---|
| `overview/xy_scatter.png` | 4×3 grid of TPCA (x, y) scatter, one panel per recording, colored by `log10(|α|+1)` | 1 |
| `overview/depth_vs_time.png` | 12-panel column of TPCA depth-vs-time scatter | 1 |

## Per-recording CSVs / JSONs

| path | rows | columns |
|---|---|---|
| `within/<stem>/icp_anchor_metrics.csv` | 1 + n_sessions | session, n_pts, n_pairs, n_iter, tx_um, ty_um, rmse_um |
| `within/<stem>/icp_sliding_metrics.csv` | 1 + n_sessions | + cum_tx_um, cum_ty_um |
| `transforms_icp/<stem>/pairwise_transform_summary.csv` | 1 + 5 × (n_sessions − 1) | source, source_idx, anchor, family, n_matched, n_icp_iters, rmse_before, rmse_after, mae_*, median_*, mae_x/y/z_*, delta_rmse, improvement_um, improvement_percent, well_conditioned, improved, invalid, ... |
| `transforms_icp/<stem>/pairwise_transform_matrices.json` | — | `{anchor, matrix_shape: [4,4], pairs: {bin_j: {family: 4×4}}}` |
| `cross/cross_recording_alignment.csv` | 1 + 12 (incl. ref↔ref zero) | ref_h5, other_h5, n_pts_ref, n_pts_other, n_pairs, n_iter, tx_um, ty_um, rmse_um |
| `cross_recording_3d/<other>/pairwise_transform_matrices.json` | — | `{anchor_h5, other_h5, matrix_shape, n_matched, icp_residual_rmse_um, n_icp_iters, families: {fam: 4×4}}` |
| `cross_recording_3d/<other>/correspondences.csv` | 1 + n_matched | cluster_id_ref, cluster_id_other, dist_um |
| `cross_recording_3d/cross_recording_3d_summary.csv` | 1 + 5 × 11 | other_h5, other_stem, family, n_matched, icp_residual_rmse_um, rmse_before/after, ..., improvement_percent, ... |
| `composed/bin_to_global.csv` | 1 + 27,141 | recording_h5, recording_stem, bin, tx_within_um, ty_within_um, rmse_within_um, tx_cross_um, ty_cross_um, rmse_cross_um, tx_um_to_global, ty_um_to_global |
| `benchmark/<stem>/benchmark_metrics.csv` | long-form | method, metric, band, y_lo, y_hi, std, range |
| `benchmark/<stem>/benchmark_metrics.json` | — | structured per-method dict (incl. `per_band_y_std_um` list) |
| `benchmark/overview.csv` | 1 + 47 | recording, method, ncc_adjacent_frames, pearson_to_ref_mean/median, band_std_median/mean |
| `fig02_metrics_overview.csv` | 1 + 23 | mode {cross,within}, recording, family, n_matched, median_dist_pre_um, median_dist_post_um, mean_dist_pre_um, mean_dist_post_um, improvement_um |

## End-to-end run order

```bash
H5_DIR=/scratch/ap7151/neurips-week/01_localization/h5
CODE=/scratch/ap7151/neurips-week/04_matching
ACCT=torch_pr_62_tandon_priority

# 1. within-recording 2D ICP (per-second Δy)
for f in $H5_DIR/AL032_*.h5; do
    sbatch --account=$ACCT \
           --export=ALL,H5=$f,OUT_DIR=$CODE/results/within/$(basename $f .h5),MODE=both \
           slurm/icp_within_recording.sbatch
done

# 2. within-recording 3D 5-family fit (seeded from step 1)
for f in $H5_DIR/AL032_*.h5; do
    stem=$(basename $f .h5)
    sbatch --account=$ACCT \
           --export=ALL,H5=$f,OUT_DIR=$CODE/results/transforms_icp/$stem,\
INIT_2D_CSV=$CODE/results/within/$stem/icp_anchor_metrics.csv \
           slurm/transforms_icp.sbatch
done

# 3. cross-recording 2D translation between bin-0 clouds
sbatch --account=$ACCT \
       --export=ALL,REF_H5=$H5_DIR/AL032_2019-11-21.h5,\
OTHER_H5_GLOB="$H5_DIR/AL032_2019-11-22.h5 ... $H5_DIR/AL032_2020-06-03.h5",\
OUT_DIR=$CODE/results/cross \
       slurm/icp_cross_recording.sbatch

# 4. cross-recording 3D 5-family fit (seeded from step 3) — inline
singularity exec --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && cd $CODE && \
        python3 icp_cross_recording_3d.py \
            --ref-h5 $H5_DIR/AL032_2019-11-21.h5 \
            --other-h5 $H5_DIR/AL032_2019-11-22.h5 ... \
            --out-dir results/cross_recording_3d \
            --init-from-2d-csv results/cross/cross_recording_alignment.csv"

# 5. composed bin_to_global.csv
sbatch --account=$ACCT slurm/compose_transforms.sbatch

# 6. per-recording raster-stability benchmark — inline
for f in $H5_DIR/AL032_*.h5; do
    stem=$(basename $f .h5)
    cross_arg=""
    [ -f $CODE/results/cross_recording_3d/$stem/pairwise_transform_matrices.json ] && \
        cross_arg="--cross-json $CODE/results/cross_recording_3d/$stem/pairwise_transform_matrices.json"
    singularity exec ... python3 benchmark.py \
        --h5 $f \
        --within-json $CODE/results/transforms_icp/$stem/pairwise_transform_matrices.json \
        $cross_arg \
        --out-dir $CODE/results/benchmark/$stem
done

# 7. plot fanouts (all inline, fast)
#    plot_xy_scatter.py → results/overview/xy_scatter.png
#    plot_depth_vs_time.py → results/overview/depth_vs_time.png
#    generate_fig02.py × 12 → transforms_icp/<stem>/figures/fig02_affine_*.png
#    generate_fig02_cross.py × 11 → cross_recording_3d/<other>/fig02_affine.png
#    plot_2x2_depth_v_time.py → cross_recording_3d/figures_2x2/depth_v_time_2x2_*.png
```

Steps 1–4 are independent of each other except that step 2 uses step 1's
output as a seed and step 4 uses step 3's. Step 5 is a tiny join. Step 6
is independent of step 5 (the benchmark consumes step-2 + step-4 outputs
directly). Step 7 plots can run any time after their respective data
sources exist.

## Output directory layout

```
/scratch/ap7151/neurips-week/04_matching/
  README.md                                    (this file)
  *.py                                         (all code at top level)
  transforms_icp_lib/{__init__,fit_3d,metrics}.py
  slurm/*.sbatch
  results/
    within/<stem>/                             (12 dirs)
      icp_anchor_metrics.csv                   (1 + n_sessions rows)
      icp_sliding_metrics.csv
      figures/
        icp_anchor.png
        icp_sliding.png
    transforms_icp/<stem>/                     (12 dirs)
      pairwise_transform_matrices.json
      pairwise_transform_summary.csv
      transform_diagnostics.json
      figures/
        raster_pre_rigid_affine.png
        anchor_tracks_pre_rigid_affine.png
        fig02_affine_anchor0_other1500.png
        fig02_affine_anchor0_other1500.metrics.csv
    anchors/<stem>/anchor_tracks.png           (12)
    cross/
      cross_recording_alignment.csv            (1 + 12 rows)
      figures/cross_alignment.png
    cross_recording_3d/                        (11 non-ref subdirs + ...)
      <other_stem>/
        pairwise_transform_matrices.json
        correspondences.csv                    (cluster_id_ref, cluster_id_other, dist_um)
        transform_diagnostics.json
        fig02_affine.png
        fig02_affine.metrics.csv
      cross_recording_3d_summary.csv
      figures_2x2/
        depth_v_time_2x2_AL032_2019-11-21_vs_<other>.png
    benchmark/<stem>/                          (12 dirs)
      benchmark_metrics.csv
      benchmark_metrics.json
      benchmark_methods_compare.png
      benchmark_pearson_curves.png
    benchmark/overview.csv                     (1 + 47 rows)
    composed/bin_to_global.csv                 (1 + 27,141 rows)
    overview/                                  (multi-recording overviews)
      xy_scatter.png
      depth_vs_time.png
    fig02_metrics_overview.csv                 (1 + 23 rows; per-figure metrics)
```

Plot count by category: 24 within (icp_anchor + icp_sliding × 12), 12
anchor_tracks, 36 transforms_icp diagnostics (raster + anchor_tracks_icp +
fig02 within × 12), 24 benchmark (compare + pearson curves × 12), 1 cross
alignment, 11 fig02 cross, 2 figures_2x2, 2 overviews. **~115 PNGs total.**

## Findings

### Cross-recording 3D affine — drift correction is large

Median pairwise centroid distance, ref bin-0 vs other bin-0, 11
non-ref recordings (n_matched = ICP NN cluster pairs):

| recording | n_matched | median dist_pre (µm) | median dist_post (µm) | improvement (µm) |
|---|---|---|---|---|
| 2019-11-22 | 117 | 22.4 | 20.7 | 1.7 |
| 2019-12-03 | 112 | 32.4 | 19.6 | 12.8 |
| 2019-12-13 | 113 | 34.7 | 21.1 | 13.6 |
| 2020-01-07 | 142 | 39.9 | 21.8 | 18.0 |
| 2020-01-16 | 131 | 39.4 | 20.5 | 18.9 |
| **2020-02-04** | 160 | **47.2** | **20.9** | **26.3** |
| 2020-02-19 | 123 | 44.7 | 20.4 | 24.3 |
| 2020-03-06 | 127 | 45.4 | 22.0 | 23.5 |
| 2020-03-19 | 111 | 32.3 | 23.7 | 8.6 |
| 2020-03-31 | 142 | 31.9 | 24.2 | 7.7 |
| 2020-06-03 | 87 | 24.2 | 21.1 | 3.1 |

After cross-affine, all 11 medians collapse to **20–24 µm regardless of
starting drift** (best case: 47.2 µm → 20.9 µm on Feb 04).

### Within-recording 3D affine — small change at bin 0 → 1500

| recording | n shared cluster_id | median dist_pre | median dist_post |
|---|---|---|---|
| 2019-11-21 | 138 | 15.7 µm | 16.4 µm |
| 2019-11-22 | 129 | 13.3 µm | 12.8 µm |
| 2020-03-19 | 132 | 13.2 µm | **15.8 µm** (worsens) |
| 2020-06-03 | 107 | 20.7 µm | 20.7 µm |

Within-recording per-bin transforms barely move bin-1500 clusters relative
to bin-0 — they're already close (median 13–21 µm pre-T). The fit
optimizes over **ICP-NN-matched** centroids while these metrics use
**shared-`ks_cluster_id`** centroids (different correspondence set), so
sometimes "improvement" is negative.

### Raster-stability benchmark (raw vs within+cross_affine)

| recording | raw NCC adj | within+cross NCC adj | Δ |
|---|---|---|---|
| 2019-11-21 (ref) | 0.568 | — | — |
| 2019-11-22 | 0.521 | 0.477 | −0.044 |
| 2020-02-04 | 0.648 | 0.617 | −0.031 |
| 2020-06-03 | 0.587 | 0.589 | **+0.002** |

Per-bin transforms slightly **hurt** adjacent-frame NCC and per-frame
Pearson r vs the raw raster (each bin's transform fit adds noise that
decorrelates adjacent columns). They **improve** `band_std_median` on
recordings furthest from the reference (2020-03-06 → 2020-06-03 see
0.25–0.79 µm reduction). Same conclusion tjv235 reached on
dataset1_p1.

### Composed transforms

`composed/bin_to_global.csv` has **27,141 rows** (one per `(recording,
1 s bin)` pair) — each row gives a 2D translation that maps that bin's
spike cloud back to ref recording's bin 0 frame.

## Conventions respected

- Singularity overlay `/scratch/ap7151/envs/pytorch.ext3:ro` + image
  `/share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif`; every
  shell block sources `/ext3/env.sh`.
- Every `.savefig` uses `dpi=800`.
- All sbatch logs go to `/scratch/ap7151/neurips-week/slurm_logs/`.
- `HDF5_USE_FILE_LOCKING=FALSE` set by every script that opens H5s.
- 2D ICP uses `xyz_global_tpca[:, 0:2]` only (faithful to tjv235's
  `icp_session_alignment.py`); 3D pipeline uses full `[:, 0:3]`.
- ICP NN correspondences (not UnitMatch) are the cross-recording cluster
  pairing source — `ks_cluster_id` is not shared across H5s.

## Out of scope (excluded by user)

- DREDge per-recording drift estimation (project policy: KS4 internal
  drift only).
- xcorr-based `session_shift_vs_first.py` (separate algorithm; tjv235
  has it, we didn't port).
- UnitMatch between recordings (we use ICP NN correspondences instead).
- `make_chunked_copy.py` (no chunked-copy step needed for AL032).
