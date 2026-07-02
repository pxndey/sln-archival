# comparison/ — post-training drift-correction comparison

Once a model is trained (`runs/<run_name>/best_model.pt` exists), the
scripts here apply it + the classical baselines (raw, DREDge, ICP) to
the same H5 and produce side-by-side diagnostics.

Inputs from elsewhere in the repo:
- `runs/<run_name>/best_model.pt` + `config.json` — trained model
- `runs/<run_name>/predictions__<stem>.npy` — **cached** per-spike
  global xyz from the model (auto-populated; see "prediction cache"
  below)
- `04_matching/results/transforms_icp/<stem>/pairwise_transform_matrices.json` — per-bin ICP H_j (anchor 0)
- `04_matching/results/within/<stem>/icp_anchor_metrics.csv` — 2D ICP Δy seed
- `comparison/dredge_outputs/<stem>/{rigid,nonrigid}/motion.npz` — DREDge motion field

## Files

### Plot / metric scripts

| file | what it produces (per stem, under `comparison/results/<stem>/`) |
|---|---|
| `plot_anchor_tracks_e2e.py` | `e2e_anchor_tracks_anchor0.png` — 4-panel raster: raw / ICP / e2e_head / e2e_head+last; 8 colored depth-anchor tracks |
| `plot_best_comparison.py` | `best_comparison_{raster,raster_zoomed,pearson_to_mean,pearson_to_mean_from500,corr_matrices}.png` — multi-method comparison |
| `plot_localization_density.py` | `localization_density_grid.png` — xy + yz density per method (one row each) |
| `benchmark_icp.py` | `benchmark_methods_compare.png`, `benchmark_pearson_curves_*.png`, `benchmark_corr_matrices.png`, `benchmark_metrics.{csv,json}` — unified stability metrics |
| `compute_xy_entropy.py` | `xy_entropy.{csv,png}` — 2D Shannon entropy `H = -Σ p log₂ p` on the (x,y) density per method, fixed bin grid (default 200×200) from raw 1st/99th pct |
| `motion_metrics.py` | `motion_metrics.csv` + per-method PNG diagnostics |
| `recon_npair.py` | per-bin ICP NN-pair count distribution histogram |
| `anchor_tracks_before_after.py` | pre/post DREDge anchor-track scatter |
| `save_inference.py` | warms `runs/<run>/predictions__<stem>.npy` (one job per (run, stem) pair; cheap if cache already present) |

### Library modules (imported by the above)

| file | role |
|---|---|
| `icp_apply.py` | `load_matrices(json, family)`, `apply_per_bin(xyz, sid, anchor, Hs, n_bins)` — the per-bin H_j applicator |
| `benchmark.py` | `interp_dredge`, `make_raster`, `adjacent_ncc`, `per_band_y_std` — shared raster + DREDge interpolation |
| `dredge_dataset1_p1.py` | DREDge fitter (now generalized; called by `experiments/02_dredge_wrap/run_dredge.py` per stem) |

### Subdirs

```
comparison/
├── results/<stem>/                  per-stem flat output (PNGs + CSVs + JSONs)
├── dredge_outputs/<stem>/           DREDge motion.npz per stem (rigid/, nonrigid/)
└── slurm/                           sbatch wrappers (apptainer, account=torch_pr_62_tandon_priority,
                                       partition=a100_tandon, logs in /scratch/ap7151/neurips-week/slurm_logs/)
```

## Prediction cache (avoid re-running model inference)

`model_corrected_y()` in `plot_anchor_tracks_e2e.py` is the entry
point ALL comparison scripts use to get a model's per-spike
predictions. It:

1. **Reads cache first**: if `runs/<run_name>/predictions__<stem>.npy`
   exists with shape `(N, 3) float32` (global frame), loads it and
   skips inference entirely (~3 s vs ~5 min on GPU).
2. **Writes cache after fresh inference**: if the cache is missing,
   runs inference once, writes the array to disk, returns it.

Pre-warm via `slurm/save_inference.sbatch` (or just let the first
plot script populate it). Cache cost: ~28–48 MB per (run, stem) pair
depending on N. With 6 stems × ~8 e2e runs = 48 caches ≈ ~1.5 GB.

To force re-inference, delete the `predictions__<stem>.npy` for that
run. Caches are bound to the cfg.H5_PATH stem at the time of writing,
so switching `H5_PATH` to a different stem produces a different cache
file (no collision).

## Submission patterns

Each plot script has a matching sbatch under `slurm/`. Per-stem
invocations follow this template:

```bash
H5_DIR=/scratch/ap7151/neurips-week/01_localization/h5
CODE=/scratch/ap7151/neurips-week/05_thiago-e2e
STEM=dataset1_p1
H5=$H5_DIR/$STEM.h5
RUNS="e2e_a0_head_plus_last_${STEM} exp01_a0_head_plus_last_${STEM} exp03a_head_plus_last_${STEM}_50ep"

# anchor-tracks raster (anchor 0; anchor 578 was dropped)
sbatch --export=ALL,H5_PATH=$H5,ANCHOR=0,ICP_SUBDIR=$STEM,\
HEAD_RUN=e2e_a0_head_${STEM},HEAD_LAST_RUN=e2e_a0_head_plus_last_${STEM} \
       $CODE/comparison/slurm/plot_anchor_tracks_e2e.sbatch

# multi-method comparison + density
sbatch --export=ALL,H5_PATH=$H5,E2E_RUNS="$RUNS" \
       $CODE/comparison/slurm/plot_best_comparison.sbatch
sbatch --export=ALL,H5_PATH=$H5,E2E_RUNS="$RUNS",\
EXTRA_ARGS="--icp-anchor0-subdir $STEM" \
       $CODE/comparison/slurm/plot_localization_density.sbatch

# entropy + benchmark
sbatch --export=ALL,H5_PATH=$H5 \
       $CODE/comparison/slurm/xy_entropy.sbatch
sbatch --export=ALL,H5_PATH=$H5,E2E_RUNS="$RUNS",\
EXTRA_ARGS="--icp-anchor0-subdir $STEM" \
       $CODE/comparison/slurm/benchmark_icp.sbatch

# pre-warm prediction cache (optional; lazy population works too)
sbatch --account=torch_pr_60_tandon_priority --partition=l40s_public \
       --export=ALL,H5_PATH=$H5,RUN_NAME=exp03a_head_plus_last_${STEM}_50ep \
       $CODE/comparison/slurm/save_inference.sbatch
```

Fan-out across all 6 `dataset*_p*` stems by looping over `STEM` (see the
parent `README.md`'s "Per-recording fan-out" section).

## Output layout

```
comparison/results/<stem>/
    e2e_anchor_tracks_anchor0.png
    best_comparison_*.png                       (5 files)
    localization_density_grid.png
    xy_entropy.{csv,png}                        (2D Shannon entropy table + bar chart)
    benchmark_metrics.{csv,json}
    benchmark_methods_compare.png
    benchmark_pearson_curves_{ref0,refmean}.png
    benchmark_corr_matrices.png
    dredge_wrap_{y.npz, metrics.csv, pearson_to_mean.png}   (only if exp02 ran)
```

Filenames are intentionally prefixed with the plot family — flat
per-stem dir, no per-plot-type subdirs. Different methods write
different filenames so no collisions across rerun.

## Conventions inherited from the parent

- All `savefig()` calls use `dpi=160` here (lower than the 800 the
  CLAUDE.md prescribes — these are diagnostics, not publication
  figures; raise to 800 if any go into a paper).
- Singularity overlay `pytorch.ext3:ro`, image
  `cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif`, source `/ext3/env.sh`
  before any python3.
- All sbatch logs to `/scratch/ap7151/neurips-week/slurm_logs/`.
- `cfg.H5_PATH` (env-var-overridable) drives every script's data
  source; `cfg.SPLITS_DIR` resolves to per-stem split files.
- Anchor 578 was dropped 2026-05-04 — only anchor 0 supported.
