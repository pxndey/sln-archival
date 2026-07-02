# 05_thiago-e2e — pretraining + e2e fine-tune + cross-method comparison

A self-contained replication of the training-side and evaluation-side
of `tjv235`'s `zigzag/` pipeline, retargeted at our `dataset*_p*.h5`
recordings. Vendored, path-clean, and converted to apptainer.

Source provenance:
- `encoder_pretrain/` (training side) → 2026-05-03 from
  `/scratch/ap7151/tjv235-paths/zigzag/encoder_pretrain/`
- `motion_estimation/` comparison plots + DREDge baseline → 2026-05-03
  from `/scratch/ap7151/tjv235-paths/zigzag/motion_estimation/`
- am15577's transformer architecture (vendored, no live import) →
  `/scratch/ap7151/am15577-paths/UnitMatch/Clean run/Transformations/Transformer_localization/code/training_xy_aware/models/`

The ICP per-bin transforms that the e2e fine-tune consumes are *not*
duplicated here — `04_matching/transforms_icp.py` already produces the
right schema.

## Follow-up experiments — `experiments/`

After the original fan-out showed e2e improving y but collapsing x/z,
three ablations were spec'd from PI feedback. Each lives in its own
subdir:

| dir | what | wall-clock |
|---|---|---|
| `experiments/01_residual_icp/` | residual head: model emits Δxyz, final = monopole + Δ. Solves x/z collapse architecturally. | ~1 h |
| `experiments/02_dredge_wrap/` | inference-time DREDge wrap: predict y → DREDge → apply. Guaranteed ≥ DREDge alone. | ~1.5 h |
| `experiments/03a_residual_dredge/` | residual head + DREDge per-spike y target instead of ICP. | ~1 h |

`train_e2e.py` was extended with `--predict-residual`,
`--target-source {icp_json, dredge_npz}`, and `--dredge-motion`. The
comparison scripts under `comparison/` honor `predict_residual`
automatically (read from each run's `config.json`).

See `experiments/README.md` for the cross-experiment overview.

## Tree

```
05_thiago-e2e/
├── README.md                          (this file)
├── config.py                          ROOT auto-resolves; H5_PATH via env var
├── h5_index.py                        in-memory session_id/n_sessions (~300 ms)
├── train.py                           pretrain transformer from scratch
├── train_e2e.py                       fine-tune against anchor-frame ICP targets
├── dataset.py                         ChunkedH5Dataset iterator
├── build_splits.py                    per-spike train/val/test indices
├── compute_centroid_stats.py          per-H5 centroid xy z-score constants
├── centroid_stats.json                (output of above; loaded by config.py)
├── plot_metrics.py                    training curves (loss, lr vs epoch)
├── plot_pred_vs_true.py               pred-vs-true scatter on val/test
├── plot_xy_density.py                 probe-face density (xy/yz)
├── splits/                            train/val/test row-index .npy files
├── models/__init__.py                 re-exports the vendored transformer
├── localization_model/                vendored transformer (am15577 architecture)
│   ├── __init__.py
│   └── transformer.py
├── slurm/                             apptainer-converted sbatch wrappers
│   ├── prep.sbatch                    centroid stats + splits
│   ├── train.sbatch                   pretraining
│   ├── train_e2e.sbatch               e2e fine-tune
│   ├── plot_pred_vs_true.sbatch
│   └── plot_xy_density.sbatch
├── comparison/                        cross-method evaluation (drift correction)
│   ├── HANDOFF.md, plan.md            (tjv's design notes for context)
│   ├── icp_apply.py                   apply per-bin 4×4 to spike xyz
│   ├── benchmark.py                   raster + DREDge stability metrics (lib)
│   ├── benchmark_icp.py               unified bench: ICP + e2e + DREDge
│   ├── plot_anchor_tracks_e2e.py      4-panel raster: raw/ICP/e2e_head/e2e_headLast
│   ├── plot_best_comparison.py        focused multi-method comparison
│   ├── plot_localization_density.py   xy/yz density grid per method
│   ├── motion_metrics.py              per-frame Pearson r diagnostic
│   ├── recon_npair.py                 per-bin ICP NN-pair distribution
│   ├── anchor_tracks_before_after.py  pre/post DREDge anchor tracks
│   ├── dredge_dataset1_p1.py          DREDge baseline (run per recording)
│   ├── dredge_outputs/                DREDge outputs, one subdir per recording
│   │   └── dataset1_p1/
│   │       ├── rigid/{drift.csv,drift.png,motion.npz}
│   │       └── nonrigid/{drift.csv,drift_heatmap.png,motion.npz}
│   └── slurm/                         apptainer-converted sbatch wrappers
└── experiments/                       PI follow-up ablations (see ## Workflow G)
    ├── README.md                      cross-experiment overview
    ├── 01_residual_icp/                residual head + ICP target
    │   ├── README.md
    │   └── slurm/train.sbatch
    ├── 02_dredge_wrap/                 inference-time DREDge wrap
    │   ├── README.md
    │   ├── run_dredge.py               parameterized DREDge fit per stem
    │   ├── apply_dredge_wrap.py        model inference → DREDge → applied
    │   └── slurm/{run_dredge,apply_wrap}.sbatch
    └── 03a_residual_dredge/            residual head + DREDge target
        ├── README.md
        └── slurm/train.sbatch
```

## Data flow

```
                  H5 file in 01_localization/h5/
                        |
                        | per-spike fields already populated
                        | (waveforms, centroid, xyz_local_tpca, …)
                        v
+--------------------+  +---------------------+  +---------------------+
| build_splits.py    |  | compute_centroid_   |  | h5_index.py         |
| → splits/*.npy     |  | stats.py → json     |  | → session_id (RAM)  |
+--------------------+  +---------------------+  +---------------------+
                        v                          v
              +-------------------------------------+
              | train.py (raw2tpca pretraining)     |
              | input: waveforms[crop], centroid xy |
              | target: xyz_local_tpca              |
              | → runs/raw2tpca/best_model.pt       |
              +-------------------------------------+
                        |
                        | (initialization for e2e)
                        v
                                                    +--------------------------+
                                                    | 04_matching/             |
                                                    |   icp_within_recording   |
                                                    |   → ty_um seed CSV       |
                                                    |   transforms_icp.py      |
                                                    |   → pairwise_transform_  |
                                                    |     matrices.json        |
                                                    +--------------------------+
                        v                                       v
              +-------------------------------------------------+
              | train_e2e.py (fine-tune head [+ last layer])    |
              | target: H_j @ xyz_local + centroid_pad          |
              | → runs/e2e_a0_{head,head_plus_last}/            |
              +-------------------------------------------------+
                        |
                        v
              +-------------------------------------+   optional
              | comparison/ plots + benchmark_icp   | ← DREDge baseline
              |                                     |   (dredge_dataset1_p1.py)
              | inputs: model checkpoints, H5,      |
              | ICP JSON from 04_matching, DREDge   |
              | npz from comparison/dredge_outputs/ |
              +-------------------------------------+
```

## Output directory layout

Two top-level output trees, with different purposes:

### `runs/` — training output (one dir per training run)

```
runs/
├── raw2tpca_<stem>/                              ← pretraining (the "localizer")
│   ├── best_model.pt, last_model.pt              checkpoints (best val + final)
│   ├── config.json                               hyperparams + centroid-stats snapshot
│   ├── metrics_train.csv                         per-epoch train loss + 3D RMSE
│   ├── metrics_val.csv                           per-epoch val loss + 3D RMSE
│   ├── metrics_test.csv                          final test loss + per-axis RMSE (1 row,
│   │                                              after best ckpt)
│   └── plots/                                    auto-generated training curves
│       ├── loss_vs_epoch.png                     train/val loss + LR schedule
│       └── rmse3d_vs_epoch.png                   3D RMSE vs epoch
│
└── e2e_a0_{head,head_plus_last}_<stem>/          ← 2 e2e fine-tune variants per dataset
    └── (same structure as raw2tpca; metrics_*.csv values are in anchor frame,
         so RMSE is higher than pretrain — that's expected)
```

6 raw2tpca + 12 e2e = **18 run dirs** for the full 6-recording fan-out, each with its
own training curves under `plots/`. (Anchor 578 was dropped 2026-05-04;
only anchor 0 retained going forward.)

### `comparison/results/` — post-training drift-correction comparison

Flat per-stem dir; filenames already encode plot type so no
intermediate subdir is needed:

```
comparison/results/<stem>/                        e.g. dataset1_p1, dataset2_p2, ...
    e2e_anchor_tracks_anchor0.png                 4-panel raster: raw / ICP / e2e_head / e2e_head+last
    best_comparison_raster.png                    side-by-side rasters: raw / DREDge / each e2e variant
    best_comparison_raster_zoomed.png             zoomed (y, t) window of the above
    best_comparison_pearson_to_mean.png           per-frame Pearson r to each method's time-mean
    best_comparison_pearson_to_mean_from500.png   same, starting at frame 500
    best_comparison_corr_matrices.png             T×T correlation heatmaps per method
    localization_density_grid.png                 xy + yz density per method (whether ICP/e2e move x/z)
    benchmark_metrics.csv                         long-form: method, metric, band, std, range
    benchmark_metrics.json                        same data, structured dict
    benchmark_methods_compare.png                 3-panel bar chart (NCC adj / Pearson r / band y-std)
    benchmark_pearson_curves_ref0.png             per-frame Pearson r to frame 0
    benchmark_pearson_curves_refmean.png          per-frame Pearson r to each method's own mean
    benchmark_corr_matrices.png                   T×T correlation heatmaps
```

Per-stem totals: 1 anchor_tracks + 5 best_comparison + 1 density + 4 bench png + 2 bench
data files = **13 plot artifacts per dataset, 78 total across all six**.

### Conceptual split

- **`runs/`** answers: "did the model learn?" — training/val/test loss curves +
  checkpoints. Per-RUN.
- **`comparison/results/`** answers: "does the drift correction actually work?" —
  applies each method's correction to spike rasters and scores stability. Per-DATASET,
  comparing all methods (raw / DREDge / ICP families / e2e variants) on equal footing.

The two are independent: `runs/` is written during training, `comparison/results/`
during the post-training plot pipeline using the saved checkpoints + the H5 data +
the ICP JSONs from `04_matching/`.

## Pipeline overview (one recording, end-to-end)

For a single `dataset*_p*.h5`, run in this order:

```
A.  prep              centroid stats + splits      (CPU,  ~5 min)
B.  pretrain          raw waveforms → xyz_local    (GPU, ~30 min)
C.  ICP fit           per-bin 4×4 transforms       (CPU, ~15 min, anchor 0)
D.  e2e fine-tune     × {head, head_plus_last}     (GPU, ~30 min ea, anchor 0)
E.  DREDge baseline   SpikeInterface drift est     (CPU, ~30 min) [optional]
F.  comparison plots  raster, density, benchmark   (GPU, ~5 min ea)
```

## Workflow A: prep (per H5)

`prep.sbatch` runs `compute_centroid_stats.py --write` and
`build_splits.py`. Both depend on `cfg.H5_PATH`, so set it via env:

```bash
H5_DIR=/scratch/ap7151/neurips-week/01_localization/h5
sbatch --export=ALL,H5_PATH=$H5_DIR/dataset1_p1.h5 slurm/prep.sbatch
```

Artifacts (per-H5, will be **clobbered** when H5 changes; namespace
manually if you need them all on disk simultaneously):
- `centroid_stats.json` — z-score constants
- `splits/{train,val,test}.npy` — row indices

## Workflow B: pretrain transformer from scratch

`train.py` reads `cfg.H5_PATH` and trains
`TransformerRowColCentroidXY10` (~580K params) to predict
`xyz_local_tpca` from a 90-sample crop of the (10, 300) waveform plus
the absolute-probe-frame centroid (x, y).

Two regimes (`--input-field`):
- **raw2tpca** — input `waveforms`, target `xyz_local_tpca`. **This is
  the e2e initialization.**
- **tpca2tpca** — input `waveforms_tpca`, target `xyz_local_tpca`.

```bash
sbatch --export=ALL,H5_PATH=$H5_DIR/dataset1_p1.h5,\
INPUT_FIELD=waveforms,RUN_NAME=raw2tpca slurm/train.sbatch

sbatch --export=ALL,H5_PATH=$H5_DIR/dataset1_p1.h5,\
INPUT_FIELD=waveforms_tpca,RUN_NAME=tpca2tpca slurm/train.sbatch
```

Outputs in `runs/<RUN_NAME>/`: `best_model.pt`, `last_model.pt`,
`config.json`, `metrics_{train,val,test}.csv`, training-curve PNGs.
Tjv's reference: dataset1_p1 raw2tpca — 31 epochs, **3D RMSE 15.98 µm**
on the held-out test set (per-axis x=10.2, y=7.4, z=9.9 µm).

## Workflow C: ICP per-bin transforms (in 04_matching)

The 5-family ICP fitter is **not in this directory** — `04_matching/`
already has it. Per recording, per anchor:

```bash
M=/scratch/ap7151/neurips-week/04_matching
H5=$H5_DIR/dataset1_p1.h5
STEM=dataset1_p1

# 2D ICP seed (per-second Δy/Δx)
sbatch --export=ALL,H5=$H5,OUT_DIR=$M/results/within/$STEM,MODE=both \
       $M/slurm/icp_within_recording.sbatch

# anchor 0 (full recording — anchor 578 dropped from pipeline)
sbatch --export=ALL,H5=$H5,\
OUT_DIR=$M/results/transforms_icp/$STEM,\
ANCHOR_BIN=0,\
INIT_2D_CSV=$M/results/within/$STEM/icp_anchor_metrics.csv \
       $M/slurm/transforms_icp.sbatch
```

Output: `<OUT_DIR>/pairwise_transform_matrices.json` —
`{anchor, matrix_shape: [4,4], pairs: {bin_j: {family: 4×4}}}` for the
5 families (translation/rigid/similarity/affine/projective).

## Workflow D: e2e fine-tune

`train_e2e.py` loads `runs/<pretrained-run>/best_model.pt` and
fine-tunes against per-spike anchor-frame targets:
`target = H_j @ [xyz_local_tpca + centroid_pad, 1] − centroid_pad`.
Anchor 0 only (anchor 578 dropped 2026-05-04). Ablation knob:
- `--unfreeze {head, head_plus_last}` — head + centroid_mlp only, or
  + the last transformer block (`encoder.layers[-1]`).

Canonical 2-way matrix (one job each, run in parallel):

```bash
UNFREEZE=head            sbatch --export=ALL slurm/train_e2e.sbatch
UNFREEZE=head_plus_last  sbatch --export=ALL slurm/train_e2e.sbatch
```

For other recordings, also pass `H5_PATH=$H5_DIR/<stem>.h5` and
`TXD_STEM=<stem>` (the subdir under
`04_matching/results/transforms_icp/` that holds that recording's
JSONs).

Loss = Smooth L1, β = 5 µm. Spikes outside the anchor's ICP coverage
(`session_id < anchor_bin`) are dropped at load time. Session indexing
is computed in-memory by `h5_index.py` (~300 ms once at startup, no
GPU-util risk).

## Workflow E: DREDge baseline (optional)

DREDge is the canonical drift estimator we benchmark against. Note:
the wider neurips-week project policy is "KS4 internal drift only,"
but DREDge here is *only used as a comparison reference*, not as the
production drift correction. Run per recording before the comparison
plots if you want the DREDge column on the comparison figures:

```bash
sbatch --export=ALL,H5_PATH=$H5_DIR/dataset1_p1.h5,\
RAW_DIR=/scratch/ap7151/neurips-week/00_raw/data/neurips-26-extra-motion/dataset1,\
PROBE=p1 \
       comparison/slurm/dredge.sbatch
```

Outputs land at `comparison/dredge_outputs/<stem>/{rigid,nonrigid}/`.
For dataset1_p1, tjv's outputs are pre-copied — no need to rerun.

The comparison scripts gracefully skip DREDge overlays if the
`motion.npz` files are missing.

## Workflow F: comparison plots

All consume: model checkpoints from `runs/`, per-bin ICP JSON from
`04_matching/results/transforms_icp/<stem>/`, and (optional) DREDge
npz from `comparison/dredge_outputs/<stem>/`.

```bash
# 4-panel raster: raw / ICP-supervision / e2e_head / e2e_head_plus_last
ANCHOR=0   sbatch --export=ALL comparison/slurm/plot_anchor_tracks_e2e.sbatch

# unified raster + Pearson curves: raw / DREDge / [e2e_runs ...]
sbatch --export=ALL comparison/slurm/plot_best_comparison.sbatch

# xy / yz spike-density grid per method
sbatch --export=ALL comparison/slurm/plot_localization_density.sbatch

# unified stability benchmark (NCC / Pearson r / band y-std)
# CPU-only by default; passes E2E_RUNS to add e2e columns (then needs GPU)
sbatch --export=ALL comparison/slurm/benchmark_icp.sbatch
sbatch --partition=a100_tandon --gres=gpu:1 \
       --export=ALL,E2E_RUNS="e2e_a0_head e2e_a0_head_plus_last" \
       comparison/slurm/benchmark_icp.sbatch

# diagnostic: per-frame Pearson r vs reference
sbatch --export=ALL comparison/slurm/motion_metrics.sbatch

# diagnostic: ICP NN-pair count distribution per bin
sbatch --export=ALL comparison/slurm/recon_npair.sbatch

# DREDge-only sanity: anchor tracks before vs after DREDge correction
sbatch --export=ALL comparison/slurm/anchor_before_after.sbatch
```

## Workflow G: ablation experiments (`experiments/`)

Three ablations spec'd from PI feedback after the original fan-out
showed e2e improving y but collapsing x/z. Each lives in its own
subdir under `experiments/` with a self-contained README. All three
share `train_e2e.py`'s new flags:

| flag | effect |
|---|---|
| `--predict-residual` | model output is interpreted as Δxyz; head[-1] zero-inited at load; loss on (Δ_pred, target − ys); final = monopole + Δ |
| `--target-source {icp_json, dredge_npz}` | switches between per-bin 4×4 ICP target and per-spike y-shift DREDge target |
| `--dredge-motion <path>` | path to DREDge `motion.npz` (required when target-source=dredge_npz) |

The comparison plot scripts under `comparison/` honor `predict_residual`
from each run's `config.json` automatically — no plot-script changes.

### Experiment matrix

| dir | what it tests | jobs | depends on |
|---|---|---|---|
| `01_residual_icp/` | residual head + ICP target. Fixes the x/z squish. | 6 stems × 2 anchors × 2 unfreeze = 24 e2e | existing pretrain + 04_matching ICP JSONs |
| `02_dredge_wrap/` | inference-time DREDge wrap: predict y → DREDge → apply | 5 DREDge fits + 6 wrap jobs | existing e2e checkpoints + raw .bin |
| `03a_residual_dredge/` | residual head + DREDge per-spike y-target instead of ICP | 6 stems × 2 unfreeze = 12 e2e | DREDge fits from exp 02 + existing pretrain |

### Submission (all three in parallel)

```bash
H5_DIR=/scratch/ap7151/neurips-week/01_localization/h5
CODE=/scratch/ap7151/neurips-week/05_thiago-e2e
STEMS=(dataset1_p1 dataset1_p2 dataset2_p1 dataset2_p2 dataset3_p1 dataset3_p2)

# --- Exp 01: 12 e2e jobs (anchor 0 only), no deps ---
for STEM in "${STEMS[@]}"; do
  for U in head head_plus_last; do
    sbatch --export=ALL,STEM=$STEM,H5_PATH=$H5_DIR/$STEM.h5,UNFREEZE=$U \
      $CODE/experiments/01_residual_icp/slurm/train.sbatch
  done
done

# --- Exp 02: DREDge fits (5 missing; d1p1 inherited from tjv) ---
declare -A DJID
for STEM in dataset1_p2 dataset2_p1 dataset2_p2 dataset3_p1 dataset3_p2; do
  DJID[$STEM]=$(sbatch --parsable \
    --export=ALL,H5_PATH=$H5_DIR/$STEM.h5,MODE=both \
    $CODE/experiments/02_dredge_wrap/slurm/run_dredge.sbatch)
done

# --- Exp 02: wrap (6 jobs; d1p1 has no dep) ---
for STEM in "${STEMS[@]}"; do
  DEP=""
  [ "$STEM" != "dataset1_p1" ] && DEP="--dependency=afterok:${DJID[$STEM]}"
  RUN="e2e_a0_head_plus_last"
  [ "$STEM" != "dataset1_p1" ] && RUN="${RUN}_${STEM}"
  sbatch $DEP --export=ALL,H5_PATH=$H5_DIR/$STEM.h5,E2E_RUN=$RUN \
    $CODE/experiments/02_dredge_wrap/slurm/apply_wrap.sbatch
done

# --- Exp 03a: 12 e2e jobs (afterok DREDge for non-d1p1) ---
for STEM in "${STEMS[@]}"; do
  DEP=""
  [ "$STEM" != "dataset1_p1" ] && DEP="--dependency=afterok:${DJID[$STEM]}"
  for U in head head_plus_last; do
    sbatch $DEP --export=ALL,STEM=$STEM,H5_PATH=$H5_DIR/$STEM.h5,UNFREEZE=$U \
      $CODE/experiments/03a_residual_dredge/slurm/train.sbatch
  done
done
```

Total: 35 jobs, ~1–1.5 h wall-clock (Greene's QOSGrpGRES caps GPU
parallelism at ~6–8 a100 slots concurrently).

### Run-name conventions (anchor 578 dropped 2026-05-04)

| prefix | source |
|---|---|
| `raw2tpca_<stem>` | pretrain |
| `e2e_a0_{head,head_plus_last}_<stem>` | original e2e fan-out (absolute prediction) |
| `exp01_a0_{head,head_plus_last}_<stem>` | residual head + ICP target |
| `exp03a_{head,head_plus_last}_<stem>` | residual head + DREDge target |

### Outputs

All experiments write to the existing layout — checkpoints under `runs/`,
comparison plots under `comparison/results/<stem>/`. Per-experiment
prefixes on run names + new file prefixes (`dredge_wrap_*`, etc.) keep
them separable. Spot-check after each experiment finishes:

```bash
# residual model val_rmse_3d should match original e2e (~20-21 µm local)
for run in runs/exp01_a0_head_*; do
  echo "$(basename $run): $(tail -1 $run/metrics_val.csv 2>/dev/null | cut -d, -f6)"
done

# DREDge-wrap headline: e2e_wrap line should sit ≥ dredge_alone everywhere
ls comparison/results/*/dredge_wrap_pearson_to_mean.png
```

## Per-recording fan-out (all six, parallel)

Each recording's chain is independent (no shared state thanks to
namespacing). Submit them in parallel with sbatch dependencies. For
each H5, the per-recording chain is:

```
prep ─┐                                  ┌─ e2e_a0_head     ─┐
      ├─ pretrain ───────────────────────┤                   │
icpw ─┤                                  └─ e2e_a0_HPL ──────┤
      └─ icp3d_0 ───────────────────────────────────────────┐│
                                                            ▼▼
                                  ┌─ plot_anchor_tracks_e2e (anchor 0)
                                  ├─ plot_best_comparison
                                  ├─ plot_localization_density
                                  └─ benchmark_icp
```

To submit all six:

```bash
H5_DIR=/scratch/ap7151/neurips-week/01_localization/h5
M=/scratch/ap7151/neurips-week/04_matching
CODE=/scratch/ap7151/neurips-week/05_thiago-e2e

for STEM in dataset1_p1 dataset1_p2 dataset2_p1 dataset2_p2 dataset3_p1 dataset3_p2; do
    H5=$H5_DIR/$STEM.h5

    PREP=$(sbatch --parsable --export=ALL,H5_PATH=$H5 $CODE/slurm/prep.sbatch)
    ICPW=$(sbatch --parsable \
        --export=ALL,H5=$H5,OUT_DIR=$M/results/within/$STEM,MODE=both \
        $M/slurm/icp_within_recording.sbatch)
    ICP_0=$(sbatch --parsable --dependency=afterok:$ICPW \
        --export=ALL,H5=$H5,OUT_DIR=$M/results/transforms_icp/$STEM,\
ANCHOR_BIN=0,INIT_2D_CSV=$M/results/within/$STEM/icp_anchor_metrics.csv \
        $M/slurm/transforms_icp.sbatch)
    PRE=$(sbatch --parsable --dependency=afterok:$PREP \
        --export=ALL,H5_PATH=$H5,INPUT_FIELD=waveforms,RUN_NAME=raw2tpca_$STEM \
        $CODE/slurm/train.sbatch)

    declare -a JIDS=()
    for U in head head_plus_last; do
        RN="e2e_a0_${U}_${STEM}"
        JIDS+=( $(sbatch --parsable --dependency=afterok:$PRE:$ICP_0 \
            --job-name=$RN \
            --export=ALL,H5_PATH=$H5,TXD_STEM=$STEM,\
UNFREEZE=$U,PRETRAINED=raw2tpca_$STEM,RUN_NAME=$RN \
            $CODE/slurm/train_e2e.sbatch) )
    done
    DEP="${JIDS[0]}:${JIDS[1]}"

    # Comparison plots (4 per dataset; benchmark_icp needs --partition + --gres override)
    E2E_RUNS="e2e_a0_head_${STEM} e2e_a0_head_plus_last_${STEM}"
    sbatch --dependency=afterok:$DEP \
        --export=ALL,H5_PATH=$H5,ANCHOR=0,ICP_SUBDIR=$STEM,\
HEAD_RUN=e2e_a0_head_${STEM},HEAD_LAST_RUN=e2e_a0_head_plus_last_${STEM} \
        $CODE/comparison/slurm/plot_anchor_tracks_e2e.sbatch
    sbatch --dependency=afterok:$DEP --export=ALL,H5_PATH=$H5,E2E_RUNS="$E2E_RUNS" \
        $CODE/comparison/slurm/plot_best_comparison.sbatch
    sbatch --dependency=afterok:$DEP --export=ALL,H5_PATH=$H5,E2E_RUNS="$E2E_RUNS",\
EXTRA_ARGS="--icp-anchor0-subdir $STEM" \
        $CODE/comparison/slurm/plot_localization_density.sbatch
    sbatch --partition=a100_tandon --gres=gpu:1 --dependency=afterok:$DEP \
        --export=ALL,H5_PATH=$H5,E2E_RUNS="$E2E_RUNS",\
EXTRA_ARGS="--icp-anchor0-subdir $STEM" \
        $CODE/comparison/slurm/benchmark_icp.sbatch
done
```

Note: comparison plots fan out per dataset and **write to per-stem
output dirs** (`comparison/results/<stem>/`), so plots
from different recordings never overwrite each other.

## I/O fix: waveforms preloaded into RAM

The first run hit a 5× slowdown vs tjv's reference: `enc_train` on
`dataset1_p1` was at ~3.5 min/epoch (vs his 37 sec/epoch), with the
A100 sitting at **0% util / 95 W idle** (confirmed via
`ssh ga026 nvidia-smi`). The model and cuDNN were on the device, but
the GPU spent every batch waiting for h5py to gzip-decompress the next
chunk on the CPU. tjv had pre-built a row-chunked H5
(`make_chunked_copy.py`, `chunks=(1, 10, 300)`) so each spike is a
single chunk; we read the source H5, which has different chunking,
so per-batch reads scatter across many chunks.

Greene's 2 h <50%-util-kill rule made this fatal: ETA-to-kill on the
in-flight job was ~40 min when we caught it.

**Fix (`dataset.py`):** `ChunkedH5Dataset.__init__` now loads the
entire input_field array **once into RAM**, with the
`(CROP_LO:CROP_HI)` crop applied at load time (300 → 90 timepoints,
8.4 GB instead of 28 GB). DataLoader workers fork from the parent and
COW-share the array — no per-batch h5py decompression. Targets and
centroid are loaded the same way (the pattern was already there for
those; we just extended it to waveforms).

- Startup cost per process: ~30 sec for 2.3M spikes.
- Steady-state RAM: 8.4 GB (`_wf`) + 28 MB (targets) + 28 MB (centroid)
  + ~60 MB of prefetch/staging ≈ **8.6 GB**. SLURM `--mem=128 GB` is
  ~15× headroom.
- Per-batch behavior unchanged — same `W[j].copy()` shape as tjv's
  original, just sliced from RAM instead of an h5py Dataset handle.
- Expected speedup: matches tjv's 37 sec/epoch (~5× faster than the
  pre-fix run) and keeps GPU util above the kill threshold.

## Residual-head experiment bugs caught on first run (2026-05-04)

Three more bugs surfaced when running the `experiments/` fan-out for
the first time. All fixed; documenting here so the chronic adapter
(`05_e2e-al032/`) inherits clean code:

**Bug 1 — `model.head` zero-init (`train_e2e.py`):**
```python
nn.init.zeros_(model.head.weight)        # wrong — head is nn.Sequential
nn.init.zeros_(model.head[-1].weight)    # right — last Linear in the head
```
The transformer's regression head is a 3-layer Sequential
`(Linear, GELU, Dropout, Linear, GELU, Dropout, Linear)`. Zeroing
the whole Sequential's `.weight` raised `AttributeError`. Fix: zero
only the final Linear (`head[-1]`) so initial Δxyz = 0 ⇒ final =
monopole + 0 = monopole.

**Bug 2 — test-eval pass missed residual flags (`train_e2e.py:519`):**
The per-epoch train/val loops were patched to forward
`predict_residual` / `target_source` / `dred` / `t_per_spike` to
`step_batch`, but the FINAL test evaluation at end-of-training
(after loading best_model.pt) was not. So `metrics_test.csv` was
computed with `predict_residual=False`, treating the residual model
output as if it were absolute → bogus 48 µm RMSE despite val showing
~20 µm. Training was correct; only the test metric was wrong.
Existing checkpoints from runs that completed before the fix are
still valid — just re-evaluate them if you need clean test metrics.

**Bug 3 — `motion.spatial_bins_um` indexing (`experiments/02_dredge_wrap/run_dredge.py`):**
SpikeInterface's Motion class uses different per-segment vs shared
attribute conventions:
- `motion.displacement` and `motion.temporal_bins_s` are
  **list-per-segment**; `[0]` gives segment 0's array. ✓
- `motion.spatial_bins_um` is **shared across segments** (1D ndarray);
  `[0]` returns the first scalar bin position. ✗ for our use.
The save+plot block did `spatial_bins_um=motion.spatial_bins_um[0]`,
storing a 0-d scalar in `motion.npz`. Downstream `apply_dredge_wrap.py`
and `compute_dredge_target` then crashed/misbehaved. Fix: use
`motion.spatial_bins_um` directly, no `[0]`.



The first parallel submission left training fully successful but
24/30 comparison plots failed with three distinct bugs that the
initial path-fix pass missed:

**Bug A — `plot_anchor_tracks_e2e.py`'s `--icp-subdir` not forwarded.**
The script defaults `--icp-subdir` to `anchor{0,578}_seeded` (tjv's
legacy zigzag layout). Our `04_matching/transforms_icp.py` writes to
`<stem>/` and `<stem>_anchor578/` instead. The `comparison/slurm/
plot_anchor_tracks_e2e.sbatch` wrapper didn't expose an `ICP_SUBDIR`
env var, so the override never reached argparse. **Fix:** added
`ICP_SUBDIR` env var with `${ICP_SUBDIR:+--icp-subdir ${ICP_SUBDIR}}`
in the python invocation; resubmit script passes
`ICP_SUBDIR=$STEM` for anchor 0 and `ICP_SUBDIR=${STEM}_anchor578`
for anchor 578.

**Bug B — `encoder_pretrain/` hardcoded paths.** `plot_best_comparison.py`,
`plot_localization_density.py`, and `benchmark_icp.py` all referenced
`ROOT / "encoder_pretrain" / "splits" / "_all_for_e2e_plot.npy"` and
`ROOT / "encoder_pretrain" / "runs" / run_name`. Our reorg made
`05_thiago-e2e/` itself the encoder dir (no `encoder_pretrain/`
subdir), and splits are now per-stem. **Fix:** all three files now use
`cfg.SPLITS_DIR / "_all_for_e2e_plot.npy"` and `ROOT / "runs" /
run_name`. The `_all_for_e2e_plot.npy` file is a per-stem artifact
(2.3M–4M int64 = 18–32 MB) that gets created on first plot run if
absent.

**Bug C — `benchmark_icp.sbatch` `--mem=24G` OOM.** Inherited from
the cpu_short partition default in the sbatch template; the
`--partition=a100_tandon --gres=gpu:1` override at submit time only
changes partition + gres, not mem. With `E2E_RUNS` set, the bench
script preloads waveforms into RAM (8.4 GB for d1p1, 13.4 GB for
d2p1/d2p2) plus 4 model checkpoints, blowing through 24G. **Fix:**
bumped `--mem=64G` unconditionally in the sbatch template (still
small relative to the GPU node's ~512 GB).

All three patches are tiny and don't affect training — just
post-training plot generation. e2e checkpoints from the first run are
on disk; the resubmission uses the same checkpoints.

## Submission strategy: parallel from the start, in waves

The first attempt at running all six recordings used a sequential
chain (d1p2 waited on d1p1's e2e, d2p1 on d1p2's, etc.). That gave a
~9 h wall. Switched to **all six datasets in parallel** with no cross-
dataset dependency: each dataset's `prep → pretrain → e2e → plots`
chain only depends on its own predecessors. Per-dataset state was
already namespaced (see next section), so no race on shared files.

Sbatch submissions are issued **in waves**, with a small sleep between
waves, to avoid hitting the scheduler with a flood of `sbatch` calls
(prior submissions of ~80 jobs back-to-back ran into queue lag):

```
wave 1   prep × 6                               (no deps)
wave 2   icp_within × 6                         (no deps)
wave 3   transforms_icp × 6 (anchor 0)         (afterok: own icp_within)
wave 4   pretrain × 6                           (afterok: own prep)
wave 5   e2e × 24                               (afterok: own pretrain + matching icp_3d)
wave 6   comparison plots × 30                  (afterok: own 4 e2e jobs)
```

Total: **84 jobs**. With each pretrain taking ~30 min on its own GPU
and 4 e2e variants per dataset running in parallel, end-to-end
wall-clock is **~1.5 h**.



Per-H5 artifacts are now **namespaced by H5 stem** so you can run all
six recordings end-to-end in parallel without races:

| Artifact | Path |
|---|---|
| centroid stats | `centroid_stats__<stem>.json` |
| splits | `splits/<stem>/{train,val,test,meta}.{npy,json}` |
| pretrain run dir | `runs/raw2tpca_<stem>/` |
| e2e run dir | `runs/e2e_a0_{head,head_plus_last}_<stem>/` |
| 04_matching ICP-0 JSON | `04_matching/results/transforms_icp/<stem>/...` |
| all comparison plots + bench data | `comparison/results/<stem>/*.{png,csv,json}` (flat) |
| DREDge baseline outputs | `comparison/dredge_outputs/<stem>/{rigid,nonrigid}/` |

`config.py` exposes `cfg.SPLITS_DIR = ROOT / "splits" / H5_PATH.stem`
and reads `centroid_stats__<stem>.json`. `train.py` / `train_e2e.py`
default `--splits-dir` to `cfg.SPLITS_DIR`. The comparison scripts
each derive their own per-stem output dir from `cfg.H5_PATH.stem`.

For dataset1_p1 specifically, the legacy unnamespaced files were
migrated to `splits/dataset1_p1/` and `centroid_stats__dataset1_p1.json`
on 2026-05-04 — the e2e jobs already in flight at the time picked up
the new layout via the patched config.

Session indexing (`session_id`, `n_sessions`) is **not** a gotcha —
`h5_index.py` recomputes it in-memory from `sample_index` at startup
(~300 ms, single CPU). All six `dataset*_p*.h5` files are already
sorted, monotonic, and have `fs=30000`.

## Things to retarget

`config.py` already auto-resolves `ROOT` to this directory and reads
`H5_PATH` from the env var. The remaining knobs:

| File | What to change |
|---|---|
| `slurm/*.sbatch`, `comparison/slurm/*.sbatch` | `--mail-user` if not `ap7151@nyu.edu` |
| `slurm/train_e2e.sbatch` `TXD_BASE` | only if you change the 04_matching results layout |
| `comparison/*.py` `ICP_CSV` paths | already point at `04_matching/results/within/<stem>/`; falls back to `cfg.H5_PATH.stem` where possible |
| `comparison/dredge_dataset1_p1.py` `RAW_DIR` | path to the SpikeGLX `.bin` for the dataset you're DREDge'ing |

All scripts use:
- `--account=torch_pr_62_tandon_priority` (kept from tjv's setup)
- `--partition=a100_tandon` for GPU jobs, `cpu_short` for CPU
- `--output=/scratch/ap7151/neurips-week/slurm_logs/...`
- `singularity exec [--nv] --overlay /scratch/ap7151/envs/pytorch.ext3:ro /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif`

## What was modified vs. tjv's original

- `config.py` — `ROOT` auto-resolves; `H5_PATH` is `H5_PATH` env var;
  added `cfg.SPLITS_DIR = ROOT / "splits" / H5_PATH.stem`; centroid
  stats now resolve to `centroid_stats__<stem>.json` (with a one-time
  fallback to the legacy unnamespaced filename).
- `compute_centroid_stats.py` — writes to
  `centroid_stats__<stem>.json`.
- `build_splits.py` — writes to `cfg.SPLITS_DIR` (per-stem).
- `train.py` / `train_e2e.py` — `--splits-dir` defaults to
  `cfg.SPLITS_DIR`; `train_e2e.py` also replaced
  `f.attrs["n_sessions"]` / `f["session_id"]` reads with a
  `load_session_index()` helper that calls
  `h5_index.compute_session_index()` (in-memory).
- `models/__init__.py` — re-exports from `localization_model/`
  instead of injecting `/scratch/tjv235/.../am15577_clean_run/...`
  onto sys.path.
- All `comparison/*.py` — `ROOT` rewired to this directory, `H5` →
  `cfg.H5_PATH`, DREDge npz paths → `comparison/dredge_outputs/<stem>/`,
  ICP CSV paths → `04_matching/results/within/<stem>/...`. xcorr-based
  shift estimator (`session_shift_metrics.csv`) is set to `None`
  (project policy: KS4 internal drift only). Each plot script writes
  to a flat per-stem `comparison/results/<stem>/` dir so
  outputs don't clash across datasets.
- `comparison/{benchmark_icp,plot_anchor_tracks_e2e,plot_best_comparison,plot_localization_density,recon_npair}.py`
  — replaced `f.attrs["n_sessions"]` + `f["session_id"]` reads with
  `compute_session_index(cfg.H5_PATH)` so they work on the source
  `dataset*_p*.h5` files (which lack the chunked-H5 attrs).
  `benchmark_icp.py` also gained `--icp-anchor0-subdir` /
  `--icp-anchor578-subdir` CLI args (mirroring
  `plot_localization_density.py`) so the hardcoded `anchor0_seeded`/
  `anchor578_seeded` defaults can be overridden to our 04_matching
  layout (`<stem>` and `<stem>_anchor578`).
- `comparison/slurm/{plot_localization_density,benchmark_icp}.sbatch`
  — read an `EXTRA_ARGS` env var so the per-stem ICP-subdir overrides
  can be passed at submission time.
- All `slurm/*.sbatch` and `comparison/slurm/*.sbatch` — converted
  from conda env (`/scratch/tjv235/conda_backup/...python`) to
  apptainer (`singularity exec [--nv] --overlay
  /scratch/ap7151/envs/pytorch.ext3:ro ...`). Logs land at
  `/scratch/ap7151/neurips-week/slurm_logs/`. Account, partition,
  time, mem, cpu, gpu requests preserved from tjv's setup.

## Not copied (intentional)

- `tjv235/.../runs/` (223 MB of tjv's checkpoints + e2e variants).
  Re-train via the workflows above.
- `tjv235/.../motion_estimation/{transforms_icp,benchmark,metrics}/`
  output directories — regenerate via 04_matching + comparison/.
- `tjv235/.../make_chunked_copy.py` — not needed; `h5_index.py`
  computes the same indices in-memory.
- `tjv235/.../zigzag/icp_session_alignment.py` — equivalent code
  vendored as `04_matching/icp_within_recording.py`.
- `tjv235/.../zigzag/session_shift_vs_first.py` — xcorr-based shift
  estimator, out of scope per project policy.
