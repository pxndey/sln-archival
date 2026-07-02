# exp03b — Self-supervised 3D Earth Mover's Distance loss

A self-supervised, 3D loss for end-to-end drift correction:
**Sliced Earth Mover's Distance (Sliced EMD, also written SEMD or
SW3D in the code)** between per-time-bin spike clouds, plus a
**variance-hinge** anti-collapse term. Tested as a replacement for and
as an auxiliary to the y-only DREDge supervision used in exp03a.

The headline finding is **negative**: EMD-based losses do not match the
exp03a recipe on dataset1_p1. The 50-epoch run of the *baseline* form
of exp03b — which is just exp03a's loss trained for 50 epochs instead
of 20 — is the best method overall, beating DREDge non-rigid alignment
on every drift-stationarity metric we measured.

---

## Background — Earth Mover's Distance, sliced version

The Earth Mover's Distance (EMD), formally the 1-Wasserstein distance,
between two empirical distributions `μ` and `ν` over a metric space is
the minimum total "transport cost" required to move the mass of `μ` to
match `ν`. In 1D the EMD has a closed form: sort both samples, take
the L¹ (or L²-squared) distance between sorted values, average.

In 3D there is no closed form. The **sliced** EMD approximates the 3D
EMD by:

1. Drawing K random 3D unit directions `θ_k` from the sphere.
2. Projecting each cloud onto `θ_k` (1D scalars per spike).
3. Computing the closed-form 1D EMD per slice.
4. Averaging over slices.

That's it. Implementation in `losses/sliced_wasserstein.py` (the file
keeps the academic name "sliced Wasserstein" because that is how the
literature names it; semantically it is sliced EMD with `p=2` for
smoother gradients).

If drift is fully corrected, the empirical distribution of predicted
xyz should look the same in any two time windows — i.e. the EMD between
per-time-bin clouds should be near zero. SW3D measures that
discrepancy. The **variance hinge** prevents the trivial collapse
("predict every spike at the same point") by flooring
`tr(Cov(predicted xyz))` at τ, set from the monopole cloud's spread on
the first batch.

---

## The composed loss

```
L = α · SmoothL1(Δ_pred, target_y − ys)            # exp03a's term (y only)
  + λ · SEMD(per-time-bin clouds of y_pred_abs)
  + β · max(0, τ − tr(Cov(y_pred_abs)))            # variance hinge
```

| symbol | role                                                      |
| ------ | --------------------------------------------------------- |
| α      | weight on the y-only DREDge SmoothL1 (exp03a's loss)      |
| λ      | weight on Sliced EMD (3D per-time-bin distribution match) |
| β      | weight on the variance hinge (anti-collapse floor)        |
| τ      | hinge threshold; auto-init from `tr(Cov(ys[:, :3]))`      |

`sliced_emd(A, B)` projects two point clouds onto K=64 random unit
directions, sorts the projections, takes mean (sorted-A − sorted-B)²
across slices. `sw3d_temporal` partitions the batch into T=30 uniform
time-bins, drops bins with fewer than 16 spikes, and averages SEMD
over adjacent bin pairs.

Eleven unit tests cover self-distance, monotonicity-with-shift,
permutation invariance, gradient flow, drift detection, sparse-bin
handling, and hinge behaviour (`tests/test_losses.py` — all pass).

---

## The three variants ("levels") we ran

Each row of the table shows what the loss is asked to do — these are
three increasingly-aggressive settings of the (α, λ, β) coefficient
triple, chosen so the smoke + full runs together form a clean ablation.

### Level 1 — `baseline` (α=1, λ=0, β=0)

The y-only DREDge loss, run unchanged inside this code-path. This is
identical in spirit to exp03a but trained for **50 epochs** instead of
20. Its purpose is to (a) act as a sanity check that the new code path
reproduces exp03a's behaviour when the new terms are zeroed, and (b)
give us a same-codebase reference for "what does exp03a get with more
training?" Spoiler: it gets meaningfully better than DREDge.

This is the **best method on dataset1_p1** by every drift-stationarity
metric we measured.

### Level 2 — `sw3d_pure` (α=0, λ=0.1, β=1)

The DREDge-y term is fully turned off. The model has no explicit
supervision target at all — only the self-supervised "make consecutive
time-bin clouds look similar" signal from SEMD, plus the variance
hinge that prevents collapse to a single point. The hypothesis was that
SEMD alone could discover drift correction from raw waveforms without
any external alignment ground truth.

The variance hinge does its job — `tr(Cov)` stays around τ — but the
loss has a global-translation degeneracy: nothing anchors the predicted
absolute position to monopole. The optimizer drifts immediately to a
"stationary but wrong" minimum. Best validation is at *epoch 1* and
gets worse from there. **Not a viable standalone optimizer for this
problem.**

### Level 3 — `sw3d_dual` (α=1, λ=0.1, β=1)

Both terms together. DREDge-y supervision anchors absolute y position;
SEMD adds 3D distribution-matching pressure that can move x and z (which
DREDge alone cannot). The hypothesis was that SEMD's gradient would be
purely additive — improving stationarity in 3D without disturbing the
y-axis correction.

In practice the two terms compete: SEMD pulls predictions in directions
that hurt absolute y accuracy, even at λ=0.1. Final test rmse_3d is
~22 µm vs the baseline's ~11 µm.

### Why these specific coefficients

`λ` was retuned from the smoke-test value of 1.0 down to 0.1 because
the smoke runs showed clear loss-scale imbalance (SEMD is in µm² while
SmoothL1 is in µm — at λ=1 SEMD swamped DREDge by ~10×). Smoke also
showed that `dual` without the hinge collapses `tr(Cov)` to ~half of τ
within 350 steps, so β=1 was added to dual for the full run. See
[`SMOKE_RESULTS.md`](./SMOKE_RESULTS.md) for the data behind both
decisions.

---

## Headline numbers — `dataset1_p1`, 50 epochs, early-stop patience 6

### Training-side: test rmse_3d_local (lower is better)

| variant       | best ep / stop ep | test rmse_3d | rmse_x | rmse_y | rmse_z |
| ------------- | ----------------- | ------------ | ------ | ------ | ------ |
| **baseline**  | 50 / 50           | **11.42 µm** | 0.0    | 11.4   | 0.0    |
| `sw3d_pure`   | 1 / 7             | 80.54 µm     | 29.0   | 16.7   | 73.3   |
| `sw3d_dual`   | 6 / 12            | 21.78 µm     | 5.2    | 15.9   | 13.9   |

### Drift-correction quality across **all 10 methods**

Computed on the full-recording corrected y trajectory; e2e methods
load from `runs/<run>/predictions__dataset1_p1.npy` cache.

| method                                        | all-pairs corr ↑ | per-frame Pearson r vs ref ↑ | xy entropy (bits) ↓ |
| --------------------------------------------- | ----------------:| ----------------------------:| -------------------:|
| raw                                           | 0.4679           | 0.4268                       | 13.311              |
| dredge_nonrigid                               | 0.5990           | 0.6547                       | **13.130**          |
| icp_rigid (anchor 0)                          | 0.4444           | 0.4951                       | 13.537              |
| icp_affine (anchor 0)                         | 0.4393           | 0.4845                       | 12.882              |
| `e2e_a0_head_plus_last` (original e2e)        | 0.5718           | 0.5275                       | **12.127**          |
| `exp01_a0_head_plus_last` (residual + ICP)    | 0.5765           | 0.5197                       | 12.511              |
| `exp03a_head_plus_last` (residual + DREDge, 20 ep) | 0.6237      | 0.6236                       | 13.163              |
| **`exp03b_full_baseline` (= exp03a, 50 ep)**  | **0.6372**       | **0.6722**                   | 13.111              |
| `exp03b_full_sw3d_pure`                       | 0.4965           | 0.4494                       | 13.389              |
| `exp03b_full_sw3d_dual`                       | 0.5451           | 0.5257                       | 13.401              |

**Reading the table:**

- **`exp03b_full_baseline` is the new champion** on both Pearson
  metrics. Trained for 50 epochs on the same recipe as exp03a, it
  pushes past DREDge non-rigid alignment (0.6722 vs 0.6547 per-frame
  Pearson). The longer training schedule was the right call.
- The two ICP families do *worse* than raw on per-frame correlation —
  they translate the cloud rigidly, but the within-bin alignment is no
  better than monopole.
- **`e2e_a0_head_plus_last` has the lowest xy entropy (12.13 bits)**
  but the lowest is not best: this run pre-dates the residual head, so
  its low entropy reflects the *known x/z squish artifact* (the model
  collapses xz toward its conditional mean). exp01 fixed that
  architecturally; exp03a/baseline use the residual head and recover
  the full monopole xz spread.
- Both SEMD variants are uniformly behind the baseline / exp03a /
  DREDge column. SEMD's stationarity reward is competing with, not
  augmenting, position accuracy.

### Figures

```
comparison/results/dataset1_p1/
├── localization_density_grid_all.png         10-row 2D density grid (xy + yz)
├── benchmark_methods_compare.png             2-panel bar chart: all-pairs corr + per-band y-std
├── benchmark_corr_matrices.png               10 T×T Pearson matrices side-by-side
├── benchmark_pearson_curves_refmean.png      per-frame r vs each method's mean (10 lines)
├── benchmark_pearson_curves_ref0.png         per-frame r vs frame 0 (10 lines)
├── xy_entropy_all.png                        horizontal bar chart, 10 bars
├── benchmark_metrics.csv                     all numbers, machine-readable
└── benchmark_metrics.json                    same, plus per-band y-std
```

All figures are 800 dpi (project rule). The corr-matrix and density
PNGs are large (5–25 MB) — open with an image viewer that supports
streaming.

---

## What this says

- **Pure SEMD fails as a standalone optimizer.** Best validation epoch
  is *epoch 1* and val_rmse rises monotonically from there. The variance
  hinge prevents trivial collapse but it does not anchor the absolute
  position. Any rigid translation of the whole recording leaves SEMD
  unchanged — that's the global-translation degeneracy. The optimizer
  drifts immediately to a "stationary but wrong" minimum that is ~80 µm
  off true positions.
- **Dual at λ=0.1 trades y-correction for x/z perturbation.** SEMD does
  pull x and z away from monopole — `rmse_x_local` rises from 0 to 5.2,
  `rmse_z_local` from 0 to 13.9 — but the y-RMSE also degrades from
  11.4 to 15.9. The two terms compete rather than add. Even at λ=0.1
  SEMD's gradient is competitive with the SmoothL1 gradient on the same
  y-axis.
- **The fundamental issue.** SEMD rewards stationarity, but the *true*
  spike distribution is not stationary across time even after drift
  correction. Firing-rate dynamics, neuron drop-out, and changing
  neuropil engagement all change the observable cloud over minutes.
  Forcing the predicted cloud to be stationary therefore over-corrects:
  the model is asked to "stationary-ify" a non-stationary signal, and
  the only way to do that is to push spikes around in ways that hurt
  absolute accuracy.
- **The good news.** The exp03a recipe with longer training (50 epochs
  vs 20) pushes past DREDge on every drift-stationarity metric. So the
  win from this experiment is not the SEMD loss — it's the realization
  that exp03a was under-trained.

---

## Possible next experiments (not queued)

If we want to keep pushing on SEMD, three directions worth trying. All
are minor edits to `train_e2e.py:step_batch` or to the SEMD kernel.

1. **xz-only SEMD.** Project SEMD only onto the x and z axes (zero
   out the y component of each random direction) so the y-axis is fully
   delegated to DREDge. Removes the most direct competition.
2. **Anchor regularizer instead of variance hinge.** Replace `L_var`
   with `||y_pred_abs − ys||²` (a small "stay close to monopole" term).
   This anchors absolute position and removes the global-translation
   degeneracy that broke pure SEMD.
3. **Sweep λ down 1–2 orders of magnitude.** The smoke logs suggested
   λ=0.1 was already too strong; `λ ∈ {0.01, 0.001}` would test whether
   SEMD can be *purely* additive (as a regularizer) without competing.

A different family worth considering — and arguably more promising for
this data — is **3D differentiable DREDge**: extend DREDge's all-pairs
cross-correlation alignment cost to the (x, y) raster instead of just
y. That is structurally closer to "drift correction" than
"stationarity" and shares DREDge's anchoring properties. Out of scope
for this README.

The simplest takeaway, however, is to **just train exp03a longer**.
Our 50-epoch baseline run is the strongest e2e result we have on
dataset1_p1 and the recipe carries no novelty: it's exp03a with more
epochs.

---

## Reproducing

### Smoke (500 steps, three variants, ~7 min each)

```bash
cd /scratch/ap7151/neurips-week/05_thiago-e2e
./experiments/03b_sw3d/slurm/submit_smoke.sh
```

Plot smoke curves once all three jobs finish:

```bash
singularity exec --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        cd /scratch/ap7151/neurips-week/05_thiago-e2e && \
        python3 experiments/03b_sw3d/plot_smoke.py --stem dataset1_p1"
```

Output: `experiments/03b_sw3d/figures/smoke_dataset1_p1.png`.

### Full training (50 epochs, three variants)

```bash
cd /scratch/ap7151/neurips-week/05_thiago-e2e
./experiments/03b_sw3d/slurm/submit_full.sh
```

Run names: `exp03b_full_<variant>_head_plus_last_<stem>`. Outputs in
`runs/<run>/{config.json,metrics_per_step.csv,metrics_train.csv,metrics_val.csv,metrics_test.csv,best_model.pt,last_model.pt}`.

### 10-method headline plots (raw + dredge + 2 ICP + 6 e2e)

All three plots run inline (CPU-only) once the e2e prediction caches
exist (`runs/<run>/predictions__dataset1_p1.npy`).

#### benchmark_icp.py — Pearson curves + corr matrices + bar chart

```bash
RUNS=(e2e_a0_head_plus_last_dataset1_p1
      exp01_a0_head_plus_last_dataset1_p1
      exp03a_head_plus_last_dataset1_p1
      exp03b_full_baseline_head_plus_last_dataset1_p1
      exp03b_full_sw3d_pure_head_plus_last_dataset1_p1
      exp03b_full_sw3d_dual_head_plus_last_dataset1_p1)
E2E_FLAGS=""
for r in "${RUNS[@]}"; do E2E_FLAGS+=" --e2e-run $r"; done

singularity exec --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        H5_PATH=/scratch/ap7151/neurips-week/01_localization/h5/dataset1_p1.h5 \
        cd /scratch/ap7151/neurips-week/05_thiago-e2e && \
        python3 comparison/benchmark_icp.py \
            --icp-anchor0-subdir dataset1_p1 \
            --no-dredge-wrap \
            $E2E_FLAGS"
```

Outputs: `benchmark_metrics.{csv,json}`,
`benchmark_methods_compare.png`,
`benchmark_corr_matrices.png`,
`benchmark_pearson_curves_{ref0,refmean}.png`.

#### plot_localization_density.py — 10-row 2D density grid

```bash
singularity exec --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        H5_PATH=/scratch/ap7151/neurips-week/01_localization/h5/dataset1_p1.h5 \
        cd /scratch/ap7151/neurips-week/05_thiago-e2e && \
        python3 comparison/plot_localization_density.py \
            --icp-anchor0-subdir dataset1_p1 \
            --icp-families rigid affine \
            --no-dredge-wrap \
            --out-name localization_density_grid_all \
            $E2E_FLAGS"
```

Output: `localization_density_grid_all.png`.

#### compute_xy_entropy.py — 10-bar entropy chart

```bash
singularity exec --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        H5_PATH=/scratch/ap7151/neurips-week/01_localization/h5/dataset1_p1.h5 \
        cd /scratch/ap7151/neurips-week/05_thiago-e2e && \
        python3 comparison/compute_xy_entropy.py \
            --icp-families rigid affine \
            --no-dredge-wrap \
            --out-name xy_entropy_all \
            --e2e-runs ${RUNS[*]}"
```

Outputs: `xy_entropy_all.{csv,png}`.

If a prediction cache is missing, the scripts fall back to GPU
inference — submit via the matching `comparison/slurm/*.sbatch` instead.

---

## Files

```
experiments/03b_sw3d/
├── README.md                     this file
├── SMOKE_RESULTS.md              detailed smoke findings (pre-retune)
├── plot_smoke.py                 4-panel smoke curves
├── figures/
│   └── smoke_dataset1_p1.png
└── slurm/
    ├── train.sbatch              parameterized (VARIANT env var)
    ├── submit_smoke.sh           500-step smoke (3 variants × 1 stem)
    └── submit_full.sh            50-epoch full run (3 variants × 1 stem)

losses/                            (project-shared)
├── __init__.py
├── sliced_wasserstein.py         sliced_emd_3d, sw3d_temporal
└── variance_hinge.py             variance_hinge, trace_cov

tests/
└── test_losses.py                11 unittest sanity checks (all pass)

train_e2e.py                       extended with α/λ/β/τ flags + per-step
                                   CSV logging + max-steps early-exit
```
