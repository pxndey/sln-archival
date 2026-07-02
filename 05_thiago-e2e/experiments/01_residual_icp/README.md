# Experiment 01 — residual head + ICP target

## What this tests

PI input #1 with the architectural fix from our discussion: the model
predicts **Δxyz** (a per-spike correction) instead of absolute xyz.
Final localization = `xyz_local_tpca + Δ`. Loss is on `Δ_pred` vs
`(ICP_target − xyz_local_tpca)`.

This is the canonical fix for the x/z squish observed in the original
e2e runs. With absolute prediction + L1 loss, the model regresses
toward the conditional mean of noisy x/z targets → x/z spread
collapses. With residual prediction + zero-init head, the model
outputs ~0 by default, so x/z fall through the skip connection
**unchanged from the monopole**. The model only learns to produce
nonzero Δ where there's signal in the input — y for within-recording
drift; potentially x/y/z for chronic.

## What changes vs. the parent pipeline

The parent `train_e2e.py` now accepts:
- `--predict-residual` — interpret model output as Δxyz; zero-init head
  after loading pretrain so initial Δ ≈ 0; loss on `Δ_pred` vs
  `target − ys`.
- `--target-source icp_json` (default) — derive target from the per-bin
  4×4 ICP transforms in `--anchor-json` (existing behavior).

`comparison/plot_anchor_tracks_e2e.py:model_corrected_y` reads
`predict_residual` from each run's `config.json` and reconstructs
`final = ys + Δ` before plotting.

## What you queue

12 e2e fine-tunes — 6 stems × {head, head_plus_last} (anchor 0 only;
anchor 578 dropped 2026-05-04). Reuses existing pretrain checkpoints
(`runs/raw2tpca_<stem>`) and ICP JSONs from
`04_matching/results/transforms_icp/`. Run names:
`exp01_a0_{head,head_plus_last}_<stem>`.

```bash
sbatch slurm/train.sbatch    # one variant; loop in submit script
```

## Expected outcome

`comparison/results/<stem>/localization_density_grid.png` should show
the e2e rows' x/z columns matching the monopole row almost exactly,
with y showing the ICP-correction. If x/z still squishes, the failure
mode is deeper than just regression-to-mean — investigate before
trying experiments 02/03a.
