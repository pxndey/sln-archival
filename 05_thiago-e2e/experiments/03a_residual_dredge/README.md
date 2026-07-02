# Experiment 03a — residual head + DREDge target

## What this tests

PI input #3 (target-based interpretation): replace the per-bin ICP
4×4 supervision with **DREDge's per-spike y-shift** as the target.
Combined with the residual head from Experiment 01, the supervision
becomes:

```
target_y     = xyz_local_tpca_y - dredge_dy_at(t_spike, global_y)
target_x     = xyz_local_tpca_x      (unchanged — DREDge doesn't move x)
target_z     = xyz_local_tpca_z      (unchanged)
loss         = SmoothL1( Δ_pred,  target − xyz_local_tpca )
final_xyz    = xyz_local_tpca + Δ_pred                  (at inference)
```

Concretely: the model learns a per-spike y-correction supervised by
DREDge's all-pairs alignment field instead of by ICP's per-bin
centroid-Kabsch fit. x and z are pinned to monopole through the
residual head.

This sidesteps the ICP-target problem (per-bin centroid noise bleeds
into x/z warps) entirely — DREDge fits 1D translation only, so x/z
are physically uncorrupted in the supervision.

## What you queue

Three sbatch scripts in dependency order:

1. **DREDge fit per recording** — same as Experiment 02's `run_dredge.sbatch`.
   You get this for free if you run Experiment 02 first.
2. **`train.sbatch`** — fine-tune the residual model with DREDge target.
   ~10 min per (stem, anchor, unfreeze). 24 jobs total for full fan-out
   (6 stems × 2 anchors × 2 unfreeze modes), but anchor doesn't apply
   here — DREDge is anchored at t=0 implicitly. Reduce to 12 jobs:
   6 stems × 2 unfreeze modes.
   ```bash
   sbatch --export=ALL,STEM=dataset1_p1,UNFREEZE=head,\
   H5_PATH=$H5_DIR/dataset1_p1.h5 slurm/train.sbatch
   ```
3. **Comparison plots** — same as the parent's `comparison/slurm/*` —
   no changes needed, they automatically honor `predict_residual`
   from each run's config.json.

## Inputs required

- DREDge motion.npz at `comparison/dredge_outputs/<stem>/nonrigid/motion.npz`
  (run experiment 02's `run_dredge.sbatch` first).
- Pretrain checkpoint at `runs/raw2tpca_<stem>/best_model.pt`.

## Expected outcome

Compared to Experiment 01 (residual + ICP target):
- x/z columns in `localization_density_grid.png` should look
  **identical to monopole** — DREDge can't move x/z.
- y column should match DREDge's correction smoothness pattern
  (which differs from ICP's per-bin pattern at bin boundaries).
- Per-frame Pearson r should be at-or-above ICP-target's curve if
  DREDge's all-pairs objective is more aligned with the metric than
  ICP's per-bin centroid fit.

If 03a clearly beats 01 on the Pearson curve, the supervision target
matters; ICP's per-bin fit was the limiting factor. If 03a ≈ 01 on
y but 03a's x/z are cleaner, the residual head was doing the heavy
lifting and the target source is secondary.
