# exp03b smoke results — dataset1_p1, 500 steps each

**Jobs:** `8010259` (baseline), `8010260` (sw3d_pure), `8010261` (sw3d_dual).
All three `COMPLETED` with `ExitCode 0`. Wall clocks: 6:47 / 7:36 / 6:25.

**Plot:** `experiments/03b_sw3d/figures/smoke_dataset1_p1.png` (4 panels:
L_total, L_dredge, L_sw3d, tr(Cov)).

**τ auto-init:** 1640.30 µm² from monopole `tr(Cov(ys[:, :3]))` on the
first batch — used by `sw3d_pure` only.

## What worked

- **Self-supervised SW3D learns.** `sw3d_pure` shows `L_sw3d` decreasing
  from spikes of 300+ down to ~20-40 by step 500 — the self-supervised
  stationarity signal is trainable end-to-end through the residual head.
- **Variance hinge prevents collapse.** `sw3d_pure` keeps
  `tr(Cov(y_pred_abs))` in `[1611, 2024]` µm² across all 500 steps, never
  crossing the τ/2 = 820 collapse line. The hinge fires intermittently
  (when `tr_cov` dips below τ) and goes to zero when it doesn't — exactly
  as designed.
- **Pipeline integrity.** No NaNs, no infs, no OOMs. All three configs
  produce `metrics_per_step.csv` (501 rows including header) and the
  per-step printer shows expected fields (`L_d`, `L_sw`, `L_v`, `trC`,
  `drop`).
- **Bin sparsity behaves as predicted.** ~19-21 of the 30 bins drop per
  batch (spikes pool from ~8 random blocks per batch given `BLOCK_SIZE=256`,
  matching the dataloader analysis from the plan).

## What needs retuning before full launch

- **Loss-scale imbalance.** `L_sw3d` is in µm² (tens to hundreds), `L_dredge`
  is in µm (single digits). With `λ=α=1`, SW3D dominates the gradient:
  - In `sw3d_dual`, `L_dredge` *rises* from 2.9 → 8.5 because the optimizer
    is mostly minimizing `L_sw3d`. The DREDge-y term is effectively
    inactive at these coefficients.
  - **Recommendation:** drop `λ` to `0.05–0.1` (or use `sqrt(L_sw3d)`) so
    the two terms are gradient-balanced. Re-smoke before full run.
- **Dual without hinge collapses.** `sw3d_dual` (β=0) shows `tr(Cov)`
  dropping monotonically 1900 → ~800 µm², crossing τ/2 around step ~350.
  Even with the DREDge-y anchor, λ=1 SW3D pressure is enough to compress
  the predicted cloud.
  - **Recommendation:** `sw3d_dual` should also use `β > 0`. The hinge is
    cheap to compute and clearly necessary whenever SW3D is in the loss.

## Suggested config matrix for the next round

After fixing the two issues above, the variants that make a clean ablation:

| variant         | α   | λ    | β   | what it tests                                        |
|-----------------|-----|------|-----|------------------------------------------------------|
| `baseline`      | 1.0 | 0.0  | 0.0 | reproduce exp03a (sanity)                            |
| `sw3d_pure`     | 0.0 | 0.1  | 1.0 | self-supervised drift correction, no DREDge          |
| `sw3d_dual`     | 1.0 | 0.1  | 1.0 | DREDge-y anchor + SW3D regularizer, both with hinge  |
| `sw3d_dual_lo`  | 1.0 | 0.02 | 1.0 | (optional) lower SW3D weight; near pure-DREDge       |

A second smoke pass (500 steps each, ~20 min total) at these coefficients
before committing GPU hours to the 20-epoch full run is cheap insurance.

## Decision

**Do not launch `submit_full.sh` yet.** Re-smoke at `λ=0.1, β=1` first,
then look at the curves to decide whether dual is genuinely additive or
just a noisier version of pure.

If the user wants to proceed straight to full training without the
re-smoke, the only safe variant at current coefficients is `sw3d_pure`
(α=0, λ=1, β=1) — the only one that didn't show collapse pressure.
