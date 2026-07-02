# Per-bin 3D transforms via ICP correspondences — dataset1_p1

## Goal
For each 1-second time bin `j ∈ [1, 1957]`, fit five closed-form 3D
transformation matrices that map bin-`j` spike positions onto bin-0
("first session" anchor) positions. Mirrors AM's pipeline in
`/scratch/am15577/UnitMatch/Clean run/Transformations/Transformer_localization_cleandata/Split1/transforms_xy_aware/`,
but replaces UnitMatch tracked-unit identity matching with **3D ICP**
correspondence-finding (since dataset1_p1 is a single recording — no
cross-session UnitMatch table is available, and a per-cluster spatial
ICP gives the same kind of `(A, B)` matched-point arrays the colleague's
fitter consumes).

The five families come from `fit_3d.py` (vendored verbatim from AM's
codebase): translation (3 DOF), rigid (6), similarity (7), affine (12),
projective (15). All return 4×4 homogeneous matrices.

## Inputs
- `h5_chunked/dataset1_p1_chunked.h5`
  - `sample_index`, `session_id` (1-s bin index, 0..1957)
  - `ks_cluster_id` (per-spike KS cluster label; stable across bins
    within a single recording)
  - `xyz_global_tpca` (per-spike global probe coords from tPCA monopolar
    localization — same field DREDge ran on)
  - `amplitude`

## Pipeline (per anchor bin = 0)
1. **Per-bin point clouds.** For each bin `j`, build `P_j ∈ R^{N_j × 3}`
   = per-cluster mean `(x, y, z)` over spikes with `session_id == j`.
   One point per active cluster in that bin. Track cluster ids alongside
   for diagnostics, but the matching downstream is purely spatial.
   - Default: per-cluster centroids (sparse, well-separated landmarks).
   - Optional `--cloud spike`: raw per-spike points (denser, noisier NN).
2. **3D rigid ICP, B → A.** Initialize `B = P_j`, `A = P_0`.
   Repeat up to `--icp-iters` (default 20):
   - KDTree on `A`; for each `b ∈ B` find nearest neighbor in `A`.
   - Drop pairs with distance > `--max-pair-dist` (default 50 µm).
   - Solve weighted Kabsch on the surviving pairs to get `(R, t)`.
   - Update `B ← R B + t`. Stop when `|Δt| < 0.05 µm`.
   The point of ICP here is correspondence discovery, not the transform
   itself.
3. **Final NN pairs as correspondences.** After convergence, take the
   final NN pairs (still gated by `--max-pair-dist`) → `A_corr ∈ R^{N_pair × 3}`,
   `B_corr ∈ R^{N_pair × 3}`. **Use the original (un-ICP'd) B coords.**
4. **Fit five families on `(A_corr, B_corr)`.** Call
   `fit_3d.fit_all(A_corr, B_corr)` — translation, rigid, similarity,
   affine, projective. Each returns a 4×4 H + diagnostics.
5. **Evaluate.** `metrics.all_metrics(A_corr, B_corr, B_after)` → RMSE,
   MAE, median, per-axis MAE, before/after, improvement %. Flag
   projective invalid if `rmse_after > 5 × rmse_before` or
   `null_space_gap < 1e-3` (matching AM's thresholds).

## Outputs (`motion_estimation/transforms_icp/`)
Schema mirrors AM's so any downstream comparison code is drop-in:
- `pairwise_transform_matrices.json`
  - `{anchor: 0, pairs: {"<bin_j>": {"<family>": [[4×4]]}}, matrix_shape: [4,4]}`
- `pairwise_transform_summary.csv`
  - one row per `(bin_j, family)`: `source, source_idx, anchor, family,
    n_matched, n_icp_iters, icp_residual_rmse, rmse_before, rmse_after,
    mae_before, mae_after, median_before, median_after,
    mae_{x,y,z}_{before,after}, delta_rmse, improvement_um,
    improvement_percent, well_conditioned, improved, invalid,
    invalid_reason`
- `transform_diagnostics.json`
  - per `(bin_j, family)`: solver-side conditioning numbers, singular
    values, valid/improved flags

## CLI
```
python motion_estimation/transforms_icp.py \
  [--cloud cluster|spike]      # default: cluster
  [--anchor-bin 0]
  [--bins j_lo:j_hi]           # default: all 1957
  [--max-pair-dist 50]         # µm
  [--icp-iters 20]
  [--icp-tol 0.05]             # µm
  [--min-spikes-per-cluster 3] # drop clusters with < N spikes in a bin
  [--min-pairs 4]              # skip bins with too few NN matches
                               # (4 = affine min, 5 = projective min)
```

## Open questions deferred until after first run
1. **Per-cluster vs per-spike cloud.** Default cluster; the spike option
   is there as a stress test. After the first run we can compare RMSE
   distributions on a few bins to decide.
2. **Cluster ID source.** Default `ks_cluster_id`; `um_uid_*` flags are
   available but redundant in a single recording.
3. **N_pair distribution per bin.** If most bins have N < 5, projective
   will skip everywhere → may need to relax `--max-pair-dist` or
   downsample to longer bins (e.g., 5-s instead of 1-s) for the
   higher-DOF families specifically. Reconnaissance script before full
   run: print histogram of N_pair across all 1957 bins for the chosen
   `--max-pair-dist`.

## Reuse / vendoring
- `fit_3d.py` and `metrics.py` from AM's `transforms_xy_aware/code/`:
  copy verbatim (pure numpy, no other deps) into
  `motion_estimation/transforms_icp_lib/` so the dataset1_p1 pipeline
  is self-contained but bit-identical to the colleague's solver.
- ICP loop: lift the 2D version in `icp_session_alignment.py` to 3D
  (KDTree on `(x, y, z)` instead of `(x, y)`, Kabsch SVD instead of
  closed-form translation).

## Why ICP instead of UnitMatch identity
Colleague's pipeline matched units across days using UnitMatch labels —
the `(A, B)` arrays were "the same neuron's centroid in session 1 and
session j". For dataset1_p1 (single recording, KS cluster IDs already
consistent across 1-s bins) we *could* match by `ks_cluster_id`, but:
- Many clusters fire in only a subset of 1-s bins → sparse identity
  matches per-pair, too few for affine/projective.
- ICP recovers correspondences purely from spatial proximity, so a
  cluster present in bin 0 can match a *different but nearby* cluster
  in bin j when they coincide in space — this is the right behaviour
  for a drift estimator (we want what's at position p in bin 0 to map
  to what's at position p+drift(p) in bin j, regardless of identity).
- It also degrades gracefully when KS oversplits or merges differ
  between bins.
