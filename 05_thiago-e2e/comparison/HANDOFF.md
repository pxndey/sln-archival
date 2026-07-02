# Handoff — drift correction pipeline (dataset1_p1)

Last updated: 2026-05-03.

## Where things stand

End-to-end fine-tuning is done for both anchors × both unfreeze modes.
Anchor-tracks rasters and the ICP-vs-DREDge benchmark are wired up and
have been run. **Pending:** re-run the benchmark with `E2E_RUNS=...` to
add the 4 e2e variants alongside DREDge/ICP, and re-run the anchor-0
plot using the h100 run name (the a100 `e2e_a0_head` job failed empty).

## Pipeline summary

| step | script | sbatch | output |
|---|---|---|---|
| Vendor solver libs | — | — | `transforms_icp_lib/{fit_3d.py, metrics.py}` (verbatim from AM via the symlink at `/scratch/tjv235/lab_research/sfm/am15577_clean_run/Transformations/Transformer_localization_cleandata/code/transforms_xy_aware/`) |
| Recon: per-bin N_pair | `recon_npair.py` | `slurm/recon_npair.sbatch` | `transforms_icp/recon_npair_*` |
| Per-bin fits, seeded | `transforms_icp.py` | `slurm/transforms_icp.sbatch` (with `SEED=1`) | `transforms_icp/anchor{0,578}_seeded/{matrices.json, summary.csv, diagnostics.json}` |
| Anchor-tracks rasters (ICP) | `plot_anchor_tracks_icp.py` | `slurm/plot_anchor_tracks_icp.sbatch` | `transforms_icp/anchor_tracks_pre_rigid_affine{,_zoomed}.png` |
| Benchmark (ICP, DREDge, e2e) | `benchmark_icp.py` | `slurm/benchmark_icp.sbatch` | `transforms_icp/benchmark_methods_compare.png`, `benchmark_corr_matrices.png` (T×T heatmaps), `benchmark_pearson_curves_{ref0,ref578,refmean}.png`, `benchmark_metrics.{csv,json}` |
| Motion-metrics (Pearson r sweep) | `motion_metrics.py` | `slurm/motion_metrics.sbatch` | `metrics/per_frame_corr_*` |
| E2E fine-tune (4 variants) | `encoder_pretrain/train_e2e.py` | `encoder_pretrain/slurm/train_e2e.sbatch` | `runs/e2e_a{0,578}_{head,head_plus_last}[_h100]/` |
| E2E anchor-tracks rasters | `plot_anchor_tracks_e2e.py` | `slurm/plot_anchor_tracks_e2e.sbatch` | `transforms_icp/e2e_anchor_tracks_anchor{0,578}.png` |
| Focused 3+ method comparison | `plot_best_comparison.py` | `slurm/plot_best_comparison.sbatch` | `transforms_icp/best_comparison_{raster,raster_zoomed,pearson_to_mean,pearson_to_mean_from<N>,corr_matrices}.png` |
| Aggregated XY/YZ density grid | `plot_localization_density.py` | `slurm/plot_localization_density.sbatch` | `transforms_icp/localization_density_grid.png` |

## Key findings to date

### ICP fits (seeded)
- Seeding the 3D ICP with the 2D-ICP `ty_um` was critical: unseeded NN
  snapped to wrong-cluster neighbors, giving ~zero drift estimates.
  After seeding, median (4D rigid t_y − 2D ICP ty) ≈ 0 with std 9.6 µm
  (was +20/16.9). Use the `_seeded/` outputs everywhere.
- Affine wins both anchors (+37% improvement_pct anchor 0, +51% anchor
  578). Drop projective.

### Benchmark (full recording)

| method                       | ref | all-pairs r | Pearson→ref | Pearson→mean |
|------------------------------|-----|-------------|-------------|--------------|
| raw                          | 0   | 0.468       | 0.427       | (lower)      |
| **dredge_nonrigid**          | 0   | **0.599**   | **0.655**   | **0.774**    |
| icp_rigid_anchor0_seeded     | 0   | 0.444       | 0.495       | —            |
| icp_affine_anchor0_seeded    | 0   | 0.439       | 0.485       | —            |
| icp_affine_anchor578_seeded  | 578 | 0.496       | 0.523       | —            |
| e2e_a0_head_h100             | 0   | 0.529       | 0.493       | —            |
| **e2e_a0_head_plus_last**    | 0   | **0.572**   | 0.523       | **0.756**    |
| e2e_a578_head                | 578 | 0.491       | 0.447       | —            |
| e2e_a578_head_plus_last      | 578 | 0.503       | 0.448       | —            |

**Headline:** e2e_a0_head_plus_last is the best non-DREDge method
on every metric. On the symmetric Pearson-vs-mean it matches DREDge
within 2.4% (0.756 vs 0.774). The per-bin 4×4 supervision targets had
all-pairs r *worse than raw* (0.44 vs 0.47) due to per-spike rotational
jitter; the e2e model raised that to 0.57 — exactly the predicted
"smooth out per-bin noise via per-spike loss" effect.

Anchor 578 e2e didn't improve much over its supervision (similar
all-pairs r ~0.50). Likely because anchor-578 trains on ~1.6M spikes
(vs 2.3M for anchor 0) over a narrower drift regime — less to learn
beyond what the supervision already gives.

- DREDge is the gold standard on raster metrics (~30% better all-pairs r
  than raw). The per-bin 4×4 corrects global drift (band 1 std drops)
  but adds spike-level rotational jitter that all-pairs Pearson
  penalizes — ICP all-pairs r is *slightly worse than raw*.
- Anchor 578 is the best ICP variant on every metric (substantive
  anchor choice helps).
- The point of ICP is closed-form 4×4 **supervision targets** for the
  e2e model. DREDge gives a displacement field, not transforms.

### E2E fine-tune (val rmse_3d_local, µm)
- Anchor 0: ~20.4 µm (head_plus_last and h100 versions); 20.7 µm (head)
- Anchor 578: ~18.3 µm (all variants)
- `head` vs `head_plus_last` are within 0.05 µm — encoder features were
  good enough that unfreezing the last layer adds nothing meaningful.
  Default to `head` only going forward.

## Naming gotcha — e2e run dirs

Each (anchor, unfreeze) pair was launched on **both a100 and h100**.
Only the h100 jobs got a `_h100` suffix in their run name:

| logical variant      | a100 dir              | h100 dir                    | a100 status |
|----------------------|------------------------|------------------------------|-------------|
| anchor 0, head       | `e2e_a0_head`          | `e2e_a0_head_h100`           | **FAILED (empty dir, no checkpoint)** |
| anchor 0, head+last  | `e2e_a0_head_plus_last`| `e2e_a0_headLast_h100`       | OK          |
| anchor 578, head     | `e2e_a578_head`        | `e2e_a578_head_h100`         | OK          |
| anchor 578, head+last| `e2e_a578_head_plus_last`| `e2e_a578_headLast_h100`   | OK          |

For consistency, prefer the `_h100` versions everywhere
(`e2e_a0_head_h100`, `e2e_a0_headLast_h100`, `e2e_a578_head_h100`,
`e2e_a578_headLast_h100`). The empty `e2e_a0_head` will trip
downstream scripts with `FileNotFoundError: config.json` if used.

## What to do next

1. **Longer/regularized e2e training** (in progress / queued).
   Initial fine-tune used 20 epochs, weight_decay=1e-4, ES=6. The
   sbatch now exposes `WEIGHT_DECAY`, `EARLY_STOP_PATIENCE`, and
   `SCHED_PATIENCE` so we can probe whether more capacity hurts:
   ```
   ANCHOR=0   UNFREEZE=head_plus_last EPOCHS=60 WEIGHT_DECAY=5e-4 \
     EARLY_STOP_PATIENCE=10 SCHED_PATIENCE=3 RUN_NAME=e2e_a0_headLast_long \
     sbatch --job-name=e2e_a0_headLast_long --partition=h100_tandon \
     --gres=gpu:h100:1 --export=ALL encoder_pretrain/slurm/train_e2e.sbatch
   ANCHOR=578 UNFREEZE=head_plus_last EPOCHS=60 WEIGHT_DECAY=5e-4 \
     EARLY_STOP_PATIENCE=10 SCHED_PATIENCE=3 RUN_NAME=e2e_a578_headLast_long \
     sbatch --job-name=e2e_a578_headLast_long --partition=h100_tandon \
     --gres=gpu:h100:1 --export=ALL encoder_pretrain/slurm/train_e2e.sbatch
   ```
   Note: model dropout (0.1) is baked into the vendored
   `nn.TransformerEncoderLayer` and not CLI-tunable. Bumping requires
   forking the model wrapper.

2. **Re-benchmark the long runs** once they finish:
   ```
   E2E_RUNS="e2e_a0_headLast_long e2e_a578_headLast_long" \
     sbatch --partition=a100_tandon --gres=gpu:1 --export=ALL \
     motion_estimation/slurm/benchmark_icp.sbatch
   ```

3. **Optional cleanups** depending on results:
   - Tighten ICP `--max-pair-dist` (currently 50 µm; recon shows 0%
     bins below projective minimum even at this gate).
   - If e2e on long-range Pearson lags but on all-pairs is fine,
     the model has the global drift right but is still introducing some
     local jitter — try a smoothness regularizer.

4. **Localization density movie** (deferred). The static
   `plot_localization_density.py` aggregates over the whole recording.
   To turn it into a per-time-window movie, add a `--time-window-sec`
   flag that emits one PNG per N-second window, then `ffmpeg` them
   together. The current script's `model_corrected_y(..., return_full=True)`
   already gives you the per-spike corrected xyz needed; only the
   plotting loop changes.

## Gotchas

- **`--export=` in slurm splits on commas.** Use shell env +
  `--export=ALL` for any value with commas (e.g. `REF_WINDOWS=1,5,30`).
- **Per-bin 4×4 uses ORIGINAL B coords for fitting** (plan §3). The
  ICP-warped Bc is only for finding pairs.
- **`per_bin_cluster_centroids` is duplicated** across `transforms_icp.py`
  and `recon_npair.py`. If you change one, change both.
- **"Session" in this codebase = 1-second time bin**, not a recording
  session. `n_sessions = 1958` in H5 attrs.
- **HDF5 load is the dominant cost** (~20–30 s) for everything. Plan
  any new analysis script around that ceiling.
- **Anchor-578 outputs live in bin-578's coord frame** — don't compare
  Pearson r against frame-0 ref naively. Use natural ref per method
  (`benchmark_icp.py` already does this; the bar plot annotates ref
  per row).
- **Anchor-578 e2e wasn't trained on bins < 578** — applying the model
  to those spikes is OOD. Visualization shows raw y for those bins via
  default identity behavior; the metric is honest at the spike level.
