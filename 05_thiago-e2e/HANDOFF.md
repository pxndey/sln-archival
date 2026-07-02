# Handoff — 05_thiago-e2e (Steinmetz dataset*_p* e2e drift correction)

Last updated: 2026-05-04, after PI follow-up experiment fan-out.

## Where the work stands

**Phase 1: original e2e replication (DONE).** Replicated tjv's
within-recording drift correction across all 6 Steinmetz extra-motion
recordings (`dataset{1,2,3}_p{1,2}.h5`). Pretrain test 3D RMSE
**15.985 µm on dataset1_p1**, matching tjv's 15.98 µm reference within
0.005 µm. All 6 stems: pretrain + 2× e2e fine-tune (anchor 0 head /
head_plus_last) + comparison plots.

**Phase 2: PI follow-up experiments (DONE TRAINING; PLOTS IN FLIGHT).**
After observing y improvement but x/z squishing in the localization
density grids, three ablations were spec'd and executed:

| dir | what | status |
|---|---|---|
| `experiments/01_residual_icp/` | residual head: model emits Δxyz, final = monopole + Δ. ICP target. | **12/12 trained** ✓ |
| `experiments/02_dredge_wrap/` | inference: model y → DREDge → applied. Wraps the original e2e checkpoint. | **6/6 wrap files done** ✓ |
| `experiments/03a_residual_dredge/` | residual head + DREDge per-spike y target (instead of ICP). | **12/12 trained** ✓ |

**Anchor 578 was dropped from the pipeline 2026-05-04** — only anchor
0 going forward. All a578 code paths, sbatch loops, and run
directories were removed (24 dirs, ~150 MB freed). The decision
rationale: anchor 0 wins on x/z preservation; anchor 578's affine
family was a noise amplifier on x/z.

Each density grid will produce a 7-row `localization_density_grid.png`
under `comparison/results/<stem>/`:

```
1. raw                                   (monopole positions)
2. dredge_nonrigid                       (DREDge alone)
3. icp_rigid_anchor0                     (per-bin ICP rigid)
4. e2e_a0_head_plus_last_<stem>          (original e2e, the one with squish)
5. exp01_a0_head_plus_last_<stem>        (residual + ICP target)
6. exp03a_head_plus_last_<stem>          (residual + DREDge target)
7. e2e_dredge_wrap                       (exp02; from comparison/results/<stem>/dredge_wrap_y.npz)
```

The plot script auto-detects the wrap npz and adds row 7 if present
(patched in this session — see `comparison/plot_localization_density.py:121–145`).

## Headline numbers so far

dataset1_p1 val_rmse_3d (apples-to-apples, ep 20, local frame):

| variant | RMSE 3D | RMSE x | RMSE y | RMSE z |
|---|---|---|---|---|
| e2e_a0_head_plus_last (original) | 20.31 | 8.91 | 17.56 | **4.95** |
| exp01_a0_head_plus_last (residual + ICP) | 20.20 | 8.86 | 16.09 | **8.41** |

Residual head improves y (~1.5 µm) but anchor 0's rigid family makes z
slightly worse on the *target-fit* metric. The x/z **density grid plot**
is the headline test — fit-RMSE doesn't tell the squish story. **Wait
for the 7-row grids to finish before drawing conclusions.**

## What you would do next

1. **Wait for the 6 density grid plots to land** (~15–30 min from
   2026-05-04 ~07:50 ET). Files:
   `comparison/results/<stem>/localization_density_grid.png`.

2. **Visual review of x/z preservation:**
   - Compare row 1 (raw) vs row 4 (original e2e) vs row 5 (exp01) on
     the xy column. Original e2e should show the squish; exp01 should
     restore raw's spread.
   - Same for row 6 (exp03a) — should look like raw on x/z (DREDge
     doesn't move them), and y reflects DREDge's correction.
   - Row 7 (exp02 wrap) shows what model+DREDge looks like — y matches
     row 2 (DREDge alone) plus model's contribution.

3. **If exp01 fixes the squish (likely):** decide which variant is the
   production model. Probably `exp01_a0_head_plus_last_<stem>` — the
   residual formulation is architecturally cleaner.

4. **If you also want apples-to-apples Pearson curves and benchmarks:**
   resubmit `comparison/slurm/{plot_best_comparison,benchmark_icp,plot_anchor_tracks_e2e}.sbatch`
   with `E2E_RUNS` pointing at the new exp01/exp03a runs. Pattern:
   ```bash
   E2E_RUNS="e2e_a0_head_plus_last_$STEM \
             exp01_a0_head_plus_last_$STEM \
             exp03a_head_plus_last_$STEM"
   ```
   These will OVERWRITE the existing comparison/results/<stem>/
   files (timestamps from May 4 03:08–04:15 — historical reference).
   Save copies first if you want to preserve the originals.

5. **Re-evaluate exp01's metrics_test.csv if needed.** Three of d1p1's
   exp01 runs (`a0_head`, `a0_head_plus_last`, `a578_head` — already
   deleted) ran *before* the test-eval flag fix and have bogus
   `metrics_test.csv` (showing 48 µm). Their checkpoints are valid;
   only the test metric is wrong. Other stems' exp01 runs were
   completed *after* the fix → clean test metrics.

## Known bugs fixed this session

All in `train_e2e.py` and `comparison/run_dredge.py`. Documented in
`README.md` under "Plot bugs caught on first parallel run" and
"Residual-head experiment bugs caught on first run":

1. **Bug A** — `comparison/slurm/plot_anchor_tracks_e2e.sbatch` not
   forwarding `--icp-subdir`. Fixed.
2. **Bug B** — `encoder_pretrain/` hardcoded paths in 3 plot scripts
   after layout reorg. Fixed (use `cfg.SPLITS_DIR` and `ROOT/runs`).
3. **Bug C** — `bench_icp.sbatch` `--mem=24G` OOM when E2E_RUNS set.
   Bumped to 64G.
4. **Bug D** — `plot_anchor_tracks_e2e.py:277` used unnamespaced
   `splits/_all_for_e2e_plot.npy` instead of per-stem path. Fixed.
5. **Bug E** — residual head zero-init: `model.head` is a Sequential,
   not a single Linear. Use `model.head[-1]` (the final Linear before
   the (Δx, Δy, Δz) output).
6. **Bug F** — final test-eval pass missed `predict_residual` /
   `target_source` flags → bogus 48 µm test RMSE. Fixed (line 519).
7. **Bug G** — `motion.spatial_bins_um` is shared across segments
   (1D ndarray), not list-per-segment. Use directly without `[0]`.

## Pipeline state files

- **READMEs**: `README.md` (entry point), `experiments/README.md`
  (cross-experiment overview), `experiments/<exp>/README.md` (each
  experiment's mechanics + expected outcome).
- **CODE-README.md**: longer historical doc; still has some 578
  prose. Trim if/when desired.
- **05_e2e-al032/HANDOFF.md**: separate handoff for the chronic
  AL032 adaptation. Independent track; the within-recording (this
  dir) is not a prerequisite for chronic.

## Useful commands when resuming

```bash
# what's running
squeue -u ap7151 -o "%.10i %.30j %.10T %.10M %R" | grep -E "exp0|plot_loc|wrap"

# what completed/failed in last 2h
sacct -u ap7151 --starttime=now-2hours --format=JobID,JobName%30,State,Elapsed,ExitCode -X

# spot-check a run's val RMSE
tail -1 runs/exp01_a0_head_plus_last_dataset1_p1/metrics_val.csv

# regenerate comparison plots with all 3 experiments
H5_DIR=/scratch/ap7151/neurips-week/01_localization/h5
CODE=/scratch/ap7151/neurips-week/05_thiago-e2e
for STEM in dataset1_p1 dataset1_p2 dataset2_p1 dataset2_p2 dataset3_p1 dataset3_p2; do
    RUNS="e2e_a0_head_plus_last_$STEM exp01_a0_head_plus_last_$STEM exp03a_head_plus_last_$STEM"
    sbatch --export=ALL,H5_PATH=$H5_DIR/$STEM.h5,E2E_RUNS="$RUNS",\
EXTRA_ARGS="--icp-anchor0-subdir $STEM" \
        $CODE/comparison/slurm/plot_localization_density.sbatch
done

# total disk usage
du -sh /scratch/ap7151/neurips-week/05_thiago-e2e/{runs,comparison/results}
```

## Status as of handoff

- **Training: complete** (24 e2e + 12 residual + 12 residual-DREDge = 48 runs, all checkpoints on disk).
- **DREDge fits: complete** for all 6 stems.
- **Wrap outputs: complete** for all 6 stems (d1p1 just rebuilt 07:48).
- **Density grids: in flight** (6 jobs PENDING, ETA 15–30 min).
- **Other comparison plots (best, anchor_tracks, benchmark_icp): not regenerated** with new variants. Decide after viewing density grids whether to.
- **CODE-README.md: lightly stripped of 578 references** (anchor 578 dropped).
