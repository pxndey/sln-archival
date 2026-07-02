# Experiment 02 — DREDge wrap at inference

## What this tests

PI input #2: wrap the model with DREDge at inference. Pipeline:

```
raw spikes → e2e model → y_pred → DREDge.estimate_motion() → y_final
                                         ↑
                          uses model y_pred as input;
                          can't be worse than DREDge(raw) by construction.
```

DREDge has the last word: whatever the model emits, DREDge re-aligns
all pairs of time bins. So `dredge(model) ≥ dredge(raw)` on DREDge's
own objective. The interesting question is: does `dredge(model)`
recover *more* than `dredge(raw)` on stability metrics — i.e. does
the model contribute anything beyond what DREDge alone can do?

## What you queue

Two sbatch scripts in dependency order:

1. **`run_dredge.sbatch`** — fit DREDge per recording. CPU-only,
   ~1 h per recording. Submit one job per stem missing under
   `comparison/dredge_outputs/<stem>/`. dataset1_p1 already has
   tjv's DREDge fit copied in; the other 5 need new runs.
   ```bash
   sbatch --export=ALL,H5_PATH=$H5_DIR/dataset1_p2.h5 slurm/run_dredge.sbatch
   ```

2. **`apply_wrap.sbatch`** — model inference + DREDge wrap + plot.
   Depends on (1) for non-d1p1 stems. GPU job, ~10 min.
   ```bash
   sbatch --export=ALL,H5_PATH=$H5_DIR/dataset1_p1.h5,\
   E2E_RUN=e2e_a0_head_plus_last_dataset1_p1 slurm/apply_wrap.sbatch
   ```

## What e2e checkpoint to wrap

Default: the `e2e_a0_head_plus_last_<stem>` from the previous
non-residual fan-out. After Experiment 01 finishes, you can rerun
this with the residual checkpoints (`exp01_a0_head_plus_last_<stem>`)
to compare.

## Outputs

`comparison/results/<stem>/dredge_wrap_*.{png,csv,npz}`:
- `dredge_wrap_pearson_to_mean.png` — 4-line per-frame Pearson r curve:
  raw / dredge_alone / e2e / e2e_wrap. Headline figure.
- `dredge_wrap_metrics.csv` — NCC adjacent + Pearson-r-to-mean per method.
- `dredge_wrap_y.npz` — saved corrected y arrays for all 4 methods.

## Required inputs

- DREDge motion.npz at `comparison/dredge_outputs/<stem>/{rigid,nonrigid}/motion.npz`
  (run_dredge.sbatch produces this).
- Trained e2e checkpoint at `runs/<run_name>/best_model.pt`.
- Raw .bin/.meta at `/scratch/ap7151/data/neurips-26-extra-motion/dataset<N>/p<M>_g*_t0.imec0.ap.{bin,meta}`.

## Expected outcome

Headline: `e2e_wrap` curve sits at-or-above `dredge_alone` everywhere
on the per-frame Pearson plot. By how much depends on whether the e2e
model contributed a signal DREDge alone can't recover.
