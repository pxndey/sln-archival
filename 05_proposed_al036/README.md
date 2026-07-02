# 05_proposed — SLN ↔ DREDGE iterative spike localization

Self-supervised refinement of spike localizations on Neuropixels recordings,
co-trained with motion estimation. The network and the motion estimator
reinforce each other: better localizations → cleaner motion estimate → better
gradient signal for the network. See `EVAROL_PLAN.md` for full method,
objective, and acceptance criteria.

**Status**: full pipeline run on all 6 partitions (`dataset{1,2,3}_p{1,2}`).
Mean windowed-ρ lift is **+0.16** across sessions (raw → SLN+DREDGE); 5/6
satisfy C1 strictly (ρ_raw < ρ_mp_dredge < ρ_sln_iter). Entropy drops 0.09–0.15
nats — strict-fails C2 (≥) but every session stays well above the 5-nat
collapse floor (7.76–8.50 nats).

Per-session windowed ρ:

| dataset | ρ_raw | ρ_mp_dr | ρ_sln | E_raw | E_sln |
|---------|-------|---------|-------|-------|-------|
| d1p1 | 0.682 | 0.731 | **0.817** | 8.31 | 8.23 |
| d1p2 | 0.744 | 0.796 | **0.876** | 8.05 | 7.95 |
| d2p1 | 0.675 | 0.712 | **0.794** | 8.39 | 8.29 |
| d2p2 | 0.679 | 0.764 | **0.845** | 8.37 | 8.27 |
| d3p1 | 0.561 | 0.550 | **0.738** | 8.66 | 8.50 |
| d3p2 | 0.564 | 0.668 | **0.793** | 7.90 | 7.76 |

dataset3_p1 is the only partition where DREDGE-on-monopolar slightly *hurts*
ρ (0.561 → 0.550); SLN+DREDGE still recovers strongly (+32 % rel). It's also
the only partition with non-zero rigid x-drift detected (|Δx|=4 µm).

---

## Layout

```
05_proposed/
├── EVAROL_PLAN.md        method, objective, acceptance criteria
├── README.md             (this file)
├── code/
│   ├── config.py         paths, hyperparams, voxel grid (env-overridable)
│   ├── model.py          vendored TransformerRowColCentroidXY10 + chunked_forward
│   ├── soft_histogram.py differentiable separable Gaussian + scatter-add
│   ├── histogram_losses.py pairwise NCC, spatial entropy, tether
│   ├── dredge_wrapper.py  spikeinterface estimate_motion + 1D x-drift +
│   │                      MotionPackage (T×Y, Δx) save/load
│   ├── h5_dataset.py     in-RAM bin-grouped loader, time-bin train/val split
│   ├── train_sln_dredge_iterative.py  outer K loop (DREDGE ↔ SLN), --resume
│   ├── compare_localization_methods.py  3-method (raw / mp_dredge / sln_iter)
│   │                      figs + acceptance.json
│   ├── cache_inference.py  one-shot heavy: SLN forward + motion apply →
│   │                       inference/<stem>/ (frees future plots from the GPU)
│   ├── plots/            single-purpose plot scripts (one plot = one file)
│   │   ├── inference_cache.py            mmap loader for inference/<stem>/
│   │   ├── raster_top_bottom.py          raw vs SLN+DREDGE raster, grey, tight
│   │   ├── entropy_timeseries.py         per-bin E_t with collapse-floor shading
│   │   ├── entropy_raw_vs_sln_scatter.py per-session E̅_raw vs E̅_sln scatter
│   │   ├── rho_raw_vs_sln_scatter.py     per-session ρ̅_raw vs ρ̅_sln scatter
│   │   └── make_pptx_pairwise_corr.py    6-slide PPTX of T×T pairwise NCC
│   │                                      heatmaps (raw / mp_dredge / sln_iter)
│   └── sbatch/
│       ├── train_full.sbatch       h100_tandon, 80 GB, 10 h, USR1 trap
│       ├── compare.sbatch          h100_tandon, 64 GB, 2 h
│       ├── cache_inference.sbatch  h100_tandon, 64 GB, 30 min
│       ├── plot.sbatch             cpu_short, 8 GB, 20 min  (light plots)
│       ├── plot_gpu.sbatch         h100_tandon, GPU         (heavy plots)
│       └── smoke.sbatch / smoke.sh end-to-end smoke test
├── runs/<run-name>/      sln_best.pt, sln_last.pt (model+opt), history.csv,
│                         motion_iter{k:02d}.npz, final_motion.npz, config.json
├── inference/<stem>/     gl_raw.npy, gl_sln.npy, gl_sln_corrected.npy,
│                         time_s.npy, amplitude.npy, peak_channel.npy,
│                         bin_id.npy, final_motion.npz, manifest.json
├── figs/<run-name>/
│   ├── raster_top_bottom.png
│   ├── entropy_timeseries.png       cache-driven, with floor shading
│   └── comparison/
│       ├── acceptance.json
│       └── {raw,mp_dredge,sln_iter}/
│           {raster.png, pairwise_corr.{png,npy}, entropy_timeseries.png}
├── figs/pairwise_corr.pptx          6-slide PPTX (one slide / partition)
└── misc/
    ├── cache/baseline_GL__<stem>.npy   pretrained-model GL (for tether)
    └── dredge/<stem>_{mp,sln}.npz       compare's DREDGE caches
```

Cross-session figures land in `../99_figures/fig2/`:
* `entropy_raw_vs_sln_scatter.png`
* `rho_raw_vs_sln_scatter.png`

---

## Pipeline

For one partition `<stem>` (e.g. `dataset1_p1`):

```bash
SBATCH=/scratch/ap7151/neurips-week/05_proposed/code/sbatch
ACCT="--account=torch_pr_62_tandon_priority --partition=h100_tandon"
GENACCT="--account=torch_pr_62_general --partition=cpu_short"

# 1. Train (K=8 outer iters × E=5 SLN epochs, ~4 h on H100)
T=$(H5_STEM=$stem RUN_NAME=sln_dredge_$stem sbatch $ACCT \
    $SBATCH/train_full.sbatch | awk '{print $4}')

# 2. Cache (one expensive forward pass, ~5 min on H100)
C=$(H5_STEM=$stem RUN_NAME=sln_dredge_$stem sbatch $ACCT \
    --dependency=afterok:$T $SBATCH/cache_inference.sbatch | awk '{print $4}')

# 3a. Comparison (3 methods, full T×T pairwise NCC, ~30 min)
sbatch $ACCT --dependency=afterok:$C $SBATCH/compare.sbatch

# 3b. Lightweight plots (CPU-only, mmap from inference/<stem>/)
H5_STEM=$stem RUN_NAME=sln_dredge_$stem PLOT_SCRIPT=plots/raster_top_bottom.py \
    sbatch $GENACCT --dependency=afterok:$C $SBATCH/plot.sbatch
```

Resume a killed/preempted training (loads sln_last.pt, restores model +
optimizer, picks up at saved (k, ep+1)):
```bash
EXTRA_ARGS="--resume" H5_STEM=$stem RUN_NAME=sln_dredge_$stem sbatch $ACCT \
    $SBATCH/train_full.sbatch
```

Lightweight scatter plots across all sessions (read acceptance.json directly,
no GPU, runs inline via singularity in seconds):
```bash
cd /scratch/ap7151/neurips-week/05_proposed/code
singularity exec --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        python3 plots/entropy_raw_vs_sln_scatter.py && \
        python3 plots/rho_raw_vs_sln_scatter.py"
```

PPTX of the per-dataset pairwise-correlation comparisons (needs python-pptx,
which lives in the parallel `pytorch-plotly.ext3` overlay):
```bash
singularity exec --overlay /scratch/ap7151/envs/pytorch-plotly.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && python3 plots/make_pptx_pairwise_corr.py"
```

---

## Key conventions

* **Probe geometry per partition** — `_p1` = NP 1.0 (4-col checkerboard,
  20 µm row pitch); `_p2` = NP 2.0 single-shank (2-col, 15 µm). See
  `dredge_wrapper.derive_channel_locations()`. The 5×2 sliding window
  pairs channels (2k, 2k+1) in every spike's neighborhood, so a pure-LSQ
  recovery from `centroid = mean(10 nbrs)` is degenerate (only the sum is
  identifiable). Hence the closed-form formulas.

* **SDPA batch cap** — high-activity bins push minibatches past CUDA
  Efficient-Attention's 65535-sample limit. `model.chunked_forward` splits
  any forward at 32K. Used everywhere a model forward runs.

* **Motion persistence** — every outer iter writes
  `runs/<run>/motion_iter{k:02d}.npz` and updates `final_motion.npz` (a
  `MotionPackage`: time_bins_s, spatial_bins_um, displacement_y[T,Y],
  delta_x_per_bin). compare/plot scripts load this rather than re-running
  DREDGE.

* **Inference cache decouples plots from GPU** — one
  `cache_inference.sbatch` per dataset writes everything later plots need
  to `inference/<stem>/`; subsequent plots read mmap'd .npy files on a CPU
  node. `plot.sbatch` defaults to lightweight CPU; `plot_gpu.sbatch` is
  reserved for plots that genuinely need a model forward pass.

* **Pretrained baseline** — fine-tunes from
  `05_thiago-e2e/runs/raw2tpca_<stem>/best_model.pt` (encoder pre-trained
  on monopolar tPCA target). The tether (λ_teth=0.01) keeps the SLN from
  drifting too far from this initialization.

---

## Acceptance criteria (EVAROL_PLAN §9)

1. **ρ gain** — ρ_raw < ρ_mp_dredge < ρ_sln_iter (windowed and full).
2. **Entropy maintained** — Ē_sln_iter ≥ Ē_raw (i.e. localizations not
   collapsed).

`compare_localization_methods.py` computes both and writes
`figs/<run>/comparison/acceptance.json` with the verdict.

Cross-session result (see Status table at top):
* **C1**: 5/6 hold strictly; dataset3_p1 fails the middle inequality
  (mp_dredge slightly *worse* than raw), but sln_iter still beats both.
* **C2 strict-form fails 6/6** by 0.09–0.15 nats; all entropies stay
  ≫ 5-nats floor and ≥ 7.7 — the plan's own "success" example. The
  prescribed remedy per Debug Ladder §11.2 is `λ_ent: 0.1 → 0.3` on a
  retrain.

---

## Notes

* All trainings run on `h100_tandon` with account
  `torch_pr_62_tandon_priority` (`a100_tandon` works as override). The
  `torch_pr_62_general` account is CPU-only — used for compare/plot
  lightweight jobs and the smoke harness.
* Email notifications on `BEGIN/END/FAIL/TIME_LIMIT` for trains, `END/FAIL`
  for compare/cache/plot, `FAIL` only for smoke.
* dataset3_p1 is the only partition observed with non-trivial rigid
  x-drift (|Δx|=4 µm); all others have |Δx|=0.
