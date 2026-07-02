# Experiments — PI's three follow-up directions

Three parallel ablations of the e2e drift-correction pipeline, each in
its own subdir. Inherits all training infrastructure from the parent
`05_thiago-e2e/` (modified `train_e2e.py` accepts new flags
`--predict-residual`, `--target-source`, `--dredge-motion`). Each
experiment's run names are prefixed (`exp01_*`, `exp02_*`, `exp03a_*`)
so checkpoints don't collide with the original e2e fan-out under
`runs/`.

## Why these three

The original e2e fan-out hit a problem: the model improves y but
collapses x/z toward conditional means (visible in
`comparison/results/<stem>/localization_density_grid.png`). The PI
suggested three follow-ups; we mapped each to a code change:

| # | PI input | Implementation in this dir |
|---|---|---|
| 01 | "tune loss to relax closeness to monopole" | residual head: model emits Δxyz, final = monopole + Δ. Solves the squish architecturally — when Δ is uninformative the skip connection preserves monopole. |
| 02 | "wrap the model with DREDge so it can't be worse than DREDge" | inference-time: model.predict → DREDge.estimate_motion → applied. Guaranteed monotone. |
| 03a | "use DREDge's loss; learn localization to minimize it" | target-based reading: per-spike y-target = monopole_y − DREDge_dy(t_spike, global_y). Trained with the same residual head as 01. |
| 03b | self-supervised stationarity loss in 3D | Sliced Wasserstein 3D between per-time-bin spike clouds + variance-hinge anti-collapse. Three variants: `baseline` (= 03a), `sw3d_pure`, `sw3d_dual`. No cluster IDs, no external supervision. |

The original "03b — differentiable DREDge as loss" was scoped out
(~30+ h compute, days of dev). The current `03b_sw3d/` is a different
loss family (sliced Wasserstein) addressing the same gap.

## Wall-clock estimates (parallel, 6× a100_tandon)

| Experiment | Compute |
|---|---|
| 01 | 24 e2e fine-tunes ≈ 30 min parallel + plots ~30 min ≈ **1 h** |
| 02 | 5 DREDge fits (~1 h CPU parallel) + 6 wrap+plot jobs (~30 min) ≈ **1.5 h** |
| 03a | DREDge fits (shared with 02) + 12 e2e fine-tunes ≈ 30 min + plots ~30 min ≈ **1 h** |
| Total | All three back-to-back: **~3-4 h** |

## What each subdir contains

```
experiments/
├── 01_residual_icp/                residual head + existing ICP target
│   ├── README.md
│   └── slurm/train.sbatch
├── 02_dredge_wrap/                 inference-time DREDge wrap
│   ├── README.md
│   ├── run_dredge.py               parameterized DREDge fit (per stem)
│   ├── apply_dredge_wrap.py        load model, predict y, wrap with DREDge
│   └── slurm/{run_dredge,apply_wrap}.sbatch
├── 03a_residual_dredge/            residual head + DREDge target
│   ├── README.md
│   └── slurm/train.sbatch
└── 03b_sw3d/                       self-supervised SW3D + variance hinge
    ├── README.md
    ├── plot_smoke.py
    └── slurm/{train.sbatch, submit_smoke.sh, submit_full.sh}
```

## Outputs

All experiments write to existing layout — checkpoints under `runs/`,
comparison plots under `comparison/results/<stem>/`. Per-experiment
prefixes on run names + new file prefixes (`dredge_wrap_*`, etc.)
keep them separable. The 4 main comparison scripts
(`plot_anchor_tracks_e2e`, `plot_best_comparison`,
`plot_localization_density`, `benchmark_icp`) all honor
`predict_residual` from each run's `config.json` automatically — no
plot-script changes needed.

## How to compare results

`localization_density_grid.png` is the headline figure. Look for:
- exp01 vs original e2e: x/z spread restored to monopole ⇒ residual
  head fixed the squish.
- exp01 vs exp03a: y differences between ICP-target and DREDge-target.
- exp02 in `dredge_wrap_pearson_to_mean.png`: e2e_wrap line ≥ dredge_alone
  line (guaranteed monotone).
