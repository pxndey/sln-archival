# ks-benchmarks

4-way Kilosort (iblsorter / KS2.5) benchmark on the 6 Steinmetz extra-motion
sessions, comparing how spike localization and drift correction inputs
affect sort quality. Separate from the canonical `01_localization/` pipeline
(which deliberately runs KS with drift correction *off*) — here we turn
drift on and swap localizer / drift estimator in 4 different ways.

---

## Agent header — paths and layout

(Read this first when picking up this dir. Everything below is verified
against the on-disk state as of 2026-05-07.)

### Sessions
`SESSIONS_EXTRA_MOTION` (defined in `code/config.py:34-38`):
- `dataset1_p1`, `dataset1_p2`
- `dataset2_p1`, `dataset2_p2`
- `dataset3_p1`, `dataset3_p2`

Naming: `dataset{N}_p{M}` = Steinmetz dataset N, probe M. Each session is one
single-shank Neuropixels probe recording, ~32 min long, fs=30 kHz.

### Raw data (READ-ONLY input)
`/scratch/ap7151/data/neurips-26-extra-motion/`
```
dataset1/  p1_g0_t0.imec0.ap.{bin,meta}      # probe 1
           p2_g0_t0.imec0.ap.{bin,meta}      # probe 2
dataset2/  p1_g1_t0.imec0.ap.{bin,meta}      # gate=1 (different gate idx, see config.extra_motion_paths)
           p2_g1_t0.imec0.ap.{bin,meta}
dataset3/  p1_g0_t0.imec0.ap.{bin,meta}
           p2_g0_t0.imec0.ap.{bin,meta}
```
Resolved at code level via `cfg.raw_bin_path(session)` / `cfg.extra_motion_paths(session)`.

### Upstream artifacts consumed (READ-ONLY)
- **01_localization H5s** — per-session H5 with monopolar TPCA localizations,
  used to build configs 02 and 04's `ext_loc.npz`:
  `/scratch/ap7151/neurips-week/01_localization/h5/{session}.h5`
  Schema (verified): `xyz_global_tpca` (N, 3) float64 µm, `sample_index` int64,
  `amplitude` float32, `shank` int8 (always 0 for these probes), `n_spikes`
  attr, `fs=30000` attr.
- **05_proposed SLN inference cache** — per-session SLN model output, used
  to build config 05's `ext_loc_sln.npz` + `ext_drift_sln/`:
  `/scratch/ap7151/neurips-week/05_proposed/inference/{session}/`
  Files: `gl_sln_corrected.npy` (N,3) — motion-corrected µm xyz; `amplitude.npy`,
  `time_s.npy`, `final_motion.npz` (keys: `time_bins_s`, `spatial_bins_um`,
  `displacement_y`, `delta_x_per_bin`).

### This dir's outputs
`/scratch/ap7151/neurips-week/ks-benchmarks/outputs/`
```
prep/{session}/
  ext_loc.npz                  # for cfg 02, 04 (monopolar from 01_localization H5)
  ext_drift/                   # for cfg 03, 04 (SI dredge_ap, DREDge defaults)
  ext_loc_sln.npz              # for cfg 05 (SLN locs from 05_proposed)
  ext_drift_sln/               # for cfg 05 (SLN+DREDGE motion from 05_proposed)
01_stock/{session}/            # phy-format KS output + qMetrics/cluster_group.tsv
02_ext_loc/{session}/
03_ext_drift/{session}/
05_sln_full/{session}/
figures/depth_vs_time/{session}.png  # one PNG per session, 1×4 panel comparing configs
summary/{session}.csv          # one row per config; columns below
summary/all.csv                # all 24 rows = 6 sessions × 4 configs concatenated
```

### Summary CSV schema (`outputs/summary/`)

Per-session CSV (e.g. `dataset1_p1.csv`) and the concatenated `all.csv` share
the same 11 columns:

| column | meaning |
|---|---|
| `config` | sort config name (`01_stock`, `02_ext_loc`, `03_ext_drift`, `05_sln_full`) |
| `session` | redundant copy of session name (handy when concatenating) |
| `status` | `ok` if the sort completed (spike_times.npy on disk), `missing` otherwise |
| `n_spikes` | total detected spike count from KS |
| `duration_s` | recording duration (= max spike time / fs) |
| `spike_rate_hz` | n_spikes / duration_s |
| `n_units` | number of unique cluster IDs in spike_clusters.npy |
| `n_good` | bombcell `cluster_group.tsv` count of `group=good` |
| `n_mua` | bombcell count of `group=mua` |
| `n_noise` | bombcell count of `group=noise` |
| `n_unassigned` | clusters with spikes but no row in cluster_group.tsv (rare) |

Regenerate at any time (CPU-only, ~5 sec):
```bash
singularity exec --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
  /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
  /bin/bash -c "source /ext3/env.sh && python3 \
    /scratch/ap7151/neurips-week/ks-benchmarks/code/summarize_runs.py"
```

### Singularity / env
- KS sorts (GPU): overlay `/scratch/ap7151/envs/pytorch-ibl.ext3:ro` + image
  `/share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif`. Always
  `--nv`. Always `source /ext3/env.sh`.
- Prep + plotting (CPU): overlay `/scratch/ap7151/envs/pytorch.ext3:ro`,
  same image.
- **`PYTHONPATH` shim required** for KS sorts: prepend
  `/scratch/ap7151/neurips-week/ks-benchmarks/code/sitecompat`. This auto-imports
  `sitecustomize.py` which aliases SI 0.104's `BaseRecording._segments` back
  to `_recording_segments` for dartsort 0.1.1 compatibility. Without this
  the dartsort peeler dies in every spawn-worker. See "Known gotchas".

### Slurm accounts
- Heavy GPU sorts (priority queue): `torch_pr_62_tandon_priority`,
  partition `l40s_public`. Used by the original 4 sbatches
  (`run_ks_0{1,2,3,4}_*.sbatch`).
- General GPU sorts (no partition pinned, scheduler picks): `torch_pr_60_general`,
  `--gres=gpu:1`. Used by the `_pr60` variants (`run_ks_01_stock_pr60.sbatch`,
  `run_ks_03_ext_drift_pr60.sbatch`, `run_ks_05_sln_pr60.sbatch`).
- CPU prep / plot / bombcell: `torch_pr_60_general`. Bombcell sbatch uses
  `torch_pr_62_tandon_priority` + `cpu_short`.
- Slurm logs: always `/scratch/ap7151/neurips-week/slurm_logs/<jobname>_%x_%j.{out,err}`.

---

## Final state on disk (2026-05-07)

| Config | Sessions on disk | Notes |
|---|---|---|
| `01_stock` | **6/6 ✅** | iblsorter defaults: DARTsort detect + DREDge drift, `nblocks=5` |
| `02_ext_loc` | **6/6 ✅** | external monopolar locs from 01_localization H5; KS internal DREDge on those |
| `03_ext_drift` | **5/6 ⚠️** | dataset2_p1 is missing — exhausted retries against 2h util-kill |
| `05_sln_full` | **6/6 ✅** | SLN locs + SLN-trained motion (both from 05_proposed) |
| `04_full_external` | not run | scaffolded but cancelled mid-investigation |

Final figure: `outputs/figures/depth_vs_time/{session}.png` — per-session
1×4 panel (configs 01, 02, 03, 05). dataset2_p1 shows MISSING in column 03;
all other cells populated.

Bombcell `cluster_group.tsv` exists alongside every completed sort.

Summary tables: `outputs/summary/{session}.csv` (one CSV per session, 4 rows
each) + `outputs/summary/all.csv` (24-row master). Schema documented in the
agent header above.

---

## The 4 configs

| # | Dir name | Spike localizer | Drift correction |
|---|---|---|---|
| 1 | `01_stock` | KS internal (DARTsort) | KS internal (DREDge on DARTsort spikes) |
| 2 | `02_ext_loc` | **External** (monopolar TPCA from 01_localization) | KS internal DREDge on external spikes |
| 3 | `03_ext_drift` | KS internal DARTsort | **External** (spikeinterface DREDge with iblsorter MotionEstimationParams defaults) |
| 5 | `05_sln_full` | **External** (SLN) | **External** (SLN+DREDGE co-trained motion) |

Config 04 (full external from manually-supplied sidecars) is documented in
`code/run_ks_04_full_external.py` but not run. To resurrect: re-add
`"04_full_external"` to `cfg.CONFIG_NAMES` and submit.

All 4 use `nblocks=5`, `perform_drift_registration=True`. Each is followed
by bombcell with the canonical AL032/AL036 thresholds for an apples-to-apples
good/mua/noise call.

### How the patches work
`code/ks_patches.py` provides three install_* helpers, called from each
`run_ks_NN_*.py` wrapper before `iblsorter.ibl.run_spike_sorting_ibl`:

- `install_si_compat_for_dartsort()` — runtime alias `BaseRecording._recording_segments → _segments`. Now superseded by the on-PYTHONPATH `sitecustomize.py`, but harmless and idempotent.
- `install_external_localizations(npz_path)` — replaces `iblsorter.datashift2.dartsort_detector` with a closure that returns a `Bunch(depths, amps, times)` from a sidecar `.npz`. Used by configs 02, 04, 05.
- `install_external_drift(motion_dir)` — replaces `iblsorter.datashift2.get_dredge_drift` with a closure that loads an SI `Motion` folder, resamples the displacement to KS's batch grid, and returns `(motion_est_stub, dshift, yblk)` matching the original contract. Used by configs 03, 04, 05.

---

## How to run

End-to-end (all 6 sessions, all configs):
```bash
cd /scratch/ap7151/neurips-week/ks-benchmarks/slurm
./submit_all.sh                              # original 4 configs
SESSIONS="dataset1_p1" ./submit_all.sh       # smoke-test one session
```

For just config 5 (SLN), all 6 sessions: see `slurm/submit_all.sh` and
`slurm/run_ks_05_sln_pr60.sbatch` — wired during this run.

For one specific (config × session) using the `_pr60` variants
(general account, scheduler-picked GPU):
```bash
sbatch --export=SESSION=dataset2_p1,OVERWRITE=1 \
       /scratch/ap7151/neurips-week/ks-benchmarks/slurm/run_ks_03_ext_drift_pr60.sbatch
```

Plot (CPU, runs inline per CLAUDE.md `feedback_plotting_inline`):
```bash
singularity exec --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
  /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
  /bin/bash -c "source /ext3/env.sh && python3 \
    /scratch/ap7151/neurips-week/ks-benchmarks/code/plot_depth_vs_time.py"
```

---

## Code layout

```
ks-benchmarks/
├── README.md                       # this file
├── code/
│   ├── config.py                   # SESSIONS, CONFIG_NAMES, path helpers
│   ├── sitecompat/                 # auto-loaded SI/dartsort compat shim
│   │   └── sitecustomize.py        # on PYTHONPATH for every KS sort
│   ├── ks_patches.py               # runtime monkey-patches for iblsorter
│   ├── prep_external_loc.py        # H5 → outputs/prep/{session}/ext_loc.npz
│   ├── prep_external_drift.py      # H5 + raw → outputs/prep/{session}/ext_drift/
│   ├── prep_sln.py                 # 05_proposed cache → ext_loc_sln.npz + ext_drift_sln/
│   ├── _run_ks_core.py             # shared sort runner (staging, params, run)
│   ├── run_ks_01_stock.py          # config 1
│   ├── run_ks_02_ext_loc.py        # config 2
│   ├── run_ks_03_ext_drift.py     # config 3
│   ├── run_ks_04_full_external.py # config 4 (scaffolded, not run)
│   ├── run_ks_05_sln.py            # config 5
│   ├── run_bombcell.py             # parameterized by --config-name
│   ├── plot_depth_vs_time.py       # per-session 1×N panel of KS spike rasters
│   ├── summarize_runs.py           # per-config row of {n_spikes,n_units,good/mua/noise} → outputs/summary/
│   ├── bombcell_thresholds.json    # canonical AL032/AL036 thresholds
│   └── utils/                      # neighbors helper (shared with 01_localization)
├── slurm/
│   ├── prep_external_loc.sbatch       prep_external_drift.sbatch
│   ├── prep_sln_pr60.sbatch
│   ├── run_ks_01_stock.sbatch         run_ks_01_stock_pr60.sbatch
│   ├── run_ks_02_ext_loc.sbatch
│   ├── run_ks_03_ext_drift.sbatch     run_ks_03_ext_drift_pr60.sbatch
│   ├── run_ks_04_full_external.sbatch
│   ├── run_ks_05_sln_pr60.sbatch
│   ├── run_bombcell.sbatch         # consumes SESSION + CONFIG_NAME
│   ├── plot_depth_vs_time.sbatch
│   ├── submit_all.sh               # original 4-config DAG launcher
│   └── resubmit_failed.sh          # one-off rescue script (kept for reference)
└── outputs/                        # per-config sort outputs + figures
```

---

## Known gotchas (real-world fires from running this)

### SI 0.104 + dartsort 0.1.1 attribute rename
Symptom: `AttributeError: 'WhitenRecording' object has no attribute '_recording_segments'` from `dartsort/peel/peel_base.py:293`. Hit it on every config-1 and config-3 sort.

Root cause: SI 0.104 renamed `BaseRecording._recording_segments` → `_segments`.
dartsort 0.1.1 still references the old name.

Fix: `code/sitecompat/sitecustomize.py` adds the alias as a class-level property. On `PYTHONPATH` so it auto-imports in **every** Python invocation including `ProcessPoolExecutor` spawn-workers (the patch survives pickle round-trip). Also recorded in user-level memory as `feedback_si_dartsort_segments.md`.

Mimics a multiprocessing crash but is NOT a fork/pickle issue; `DART_MAX_JOBS=0` (serial) doesn't help and just makes peeling 10× slower. Use parallel + the sitecustomize shim.

### NYU Greene 2h low-GPU-util auto-kill
Threshold: 50% sustained util over 2 hours → SLURM cancels the job
(per `feedback_gpu_util_kill.md`). Reason field on cancelled jobs is
misleading (often shows `QOSGrpGRES`).

DARTsort's chunk peeler does **brief GPU bursts + long CPU bookkeeping
between chunks**, so even with parallel `n_jobs=12` workers the
time-averaged util can dip below 50% on slow nodes (notably gl001 with
slow local NVMe staging). dataset2_p1 lost 4 attempts to this; we
accepted the gap rather than burn more fairshare.

If you re-run, prefer landing on L40S nodes (avoid H200 — overkill,
larger memory makes it idle harder when CPU-bound) and accept that ~10–20%
of attempts on dataset2 will land on slow-disk nodes and miss the threshold.

### iblsorter has no checkpoint
`scratch_dir = $SLURM_TMPDIR` by design (fast NVMe), but it's wiped when
SLURM kills the job. dartsort's peeler **does** support
`check_resuming(thresholding.h5)` if the file persists, but it doesn't.
There's no SIGUSR1 trap.

To add resumption: point `scratch_dir` at a GPFS path under
`outputs/scratch/{config}/{session}/`. Cost: GPFS reads slow template
matching (CLAUDE.md `feedback_singularity_nv` adjacent gotcha).

### `--fakeroot` not used
None of these sbatches pass `--fakeroot`. Per `feedback_singularity_parallel`,
fakeroot + FUSE overlay would break the dartsort `ProcessPoolExecutor` workers
with `BrokenProcessPool`. We're clean.

### DREDge-on-GPU wastage (config 01)
`iblsorter.datashift2.get_dredge_drift` calls `dredge_ap.register(...)` (CPU-only)
inside the GPU sbatch. For config 01 (stock) we don't patch this out, so the
GPU sits idle during the post-DARTsort drift estimate — contributes to low
util but not severely. Configs 03 + 05 monkey-patch it out.

---

## Reuse / extension

To add a new external-localizer comparison, the pattern is:
1. New `prep_<NAME>.py` that reads your localizer's output and writes
   `outputs/prep/{session}/ext_loc_<NAME>.npz` (keys: `depths` float32 µm,
   `amps` float32 positive, `times` float64 sec).
2. Optionally `outputs/prep/{session}/ext_drift_<NAME>/` if you also have
   a custom drift estimate.
3. New `run_ks_NN_<NAME>.py` that calls `ks_patches.install_external_localizations(...)`
   (and optionally `install_external_drift(...)`) before `run_one_session(...,"NN_<NAME>",...)`.
4. New `slurm/run_ks_NN_<NAME>_pr60.sbatch` mirroring the SLN sbatch.
5. Add `"NN_<NAME>"` to `cfg.CONFIG_NAMES` so the plot picks it up.

Config 4 (`run_ks_04_full_external.py`) is the template for the
"both external" case. Config 5 (`run_ks_05_sln.py`) is the template for the
"both external + auto-resolved sidecar paths" case.
