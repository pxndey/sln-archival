# Drift-correction benchmark — CoM, AVI, and DREDge over extra-motion sessions

## Goal

Run **DREDge AP drift estimation** on three different per-spike localizers
applied to the *same spike detections and TPCA-denoised waveforms*, so the
only thing that varies across the three drift estimates is the localizer.

| Method            | H5 dataset(s)                       | Localizer node                                  |
|-------------------|-------------------------------------|-------------------------------------------------|
| `monopolar_tpca`  | `xyz_global_tpca` (existing)        | `LocalizeMonopolarTriangulation` (`relocalize_clean.py`) |
| `com`             | `xy_global_com`, `xy_local_com`     | `LocalizeCenterOfMass` (`relocalize_com.py`)    |
| `avi`             | `xyz_global_avi`, `xyz_local_avi`   | `LocalizeGridConvolution` (`relocalize_avi.py`) |

## Scope

**Extra-motion / Steinmetz cohort only** (6 sessions, mixed NP1.0 + NP2.0
single-shank, single shank per session):

```
dataset1_p1   NP1.0    dataset1_p2   NP2.0 (type=21)
dataset2_p1   NP1.0    dataset2_p2   NP2.0 (type=21)
dataset3_p1   NP1.0    dataset3_p2   NP2.0 (type=21)
```

Raw `.bin`/`.meta` paths resolved by `config.extra_motion_paths()` from
`/scratch/ap7151/data/neurips-26-extra-motion/dataset{N}/{p}_g*_t0.imec0.ap.{bin,meta}`.

AL032 was explicitly excluded.

## What was added

### `code/`
- **`relocalize_com.py`** — clones `relocalize_clean.py`, swaps the final
  localization node for `LocalizeCenterOfMass(radius_um=75, feature='ptp')`.
  Reuses the per-session TPCA basis pickle in `models/tpca_fresh/` (do not
  refit — that would introduce a third source of variance between methods).
  Writes `xy_global_com` (N, 2) and `xy_local_com` (N, 2) into the existing
  H5 plus `com_relocalize_*` attrs.
- **`relocalize_avi.py`** — same template, swaps in
  `LocalizeGridConvolution` with SI defaults
  (`radius_um=40, upsampling_um=5, sigma_ms=0.25, margin_um=50, prototype=None,
  percentile=5, peak_sign='neg'`). Writes `xyz_global_avi` (N, 3),
  `xyz_local_avi` (N, 3), and `avi_relocalize_*` attrs.
- **`run_dredge.py`** — given `(session, method, shank)`, loads the recording
  via the same cohort-aware loader as `relocalize_clean.py`, builds SI
  `peaks` and `peak_locations` structured arrays from the H5, filters to
  the requested shank, calls `dredge_ap` (nonrigid, defaults), and saves the
  resulting `Motion` object.

### `slurm/`
- **`relocalize_com.sbatch`**, **`relocalize_avi.sbatch`** — per-session
  CPU jobs (24 cpus / 128 GB / 12 h), mirror `relocalize_clean.sbatch`.
- **`run_dredge.sbatch`** — array job, one task per `(session, method, shank)`
  via a CSV manifest indexed by `SLURM_ARRAY_TASK_ID`. 8 cpus / 32 GB / 4 h.
- **`submit_com_avi.sh`** — chained dispatcher.
  Per session, submits `relocalize_com` then `relocalize_avi` with
  `--dependency=afterok` so the two methods never write the same H5
  concurrently. Cohort flag: `al032 | extra_motion | all`.
- **`submit_dredge.sh`** — builds the manifest CSV under
  `drift-correction-benchmarks/dredge_manifest_<cohort>.csv` and submits the
  array job. Optional `AFTEROK=<jid:jid:...>` env var to chain on Stage A.

### Conventions enforced
- `HDF5_USE_FILE_LOCKING=FALSE` in every sbatch and at the top of every
  Python entry point (Lustre/GPFS — POSIX locking will stall otherwise);
  every `h5py.File(...)` call also passes `locking=False` defensively.
- Singularity exec via `/share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif`
  with overlay `/scratch/ap7151/envs/pytorch.ext3:ro`, sourcing
  `/ext3/env.sh` before `python3` (no bare-metal Python on the host).
- All slurm logs in `/scratch/ap7151/neurips-week/slurm_logs/`.
- Account `torch_pr_60_general`.
- Per-shank dispatch is driven from `np.unique(h5['shank'])`, never from a
  hardcoded shank count — handles AL032 (4 shanks), NP1.0 (1 shank), and
  NP2.0 single-shank (1 shank) uniformly.

## How to run (extra-motion)

Prerequisite: `relocalize_clean.py` must already have run for every target
session — its TPCA basis pickle is reused by both CoM and AVI. Pickles live
at:

```
models/tpca_fresh/{session}_k7_n10000_recordingslice300s.pkl
```

These existed at the time of writing for all 6 extra-motion sessions and
all 12 AL032 sessions.

```bash
# Stage A — CoM, then AVI (chained per session)
slurm/submit_com_avi.sh extra_motion
# → records jobids; the script prints the AFTEROK string for Stage B

# Stage B — DREDge benchmark, gated on the 6 AVI jobs
AFTEROK=<avi_jid:avi_jid:...> slurm/submit_dredge.sh extra_motion
```

Optional flags:
- `OVERWRITE=1` env var for either stage replaces existing outputs.
- `slurm/submit_com_avi.sh al032` / `all` for other cohorts.

## H5 schema additions (after Stage A)

Each session's H5 at `01_localization/h5/{session}.h5` gains:

```
xy_global_com   float64 (N, 2)   probe-frame CoM (x, y) in µm
xy_local_com    float64 (N, 2)   centroid-subtracted (x, y)
xyz_global_avi  float64 (N, 3)   probe-frame grid-convolution (x, y, z)
xyz_local_avi   float64 (N, 3)   centroid-subtracted (x, y) + raw z

attrs:
  com_relocalize_done = True
  com_relocalize_pca_path, _radius_um, _feature, _window_ms_before/after, _n_jobs
  avi_relocalize_done = True
  avi_relocalize_pca_path, _radius_um, _upsampling_um, _sigma_ms, _margin_um,
    _percentile, _peak_sign, _window_ms_before/after, _n_jobs
```

CoM is 2D by construction (the SI implementation only solves `(x, y)`); the
matching `xy_*` naming is intentional.

## DREDge output layout (after Stage B)

```
neurips-week/drift-correction-benchmarks/
  dredge_manifest_extra_motion.csv      # session,method,shank tuples
  dataset1_p1/
    monopolar_tpca/shank0/
      spikeinterface_info.json          # SI Motion metadata
      spatial_bins_um.npy
      displacement_seg0.npy             # (n_time_bins, n_spatial_bins)
      temporal_bins_s_seg0.npy
      run_summary.json                  # dredge_kwargs, fs, n_spikes, wall time
    com/shank0/...
    avi/shank0/...
  dataset1_p2/...
  ... (6 sessions × 3 methods × 1 shank = 18 Motion folders)
```

DREDge is invoked with: `direction='y'`, `rigid=False`, `win_shape='gaussian'`,
`win_step_um=400`, `win_scale_um=450`, `bin_um=1.0`, `bin_s=1.0`,
`time_horizon_s=1000`, `mincorr=0.1`. These are SI's defaults except where
noted.

## Status

The Stage A and Stage B SLURM jobs were submitted on 2026-05-04
(IDs 7985212-7985223 + 7985241) and **cancelled at the user's request
before any started running**. No localization datasets were written and no
Motion folders were produced. The code, sbatch wrappers, and submit
scripts are in place for resubmission whenever desired.
