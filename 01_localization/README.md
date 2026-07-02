# 01_localization — per-spike H5 builder + TPCA denoise + clean re-localize

End-to-end pipeline that turns Neuropixels raw recordings into per-session
HDF5 files containing, for every spike: KS cluster id, UnitMatch IDs (×3),
spike sample index, monopolar `(x, y, z, alpha)` localization (raw and
TPCA-cleaned), 10-channel neighborhood, and 10-channel × 300-sample waveform
windows (raw and TPCA-cleaned).

Three cohorts run end-to-end:

| cohort | mice / probes | sessions | source | UnitMatch run | spike list source |
|---|---|---|---|---|---|
| **AL032** | 1 mouse, NPx 2.0 4-shank | 12 | `00_raw/AL032_*` | am15577's pre-existing 12-session run | KS sort + bombcell GOOD filter |
| **AL036** | 1 mouse, NPx 2.0 4-shank | 16 | `00_raw/AL036_*` | **we ran it** (`03_preloc-unitmatch/al036/`) | KS sort + bombcell GOOD filter |
| **Steinmetz 2021 extra-motion** | 3 mice × 2 probes (p1=NP1.0, p2=NP2.0 single-shank) = 6 "sessions" | 6 | `data/neurips-26-extra-motion/dataset{1,2,3}/` | none | **SpikeInterface `detect_peaks`** (no KS) |

Outputs: 12 + 16 + 6 = **34 per-session H5 files** in `01_localization/h5/`,
all conforming to the same schema (KS/UM fields are filled with `-1` for
Steinmetz where they don't apply).

---

## Pipeline architecture

Two parallel pipelines feed the same H5 schema. Both share Stages 2 and 3.

### KS-driven (AL032, AL036) — 3 sbatch stages, parallel-per-session

```
.cbin (mtscomp) ──> bandpass (300-6000 Hz) ──> global CMR
                          │
                          ├─> Stage 1  build_session_h5.py
                          │     ├─ Load KS arrays (spike_times, spike_clusters,
                          │     │   templates, bombcell peak channels)
                          │     ├─ Filter to GOOD clusters via
                          │     │   ClusInfo.pickle["good_units"][session_idx]
                          │     ├─ For each shank: SI LocalizeMonopolarTriangulation
                          │     │   on the GOOD-cluster spikes
                          │     ├─ 10-channel neighbor table (5 rows × 2 cols),
                          │     │   centroid, xyz_local
                          │     ├─ Stream-extract (10, 300) raw waveforms
                          │     └─ Write H5 with raw `waveforms` + `xyz_global`
                          │        + KS/UM IDs from ClusInfo + MatchTable
                          │
                          ├─> Stage 2  smoke_test_tpca.py    (afterok stage 1)
                          │     ├─ Sample 50K spikes from H5
                          │     ├─ Fit sklearn.PCA(n_components=7) per-channel
                          │     │   on (T,) traces
                          │     ├─ Stream-apply over all spikes
                          │     └─ Add `waveforms_tpca` to the same H5
                          │
                          └─> Stage 3  relocalize_clean.py   (afterok stage 2)
                                ├─ Re-open recording (bandpass+CMR'd)
                                ├─ Run SI node pipeline:
                                │   PeakRetriever → ExtractDenseWaveforms →
                                │   TemporalPCADenoising → LocalizeMonopolarTriangulation
                                ├─ Get per-spike (x_clean, y_clean, z_clean, alpha_clean)
                                └─ Add `xyz_global_tpca`, `alpha_tpca`,
                                  `xyz_local_tpca` to the same H5
```

### Detection-driven (Steinmetz 2021) — same 3 stages, but Stage 1 is different

```
SpikeGLX .bin/.meta ──> bandpass (300-6000 Hz) ──> global CMR
                          │
                          ├─> Stage 1  build_session_h5_detect.py
                          │     ├─ Symlink one probe's .bin/.meta into a fresh
                          │     │   tempdir (avoids SI stream-name collision
                          │     │   when two probes share a directory)
                          │     ├─ se.read_spikeglx(tmpdir, stream_id="imec0.ap",
                          │     │     load_sync_channel=False)
                          │     ├─ SI detect_peaks(method="locally_exclusive",
                          │     │     peak_sign="neg", detect_threshold=5,
                          │     │     exclude_sweep_ms=1.0, radius_um=50,
                          │     │     mp_context="spawn")
                          │     ├─ Per-shank LocalizeMonopolarTriangulation
                          │     │   (1 shank for both NP1.0 and NP2.0-single-shank)
                          │     ├─ Same neighbor table / centroid / xyz_local
                          │     ├─ 10-channel waveform streaming
                          │     └─ Write H5 with `ks_cluster_id, um_uid,
                          │        um_uid_liberal, um_uid_conservative` = -1
                          │
                          └─> Stages 2 & 3 unchanged (schema-agnostic)
```

UnitMatch is run **once per mouse**, before Stage 1, on whatever KS sort
exists. Steinmetz has no KS, so its UM stage is skipped and the UM columns
end up uniformly `-1`.

---

## File layout

```
neurips-week/
├── 00_raw/                        SpikeGLX .cbin/.bin + KS sort outputs (input data)
│   ├── AL032_*/ks/                  AL032 KS dirs (probe-global sort, 4-shank, 12 sessions)
│   ├── AL036_*/ks/                  AL036 KS dirs (probe-global sort, 4-shank, 16 sessions)
│   └── data/neurips-26-extra-motion/
│       ├── dataset1/                Steinmetz 2021 mouse 1 (raw .bin/.meta only, no KS)
│       │   ├── p1_g0_t0.imec0.ap.{bin,meta}    NP1.0  (imDatPrb_type=0)
│       │   └── p2_g0_t0.imec0.ap.{bin,meta}    NP2.0 single-shank (imDatPrb_type=21)
│       ├── dataset2/  (gate index g1, otherwise same structure)
│       └── dataset3/  (gate index g0)
│
├── 03_preloc-unitmatch/           UnitMatch runs (only needed for AL036 — AL032 used am15577's)
│   ├── code/
│   │   └── run_unitmatch.py         Lifted from am15577's run_unitmatch_al032.py
│   ├── configs/
│   │   └── al036_run_config.json    16-session AL036 config (paths, params)
│   ├── slurm/
│   │   └── run_unitmatch_al036.sbatch   4 cpu / 96 GB / 12 h, mail on BEGIN/END
│   └── al036/                       Outputs (ClusInfo.pickle + MatchTable.csv + …)
│
├── 01_localization/
│   ├── README.md                  this file
│   ├── code/                      Python modules (all imported across sbatch jobs)
│   │   ├── config.py                Paths, session lists (SESSIONS_AL032, _AL036, _EXTRA_MOTION),
│   │   │                            mouse_of(), clusinfo_for(), extra_motion_paths(),
│   │   │                            is_no_ks_session(), constants (FS, FREQ_MIN/MAX,
│   │   │                            MS_BEFORE/AFTER, RADIUS_UM, N_ROWS_EACH_SIDE, …)
│   │   ├── unitmatch_lookup.py      build_lookup(ci_path, mt_path) →
│   │   │                            (uid_table, lib_table, con_table) dense arrays
│   │   │                            indexed by (session_idx, ks_cluster_id)
│   │   ├── tpca_denoise.py          fit_tpca(N×C×T waveforms, n_components),
│   │   │                            apply_tpca_streaming(h5_path, pca, ...)
│   │   ├── utils/
│   │   │   └── neighbors.py         build_neighbor_table_sliding(channel_x, channel_y,
│   │   │                            n_rows_each_side=2, shank_x_threshold=100)
│   │   │                            → 5 rows × n_cols channels per peak channel
│   │   │
│   │   ├── build_session_h5.py    Stage 1 KS-driven (AL032/AL036)
│   │   ├── build_session_h5_detect.py   Stage 1 detect-driven (Steinmetz extra-motion)
│   │   ├── smoke_test_tpca.py     Stage 2 — fit TPCA, write `waveforms_tpca` to H5
│   │   ├── relocalize_clean.py    Stage 3 — TPCA-cleaned re-localize, write
│   │   │                          `xyz_global_tpca`, `alpha_tpca`, `xyz_local_tpca`
│   │   │
│   │   ├── plot_per_mouse_xy.py   XY scatter, probe geometry overlay
│   │   ├── plot_depth_vs_time.py  Depth-vs-time scatter, sessions concatenated;
│   │   │                          highlights top-10 cross-session-tracked UIDs
│   │   ├── plot_um_pairwise_heatmap.py  Pairwise UnitMatch overlap heatmap
│   │   ├── plot_xy_compare.py     XY comparison plot (vs am15577 cache, kept for reference)
│   │   ├── sample_plot_tpca.py    In-memory TPCA sample plot (no streaming write)
│   │   └── smoke_test_first10s.py First-10s probe-frame fix smoke test (kept for reference)
│   │
│   ├── slurm/                     sbatch wrappers; all run via singularity overlay
│   │   ├── run_session.sbatch                Stage 1 — KS-driven (AL032/AL036)
│   │   ├── run_session_detect.sbatch         Stage 1 — detect-driven (Steinmetz)
│   │   ├── smoke_test_tpca.sbatch            Stage 2
│   │   ├── relocalize_clean.sbatch           Stage 3
│   │   ├── notify_when_done.sbatch           Generic afterok notifier (mails ap7151@nyu.edu)
│   │   ├── notify_relocalize_done.sbatch     Notifier specifically for relocalize stage
│   │   ├── notify_tpca_done.sbatch           Notifier for tpca stage
│   │   ├── plot_xy_compare.sbatch            Optional — submitted plot job
│   │   ├── submit_all.sh                     Original AL032 launcher (legacy)
│   │   ├── submit_al036_pipeline.sh          Submits 16 AL036 sessions through 3 stages
│   │   └── submit_extra_motion_pipeline.sh   Submits 6 Steinmetz sessions through 3 stages
│   │
│   ├── h5/                        Outputs — 34 per-session H5s (raw + tpca'd)
│   │   ├── AL032_2019-11-21.h5  …  AL032_2020-06-03.h5
│   │   ├── AL036_2020-02-14.h5  …  AL036_2020-08-05.h5
│   │   ├── dataset1_p1.h5  dataset1_p2.h5  …  dataset3_p2.h5
│   │   └── archive/                Buggy / superseded H5s (e.g. pre-probe-fix runs)
│   │
│   └── models/
│       └── tpca/                  Saved sklearn.PCA models per session
│           └── {session}_k7_n50000.pkl
│
└── 99_figures/localization/       Figures across all 34 sessions
    ├── per_mouse_xy/
    │   ├── AL032.png  (12 sessions overlaid, color-by-session)
    │   ├── AL036.png  (16 sessions overlaid)
    │   └── dataset{1,2,3}_p{1,2}.png  (single-probe, amplitude-colored)
    ├── depth_vs_time/
    │   ├── AL032.png   (12 sessions concat'd; top-10 tracked UIDs colored α=0.5)
    │   ├── AL036.png   (16 sessions concat'd; top-1 tracked UID — UID 119)
    │   └── dataset{1,2,3}_p{1,2}.png  (no UM, all grey α=1.0)
    ├── um_pairwise_heatmap/
    │   ├── AL032.png   (12×12 |UID Liberal ∩|; all-12 intersection = 16)
    │   └── AL036.png   (16×16; all-16 intersection = 1)
    └── tpca_smoke/                 TPCA validation plots
```

---

## H5 schema (every session, all 3 cohorts)

```
attrs:
  session              str   "AL032_2019-11-21" | "dataset1_p1" | …
  mouse                str   "AL032" | "AL036" | "extra_motion"
  n_spikes             int64
  fs                   float64  30000.0
  n_chan               int32    10
  n_t                  int32    300
  ms_before            float64  5.0
  ms_after             float64  5.0
  n_rows_each_side     int32    2
  radius_um            float64  75.0
  max_distance_um      float64  150.0
  freq_min             float64  300.0
  freq_max             float64  6000.0
  unitmatch_source     str (json)   {"clusinfo": "/path/...", "matchtable": "/path/..."}
                                    (or {"clusinfo": null, "matchtable": null} for Steinmetz)
  source_pipeline      str   "detect_peaks_locally_exclusive"  (Steinmetz only)
  safe_end_sample      int64 (only AL032_2019-11-21)
  tpca_n_components    int32       7
  tpca_explained_variance_ratio  float64[7]
  tpca_n_train_spikes  int32       50000
  tpca_model_path      str   "models/tpca/{session}_k7_n50000.pkl"
  tpca_relocalize_done             bool   True
  tpca_relocalize_radius_um        float64  75.0
  tpca_relocalize_max_distance_um  float64  150.0
  tpca_relocalize_window_ms_before float64  5.0
  tpca_relocalize_window_ms_after  float64  5.0
  tpca_relocalize_n_jobs           int32
  tpca_relocalize_pca_path         str

datasets (all length N = n_spikes unless stated):
  sample_index           int64                      # KS spike time (KS data) or detect_peaks index (Steinmetz), at 30 kHz
  ks_cluster_id          int64                      # KS cluster id for KS data; -1 for Steinmetz
  um_uid                 int64                      # per-cluster unit-index 0..3366; -1 if no UM run
  um_uid_liberal         int64                      # canonical Liberal UID (cross-session merged); -1 if no UM
  um_uid_conservative    int64                      # canonical Conservative UID; -1 if no UM
  shank                  int8                       # derived from peak channel x position (0..N_SHANKS-1)
  peak_channel           int32                      # probe-global peak channel
  amplitude              float32                    # spike amplitude (KS or detect_peaks)
  alpha                  float64                    # SI monopolar source-strength
  xyz_global             (N, 3) float64             # SI monopolar (x, y, z) in probe-global µm
  centroid               (N, 3) float64             # mean (x, y) of the 10 neighbor channels; z = 0
  xyz_local              (N, 3) float64             # xyz_global − centroid (z preserved)
  neighbor_channels      (N, 10) int32              # probe-global indices of 10 neighbor channels
  waveforms              (N, 10, 300) float32       # bandpass+CMR'd µV, 5 ms before + 5 ms after peak
  waveforms_tpca         (N, 10, 300) float32       # TPCA-denoised waveforms (Stage 2)
  xyz_global_tpca        (N, 3) float64             # SI monopolar fit on TPCA-cleaned dense waveforms (Stage 3)
  alpha_tpca             float64                    # source-strength from TPCA-cleaned fit
  xyz_local_tpca         (N, 3) float64             # xyz_global_tpca − centroid
```

For **Steinmetz** sessions: `ks_cluster_id, um_uid, um_uid_liberal, um_uid_conservative` are uniformly `-1`. Everything else is real.

---

## Probe geometry per cohort

| cohort | imDatPrb_type | shank pitch (KS frame) | row pitch | n_shanks | n_cols/shank | total channels |
|---|---|---|---|---|---|---|
| AL032 | NP 2.0 4-shank | 200 µm (KS-frame override; SI gives 250) | 15 µm | 4 | 2 | 384 |
| AL036 | NP 2.0 4-shank | 200 µm (same override) | 15 µm | 4 | 2 | 384 |
| Steinmetz p1 | NP 1.0 (`type=0`) | n/a (1 shank) | 20 µm staggered | 1 | 4 unique x: 0,16,32,48 | 384 |
| Steinmetz p2 | NP 2.0 1-shank (`type=21`) | n/a (1 shank) | 15 µm | 1 | 2 unique x: 0,32 | 384 |

**KS-frame override** (`build_session_h5.py:73 _override_probe_with_ks_positions`):
the IBL `read_cbin_ibl` reader returns the AL032/AL036 probe with a 250 µm
shank pitch (`x_max=782`), but KS sorted those recordings on a 200 µm
pitch (`x_max=632`). Without the override, every spike on shanks 1-3 is
mis-localized by 50 µm × shank index. SpikeGLX raw (Steinmetz) doesn't have
this issue — `read_spikeglx` returns the correct probe natively.

`build_neighbor_table_sliding(n_rows_each_side=2, shank_x_threshold=100)`
returns **10 channels per spike** (5 rows × 2 cols) for all four geometries
because per-row count is 2 in each.

---

## Stage-by-stage details

### Stage A — UnitMatch (only AL036; AL032 reused am15577's run)

**Path:** `03_preloc-unitmatch/`

**What it does:** Runs UnitMatchPy directly on the existing KS sort + bombcell quality metrics in `00_raw/AL036_*/ks/`. UnitMatchPy auto-handles the bombcell-GOOD filter via `cluster_group.tsv` (rows labeled `good`).

**Reused from:** `/scratch/ap7151/am15577-paths/UnitMatch/old/match_raw_unitmatch/scripts/run_unitmatch_al032.py` — copied with the `sys.path.insert(unitmatch_root)` removed (UnitMatchPy is pip-installed in our singularity overlay at `/ext3/miniforge3/lib/python3.13/site-packages/UnitMatchPy/`).

**Inputs per session** (same as am15577's pipeline):
- `00_raw/{session}/ks/spike_times.npy, spike_clusters.npy, templates.npy, channel_positions.npy`
- `00_raw/{session}/ks/cluster_group.tsv` — phy curation labels
- `00_raw/{session}/ks/qMetrics/RawWaveforms/Unit{N}_RawSpikes.npy` — bombcell per-unit raw waveform tensors

**Run:**
```bash
sbatch /scratch/ap7151/neurips-week/03_preloc-unitmatch/slurm/run_unitmatch_al036.sbatch
```

**Outputs** (saved to `03_preloc-unitmatch/al036/`):
- `ClusInfo.pickle` — dict with `session_names (16,) object`, `session_id (n_total_units,)`, `original_ids (n_total_units, 1)`, `good_units list[16]` of per-session GOOD KS-cluster lists
- `MatchTable.csv` — pairwise match records (~M rows × 21 cols), incl. `RecSes 1, ID1, UID Liberal 1, UID Conservative 1`
- `MatchProb.npy, Matches.npy, UM Scores.npz, UMparam.pickle, WaveformInfo.npz, run_summary.json`

**Result:** 2,075 GOOD units across 16 sessions; 8,984 thresholded matches; Liberal=2711 / Intermediate=2128 / Conservative=1416 cross-session merges. Wall time: 3 min 31 s.

### Stage 1 — H5 build

| script | sbatch | for | reads | writes |
|---|---|---|---|---|
| `code/build_session_h5.py` | `slurm/run_session.sbatch` | AL032, AL036 | `00_raw/{session}/ks/`, ClusInfo + MatchTable | H5 with raw waveforms + xyz_global + UM IDs |
| `code/build_session_h5_detect.py` | `slurm/run_session_detect.sbatch` | Steinmetz | `data/neurips-26-extra-motion/{ds}/{p}_g*_t0.imec0.ap.{bin,meta}` (symlinked into tmpdir) | same schema, KS/UM cols = -1 |

**Resources:** 10 CPU / 64 GB / 10 h. CPU-only. Runs `singularity exec --overlay /scratch/ap7151/envs/pytorch.ext3:ro /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif`. Sets `PYTHONUNBUFFERED=1` and `HDF5_USE_FILE_LOCKING=FALSE` (GPFS fix). No `--fakeroot` (per CLAUDE.md guidance).

**Wall time observed**: AL032 36-85 min/session, AL036 33-79 min/session, Steinmetz 36-85 min/session.

### Stage 2 — TPCA fit + apply

**Script:** `code/smoke_test_tpca.py`
**Sbatch:** `slurm/smoke_test_tpca.sbatch` (4 CPU / 32 GB / 2 h)

What it does:
1. Sample `--n-train 50000` random spikes' waveforms from `H5["waveforms"]`.
2. `fit_tpca(...)` → `sklearn.decomposition.PCA(n_components=7)` on the (50K * 10, 300) per-channel temporal traces.
3. Save the fitted PCA as `models/tpca/{session}_k7_n50000.pkl`.
4. Stream-apply across all spikes in 2048-spike batches (`apply_tpca_streaming` from `tpca_denoise.py`); write `waveforms_tpca` (same shape, gzip-4) to the same H5.
5. Write per-spike before/after sample plots to `99_figures/localization/tpca_smoke/`.

Explained variance ratio for k=7 typically lands around 0.34-0.37 — the spike subspace; the dropped 63% is per-channel noise.

### Stage 3 — TPCA-cleaned re-localize

**Script:** `code/relocalize_clean.py`
**Sbatch:** `slurm/relocalize_clean.sbatch` (24 CPU / 128 GB / 1 h, with the geometry-aware refactor explained below)

What it does:
1. Re-open the bandpass+CMR'd recording (with the KS-frame override for AL032/AL036; SI native geometry for Steinmetz).
2. Reload spike list — for AL032/AL036 from KS arrays + the same GOOD filter; for Steinmetz from the existing H5 (which already has the detect_peaks output).
3. Build SI run_node_pipeline:
   `PeakRetriever → ExtractDenseWaveforms (5+5 ms) → TemporalPCADenoising(pca_model=loaded_pca) → LocalizeMonopolarTriangulation(radius_um=75, max_distance_um=150)`.
4. Per-shank, get cleaned `(x, y, z, alpha)`.
5. Append to the same H5 as `xyz_global_tpca, alpha_tpca, xyz_local_tpca` and the `tpca_relocalize_*` attrs.

**Important:** for Steinmetz, the `_override_probe_with_ks_positions` step is gated off (`is_no_ks_session(session)` → True). For AL032/AL036 it's applied as in Stage 1 because KS sorted those recordings on the 200 µm pitch.

---

## Submitting the full pipelines

### AL032 (12 sessions) — already complete
```bash
# Stage 1
cd /scratch/ap7151/neurips-week/01_localization/slurm
for s in <12 sessions>; do
  sbatch --export=SESSION=$s --job-name=loc_$s run_session.sbatch
done
# Stage 2 chained: smoke_test_tpca.sbatch afterok per-session build
# Stage 3 chained: relocalize_clean.sbatch afterok per-session tpca
# Notifier afterok all 12 reloc → notify_when_done.sbatch
```
(Outputs: `01_localization/h5/AL032_*.h5`)

### AL036 (16 sessions) — already complete
```bash
sbatch /scratch/ap7151/neurips-week/03_preloc-unitmatch/slurm/run_unitmatch_al036.sbatch
# Then once that lands:
UM_AFTEROK=<um_jobid> /scratch/ap7151/neurips-week/01_localization/slurm/submit_al036_pipeline.sh
```
(Outputs: `03_preloc-unitmatch/al036/{ClusInfo.pickle, MatchTable.csv, …}` + `01_localization/h5/AL036_*.h5`)

### Steinmetz 2021 extra-motion (6 sessions) — already complete
```bash
/scratch/ap7151/neurips-week/01_localization/slurm/submit_extra_motion_pipeline.sh
```
(Outputs: `01_localization/h5/dataset{1,2,3}_p{1,2}.h5`)

The submit-all-pipeline shell scripts handle the per-session afterok chains and the final notifier.

---

## Plot scripts

| script | output | purpose |
|---|---|---|
| `code/plot_per_mouse_xy.py --target {AL032,AL036,dataset*}` | `99_figures/localization/per_mouse_xy/{target}.png` | XY scatter of `xyz_global_tpca` with probe channel positions overlaid. AL032/AL036: 12/16 sessions overlaid color-by-session. Steinmetz: per-probe single plot, amplitude-colored. |
| `code/plot_depth_vs_time.py --target all` | `99_figures/localization/depth_vs_time/{AL032,AL036,dataset*_p*}.png` | Depth-vs-time scatter; AL032/AL036 sessions concatenated end-to-end with vertical session boundaries. Top-10 cross-session-tracked UIDs colored α=0.5 by `tab10`; everything else grey α=1.0. |
| `code/plot_um_pairwise_heatmap.py --all` | `99_figures/localization/um_pairwise_heatmap/{AL032,AL036}.png` | Pairwise overlap heatmap: `cell[i,j] = |UID Liberal_i ∩ UID Liberal_j|`; diagonal = within-session unique UID count. Title shows the all-N intersection. |
| `code/plot_xy_compare.py` | `99_figures/localization/xy_scatter/*.png` | Legacy comparison vs am15577's `xyz_cache`. Kept for reference. |

All plots run inline via singularity (no sbatch needed; <20 min each per
CLAUDE.md guidance), `dpi=300-800` saves.

---

## Auxiliary signals captured

- **Cross-session matched-unit counts:**
  - AL032: 16 UIDs present in all 12 sessions (top-10 by spikes: `[7, 35, 115, 127, 4, 40, 93, 42, 114, 132]`)
  - AL036: **1 UID** (`119`, ~2.1M spikes) in all 16 sessions; only 1 even when dropping AL036_2020-02-19 (the all-on-shank-0 outlier)
  - Steinmetz: not applicable (no UM)

- **AL036_2020-02-19 anomaly:** all 79 GOOD clusters land on shank 0 — likely
  in-vivo electrode contact issue that day. The pipeline correctly handles it
  (skips empty shanks). H5 still produced.

- **AL032_2019-11-21 mtscomp corruption:** `cfg.SESSION_SAFE_END_SAMPLE` clips
  the recording at sample 52,800,000 before any preprocessing. Pre-localization
  boundary filter then drops the 76,790 spikes whose `sample_index` exceeds
  the clip.

---

## Compute environment + cluster guardrails

- **Singularity overlay** at `/scratch/ap7151/envs/pytorch.ext3:ro` with the
  `cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif` image. `source /ext3/env.sh`
  inside every container call to activate the conda env.
- `UnitMatchPy` is already pip-installed in the overlay (no need for
  am15577's conda env).
- Every sbatch uses `--account=torch_pr_60_general`. Mail goes to
  `ap7151@nyu.edu`, mail-type `BEGIN,END,INVALID_DEPEND` only on the
  notifier (not per-session) to avoid 30+ emails per pipeline run.
- Logs land in `/scratch/ap7151/neurips-week/slurm_logs/`.
- Per CLAUDE.md: no `--fakeroot` (FUSE-overlay UID remap breaks
  multiprocessing-spawn workers); `mp_context="spawn"` is passed in
  `job_kwargs` of every `detect_peaks` / `run_node_pipeline` call.
- `HDF5_USE_FILE_LOCKING=FALSE` exported on every Stage that reads or writes
  H5 (GPFS doesn't support file locking the way HDF5 expects).

---

## References

- **Spike localization theory:** Boussard, Varol & Windolf, *Three-dimensional
  spike localization and improved motion correction for Neuropixels recordings*,
  NeurIPS 2021. The monopolar triangulation we use is their model.
- **UnitMatch:** Fabre, Bréchet & Carandini, *UnitMatch: a tool for cross-day
  spike-sorting matching*, eLife (2024). Library: `UnitMatchPy`.
- **bombcell:** Fabre, *bombcell: automated quality control for Kilosort
  outputs*. We don't run it ourselves — we consume its output via
  `_bc_qMetrics.parquet` + `cluster_group.tsv`.
- **Steinmetz 2021** (extra-motion source): Steinmetz et al., *Distributed
  coding of choice, action and engagement across the mouse brain*, Nature
  2019; the multi-probe NPx data we used here was derived from that lab's
  follow-up motion-stress recordings (one mouse per "dataset", two
  simultaneous probes p1=NP1.0 and p2=NP2.0-single-shank).

---

## Memory of recent gotchas

(See `/home/ap7151/.claude/projects/-scratch-ap7151-neurips-week-01-localization/memory/`
for the full record. Highlights:)

- **NEVER** use the IBL reader's default 250 µm shank pitch on AL032/AL036 —
  it mis-localizes shank 1-3 spikes by ~50 µm × shank index. Always
  `_override_probe_with_ks_positions` for KS-driven sessions.
- **Don't bake commit hashes** into output H5 attributes.
- **`HDF5_USE_FILE_LOCKING=FALSE`** is mandatory on this filesystem.
- For SLURM mail: `ap7151@nyu.edu`, mail-type `BEGIN,END,INVALID_DEPEND`
  only — never on per-session jobs.
- **Archive don't delete** when superseding result files: `mv` to `archive/`
  with a reason suffix.
- For sessions in dual-probe SpikeGLX dirs, **symlink each probe into its
  own tmpdir before `read_spikeglx`** to avoid `KeyError: (0, 'imec0.ap')
  is already in the signals_info_dict`.
- SI's `detect_peaks` API: pass `method_kwargs={...}` and `job_kwargs={...}`
  as **separate dicts**. Mixing them with flat kwargs trips
  `assert method_kwargs is None`.
