# ZigZag drift-correction comparison

Runs four localization methods + DREDGe on the 6 ZigZag recordings in
`/scratch/ap7151/data/neurips-26-extra-motion/dataset{1,2,3}/p{1,2}` and
saves SpikeInterface `Motion` objects + per-spike peak locations.

## Methods

| key                | localization                                          | DREDGe |
|--------------------|-------------------------------------------------------|--------|
| `monopolar`        | H5 `xyz_global` (Boussard monopolar triangulation, from ap7151's pipeline) | ✅ |
| `com`              | center-of-mass over the 10 stored neighbor channels   | ✅ |
| `grid_convolution` | grid-conv argmax (Gaussian template, 5 µm pitch grid) | ✅ |
| `ours`             | `gl_sln.npy` from `05_proposed/inference/<stem>/`     | ✅ |

CoM and grid_convolution are computed from H5's pre-extracted waveforms
(`waveforms`, `neighbor_channels`) rather than reading raw `.bin` via
`SpikeInterface.localize_peaks`, because reading 2 M peaks × 384 ch × 90
samples per session × 3 methods would require ~15 TB of disk I/O per
session. The math matches SI's localizers — same channel-amplitude inputs,
same channel locations.

DREDGe motion estimation goes through SpikeInterface's
`estimate_motion(method="dredge_ap")` on a stub `NumpyRecording` that
exposes channel locations + `num_samples` (the recipe used by ap7151's
existing `dredge_wrapper.py`). Motion objects are saved with SI's native
`Motion.save(folder)`.

## Usage

```bash
sbatch /scratch/tjv235/zigzag_compare/code/sbatch/run_compare.sbatch
# 24 array tasks = 6 sessions × 4 methods. ~30–60 min/task on CPU.
```

Single task locally inside the singularity overlay:

```bash
singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    bash -c 'source /ext3/env.sh && \
        python3 /scratch/tjv235/zigzag_compare/code/run_compare.py \
            --h5 /scratch/ap7151/neurips-week/01_localization/h5/dataset1_p1.h5 \
            --method com'
```

## Output layout

```
/scratch/tjv235/zigzag_compare/out/<stem>/<method>/
    peak_locations.npy        (N, 3) float32   x, y, z [µm]
    peak_sample_index.npy     (N,)  int64
    peak_channel.npy          (N,)  int64
    peak_amplitude.npy        (N,)  float32
    motion/                   SpikeInterface Motion folder
                              (load with `Motion.load_from_folder(...)`)
    manifest.json
```

## Caveats

- "Ours" reuses `05_proposed/inference/<stem>/gl_sln.npy` (uncorrected SLN
  prediction). DREDGe is re-run on top so all 4 methods share an identical
  SI-DREDGe motion-estimation pass — the only thing that differs is the
  input localization.
- All 4 methods leave `z` (depth) at 0 except `monopolar`/`ours`, since CoM
  and grid-conv are 2D from amplitude only.
- Probe geometry is hardcoded by suffix (`_p1` → NP1.0 4-col, `_p2` → NP2.0
  2-col). If a future ZigZag session uses a different probe, extend
  `probe_geom.py`.
