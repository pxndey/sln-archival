# PATCH: DREDGE y-frame mismatch (AL036)

## Symptom

Every cached `*_mp.npz` motion package and every trainer-saved
`motion_iter*.npz` has `displacement_y` identically zero. Concretely:

- `comparison/mp_dredge/pairwise_corr.npy` is byte-identical to
  `comparison/raw/pairwise_corr.npy` for every session-shank.
- 473 / 473 saved trainer motion packages across 60 run dirs have
  `|dy|max == 0`.

## Root cause

DREDGE places its non-rigid spatial windows over the **probe channel
y-extent**, then bins peaks into those windows by
`peak_locations["y"]`. In `05_proposed_al036` these two coordinate
systems do not share an origin:

| Quantity                              | Range (AL036_2020-02-24_s2) |
| ------------------------------------- | --------------------------- |
| `peak_locations["y"]` (global gl_raw) | 3655 – 4417 µm              |
| Synthetic probe `_np2_2col_single_shank(96)` y | 0 – 705 µm        |
| `cfg.Y_LO`, `cfg.Y_HI`                | 3644, 4428 µm               |

Every peak falls outside every spatial window → empty rasters →
estimator returns zero everywhere. DREDGE doesn't error; it silently
produces a degenerate motion field.

The `*_p1`/`*_p2` tree (`05_proposed/`) does not hit this because its
probe-geometry helpers were verified against H5 channel centroids and
landed in the same global frame as the peaks.

## Why both code paths are affected

Two callers share `_np2_2col_single_shank` and feed peak y in the
global stripe-240 frame:

1. `compare_from_cache.py:38` — `dredge_on_cache` builds the recording
   inline. Used by the comparison script.
2. `dredge_wrapper.py:84` — `derive_channel_locations` is called by
   `make_stub_recording`, which is called by `run_dredge`. Used by the
   trainer at `train_sln_dredge_iterative.py:375` every outer iteration.

So the bug propagates from the comparison plots into the SLN training
objective: the trainer's `apply_motion_to_batch` subtracts a zero
field, the loss is computed on uncorrected GL, and the iterative
DREDGE → SLN loop reduces to "train SLN with no motion correction" —
equivalent to running with `--no-dredge`.

## Fix

Anchor the synthetic probe at `cfg.Y_LO` so its y-extent overlaps the
peak y-extent. One-line change in `_np2_2col_single_shank` plus the
two callers passing the origin through.

### `code/dredge_wrapper.py`

```python
def _np2_2col_single_shank(n_ch: int = 384, y_pitch: float = 15.0,
                           y_origin: float = 0.0) -> np.ndarray:
    """NP 2.0 single-shank: 2 columns, 15 µm row pitch."""
    c = np.arange(n_ch, dtype=np.int64)
    y = (c // 2).astype(np.float32) * y_pitch + np.float32(y_origin)
    x = np.where(c % 2 == 0, 0.0, 32.0).astype(np.float32)
    return np.stack([x, y], axis=1)
```

In `derive_channel_locations`, replace the AL036 branch:

```python
if _is_al036(stem):
    info = _load_al036_shank_filter(h5_path, cfg.SHANK, cfg.MAX_TIME_S)
    n_ch = max(info["n_unique_pc"], 96)
    return _np2_2col_single_shank(n_ch=n_ch, y_origin=cfg.Y_LO)
```

### `code/compare_from_cache.py`

In `dredge_on_cache`:

```python
locs = dw._np2_2col_single_shank(n_ch=n_ch, y_origin=cfg.Y_LO)
```

That's it for the data-flow fix. The `MotionPackage` construction
already uses `ygrid = np.linspace(cfg.Y_LO, cfg.Y_HI, 192)` (both
files, unchanged), which now sits inside the probe's spatial extent
instead of 3 mm above it. `apply_motion_from_package` is independent
of the absolute y origin (it does an interpolation into
`pkg.spatial_bins_um` then subtracts), so no downstream change is
needed.

## Recovery

After applying the patch:

```bash
# Stale comparison caches — every one has dy == 0.
rm /scratch/ap7151/neurips-week/05_proposed_al036/misc/dredge/*_mp.npz

# Stale trainer motion packages — keep model checkpoints, blow away
# motion files so a re-run regenerates them. Optional: keep the run
# dirs for sanity-check diffing.
find /scratch/ap7151/neurips-week/05_proposed_al036/runs \
    -name "motion_iter*.npz" -o -name "final_motion.npz" -delete
```

Re-run one session-shank end-to-end first and confirm
`|Δy| max` is on the 30–50 µm scale (per `05_proposed`) before
re-launching the full 60-run sweep.

## Compute impact

Measured per-call wallclock:

| Path                                          | Currently (broken) | After fix (estimated) |
| --------------------------------------------- | ------------------ | --------------------- |
| `dredge_on_cache` (CPU, 188k spikes, 600 bins) | 5.8 s             | ~10–25 s              |
| `run_dredge` per outer iter (trainer)          | ~5–6 s            | ~15–30 s              |

Reference: same DREDGE settings on `05_proposed/dataset3_p2`
(1.44M spikes, 384 ch, 2103 bins) take 43.6 s; on `dataset2_p1`
(3.96M spikes, 2691 bins) 107.8 s. AL036 chains are ~5–25× smaller in
peak-bin product, so per-call cost lands in the 10–30 s range.

### Per-run impact

- Trainer (`K_OUTER=8`): currently each outer iter is ~254 s
  (~250 s SLN inner loop + ~4 s broken DREDGE). After fix: ~270 s
  (~250 s + ~20 s working DREDGE). **Per session-shank: +~120 s ≈
  +6 % wallclock** (34 min → 36 min).
- Comparison script (one DREDGE call per session-shank):
  **+~15 s per session**.

### Sweep totals

- 60 trainer runs × +120 s = **~2 hours total added GPU time**.
- 17 comparison runs × +15 s ≈ **~4 minutes total added CPU time**.

Negligible on the budget already spent producing the 60 broken runs;
the limiting factor is human time to re-launch and validate, not
compute.

## Validation checklist

- [ ] Apply patch; rebuild one cache:
      `python compare_from_cache.py --run-name sln_dredge_AL036_2020-02-24_s2 --methods raw,mp_dredge`
- [ ] Confirm `|Δy| max` ≥ 10 µm in the regenerated `*_mp.npz`.
- [ ] Confirm `mp_dredge/pairwise_corr.npy` is no longer
      byte-identical to `raw/pairwise_corr.npy` (compare with
      `np.allclose` with `atol=1e-6` — should fail).
- [ ] Confirm `mp_dredge` ρ̄ > raw ρ̄ in the new `acceptance.json`.
- [ ] Re-launch one trainer run, confirm `motion_iter00.npz` has
      `|dy|max` on the 30–50 µm scale, and that `val_rho` is no longer
      driven entirely by SLN absorbing drift into the localization
      head.
