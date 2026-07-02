# 05_thiago-e2e — CODE-README

A file-by-file deep dive of the pretraining + ICP-supervised end-to-end
fine-tuning + cross-method comparison code in this directory.

The companion `README.md` covers *what to run*. This file covers *what
the code does*: math, design choices, loss functions, tensor shapes,
data flow, and the why-it's-this-way of each module.

---

## 0. Project recap (one paragraph)

The pipeline takes a single Steinmetz recording (a `dataset*_p*.h5`
holding ≈2–4 M detected spikes, each described by a 10×300 waveform
crop, a probe-frame channel centroid `(x, y)`, a TPCA monopolar
localization `(x, y, z)_local`, and a session bin id) and:

1. **Pretrains** a small Transformer that maps `(waveform_crop,
   centroid_xy)` → `xyz_local_tpca` (regression).
2. **Fine-tunes** that pretrained encoder against an *ICP-derived*
   target — per-1-second-bin 4×4 homogeneous matrices `H_j` that map
   each spike's global position into a chosen anchor frame
   (`anchor_bin = 0` or `578`). Two ablations: train only the head
   (`head`) vs head + last transformer block (`head_plus_last`).
3. **Compares** the resulting per-spike corrected positions against
   the ICP-only target and the SpikeInterface DREDge baseline
   (rigid + non-rigid), via raster plots, density plots, all-pairs
   Pearson correlation matrices, per-frame Pearson r curves, and
   per-band y-std stability metrics.

Coordinate convention used throughout:

```
xyz_global   = xyz_local + centroid_pad                  (centroid_pad = (cx, cy, 0))
xyz_local    = xyz_global - centroid_pad
target_local_anchor_j(spike) = (H_j · [xyz_global, 1])[:3]/w  −  centroid_pad
```

The model only ever predicts a 3-vector in **local-anchor-frame
coordinates**; centroid_xy is added back at viz/inference time to
recover global probe-frame positions.

---

## 1. Top-level Python files

### `config.py` — single source of truth for paths + crop + stats

Sets module-level constants imported by every file (`import config as
cfg`). Key entries:

| Symbol | Value | Why |
|---|---|---|
| `ROOT` | `Path(__file__).resolve().parent` | self-locating; no hard-coded absolute path |
| `H5_PATH` | `os.environ["H5_PATH"]` (default = dataset1_p1) | enables one sbatch template across six recordings |
| `INPUT_CHANNELS` | 10 | 5 rows × 2 cols sliding-window neighbors per spike |
| `INPUT_ROWS, INPUT_COLS` | 5, 2 | discrete-position embeddings in the transformer |
| `RAW_INPUT_TIME` | 300 | original waveform length (10 ms @ 30 kHz) |
| `CROP_CENTER, CROP_LEN` | 150, 90 | symmetric ±1.5 ms crop around the spike peak |
| `CROP_LO, CROP_HI` | 105, 195 | pre-applied at H5 load to drop ≈70 % of bytes |
| `INPUT_TIME` | 90 | post-crop length the transformer sees |
| `PREPROC_SCALE` | 100.0 | divides raw waveform amplitudes |
| `PREPROC_CLAMP` | 10.0 | symmetric clamp after the divide |
| `TARGET_FIELD` | `"xyz_local_tpca"` | TPCA-cleaned local localization (canonical label) |
| `INPUT_FIELD_DEFAULT` | `"waveforms_tpca"` | overridable by `--input-field` to `"waveforms"` |
| `SPLITS_DIR` | `ROOT/"splits"/H5_PATH.stem` | per-stem namespacing for parallel jobs |
| `CENTROID_*_MEAN/STD` | loaded from `centroid_stats__<stem>.json` | populated lazily at import |

Design choices:

- **Z-score constants live in JSON, not in code.** The centroid stats
  vary slightly per recording; serializing them keeps the same
  `config.py` valid across all six datasets.
- **Backwards-compat fallback.** If the per-stem
  `centroid_stats__<stem>.json` doesn't exist yet, falls back to the
  legacy unnamespaced `centroid_stats.json`.
- **Crop is a hard-coded constant**, not a CLI argument. It matches
  the AL032-trained transformer's input shape so the architecture
  swap stays a no-op.

The waveform preprocessing the trainers apply is

```
x_norm = clamp(x_raw / PREPROC_SCALE,  −PREPROC_CLAMP, +PREPROC_CLAMP)
       = clamp(x_raw / 100,            −10,            +10)
```

i.e. typical waveforms (~50 µV) end up in roughly `[-0.5, 0.5]`, and
genuinely large outliers are saturated, not extrapolated.

---

### `h5_index.py` — in-memory session-id construction

Replaces tjv's `make_chunked_copy.py`-materialized `session_id`
dataset. Reads only `sample_index` (≈18 MB for 2.3 M spikes) and
computes:

| Output | Shape | Meaning |
|---|---|---|
| `session_id` | `(N,)` int64 | per-spike 1 s bin id (dense after unique) |
| `session_starts/ends` | `(n_sessions,)` int64 | half-open row ranges per bin |
| `n_sessions, fs, chunk_samples, N` | scalars | summary metadata |

Math:

```
chunk_samples = round(chunk_size_s × fs)         # = 30000 for 1.0 s @ 30 kHz
raw_sid       = sample_index // chunk_samples    # raw bin id
                                                  # may have gaps if a 1 s window is empty

if keep_gaps:
    session_id     = raw_sid
    session_starts[k] = first row r with session_id[r] >= k    (searchsorted left)
    session_ends[k]   = first row r with session_id[r] >  k    (searchsorted right)
else:
    session_id     = unique_inverse(raw_sid)     # dense [0, n_sessions)
    boundaries     = positions where diff(session_id) != 0
    starts/ends    = boundaries[:-1] / boundaries[1:]
```

Pre-conditions enforced:

- `fs` attr present on the H5.
- `sample_index` present and **monotonic non-decreasing** — ICP/DREDge
  bin lookups assume sorted samples.

Why: the source `dataset*_p*.h5` files are already sorted with
`fs=30000`, so doing this in RAM (≈300 ms, single CPU) avoids the
~50 GB rewrite per recording that the chunked-copy approach needed.
Used as a lazy startup hook by `train_e2e.py`, `benchmark_icp.py`,
`plot_anchor_tracks_e2e.py`, `plot_best_comparison.py`,
`plot_localization_density.py`, and `recon_npair.py`.

---

### `compute_centroid_stats.py` — per-recording z-score fit

CLI:

```
python compute_centroid_stats.py [--n N] [--write]
```

Loads `centroid[:, :2]` (the (x, y) component), takes a uniform random
subsample of size `min(N, total)` (default `N = 100_000`), and computes
moments:

```
x_mean, y_mean           = centroid mean
x_std,  y_std            = centroid std (+ 1e-9)
x_min, x_max, y_min, y_max = bounding box
```

Writes `centroid_stats__<stem>.json` next to `config.py`. The 1e-9
floor on std avoids divide-by-zero pathology in the (impossible)
constant-centroid case.

The probe-frame centroid `(cx, cy)` enters the transformer at
inference as the only spike-varying geometric quantity (the 10
neighbor channels collapse to identical relative coords thanks to the
deterministic 5×2 sliding window). Z-scoring matters because the head
MLP takes raw centroid in µm.

---

### `build_splits.py` — 70 / 15 / 15 row-index split with NaN filter

CLI: `--seed`, `--split a b c` (default `0.70 0.15 0.15`).

Logic:

1. Load `xyz_local_tpca` (the target field), drop rows containing any
   NaN (TPCA failures).
2. RNG-permute the surviving row indices with `np.random.default_rng`.
3. Slice into three contiguous groups whose sizes add up to N.
4. **Re-sort each group** before saving — `ChunkedH5Dataset` later
   block-groups by sorted index for contiguous H5 reads.

Outputs (under `splits/<stem>/`):

```
train.npy  val.npy  test.npy   (int64 row indices into the H5)
meta.json  ({n_total, n_nan_target, n_train, n_val, n_test, seed, ...})
```

`meta.json` is the audit trail: re-running with a different seed will
produce a different split, and re-loading from disk will use the
existing split until you delete it.

---

### `dataset.py` — `ChunkedH5Dataset` IterableDataset

Yields one tuple per spike:

```
(waveform_crop[10, 90] float32,
 xyz_local_tpca[3]     float32,
 centroid[2 or 3]      float32,
 session_label_str,           # "<stem>" — kept for collate compat
 absolute_row_index    int)
```

Two key design choices:

**1. Pre-load everything into RAM at `__init__`.**

```python
with h5py.File(cfg.H5_PATH, "r") as f:
    self._y   = f[cfg.TARGET_FIELD][:].astype(np.float32)          # ~28 MB
    self._cen = f["centroid"][:].astype(np.float32)                 # ~28 MB
    self._wf  = f[self.input_field][:, :, cfg.CROP_LO:cfg.CROP_HI] # ~8.4 GB cropped
                 .astype(np.float32)                                #   (vs 28 GB uncropped)
```

The crop happens at H5 read time (90 of the 300 samples kept), saving
≈70 % of the bytes. With `num_workers > 0`, DataLoader workers fork
the parent and copy-on-write share `_wf` / `_y` / `_cen` — no per-batch
h5py decompression on the GPU's hot path. This was the fix for the
5× slowdown vs tjv's pre-row-chunked H5 (see `README.md` "I/O fix").

**2. Block iteration order.**

The loaded row-index array is *globally* sorted, then partitioned into
fixed-position blocks of 256 rows (`BLOCK_SIZE = 256`):

```python
block_id = self._all_idx // BLOCK_SIZE          # which 256-row block each row falls into
# self.blocks: list of (lo, offsets) per block
#     lo      = block start row (multiple of 256)
#     offsets = positions within [lo, lo+256) that belong to this split
```

Per-worker, blocks are sliced via `wi.id::wi.num_workers` (round-robin
sharding) so workers don't read the same memory. Iteration:

```python
for lo, offs in blocks:
    W = wf[lo:lo+B]                 # contiguous 256-row slice (already cropped, already float32)
    for ic in (shuffle(offs) if shuffle else offs):
        yield (W[ic].copy(), y[lo+ic].copy(), cen[lo+ic].copy(),
               cfg.H5_PATH.stem, lo+ic)
```

Shuffling happens *within* each block plus across blocks (per-epoch
RNG seeded from `seed + epoch*1000003 + worker_id*7919`). The yielded
arrays are `.copy()`'d so PyTorch's pin-memory transfer doesn't
share underlying memory with the long-lived `_wf` array.

`collate_fn` does the obvious `np.stack → torch.from_numpy` for each
of the five tuple fields.

---

### `models/__init__.py` and `localization_model/`

`models/__init__.py` is a thin re-export of two classes from
`localization_model/transformer.py`:

```python
TransformerRowCol10                  # baseline (no centroid)
TransformerRowColCentroidXY10        # used everywhere — has centroid_mlp
build_model(name) → instance
```

#### `localization_model/transformer.py` — the encoder

Two architectures live here. Only `TransformerRowColCentroidXY10` is
used by `train.py` / `train_e2e.py` (`MODEL_NAME = "transformer_rowcol_centroidxy"`).

**Tokenization.** Each spike's input `x ∈ ℝ^{B×10×90}` is treated as
**10 tokens**, one per channel. Each token is a length-90 time vector
projected into `d_model = 128`:

```
t = Linear_{90 → 128}(x)            # (B, 10, 128)
```

Each token is then position-tagged by a *discrete* row+col embedding,
not a continuous positional encoding. With the sliding-neighbor
ordering `k = 0..9`, the row/col ids are deterministic:

```
row_ids = k // 2     # 0,0,1,1,2,2,3,3,4,4
col_ids = k %  2     # 0,1,0,1,0,1,0,1,0,1
t       = t + row_embed(row_ids) + col_embed(col_ids)
```

This is the key reason the model generalizes across NP 1.0 and NP 2.0
probes: the absolute (x, y) of each channel is allowed to vary, but
the *relative* row/col index inside the 5×2 neighbor block is the
same. Continuous per-channel `(dx, dy)` embeddings would be redundant
because the neighbor table is deterministic.

**Backbone.** Standard `nn.TransformerEncoder` with:

| Param | Value |
|---|---|
| `d_model` | 128 |
| `nhead` | 8 |
| `num_layers` | 4 |
| `dim_feedforward` | 256 |
| `dropout` | 0.10 |
| `activation` | gelu |
| `batch_first, norm_first` | True, True |

Pre-LN (`norm_first=True`) is used because it's known to be more
stable at small depths without warmup tricks.

**Pooling.** Token-axis mean over the 10 channel tokens:
`v = t.mean(dim=1) ∈ ℝ^{B×128}`.

**Centroid pathway.** A small MLP encodes the z-scored centroid (only
the absolute probe-frame `(x, y)`, not z, since channels along z are
the same for all spikes in a given session):

```
g = MLP_{2 → 64 → 64}(centroid_xy_normed)         # (B, 64)
   = GELU(Linear_{64→64}(GELU(Linear_{2→64}(c_xy))))
```

**Regression head.** Concatenate token-mean + centroid embedding,
then a 3-layer MLP into the 3-vector output:

```
h     = cat([v, g])   ∈ ℝ^{192}
y_pred = MLP_{192 → 128 → 64 → 3}(h)
```

with GELU + dropout(p) + dropout(p/2) between layers.

The output is interpreted as **`xyz_local`** — a 3-vector of µm
*relative to the centroid* (so global y is `y_pred + centroid_y`).
There is no activation on the final layer; loss is computed in raw µm.

**Total parameters.** ≈580 K trainable.

---

### `train.py` — pretraining loop

This is the "regression from scratch" trainer. The loss target is
`xyz_local_tpca` directly. The two regimes are picked by
`--input-field`:

| Regime | Input field | Target field | Used as |
|---|---|---|---|
| `raw2tpca` | `waveforms` | `xyz_local_tpca` | **Initialization for e2e fine-tune** |
| `tpca2tpca` | `waveforms_tpca` | `xyz_local_tpca` | Sanity baseline |

Pipeline:

```
batch (waves, ys, cs, sess, spike_idx)
  ↓ preprocess_waveform: clamp(waves/100, ±10)             →  x ∈ ℝ^{B×10×90}
  ↓ normalize_centroid_xy: (cs[:, :2] − μ) / σ            →  c_xy ∈ ℝ^{B×2}
  ↓ model(x, c_xy)                                          →  y_pred ∈ ℝ^{B×3}
  ↓ loss = SmoothL1Loss(β=5 µm)(y_pred, ys)
  ↓ AdamW + ReduceLROnPlateau(min(val_rmse_3d_local), factor=0.5, patience=3)
  ↓ AMP fp16 (autocast cuda) + GradScaler + grad-clip 5.0
  ↓ early stop after 8 epochs without val_rmse_3d_local improvement
```

Loss formula. Per-coordinate Smooth L1 (β = 5 µm), summed:

```
ℓ_β(d) = 0.5 · d² / β     if |d| < β
       = |d| − 0.5 · β    otherwise

L = mean over batch over axes  ℓ_β( y_pred[i, c] − y_true[i, c] )
```

β = 5 µm matches the AL032 setup: gives quadratic gradients for
sub-5-µm errors (where we want to keep optimizing) and linear
gradients (i.e. constant-magnitude updates) once the prediction is
already off by more than a typical TPCA noise floor — robust to the
small fraction of mis-localized targets without giving them
disproportionate gradient weight.

Metrics tracked per epoch (`GPUStatsAccum`):

| Field | Formula |
|---|---|
| `loss` | `Σ batch_loss · batch_size  /  Σ batch_size` |
| `rmse_{x,y,z}_local` | `sqrt( mean over n of (pred − true)² )` per axis |
| `rmse_3d_local` | `sqrt( mean over n of ‖pred − true‖²₃ )` |
| `mae_{x,y,z}_local` | `mean over n of |pred − true|` per axis |

`GPUStatsAccum` keeps three running tensors on-device (`sum_loss`,
`sum_sq[3]`, `sum_abs[3]`, `sum_sq3d`, `n`) and only `.item()`s once
per epoch, avoiding per-batch CPU↔GPU sync that would otherwise tank
throughput on Greene's 50 % util kill rule.

Run-output layout:

```
runs/<RUN_NAME>/
  config.json         resolved hyperparams + h5/centroid stats snapshot
  best_model.pt       {epoch, model_state, val_rmse_3d_local, input_field, model_name}
  last_model.pt       full training state (model + optimizer + scheduler + scaler)
  metrics_train.csv
  metrics_val.csv
  metrics_test.csv    one row, written after best ckpt re-eval on test split
```

Test eval is done **after early stop / final epoch** by reloading
`best_model.pt` and running one pass over `test.npy`.

---

### `train_e2e.py` — ICP-supervised fine-tune

The encoder architecture is unchanged. What changes is the **target**.
Per spike with absolute row index `i`, the target is constructed
on-the-fly:

```
1.  bin id          j = session_id[i]
2.  homog matrix    H_j ∈ ℝ^{4×4}  (loaded from anchor JSON; identity for missing bins)
3.  centroid pad    c_pad = (cx, cy, 0)  ∈ ℝ³
4.  global pos      p_g  = ys_local + c_pad           ∈ ℝ³
5.  homog vec       p_h  = (p_g, 1)                   ∈ ℝ⁴
6.  apply           q    = H_j · p_h                  ∈ ℝ⁴
7.  dehomogenize    q_3D = q[:3] / max(q[3], 1e-12)
8.  back to local   target_local_anchor = q_3D − c_pad
```

i.e. the network learns the same `xyz_local`-style 3-vector, but in
the **anchor session's reference frame**, not the original recording
frame. Implemented as `compute_anchor_target` in vectorized form using
`torch.bmm(H_batch, homo.unsqueeze(-1))`.

Loss:

```
L = SmoothL1(y_pred, target_local_anchor)              β = 5 µm
```

Same accumulator and metric set as `train.py`.

**Ablation knobs.**

`--unfreeze head` keeps only the regression head and `centroid_mlp`
trainable (~38 K params). `--unfreeze head_plus_last` additionally
unfreezes `encoder.layers[-1]` (~138 K params).

```python
def freeze_layers(model, mode):
    for p in model.parameters(): p.requires_grad = False
    for p in model.head.parameters():         p.requires_grad = True
    for p in model.centroid_mlp.parameters(): p.requires_grad = True
    if mode == "head_plus_last":
        for p in model.encoder.layers[-1].parameters(): p.requires_grad = True
```

The optimizer is built only over `requires_grad=True` parameters, and
the gradient clipping list is filtered the same way.

**Anchor JSON loading.**

```python
def load_h_tensor(json_path, n_bins, family, device):
    H = np.tile(np.eye(4), (n_bins, 1, 1)).astype(np.float32)   # default identity
    for sj, fams in json["pairs"].items():
        H[int(sj)] = np.asarray(fams[family], dtype=np.float32)
    return torch.from_numpy(H).to(device), int(json["anchor"])
```

Bins not present in the JSON (and the anchor itself) get **identity**,
which is correct: applied to a global position they leave it
unchanged, so for the anchor the target collapses to
`(p_g − c_pad) = p_g − c_pad = ys_local`, i.e. the original
pretrain target.

**Coverage filtering.** For `anchor_bin > 0` (e.g. 578), bins
0…anchor−1 have no fitted matrix because the within-recording 2D ICP
was anchored at session 578, not at session 0. Spikes there are
filtered out at split time:

```python
def filter_split(in_path, out_path, sid_np, anchor_bin):
    if anchor_bin == 0: keep all
    else: keep i where session_id[i] >= anchor_bin
```

Filtered indices are written to `<run_dir>/splits_filtered/{train,val,test}.npy`
and used for training/eval. This restricts the e2e fine-tune to learn
only over the temporal range the ICP supervisor actually covers.

**Hyperparameters that differ from pretrain:**

| Param | Pretrain | E2E fine-tune |
|---|---|---|
| `lr` | 1e-3 | 3e-4 |
| `epochs` | 50 | 20 |
| `early_stop_patience` | 8 | 6 |
| `sched_patience` | 3 | 2 |
| `min_lr` | 1e-5 | 1e-6 |

Lower LR + tighter patience reflect that we're re-using a converged
encoder and only nudging the output side.

`anchor_family` defaults to `affine` (the most expressive ICP family
that's still well-conditioned at typical N_pair counts). Per the
project's anchor convention, anchor 0 jobs typically use `rigid`
(simpler is enough for the high-signal stable region), and anchor 578
jobs (drift onset) use `affine`. The flag is shared with `comparison/`.

---

### `plot_metrics.py` — per-run training curves

For each `runs/<NAME>/`, reads `metrics_{train,val,test}.csv` +
`config.json`, then writes:

| Plot | Content |
|---|---|
| `plots/curves.png` | `loss` and `rmse_3d_local` as 2 panels, train vs val, with best-val annotation and test-split star marker |
| `plots/per_axis_rmse.png` | `rmse_{x,y,z}_local` train (solid) vs val (dashed) on one axis |
| `plots/per_axis_mae.png` | same for MAE |

Multi-run: if `--runs A B [C ...]`, also writes
`runs/_compare_<A>_vs_<B>...png` overlaying val curves and adding
horizontal lines at each run's test-rmse_3d.

Pure matplotlib — no model loading. Used by both `slurm/train.sbatch`
and `slurm/train_e2e.sbatch` after the trainer exits.

---

### `plot_pred_vs_true.py` — pred-vs-true scatter (3 panels)

Loads `<run>/best_model.pt`, runs inference over `splits/<stem>/<split>.npy`
(default split = `val`), then per axis:

```
err  = pred − true
RMSE = sqrt(mean(err²))
MAE  = mean(|err|)
bias = mean(err)
R²   = ρ_Pearson(pred, true)²
```

Each panel is a square scatter (raster, alpha=0.15, dpi=160) with the
`y = x` diagonal. Predicts in **local** frame, then promotes to global
(probe frame) at plot time:

```
P[:, 0] += C[:, 0]        # global_x = local_x + centroid_x
P[:, 1] += C[:, 1]        # global_y = local_y + centroid_y
P[:, 2]                   # global_z = local_z   (no centroid_z)
T[:, 0] += C[:, 0]
T[:, 1] += C[:, 1]
```

(Same operation applied to true and pred for fair comparison.)

`--max-points` (default 400 K) caps the scatter density. AMP is on
by default to match training; turn off with `--no-amp`.

Output: `<run>/plots/pred_vs_true_<split>.png`.

---

### `plot_xy_density.py` — probe-face density grid (true vs predicted)

Same inference loop as above, but the visual is a 2D log-density
histogram (`hist2d` + `LogNorm(vmin=1)`). Two panels (true | pred),
with a shared extent computed from the 0.1 / 99.9 percentiles so a
handful of outliers don't crush the colormap.

Coordinate frame:

| `--coords` | Effect |
|---|---|
| `global` (default) | adds centroid xy (z=0) to both true and pred so the figure shows where on the probe spikes localize |
| `local` | plots raw target / prediction local offsets |

Axis pair selection: `--axes-pairs xy,yz` emits two PNGs per run (one
xy probe-face view, one yz depth-vs-axial view). Output:
`<run>/plots/<pair>_density_<coords>_<split>.png`.

---

## 2. `comparison/` — cross-method evaluation

All scripts in this dir consume the model checkpoints from `runs/`,
the per-bin ICP JSONs from `04_matching/results/transforms_icp/<stem>/`,
and (optionally) the DREDge npz from `comparison/dredge_outputs/<stem>/`.

### `comparison/icp_apply.py` — shared 4×4 application

Two helpers used by every method that needs to apply the per-bin
ICP correction.

`load_matrices(path, family) → (anchor:int, Hs:dict[int, (4,4) ndarray])`
just reads the JSON and unpacks the requested family.

`apply_per_bin(xyz, sid, anchor, Hs, n_bins) → (N, 3) corrected xyz`
applies each bin's matrix to its slice of spikes:

```python
order   = argsort(sid, stable)
sid_s   = sid[order]
starts  = searchsorted(sid_s, [0..n_bins),   side="left")
ends    = searchsorted(sid_s, [1..n_bins+1), side="left")  # i.e. side="right" for bin j

for j in 0..n_bins:
    if j == anchor or j not in Hs or empty: continue
    idx     = order[starts[j]:ends[j]]
    P       = xyz[idx]                    # (n_j, 3)
    Ph      = [P, 1]                      # (n_j, 4)
    Q       = Ph @ H_j.T                  # (n_j, 4)
    out[idx] = Q[:, :3] / Q[:, 3:4]       # projective dehomog
```

The `where(|w| > 1e-12, w, 1.0)` guard in the divide protects against
near-degenerate projective rows (rare in practice for the affine
family, possible for `projective`).

---

### `comparison/benchmark.py` — DREDge baseline metrics + library

This file plays two roles. As a script, it produces the
`comparison/results/benchmark/<stem>/` artifacts:
`compare_estimators_zeroed.png`, before/after rasters, and
`metrics.{json,csv}`. As a library, it exports `interp_dredge`,
`make_raster`, `adjacent_ncc`, and `per_band_y_std` — used by every
other comparison script.

#### `interp_dredge(dred, t_query, y_query=None)`

Given the SI motion struct (`displacement[T, n_windows]`, `t_b[T]`,
`y_w[n_windows]`):

- **Rigid** (`disp.shape[1] == 1`): linear time-interpolation only.

  ```
  Δy_i = interp(t_b → disp[:, 0])(t_query_i)
  ```

- **Non-rigid**: bilinear-ish — first time-interp per window, then
  y-interp across windows.

  ```
  per_win[i, w] = interp(t_b → disp[:, w])(t_query_i)
  Δy_i          = interp(y_w → per_win[i, :])(y_query_i)
  ```

The two-pass approach mirrors how DREDge was fit. `RegularGridInterpolator`
in `motion_metrics.py` does the same operation in a single 2D call.

#### `make_raster(t, y, t_max, y_min, y_max, t_bin=1.0, y_bin=5.0, weights=None)`

```
edges_t = linspace(0, ⌈t_max / t_bin⌉ · t_bin, ...)
edges_y = arange(y_min, y_max + y_bin, y_bin)
R, _, _ = histogram2d(y, t, bins=(edges_y, edges_t), weights=weights)
```

`R` has shape `(Y, T)`. With `weights=alpha`, this is the
amplitude-weighted activity raster the SI / KS family of tools use.

#### `adjacent_ncc(R)` — adjacent-frame normalized cross-correlation

```
R_z = R − R.mean(axis=0)            # column-mean-subtracted
R_n = R_z / ‖R_z‖₂                  # unit-norm columns

NCC_t = ⟨R_n[:, t], R_n[:, t+1]⟩    # Pearson r between adjacent columns
NCC   = mean over t                  # scalar summary
```

A higher number is better — drifty rasters break adjacency.

#### `per_band_y_std(t, y, alpha, t_bin=1, n_bands=4, alpha_pct=70)`

Selects high-amplitude spikes (top 30 % α), partitions them into
`n_bands` equal-quantile depth bands, computes the median-y trace per
band over time bins, and returns each band's std and range:

```
σ_b = std over t of  median_{i: y_i ∈ band_b ∧ α_i ≥ α_thr}(y_i, t)
```

A drift-corrected raster has small per-band σ; a drifty raster has
large σ.

#### Script flow (when run as `__main__`)

1. Load H5: `t = (sample − sample[0]) / fs`, `y = xyz_global_tpca[:, 1]`,
   `α = |alpha_tpca|`.
2. Load DREDge rigid + non-rigid `motion.npz`.
3. **Re-zero** the DREDge displacement to t=0 so curves start at 0:
   `disp − disp[0]`. Plot vs ICP-anchor `ty_um` (also zeroed).
4. Apply DREDge per-spike correction (non-rigid if available, else
   rigid): `y_corr = y − Δy_per_spike`.
5. Plot raw + corrected rasters (sub-sampled to 250 K spikes for size).
6. Compute `(NCC_raw, NCC_corr)` and `(per_band_σ_raw, per_band_σ_corr)`,
   write to JSON + CSV with a Δ column.

---

### `comparison/benchmark_icp.py` — unified motion-stability benchmark

The headline cross-method evaluator. Scores `raw`, `dredge_nonrigid`,
3 ICP variants, and any number of e2e runs (passed via repeated
`--e2e-run`).

Pipeline:

```
1. load H5: sample, xyz_global_tpca, |alpha_tpca|, session_id (in-memory)
2. methods = {"raw": y_raw}
   + DREDge non-rigid:           y − interp_dredge(dred, t, y)
   + ICP rigid (anchor 0):       y_corrected = apply_per_bin(...,family="rigid")[:, 1]
   + ICP affine (anchor 0):      family="affine"
   + ICP affine (anchor 578):    family="affine"
   + each --e2e-run:             pred[:, 1] + centroid[:, 1]   (load model, infer over all spikes)
3. optional --time-window 't_lo:t_hi' restricts the metric to that slice
4. for each method, build the (Y, T) amplitude-unweighted raster and compute
   four metrics
5. write CSV + JSON, plus 4 figures
```

#### Metrics

For each method's `(Y, T)` raster R:

**(a) all-pairs Pearson correlation matrix**

```
R_c = R − R.mean(axis=0)
R_n = R_c / ‖R_c‖₂
C   = R_nᵀ · R_n            # (T, T) — Pearson r between every pair of frames

allpairs_corr_mean = mean over upper triangular (i < j) of C
```

The headline figure plots C as a heatmap per method, sharing a colour
scale. `mean_off` (the upper-tri mean) is a reference-free summary of
how stable the raster is over time.

**(b) per-frame Pearson r to natural reference frame**

For methods that were fit at anchor 0, the natural ref is frame 0;
for anchor-578 methods, frame 578; for raw / DREDge, frame 0.

```
nref = natural_ref_idx[name]
c[t]  = ρ_Pearson(R[:, t], R[:, nref])
pearson_to_ref_mean = mean over t ≠ nref of c[t]
```

Computed at both ref=0 and ref=578 for every method (so each method
appears in whichever plot matches its anchor). E2e runs inherit their
anchor from `cfg_run["anchor_bin"]`.

**(c) per-frame Pearson r to mean frame** (symmetric variant)

```
ref_mean = R.mean(axis=1)            # average frame over the recording
c[t]     = ρ_Pearson(R[:, t], ref_mean)
```

This gives every method the same reference-free baseline — no method
gets favored by being scored against its own anchor.

**(d) per-band y-std**

Same as `benchmark.per_band_y_std`. Reported as a list of 4 band
records and as `band_std_{mean, median}` summary.

#### Outputs

```
results/benchmark_icp/<stem>/
  benchmark_metrics.csv
  benchmark_metrics.json           (with method-keyed dicts + _args)
  benchmark_methods_compare.png    (2 horizontal bar plots)
  benchmark_corr_matrices.png      (T×T heatmaps per method, shared cmap)
  benchmark_pearson_curves_ref0.png
  benchmark_pearson_curves_ref578.png
  benchmark_pearson_curves_refmean.png
```

#### Implementation notes

- The `--e2e-run` flag expects a run name under `runs/`. The model is
  loaded, run over all spikes via a one-shot index file
  `splits/_all_for_e2e_plot.npy = arange(N)`, and the corrected y
  is `pred[:, 1] + centroid[:, 1]`. The anchor used by the model is
  re-read from `<run>/config.json` to pick the natural ref frame.
- `--icp-anchor0-subdir` / `--icp-anchor578-subdir` map the legacy
  `anchor{0,578}_seeded` defaults to our `<stem>` /
  `<stem>_anchor578` layout. Same flags exist on
  `plot_localization_density.py` for symmetry.
- The script defaults to CPU-only (no `--e2e-run`). With `--e2e-run`
  set, it requires a GPU (passing `--partition=a100_tandon --gres=gpu:1`
  to sbatch).

---

### `comparison/plot_anchor_tracks_e2e.py` — 4-panel anchor-tracking raster

One figure per anchor (0 or 578). Panels stacked vertically:

```
Panel 1: RAW                           y = xyz_global_tpca[:, 1]
Panel 2: ICP supervision target        y = (apply_per_bin(family))[:, 1]
Panel 3: e2e_a{anchor}_head            y = pred[:, 1] + centroid[:, 1]
Panel 4: e2e_a{anchor}_head_plus_last  y = pred[:, 1] + centroid[:, 1]
```

#### Anchor-tracking logic (`select_anchors_and_tracks`)

A *visual* tracking system, not a registration step. Picks `N_ANCHORS = 8`
y-depth peaks in session 0 (the first 1-s bin), then for each later
session predicts where each peak should be using the within-recording
2D-ICP `Δy(t)` trace and gathers nearby high-α spikes as the track.

```
1. Build session-0 amplitude-weighted depth profile h0(y) on 5 µm bins,
   restricted to top-30 % α spikes:
      h0[i] = Σ_{spike in s0, α high, y in bin i} α
2. Light moving-average smoothing (length 5).
3. find_peaks(distance=40 µm/Y_BIN_UM, height=0.05·max).
4. Take the top N_ANCHORS by peak_heights.
5. For each session k and each anchor a (with y0 = anchor_y[a]):
        y_pred = anchor_y[a] − ty_2d[k]            # ICP says it moved by +ty
        track[a] += { i : i ∈ session k, α_i high, |y_i − y_pred| ≤ 25 µm }
```

`ty_2d` is `04_matching/results/within/<stem>/icp_anchor_metrics.csv`'s
`ty_um` column — the 1D Δy(t) seed trace. This is *not* the per-bin
3D ICP that the e2e network was fit against; it's used here only to
gather *which spikes* belong to each track. The colored bands are
plotted in raw y (panel 1), in ICP-corrected y (panel 2), in e2e_head
y (panel 3), and in e2e_head+last y (panel 4) — same row indices in
all four panels, only the y values change. The figure visually
answers: do the colored bands flatten under each correction?

#### Model inference (`model_corrected_y`)

Generic helper used by `plot_anchor_tracks_e2e.py`,
`plot_best_comparison.py`, `plot_localization_density.py`, and
`benchmark_icp.py`:

```python
def model_corrected_y(run_dir, total_n, batch_size, num_workers,
                      device, scratch_idx, return_full=False):
    cfg_run = json.load(<run_dir>/config.json)
    input_field = cfg_run["input_field"]; anchor_bin = cfg_run["anchor_bin"]
    model = build_model("transformer_rowcol_centroidxy")
    model.load_state_dict(torch.load(<run_dir>/best_model.pt)["model_state"])

    ds = ChunkedH5Dataset(scratch_idx, input_field, shuffle=False)
    loader = DataLoader(ds, batch_size, num_workers, ...)

    out_y = empty(total_n, float32)            # or out_xyz: (total_n, 3)
    for waves, ys, cs, _, spike_idx in loader:
        x    = preprocess_waveform(waves)
        c_xy = normalize_centroid_xy(cs, mean, std)
        with autocast: pred = model(x, c_xy)
        out_y[spike_idx] = (pred[:, 1] + cs[:, 1])      # corrected GLOBAL y
    return out_y, anchor_bin, ckpt["epoch"]
```

`return_full=True` writes corrected (x, y, z) into a `(N, 3)` array
(used by `plot_localization_density.py`).

`all_spikes_index_npy(out_path, total_n)` writes `arange(N, dtype=int64)`
to disk so `ChunkedH5Dataset` can iterate everything (it's an
IterableDataset that consumes a `.npy` index file).

#### Output

```
results/anchor_tracks_e2e/<stem>/
  e2e_anchor_tracks_anchor0.png   (4 stacked panels, dpi=180)
  e2e_anchor_tracks_anchor578.png
```

A vertical line is drawn at `t = anchor_bin` (only for anchor>0) so
the reader can see the boundary between the uncorrected and corrected
windows.

---

### `comparison/plot_best_comparison.py` — focused multi-method comparison

Three figures per recording:

**(1) `best_comparison_raster.png`** — N stacked panels of the same
anchor-tracked raster used in `plot_anchor_tracks_e2e.py`, here
showing `[raw, dredge_nonrigid, *e2e_runs...]` (one panel per e2e run).
Same `select_anchors_and_tracks` logic, same colored anchor bands
overlaid in each panel.

**(2) `best_comparison_pearson_to_mean.png`** — per-frame Pearson r
to each method's mean frame (`per_frame_corr_to_mean(R)`), all curves
on one axes. Mean Pearson over time is annotated in the legend.
Optional `--start-frame N` adds a `_fromN<N>.png` variant where the
mean frame and the Pearson r are both restricted to frames ≥ N (so
the metric isn't dominated by the stable pre-drift window).

**(3) `best_comparison_corr_matrices.png`** — heatmaps of the T×T
all-pairs Pearson matrix `C` per method, shared colour scale.

Plus an optional `best_comparison_raster_zoomed.png` (default
`--zoom-y=1500,2500`, `--zoom-t=750,1500`) that crops the raster to a
fixed depth/time window so the sub-µm differences between methods are
visible.

CLI:

```
--e2e-run NAME            (repeatable; default = ['e2e_a0_head_plus_last'])
--start-frame N           (default = 0; set to 578 to focus on drift window)
--zoom-y lo,hi            (default = "1500,2500")
--zoom-t lo,hi            (default = "750,1500")
--no-zoom                 (skip the zoomed figure)
--batch-size, --num-workers
```

Output dir: `results/best_comparison/<stem>/`.

---

### `comparison/plot_localization_density.py` — xy/yz density grid

Per-method aggregated localization density. Produces a single grid
figure with rows = methods, cols = `(xy probe face, yz depth/axial)`.
Each cell is `hist2d` with `LogNorm(vmin=1)` and a `magma` cmap.

Methods (in row order):

```
1. raw                                xyz unchanged
2. dredge_nonrigid                    xyz with y replaced by y − Δy_dredge
3. icp_rigid_anchor{0}                full 4×4 (defaults: rigid family)
4. icp_affine_anchor{578}             full 4×4 (defaults: affine family)
5..  --e2e-run runs                   model.return_full → corrected (x, y, z)
```

Shared extents are computed from the **raw** x/y/z 0.1/99.9 percentiles
so all rows fit the same axes — apples-to-apples comparison. Methods
that move points outside the raw bounding box are clipped (not
shown). Padding is 2 % of the range on each side.

CLI:

```
--e2e-run NAME              (repeatable; default = ['e2e_a0_head_plus_last',
                                                    'e2e_a578_head_plus_last'])
--icp-anchor0-subdir PATH   (default = anchor0_seeded; per-stem: <stem>)
--icp-anchor0-family FAM    (default = rigid)
--icp-anchor578-subdir PATH (default = anchor578_seeded; per-stem: <stem>_anchor578)
--icp-anchor578-family FAM  (default = affine)
--bins, --batch-size, --num-workers
```

Output: `results/localization_density/<stem>/localization_density_grid.png`.

---

### `comparison/motion_metrics.py` — image-registration metrics (DREDge focus)

Pure CPU script that scores three (or more, with `--icp-spec`)
registrations of the same recording against image-registration metrics:

| Metric | Formula | Direction |
|---|---|---|
| `corr_to_ref_mean` | mean over t≠ref of ρ_Pearson(R[t, :], R[ref, :]) | ↑ better |
| `rmse_to_mean_mean` | mean over t of √(mean over y of (R[t, y] − mean R[:, y])²) | ↓ better |
| `mean_image_entropy` | Shannon entropy of histogram of `R.mean(axis=0)` | ↓ better (sharper) |

**Convention difference vs `benchmark_icp.py`.** Here `R` is built as
`histogram2d((t_s, y_um), bins=(t_edges, y_edges))`, so `R` has shape
`(T, Y)` — rows are frames. (In `benchmark.py`, R has shape `(Y, T)`.)
Pearson correlation, RMSE, and entropy are computed accordingly.

**Registration application.**

- **Rigid** (`apply_rigid`): nearest-bin lookup along time then
  `y − disp[idx]`.
- **Non-rigid** (`apply_nonrigid`): `RegularGridInterpolator((t_b,
  y_w), disp, method="linear")` evaluated at each spike's `(t, y)`,
  with both `t` and `y` clamped to the grid bounds before evaluation.
- **ICP** (optional, via `--icp-spec name:subdir:family`): same
  `apply_per_bin` shared with the other comparison scripts.

**Optional reference-window sweep.** With `--ref-windows N1,N2,...`
(or `all`), builds `ref = R[ref_frame:ref_frame+N].mean(axis=0)` for
each N and computes the per-frame Pearson r against this *averaged*
reference (excluding frames inside the window from the mean). Plots
both per-N curves and a summary "mean r vs N" log-x scatter. Useful
to ask: how many frames do we need to average to stabilize the
reference?

Outputs:

```
results/metrics/<stem>/
  motion_metrics.csv             append-mode (one row per registration)
  mean_images_<source>.png       R.T heatmap per method (Y on vertical)
  per_frame_corr_<source>.png    Pearson r curves per method
  per_frame_corr_<source>_refN<N>.png   (per N, if --ref-windows)
  per_frame_corr_<source>_sweep.png     (summary scatter)
```

`--source com` swaps the spike y from `xyz_global_tpca[:, 1]` to
`centroid[:, 1]` — the centroid-of-mass version. The CoM has
artifactually high correlation (it's quantized to channel positions),
so this option exists explicitly to demonstrate that "high Pearson r"
is meaningless without considering the resolution of the source y.

---

### `comparison/recon_npair.py` — ICP correspondence-count diagnostic

Answers the question "do enough bins have ≥ 5 NN-pairs to fit a
projective ICP?".

Pipeline:

1. Build per-bin per-cluster centroid clouds. For each spike
   `(session_id, ks_cluster_id, xyz_global_tpca)`:
   - Sort by `(session_id, cluster_id)`.
   - Per session, group by cluster, drop clusters with
     `< min_spikes_per_cluster` (default 3) spikes, mean their xyz.
   - Per session, return a `(K_j, 3)` cluster-centroid cloud and
     the surviving cluster ids.
2. **Anchor cloud** A = clouds[anchor_bin][0] (default anchor=0).
3. For each bin j, run 3D rigid ICP (Kabsch + KD-tree NN):
   - Inner loop iterates `max_iters=20` (or until `‖Δt‖ < tol_um=0.05`).
   - Each iteration: NN match B → A via cKDTree, drop pairs with
     `d ≥ max_pair_dist=50 µm`, fit `R, t` via Kabsch SVD on the
     remaining pairs, apply, repeat.
4. Record `(n_pair_final, n_iter, residual_rmse_um)` per bin.

#### Kabsch (closed-form rigid-fit)

For matched point sets A, B both in ℝ^{N×3} centered at their
centroids:

```
H = (B − c_B)ᵀ (A − c_A)
U, S, Vᵀ = SVD(H)
d = sign(det(Vᵀ Uᵀ))                  # det must be +1 for proper rotation
R = Vᵀ · diag(1, 1, d) · Uᵀ
t = c_A − R · c_B
```

#### Outputs

```
results/transforms_icp/<stem>/
  recon_npair_anchor<A>[_bins<lo>-<hi>].csv
        rows = (bin_j, n_clusters, n_pair, n_iter, icp_residual_rmse_um)
  recon_npair_anchor<A>[_bins<lo>-<hi>]_hist.png
        left:  histogram of n_pair with thresholds at 4 (affine), 5 (projective), 10 (comfort)
        right: n_pair vs bin index (time)
```

Console summary prints `min/max/mean/median` and percentile of
`n_pair`, plus the fraction of bins below each threshold. This is
how the `affine` vs `projective` family choice in
`transforms_icp.py` was justified for each recording.

---

### `comparison/anchor_tracks_before_after.py` — DREDge sanity check

Two-panel raster (DREDge `before` vs `after`, plus a zoomed variant)
using exactly the `select_anchors_and_tracks`-style anchor selection,
but only comparing raw to DREDge-corrected y.

Used as a standalone diagnostic when `motion.npz` files have just
been regenerated and you want a quick "does it work at all?" plot
without going through `benchmark_icp.py`'s full method set.

Output: `results/benchmark/<stem>/anchor_tracks_before_after{,_zoomed}.png`.

---

### `comparison/dredge_dataset1_p1.py` — DREDge baseline runner

Wrapper around SpikeInterface's `estimate_motion(method="dredge_ap")`.
Notes:

- The script is named `_dataset1_p1.py` for historical reasons — it
  honors `cfg.H5_PATH` and `RAW_DIR / PROBE`, so it works for any
  recording.
- DREDge needs raw `.bin` access. To work around SI's "stream-name
  collision" when both `p1_g0_t0.imec0.ap.bin` and `p2_g0_t0.imec0.ap.bin`
  live in the same dataset folder, the script symlinks just the
  active probe's `.bin` and `.meta` into a scratch tmpdir
  (`tempfile.mkdtemp(prefix="sglx_p1_")`) and points
  `read_spikeglx(folder_path=tmp)` there. Tmpdir is `rmtree`'d in a
  `finally` block.
- Builds the SI peaks dtype and `peak_locations` dtype from the H5
  fields (`sample_index, peak_channel, amplitude, xyz_global_tpca,
  alpha_tpca`) so DREDge sees exactly the same spike list the rest
  of the pipeline uses.
- `direction="y"` everywhere; the probe is vertical.
- Two passes (configurable via `--mode`):
  - `rigid=True`: single drift trace `(T,)` → saves
    `displacement: (T, 1)` for shape consistency.
  - `rigid=False`: per-window non-rigid trace `(T, n_windows)` with
    `win_step_um=400, win_scale_um=450`.
- Writes `motion.npz` (`displacement, temporal_bins_s, spatial_bins_um`)
  + a CSV per pass + drift PNGs + a `compare_estimators.png` overlay
  vs the ICP-anchor `ty_um` trace.

The npz schema is what `interp_dredge` (in `benchmark.py`) consumes —
this script is the DREDge artifact producer; everything in
`comparison/` else is a consumer.

Output dir: `comparison/dredge_outputs/<stem>/{rigid,nonrigid}/`.

---

## 3. SLURM wrappers (`slurm/` and `comparison/slurm/`)

Every sbatch follows the same pattern:

```bash
#!/bin/bash
#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=a100_tandon (GPU jobs)  or  cpu_short (CPU jobs)
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/<job>_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/<job>_%j.err
#SBATCH --time=...   --cpus-per-task=...   --mem=...   --gres=gpu:1 (if GPU)
#SBATCH --mail-user=ap7151@nyu.edu

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

# Read env vars with defaults (H5_PATH, RUN_NAME, ANCHOR, UNFREEZE, ...)

singularity exec [--nv] \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        H5_PATH='${H5_PATH}' \
        cd ${CODE} && \
        python3 <script>.py [args]"
```

Notes that apply across the wrappers:

- `--nv` is **required** for any GPU job. Without it, PyTorch's
  `cuda.is_available()` returns `False` inside the container and
  Slurm will eventually kill the job for low GPU util.
- `--overlay … :ro` is read-only; the conda env never mutates.
- `H5_PATH` is the only path-affecting env var — every script reads
  `cfg.H5_PATH` from the env.
- `set -euo pipefail` so a Python failure aborts the job (otherwise
  the `singularity exec` exit code is suppressed by the `&& ...`
  chaining).
- `mkdir -p .../slurm_logs` happens before the singularity call so
  the SLURM stdout/stderr files have somewhere to land.

Per-script env vars (defaults in parens):

| Wrapper | Env vars |
|---|---|
| `slurm/prep.sbatch` | `H5_PATH` |
| `slurm/train.sbatch` | `H5_PATH`, `INPUT_FIELD` (`waveforms_tpca`), `RUN_NAME`, `EPOCHS` (50), `BATCH` (2048) |
| `slurm/train_e2e.sbatch` | `H5_PATH`, `TXD_STEM` (`dataset1_p1`), `ANCHOR` (0), `UNFREEZE` (head), `FAMILY` (affine), `PRETRAINED` (raw2tpca), `EPOCHS` (20), `BATCH` (2048), `LR` (3e-4), `INPUT_FIELD` (waveforms), `WEIGHT_DECAY` (1e-4), `EARLY_STOP_PATIENCE` (6), `SCHED_PATIENCE` (2), `RUN_NAME` (`e2e_a${ANCHOR}_${UNFREEZE}`) |
| `slurm/plot_pred_vs_true.sbatch` | model-side plotting wrappers; pass `RUNS=…`, `SPLIT=…` |
| `slurm/plot_xy_density.sbatch` | same |
| `comparison/slurm/dredge.sbatch` | `H5_PATH`, `RAW_DIR`, `PROBE` |
| `comparison/slurm/benchmark_icp.sbatch` | `H5_PATH`, `E2E_RUNS`, `EXTRA_ARGS` (e.g. `--icp-anchor0-subdir <stem>`); `--mem=64G` (bumped from 24G — see README "Bug C") |
| `comparison/slurm/plot_anchor_tracks_e2e.sbatch` | `H5_PATH`, `ANCHOR`, `HEAD_RUN`, `HEAD_LAST_RUN`, `ICP_SUBDIR` (forwarded to `--icp-subdir`; default `anchor<ANCHOR>_seeded` → fixed in README "Bug A") |
| `comparison/slurm/plot_best_comparison.sbatch` | `H5_PATH`, `E2E_RUNS` |
| `comparison/slurm/plot_localization_density.sbatch` | `H5_PATH`, `E2E_RUNS`, `EXTRA_ARGS` |
| `comparison/slurm/anchor_before_after.sbatch` | `H5_PATH` |
| `comparison/slurm/motion_metrics.sbatch` | `H5_PATH`, `SOURCE`, `REF_WINDOWS` |
| `comparison/slurm/recon_npair.sbatch` | `H5_PATH`, `ANCHOR_BIN` |

The submission orchestration (parallel waves, dependency chains) is
documented in detail in `README.md` "Submission strategy".

---

## 4. End-to-end data-flow summary

Per recording (`<stem>` = `dataset?_p?`):

```
+------------------------------------------------------------+
|  H5: 01_localization/h5/<stem>.h5                          |
|     sample_index, fs, centroid, waveforms[10,300],         |
|     waveforms_tpca, xyz_local_tpca, xyz_global_tpca,       |
|     alpha_tpca, ks_cluster_id, peak_channel, amplitude     |
+------------------------------------------------------------+
   |                          |                          |
   v                          v                          v
[build_splits]         [compute_centroid_stats]    [h5_index] (lazy)
splits/<stem>/         centroid_stats__<stem>.json session_id (RAM)
{train,val,test}.npy
   |
   v
+------------------------------------------------------------+
|  train.py  (raw2tpca:  input=waveforms, target=xyz_local_tpca)
|     loss = SmoothL1(β=5)(model(x, c_xy), xyz_local_tpca)
|     → runs/raw2tpca_<stem>/best_model.pt                   |
+------------------------------------------------------------+
   |
   |   (warm init)
   v
+------------------------------------------------------------+
|  04_matching/transforms_icp.py    (per anchor:  0,  578)    |
|     → 04_matching/results/transforms_icp/<stem>{,_anchor578}/
|       pairwise_transform_matrices.json
|       {anchor, pairs: {bin_j: {translation, rigid, similarity, affine, projective}}}
+------------------------------------------------------------+
   |
   v
+------------------------------------------------------------+
|  train_e2e.py  (× anchor∈{0,578} × unfreeze∈{head, head+last})
|    target_local_anchor =                                    |
|        ((H_j @ [xyz_local + cpad, 1])[:3] / w)  −  cpad     |
|    loss = SmoothL1(β=5)(model(x, c_xy), target_local_anchor)|
|    coverage filter: drop sid < anchor_bin (e.g. anchor=578) |
|    → runs/e2e_a{0,578}_{head,head+last}_<stem>/best_model.pt|
+------------------------------------------------------------+
   |
   v
+------------------------------------------------------------+
|  comparison/dredge_<>.py (optional)                         |
|     SI estimate_motion(dredge_ap, rigid + nonrigid)         |
|     → comparison/dredge_outputs/<stem>/{rigid,nonrigid}/    |
+------------------------------------------------------------+
   |
   v
+------------------------------------------------------------+
|  comparison/                                                 |
|     plot_anchor_tracks_e2e   (per anchor)                    |
|     plot_best_comparison                                     |
|     plot_localization_density                                |
|     benchmark_icp           (NCC / Pearson / band-σ)         |
|     motion_metrics          (image-reg metrics, DREDge)      |
|     recon_npair             (ICP NN-pair distribution)       |
|  → comparison/results/<plot-type>/<stem>/                    |
+------------------------------------------------------------+
```

---

## 5. Mathematical reference card

Symbol cheat-sheet:

| Symbol | Meaning | Source |
|---|---|---|
| `x ∈ ℝ^{B×10×90}` | preprocessed waveform crop | `train.preprocess_waveform` |
| `c ∈ ℝ^{B×3}` | raw centroid `(cx, cy, cz)` (`cz=0` always) | `centroid` H5 dataset |
| `c_xy ∈ ℝ^{B×2}` | z-scored centroid xy | `train.normalize_centroid_xy` |
| `y_pred ∈ ℝ^{B×3}` | model output, local-frame xyz | `model(x, c_xy)` |
| `y_true ∈ ℝ^{B×3}` | `xyz_local_tpca` from H5 | `xyz_local_tpca` |
| `c_pad ∈ ℝ^{B×3}` | `(cx, cy, 0)` | runtime `cat([cs[:,:2], 0])` |
| `H_j ∈ ℝ^{4×4}` | per-bin homogeneous transform | ICP JSON |
| `σ` | per-band y-std | `benchmark.per_band_y_std` |
| `R ∈ ℝ^{Y×T}` (or T×Y) | activity raster | `benchmark.make_raster` (Y×T) / `motion_metrics.build_raster` (T×Y) |
| `ρ_Pearson(a, b)` | `((a−ā)·(b−b̄)) / (‖a−ā‖·‖b−b̄‖)` | inlined |

Key formulas:

**Waveform preprocessing**

```
x = clamp(x_raw / 100, ±10)
```

**Centroid normalization**

```
c_xy = (centroid[:, :2] − [μ_x, μ_y]) / [σ_x + 1e-9, σ_y + 1e-9]
```

**Loss (Smooth L1, β=5 µm)**

```
ℓ_β(d) = 0.5·d²/β        if |d| < β
       = |d| − 0.5·β     otherwise
L = mean over batch over axes  ℓ_β(y_pred − y_true)
```

**Pretrain target**

```
y_true = xyz_local_tpca         (the H5 column)
```

**E2E target**

```
p_g           = y_true + c_pad                 # global probe-frame position
p_h           = (p_g, 1)                       # 4-vector
q             = H_j · p_h                      # apply per-bin transform
q_3D          = q[:3] / max(q[3], 1e-12)       # dehomogenize (projective-safe)
target_e2e    = q_3D − c_pad                   # local in anchor frame
```

**Inference: corrected global position**

```
y_pred_global = y_pred + c_pad   = y_pred + (cx, cy, 0)
```

**Per-bin ICP application** (apply_per_bin)

```
For each session bin j (j ≠ anchor, j ∈ Hs):
    P_j = xyz[sid == j]                   # (n_j, 3)
    P_j_h = [P_j, 1]                       # (n_j, 4)
    Q_j = P_j_h · H_jᵀ                     # (n_j, 4)
    out[sid == j] = Q_j[:, :3] / Q_j[:, 3:4]
```

**Stability metrics on R:**

```
adjacent NCC:
   R_z = R − col_mean(R);   R_n = R_z / ‖R_z‖₂
   NCC = mean over t of ⟨R_n[:, t], R_n[:, t+1]⟩

all-pairs Pearson mean (R has shape Y×T):
   C   = R_nᵀ · R_n          # (T, T)
   m   = mean over (i<j) of C

per-frame Pearson r to ref vector r:
   c[t] = ρ_Pearson(R[:, t], r)
   pearson_to_ref_mean = mean over t≠ref of c[t]

per-band y-std:
   for each depth quartile band b (top-30% α only):
       σ_b = std over t of median y in band b at time t
```

**RMSE / MAE used in trainer logs:**

```
RMSE_axis = sqrt( mean over n of (pred_axis − true_axis)² )
RMSE_3D   = sqrt( mean over n of ‖pred − true‖²₃ )
MAE_axis  = mean over n of |pred_axis − true_axis|
```

---

## 6. Design choices not visible from the code surface

A short list of things that look arbitrary but aren't:

- **CROP_LEN = 90, not 60 or 120.** Matches the AL032-trained transformer
  exactly; deviating breaks the linear `token_proj: 90 → 128` weights
  that the pretrained checkpoint relies on. Don't change without
  retraining from scratch.
- **`d_model = 128, num_heads = 8, num_layers = 4`** is just enough
  capacity to pretrain in ≈30 min on an A100, while staying above
  Greene's 50 % GPU-util kill threshold (more layers → bigger batches
  fit on a single GPU → higher util). These were tuned by the
  upstream AL032 work, kept here.
- **β = 5 µm in Smooth L1** corresponds roughly to the TPCA noise
  floor for `xyz_local_tpca`: errors below 5 µm get quadratic
  pressure (we want to fit the signal), errors above get linear
  pressure (we don't want to overfit to mis-localized targets).
- **AdamW + ReduceLROnPlateau, not cosine schedules.** Plateau is a
  good fit for fine-tuning regimes where epoch count is not known
  in advance (early stop kicks in long before 50 epochs in practice).
- **Identity for missing ICP bins.** If a session bin has no fit
  (e.g. too few NN pairs), `H_j = I_4` means the loss target
  collapses to `xyz_local_tpca` — i.e. for those rare bins the e2e
  loss reduces to the pretrain loss. This is gentle: missing bins
  can't drag the model toward wrong corrections.
- **anchor 578 used identity for bins < 578.** Combined with the
  coverage filter (`session_id < anchor_bin` rows are dropped at
  load time), the model never trains on bins it has no supervision
  for. This is *not* the same as "training only the corrected
  half"; it's "training on only the rows ICP can actually supervise."
- **All comparison plots are raster + density**, not unit-by-unit
  matching. Drift correction is evaluated visually by depth-band
  flattening + reference-frame stability — no clustering required.
  Unit matching is what `04_matching/` does.
- **All-pairs Pearson + mean-frame Pearson live next to each other.**
  All-pairs is anchor-free and slightly favors methods that smooth
  spurious activity. Mean-frame is exposed for the same reason. Both
  are reported; pick the one that matches the question being asked.
