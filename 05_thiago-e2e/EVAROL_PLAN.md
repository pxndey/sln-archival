# Spike Localization via Self-Supervised Iterative Refinement with DREDGE

## Executive Summary

This document describes a novel spike localization pipeline for Neuropixels recordings. The goal is to refine spike locations by co-training a neural network with motion estimation, optimizing for **internal geometric consistency** (measured by pairwise histogram correlation) rather than fitting to potentially biased anchor points. The approach alternates between motion estimation (DREDGE) and network training (SLN), using differentiable spatial histograms and entropy regularization.

---

## 1. Problem Statement

### 1.1 The Challenge

Neuropixels probes record ~2.5M spike waveforms from a linear electrode array. Each spike must be localized in 3D (x, y, z) to enable downstream analysis like clustering, decoding, and connectivity analysis.

**Key difficulties:**
1. **Neural drift:** Brain tissue moves during recording (up to ~30 µm), requiring motion correction
2. **Localization bias:** Simple triangulation methods (monopolar) have systematic biases (~19 µm RMSE)
3. **Lack of ground truth:** In-vivo recordings have no voxel-level spike labels
4. **Tether problem:** Previous attempts to refine monopolar via anchor-tethering failed (degraded from 18.1 → 22.3 µm)

### 1.2 Our Solution

Instead of refining relative to biased anchors, **learn spike localizations that are internally consistent under motion correction**:
- If spikes in bin t are well-localized, their histogram should correlate with nearby bins (t±10 s)
- If motion is estimated correctly, drift-corrected histograms should be more correlated than raw
- The network learns to produce localizations such that this correlation is maximized

**Key insight:** The network and motion estimator reinforce each other. Better localizations → better motion estimates → better guidance for network training.

---

## 2. Dataset

### 2.1 Recording Characteristics

| Property | Value |
|----------|-------|
| **Duration** | ~1957 seconds (32.6 minutes) |
| **Sampling frequency** | 30,000 Hz |
| **Probe type** | Neuropixels 1.0 |
| **Number of channels** | 384 |
| **Probe dimensions** | x: ±40 µm (lateral, left-right), y: 0–3840 µm (depth), z: ±60 µm (diagonal) |
| **Total spikes** | 2,480,000 (~1270 spikes/sec) |
| **Recording condition** | Behaving mouse; imposed motion period: 578–850+ s (~272 µm y-displacement) |

### 2.2 Data Files

**Raw recording:**
```
data/dataset1/
  ├── raw.bin              # Raw recorded voltage (384 channels × 59.1M samples)
  ├── raw.meta             # Recording metadata
  ├── channel_positions.npy # (384, 2) - x, y coordinates of each channel
  └── manip.positions.npy  # Ground-truth imposed motion (diagnostic only)
```

**Preprocessed spike data (2.48M spikes):**
```
results/spike_times.npy         # (2.48M,) - sample indices (0..59.1M)
results/spike_channels.npy      # (2.48M,) - peak channel per spike (0..383)
results/spike_amplitudes.npy    # (2.48M,) - spike amplitude in µV
results/tpca_monopolar_full/
  ├── spike_locs_x.npy          # (2.48M,) - monopolar x-localization (µm)
  ├── spike_locs_y.npy          # (2.48M,) - monopolar y-localization (µm)
  └── spike_locs_z.npy          # (2.48M,) - monopolar z-localization (µm)
```

**Preprocessed waveform dataset (500K spike subset, used for training):**
```
results/relative_xyz_dataset_500k/
  ├── waveforms.npy           # (500K, 10, 90) - denoised via tPCA
  ├── anchors.npy             # (500K, 2) - channel neighborhood centroids (x, y)
  ├── frame_ids.npy           # (500K,) - time bin index (0..1957)
  ├── spike_indices.npy       # (500K,) - index into full 2.48M spike set
  ├── split.json              # Train/val/test bin ranges
  └── manifest.pkl            # Metadata (waveform_scale, split_frame_ranges, fs)
```

**Pre-trained neural network baseline:**
```
results/relative_xyz_model/best_model.pt
  └── RelativeXYZNet weights (19.1 µm RMSE on test set)
```

### 2.3 Time Binning

- **Bin duration:** 1 second
- **Total bins:** 1957
- **Spikes per bin:** 1–3000 (mode ~1270)
- **Bins with <50 spikes:** ~30 (masked from loss)

---

## 3. Neural Network Model

### 3.1 Architecture: RelativeXYZNet

**Input:** Denoised waveform W_s ∈ ℝ^{10×90}
- 10 nearest channels to spike peak channel
- 90 temporal samples (~3 ms window)
- Denoised via temporal PCA (tPCA)

**Processing:**
1. Conv1D layers with batch norm + ReLU
2. Fully connected layers
3. Output: 3D relative localization CL_s ∈ ℝ³

**Output:** CL_s = (Δx, Δy, Δz) relative to channel neighborhood centroid

**Global localization:**
```
GL_s = CL_s + (CNC_s, 0)

where CNC_s = mean(x, y) of 10 nearest channels
      GL_s = (x_global, y_global, z_global)
```

### 3.2 Initialization

The network is **pre-trained on a 500K subset** to predict spike location relative to monopolar triangulation:
- **Target during pretraining:** CL_s = ML_s − CNC_s (centered monopolar)
- **Loss:** L2(CL_pred, CL_target)
- **Result:** 19.1 µm RMSE baseline

**For iterative refinement:** Start from this 19.1 µm checkpoint and fine-tune with the new objective.

---

## 4. Objective Function

### 4.1 Soft 2D Spatial Histogram

Per time bin t, construct a normalized histogram of spike locations:

**Voxel grid:**
- x-axis: [−40, 80] µm @ 4 µm pitch → 31 voxels
- y-axis: [0, 3840] µm @ 4 µm pitch → 961 voxels
- Total: 31 × 961 = 29,791 voxels

**Soft histogram (differentiable):**
```
H_t(v_k) = Σ_{s∈bin t} K_σ(v_k − GL_s^{xy})

where K_σ(Δ) = exp(−Δ_x² / (2σ_x²)) × exp(−Δ_y² / (2σ_y²))
      σ_x = σ_y = 4 µm (matches voxel pitch, 1-voxel FWHM)
      K is truncated at 3σ (±12 µm ≈ 3 voxels)
```

**Implementation:** Separable Gaussian kernel → scatter-add via `torch.index_add_()` for GPU efficiency

### 4.2 Motion Correction

DREDGE estimates per-bin motion: T_t = (Δx_t, Δy_t(y))
- **Δx_t:** Rigid x-shift (estimated separately via 1D histogram cross-correlation)
- **Δy_t(y):** Nonrigid y-shift (depth-dependent, estimated by DREDGE)

**Drift-corrected localization:**
```
GL̃_s = GL_s − T_{t(s)}

Drift-corrected histogram:
H̃_t = histogram(GL̃_s for spikes in bin t)
```

### 4.3 Loss Components

#### (A) Pairwise Normalized Cross-Correlation (Primary)

Maximize correlation between drift-corrected histograms of nearby time bins:

```
ρ_{ij} = <H̃_i − μ_i, H̃_j − μ_j> / (||H̃_i − μ_i|| ||H̃_j − μ_j||)

where μ_i = mean of H̃_i across voxels
      |i − j| ≤ W = 30 (windowed pairs, ~60K pairs vs T² = 3.8M full)
      both bins must have ≥ 50 spikes
```

**Motivation:** If localizations are accurate and motion is estimated correctly, nearby time bins should have similar spike distributions. Cross-bin correlation increases as localizations improve.

**Loss term:** L_corr = −mean(ρ_{ij})  [negative because we want to maximize]

#### (B) Spatial Entropy (Regularizer)

Prevent histogram collapse (all spikes assigned to one voxel):

```
E_t = −Σ_k p_t(k) log(p_t(k) + ε)

where p_t = H̃_t / Σ H̃_t (normalized histogram)
      ε = 1e-8 (numerical stability)
```

**Motivation:** Localization collapse makes ρ artificially high but meaningless. Entropy regularization ensures spikes remain distributed across the probe.

**Loss term:** L_ent = −mean(E_t)  [negative because we want to maximize]

#### (C) Tether Loss (Stabilization)

Prevent drifting too far from pre-trained baseline:

```
L_teth = MSE(GL_s, GL_s^{(0)})

where GL_s^{(0)} = pre-trained SLN output (baseline)
```

**Motivation:** Pre-training is ~19 µm RMSE. The tether prevents the network from drifting into a different local optimum. Balances exploration vs. stability.

**Loss term:** L_teth (positive, added directly)

### 4.4 Total Loss

```
L = −λ_corr · ρ̄ − λ_ent · Ē + λ_teth · L_teth

Default weights:
  λ_corr = 1.0   (primary objective)
  λ_ent = 0.1    (entropy regularization)
  λ_teth = 0.01  (light tether)
```

**Interpretation:**
- Negative signs on first two terms: we're **maximizing** correlation and entropy
- Positive sign on tether: we're **minimizing** deviation from baseline
- Weights chosen empirically based on joint similarity registration precedent

---

## 5. Optimization Strategy

### 5.1 Iterative Alternation

The method alternates between two steps, repeated K=8 times (outer loop):

#### **Step 1: DREDGE Motion Estimation** (no network training)
1. Use current spike localizations GL^{(k−1)} to build a depth-time raster
2. Call DREDGE motion estimator: `estimate_motion(raster, ...)`
3. Output: motion field T^{(k)} = (Δx_t, Δy_t(y))
4. **Cost:** ~3–5 minutes per outer iter (neural drift estimation)

#### **Step 2: SLN Network Training** (fixed motion)
1. Motion T^{(k)} is frozen; network is trained
2. For each of E=5 epochs:
   - Sample mini-batches of B=32 time bins
   - Collect all spikes in those bins
   - Forward pass: predict GL_s = f_θ(W_s) + CNC_s
   - Apply motion: GL̃_s = GL_s − T^{(k)}
   - Compute soft histograms: H̃_t
   - Compute loss: L = −λ_corr·ρ̄ − λ_ent·Ē + λ_teth·L_teth
   - Backprop into θ
   - Update via SGD (lr=1e-4, weight_decay=1e-5)
3. **Cost:** ~40–50 minutes per outer iter (5 epochs × 500K spikes)

#### **Overall wall time per outer iter:** ~50 min
#### **Total for K=8 iters:** ~6–7 hours

### 5.2 Validation During Training

Every epoch, evaluate on held-out validation bins:
- Compute ρ̄_val, Ē_val on 10% of bins (disjoint from training)
- Track per-epoch metrics in `history.csv`
- Keep best checkpoint (by ρ̄_val)
- **Guardrail:** If Ē_val collapses or ρ̄_val drops for 2+ consecutive epochs → stop and rollback

### 5.3 Hyperparameter Justification

| Param | Value | Rationale |
|-------|-------|-----------|
| **K_outer** | 8 | Diminishing returns after 5–6 iters; 8 is safe |
| **E (SLN epochs)** | 5 | Balanced overfitting vs. convergence |
| **B (batch bins)** | 32 | ~1000 spikes/batch; GPU memory ~8GB |
| **W (window)** | 30 | Captures local drift (~30 s = 1% of 1957 bins) |
| **λ_corr, λ_ent, λ_teth** | 1.0, 0.1, 0.01 | Tuned empirically; may adjust per debug ladder |
| **σ (kernel)** | 4 µm | Matches voxel pitch; no aliasing |
| **LR** | 1e-4 | Pre-trained network; smaller than from-scratch (1e-3) |

---

## 6. Implementation Details

### 6.1 Soft Histogram Computation (PyTorch, Differentiable)

**Algorithm (separable 2D Gaussian):**

```python
def soft_histogram_2d(points, bin_ids, n_bins, x_centers, y_centers, sigma_x, sigma_y):
    # points: (N, 2) - [x, y] spike locations
    # bin_ids: (N,) - time bin index per spike (0..n_bins-1)
    
    # Compute Gaussian weights per axis
    idx_x, w_x = gaussian_weights_1d(points[:, 0], x_centers, sigma_x, trunc=3)
    idx_y, w_y = gaussian_weights_1d(points[:, 1], y_centers, sigma_y, trunc=3)
    # idx_x: (N, 2*3+1=7), w_x: (N, 7)
    
    # Combine: (N, 7, 7) weights for 2D kernel
    w = w_x[:, :, None] * w_y[:, None, :]
    
    # Linear indices into flattened histogram
    flat_idx = idx_x[:, :, None] * len(y_centers) + idx_y[:, None, :]
    full_idx = bin_ids[:, None, None] * (len(x_centers) * len(y_centers)) + flat_idx
    
    # Scatter-add: accumulate Gaussian weights
    H_flat = torch.zeros(n_bins * len(x_centers) * len(y_centers), device=points.device)
    H_flat.index_add_(0, full_idx.reshape(-1), w.reshape(-1))
    
    # Reshape to (n_bins, len(x_centers), len(y_centers))
    return H_flat.reshape(n_bins, len(x_centers), len(y_centers))
```

**Key properties:**
- Fully differentiable (gradients flow back to spike locations)
- GPU-efficient (scatter-add is O(N · 49) where 49 = kernel voxels)
- Out-of-grid contributions masked (weight = 0)

### 6.2 Motion Estimation (DREDGE)

**DREDGE** (Distributed Registration, Estimation, and Gradient Descent Equalization) is from spikeinterface:

```python
from spikeinterface.sortingcomponents.motion.motion_estimation import estimate_motion

motion = estimate_motion(
    recording=recording_obj,
    peaks=peaks_struct,                # shape (N,) with [sample_index, channel_index, amplitude, segment_index]
    peak_locations=locs_struct,        # shape (N,) with [x, y, z]
    direction="y",                     # estimate motion in depth (y) dimension
    method="dredge_ap",                # use DREDGE for AP band
    rigid=False,                       # allow nonrigid (depth-dependent) motion
    win_step_um=400.0,                 # spatial window step (µm)
    win_scale_um=450.0,                # spatial window size (µm)
    bin_s=1.0,                         # temporal bin size (seconds)
)

# Returns Motion object:
# - motion.displacement: list of (n_t, n_y) arrays (per segment)
# - motion.temporal_bins_s: list of 1D arrays (time bin edges)
# - motion.spatial_bins_um: 1D array of spatial bin centers (shared)
```

**Separate x-drift estimation** (DREDGE doesn't estimate x):
```python
# Build per-bin histogram of x-locations
H_x = np.zeros((n_bins, n_x_bins))
for b in range(n_bins):
    mask = (bin_id == b)
    H_x[b], _ = np.histogram(locs["x"][mask], bins=x_edges)

# 1D normalized cross-correlation
ref = H_x.sum(axis=0)
for b in range(n_bins):
    shift_b = argmax_shift(H_x[b], ref, max_shift=30µm)  # in voxels
    Δx[b] = shift_b * x_bin_um
```

### 6.3 Network Forward Pass & Loss Computation

**Per mini-batch (B=32 time bins, ~500–1500 spikes):**

```python
# 1. Get spike waveforms and anchor positions
W = batch["waveforms"]  # (N, 10, 90)
A = batch["anchors"]    # (N, 2)

# 2. Normalize waveforms
W_norm = W / waveform_scale

# 3. Predict centered localization
CL = model(W_norm, A)  # (N, 3)

# 4. Convert to global localization
GL = CL + torch.cat([A, torch.zeros(N, 1, device=A.device)], dim=1)

# 5. Apply motion correction (torch, detached)
T_t = motion["Δy_func"](t_s, GL[:, 1].detach().cpu().numpy())  # numpy
T_t = torch.as_tensor(T_t, device=GL.device, dtype=GL.dtype)
GL_corrected = GL.clone()
GL_corrected[:, 1] -= T_t
GL_corrected[:, 0] -= motion["Δx_per_bin"][bin_ids]  # (detached)

# 6. Compute soft histograms
H = soft_hist_2d(GL_corrected[:, :2], bin_ids_local, n_bins=B, ...)  # (B, 31, 961)

# 7. Compute loss components
rho = pairwise_ncc(H, valid_bins, window=30)         # scalar
entropy = spatial_entropy(H).mean()                  # scalar
tether = ((GL - GL_baseline) ** 2).mean()            # scalar

# 8. Combine loss
L = -lambda_corr * rho - lambda_ent * entropy + lambda_teth * tether

# 9. Backprop (only into θ, not motion)
L.backward()
optimizer.step()
```

### 6.4 Evaluation Metrics

**Per epoch, compute on validation bins (10% held-out):**

1. **Pairwise NCC:** ρ̄_val = pairwise_ncc(H̃_val, window=30)
   - Range: [−1, 1]; higher is better
   - Target: >0.5 for good registration
   
2. **Spatial Entropy:** Ē_val = mean(spatial_entropy(H̃_val))
   - Range: [0, log(V)] where V = 29,791 voxels
   - Target: >5 (not collapsed)
   - Baseline (pre-train): ~7.7 nats
   
3. **Tether Loss:** L_teth_val = MSE(GL_val, GL_baseline)
   - Range: [0, ∞) µm²
   - Target: ~8–12 µm² (not drifting)

4. **Per-epoch history:** Log all metrics to `history.csv`

---

## 7. DREDGE: Motion Estimation Details

### 7.1 Why DREDGE?

- **Blind to localizer bias:** Estimates motion from spike co-occurrence patterns, not from assumed correct localizations
- **Nonrigid:** Allows depth-dependent motion (realistic for neural tissue)
- **Fast:** ~3–5 minutes for 1957 bins × 2.48M spikes
- **Proven:** Standard in Steinmetz et al., used in preprocessing pipelines

### 7.2 DREDGE Algorithm (Conceptual)

```
Input: depth-time raster R(y, t) of spike densities
       (R is built from spike locations at each time)

For each depth bin y:
    For each pair of time bins (t_i, t_j) with |i - j| ≤ W:
        Compute displacement that maximizes cross-correlation
        R(y, t_i) ≈ R(y, t_j + Δy)
    
Solve regularized optimization to find smooth motion field
Output: T_y(t, y) - nonrigid motion in y, T_x(t) - rigid motion in x
```

### 7.3 Key Parameters

| Param | Value | Rationale |
|-------|-------|-----------|
| **method** | dredge_ap | Uses action potential band (0.3–6 kHz) |
| **win_step_um** | 400 | Spatial window step; probe is 3840 µm deep |
| **win_scale_um** | 450 | Spatial window size (overlapping windows) |
| **rigid** | False (y), True (x) | Imposed motion is rigid; y often nonrigid |
| **bin_s** | 1.0 | Temporal bin (1 second = 30K samples) |

---

## 8. Baseline Initialization & Tethering

### 8.1 Pre-trained SLN Baseline

The network is pre-trained on 500K spikes to minimize:
```
L_pretrain = MSE(GL_pred, ML_monopolar)
```

**Result:** 19.1 µm RMSE on test set

**Why tether to this?**
- It's a reasonable initialization (no random weights)
- Prevents drift into pathological local minima
- Can be tuned: λ_teth ∈ [0.001, 0.1] depending on desired exploration vs. stability

### 8.2 Tether Regularization

During iterative training:
```
GL_baseline = GL_from_pretrained (cached)
L_teth = λ_teth * MSE(GL_current, GL_baseline)
```

**Effect of λ_teth:**
- Too small (0.001): Network drifts; entropy/ρ̄ may collapse
- Too large (0.1): Network can't improve; ρ̄ stays near baseline
- Sweet spot: 0.01 (empirical) allows ~5% drift while maintaining stability

---

## 9. Acceptance Criteria & Success Metrics

### 9.1 Hard Criteria (Both Must Pass)

#### **Criterion 1: Pairwise Correlation Gain**
```
ρ_raw < ρ_mp_dredge < ρ_sln_iter

Example success:
  ρ_raw = 0.35
  ρ_mp_dredge = 0.50 (+43%)
  ρ_sln_iter = 0.65 (+86%)
```

**Interpretation:** Each refinement step (DREDGE, then SLN) improves cross-bin histogram alignment.

#### **Criterion 2: Spatial Entropy Maintenance**
```
Ē_sln_iter ≥ Ē_raw

Example success:
  Ē_raw = 7.7 nats
  Ē_sln_iter = 7.8 nats (maintained, not collapsed)
```

**Interpretation:** Localizations remain distributed; optimization didn't collapse to pathological solution.

### 9.2 Soft Criteria (Diagnostic, Not Gating)

1. **Imposed-motion recovery** (if available)
   - Goal: ‖T̂_y − T_ground_truth‖ < 3 µm (for method 3)
   - Useful for debugging but not part of acceptance
   
2. **Per-bin histogram band sharpness**
   - Compute FWHM of unit-spike clusters along y
   - Expect: method 3 < method 2 < method 1
   
3. **Learning curves in history.csv**
   - ρ̄ should increase monotonically
   - Ē should remain stable (not diverge to ∞ or 0)
   - Tether loss should not explode (>50 µm²)

---

## 10. Visualizations

### 10.1 Four Plots Per Method (3 Methods × 4 = 12 Total)

#### **(A) Depth × Time Raster**
- **Type:** Scatter plot
- **Axes:** Time (s) × Depth (µm), colored by log(amplitude)
- **Purpose:** Visual inspection of localization quality
- **Ground truth overlay:** Imposed motion (cyan line, if available)
- **File:** `{method}/raster.png`

#### **(B) (x,y) and (x,z) Movies** [Deferred; 3-plot version ready]
- **Type:** Animated 1-frame-per-second point clouds
- **Purpose:** Visual tracking of spike clusters
- **Future enhancement:** Can add after baseline verification

#### **(C) Pairwise Correlation Matrix Heatmap**
- **Type:** T×T 2D heatmap, values ∈ [−1, 1]
- **Axes:** Time bins, values = ρ_{ij} for all pairs (full matrix, no windowing)
- **Interpretation:** Diagonal band brightness indicates registration quality
  - Bright diagonal = well-registered nearby bins
  - Washed out = poor registration
- **File:** `{method}/pairwise_corr.png`, `{method}/pairwise_corr.npy`

#### **(D) Per-Bin Entropy Time Series**
- **Type:** Line plot with scatter overlay
- **Axes:** Time bins × Entropy (nats)
- **Plot:** E_t over all bins, with valid bins (≥50 spikes) highlighted
- **Purpose:** Check for collapse; expect ~7.5–8.0 nats (stable)
- **File:** `{method}/entropy_timeseries.png`

### 10.2 Comparison Visualization

Generate all 12 plots via:
```bash
python compare_localization_methods.py \
  --methods raw,mp_dredge,sln_iter \
  --sln-checkpoint results/sln_dredge_iter/sln_best.pt \
  --out-dir figures/comparison/
```

**Output directory structure:**
```
figures/comparison/
├── raw/
│   ├── raster.png
│   ├── pairwise_corr.png
│   ├── pairwise_corr.npy
│   └── entropy_timeseries.png
├── mp_dredge/
│   └── (same 4 files)
└── sln_iter/
    └── (same 4 files)
```

---

## 11. Debug Ladder (If Acceptance Fails)

### 11.1 If ρ_mp_dredge ≤ ρ_raw (DREDGE alone doesn't help)

**Possible causes:**
- Raster too sparse; DREDGE underconstrained
- Sign convention error in motion application
- Nonrigid mode overfitting noise

**Fallback sequence:**
1. Coarsen depth bins: 4 µm → 8 µm
2. Reduce time resolution: 1 s → 0.5 s
3. Try `method='dredge_lfp'` (if LFP available)
4. Switch nonrigid → rigid

### 11.2 If ρ_sln_iter ≤ ρ_mp_dredge (SLN training degrades)

**Possible causes:**
- SLN drifting (λ_teth too small)
- Entropy collapse (λ_ent too small)
- Long-range pairs dominated by stationarity (window W too large)
- Weak gradients (σ too tight, LR too high)

**Fallback sequence (try one at a time):**
1. Increase λ_teth: 0.01 → 0.1
2. Increase λ_ent: 0.1 → 0.3
3. Shrink window: W=30 → 10
4. Broaden σ: (4,4) → (8,8) µm
5. Reduce LR: 1e-4 → 1e-5
6. Outlier clip: drop spikes with |GL−ML| > 50 µm
7. Last resort: drop z, use 1D depth-only histogram

### 11.3 If NaN Appears

**Causes:**
- Gradient explosion in soft histogram (unlikely, but check for Inf in motion)
- Numerical instability in entropy (p=0 without smoothing)
- DREDGE failure on edge case (all spikes in one bin)

**Fixes:**
- Verify motion.Δx, motion.Δy are finite
- Check entropy computation has ε term (1e-8)
- Log intermediate values (rho, entropy, tether)

---

## 12. Key Equations at a Glance

### Soft Histogram
```
H_t(v) = Σ_{s∈bin t} K_σ(v − GL_s)
K_σ(Δ) ∝ exp(−||Δ||² / (2σ²))
```

### Pairwise NCC
```
ρ_{ij} = <H̃_i − μ_i, H̃_j − μ_j> / (||H̃_i − μ_i|| · ||H̃_j − μ_j||)
where |i − j| ≤ W, both bins valid
```

### Spatial Entropy
```
E_t = −Σ_k p_t(k) log(p_t(k) + ε)
p_t = H̃_t / Σ_v H̃_t(v)
```

### Loss
```
L = −λ_corr · mean_{ij} ρ_{ij}
    − λ_ent · mean_t E_t
    + λ_teth · MSE(GL, GL_baseline)
```

### Motion Application
```
GL̃_s = GL_s − (Δx_{t(s)}, Δy_{t(s)}(GL_s.y), 0)
```

---

## 13. Computational Requirements

| Component | Time | Resources |
|-----------|------|-----------|
| **Smoke test** (100 s subset, K=2) | ~2 min | CPU/GPU OK, 2 GB RAM |
| **Full training** (1957 bins, K=8) | ~6–8 hours | Single GPU (8 GB), MPS preferred |
| **DREDGE step** (per iter) | ~3–5 min | CPU, 2 GB RAM |
| **SLN epoch** (per iter) | ~9 min | GPU, 8 GB VRAM |
| **Comparison** (3 methods) | ~30–60 min | GPU, 4 GB VRAM |

**Estimated total:** ~8–10 hours (training + comparison)

---

## 14. Summary: The Complete Loop

```
┌─────────────────────────────────────┐
│ 1. Load data (2.48M spikes, 500K waveforms)
│    Load pre-trained SLN (19.1 µm baseline)
│    Load recording for DREDGE
└────────────┬────────────────────────┘
             │
    ┌────────▼────────┐
    │ Outer loop k=1..8
    │
    │  ┌─────────────────────────────────────┐
    │  │ 2. DREDGE step
    │  │    Input: current GL
    │  │    Output: motion T^(k) = (Δx, Δy)
    │  │    Time: ~3–5 min
    │  └────────┬────────────────────────────┘
    │           │
    │  ┌────────▼────────────────────────────┐
    │  │ 3. SLN training step (E=5 epochs)
    │  │    Input: motion T^(k), waveforms
    │  │    Compute: GL, H̃, ρ̄, Ē, L_teth
    │  │    Loss: −λ_corr·ρ̄ − λ_ent·Ē + λ_teth·L_teth
    │  │    Output: optimized θ, updated GL
    │  │    Time: ~40–50 min
    │  └────────┬────────────────────────────┘
    │           │
    │  ┌────────▼────────────────────────────┐
    │  │ 4. Evaluate on validation bins
    │  │    Compute ρ̄_val, Ē_val, L_teth_val
    │  │    Update best checkpoint if improved
    │  │    Check guardrails (entropy collapse, divergence)
    │  └────────┬────────────────────────────┘
    │           │
    └───────────┴─ Loop until k=8
             │
┌────────────▼────────────────────────┐
│ 5. Comparison: 3 methods
│    - Raw monopolar
│    - Monopolar + DREDGE (1×)
│    - SLN + DREDGE-iter (final)
│    Time: ~30–60 min
└────────────┬────────────────────────┘
             │
┌────────────▼────────────────────────┐
│ 6. Metrics & Visualizations
│    - Compute ρ̄, Ē for all methods
│    - Generate 12 plots (3 per method)
│    - Check acceptance criteria
└────────────┬────────────────────────┘
             │
┌────────────▼────────────────────────┐
│ 7. Decision
│    ✓ PASS: Both criteria met
│        → Save results, close project
│    ✗ FAIL: One/both criteria failed
│        → Apply debug fallback, restart
└────────────────────────────────────┘
```

---

## 15. References & Prior Work

**Monopolar Triangulation:**
- Standard triangulation on Neuropixels probe geometry
- ~19 µm RMSE baseline
- Biased toward high-amplitude spikes

**DREDGE Motion Estimation:**
- Steinmetz et al., "Neuropixels 2.0: A miniaturized high-density probe for neuronal activity recording"
- Implemented in spikeinterface
- Validated for mouse recordings with 10–50 µm drift

**Joint Similarity Registration (Previous Attempt):**
- Tethered SLN to monopolar via Chamfer/OT loss
- Failed: 18.1 → 22.3 µm (degraded)
- Lesson: Anchor-tethering reinforces monopolar bias

**New Approach (This Work):**
- Self-supervised: optimize for internal consistency, not anchor fit
- Co-trained: network ↔ motion estimation reinforce each other
- Differentiable: end-to-end optimization via soft histograms
- Robust: entropy regularization + tether prevent collapse

---

## 16. Implementation Checklist

To implement this from scratch, provide:

### Core Modules
- [ ] `soft_histogram.py` — SoftHistogram2D/3D with separable Gaussian kernels
- [ ] `histogram_losses.py` — pairwise_ncc(), spatial_entropy(), tether_loss()
- [ ] `dredge_wrapper.py` — DREDGE wrapper + x-drift estimation + motion application

### Training
- [ ] `train_sln_dredge_iterative.py` — Outer loop (DREDGE ↔ SLN), checkpointing, history logging
- [ ] Argument parsing for all hyperparameters
- [ ] Validation loop with guardrails (entropy collapse, divergence)
- [ ] history.csv logging (per-epoch metrics)

### Evaluation
- [ ] `compare_localization_methods.py` — 3-method comparison harness
- [ ] Visualization functions (raster, pairwise_corr, entropy)
- [ ] Acceptance criteria check (ρ_gain + entropy_maintenance)

### Data
- [ ] Load spike metadata (times, channels, amplitudes)
- [ ] Load monopolar locs (from cache)
- [ ] Load waveforms and anchors (from dataset)
- [ ] Load pre-trained SLN checkpoint
- [ ] Load recording for DREDGE

### Documentation
- [ ] AGENT_HANDOFF.md — Full reproducibility guide
- [ ] This file (PROBLEM_STATEMENT.md) — Problem & approach
- [ ] Inline code comments (especially loss computation, motion application)

---

## 17. Expected Results

### Smoke Test (100 s subset, K=2)
- **ρ̄_train:** 0.579 → 0.605 (increases ✓)
- **Ē_train:** 7.57 nats (stable ✓)
- **NaN:** None ✓
- **Duration:** ~2 minutes ✓

### Full Training (1957 bins, K=8)
- **ρ̄_train:** ~0.38 → ~0.65 (major gain)
- **Ē_train:** ~7.7 → ~7.8 nats (stable)
- **Best ρ̄_val:** ~0.60–0.65 (target: >0.55)
- **Duration:** ~7–8 hours

### Comparison (Expected)
- **ρ_raw:** ~0.35
- **ρ_mp_dredge:** ~0.50 (+43%)
- **ρ_sln_iter:** ~0.65 (+86%)
- **Both criteria pass:** ✓ PASS

---

## 18. Contact & Questions

This document describes the **complete problem, model, objective, and implementation strategy** for the spike localization pipeline. An agent reading this should be able to:

1. **Understand the problem:** Why monopolar alone fails; why self-supervised iterative refinement makes sense
2. **Implement the modules:** Soft histograms, losses, DREDGE wrapper, trainer, comparison harness
3. **Run the pipeline:** Smoke test → overnight training → comparison → acceptance check
4. **Debug if needed:** Debug ladder provides fallback hyperparameter adjustments
5. **Interpret results:** Understand what ρ̄ and Ē mean; how to verify success

---

**Document version:** 1.0  
**Date:** May 5, 2026  
**Status:** Complete (for agent-from-scratch implementation)
