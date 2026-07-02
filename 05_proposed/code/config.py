"""Configuration for the SLN ↔ DREDGE iterative refinement pipeline.

Paths and hyperparameters are env-overridable (mirroring 05_thiago-e2e/config.py)
so a single sbatch template can fan out across all six recordings:

    H5_STEM=dataset2_p1 sbatch sbatch/train_full.sbatch

The H5 stem (dataset{1,2,3}_p{1,2}) is the canonical name; everything else
(raw .bin path, pretrained checkpoint, splits, centroid stats) is derived.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT          = Path(__file__).resolve().parent.parent     # 05_proposed/
CODE_DIR      = ROOT / "code"
FIGS_DIR      = ROOT / "figs"
RUNS_DIR      = ROOT / "runs"
MISC_DIR      = ROOT / "misc"
CACHE_DIR     = MISC_DIR / "cache"
DREDGE_CACHE  = MISC_DIR / "dredge"
SLURM_LOG_DIR = Path("/scratch/ap7151/slurm_logs")

H5_DIR        = Path("/scratch/ap7151/neurips-week/01_localization/h5")
RAW_BIN_ROOT  = Path("/scratch/ap7151/data/neurips-26-extra-motion")
THIAGO_RUNS   = Path("/scratch/ap7151/neurips-week/05_thiago-e2e/runs")
THIAGO_ROOT   = Path("/scratch/ap7151/neurips-week/05_thiago-e2e")
SPLITS_ROOT   = THIAGO_ROOT / "splits"     # reuse thiago's train/val/test split

H5_STEM = os.environ.get("H5_STEM", "dataset1_p1")
H5_PATH = Path(os.environ.get("H5_PATH", str(H5_DIR / f"{H5_STEM}.h5")))

# raw.bin: dataset{N}/{p1|p2}_g{G}_t0.imec0.ap.bin where g varies per dataset
# Resolved at runtime by `resolve_raw_bin()` to avoid hard-coding the g index.
DATASET_DIR  = RAW_BIN_ROOT / H5_STEM.split("_")[0]
PARTITION_ID = H5_STEM.split("_")[1]                       # "p1" or "p2"

PRETRAINED_RUN_DIR = THIAGO_RUNS / f"raw2tpca_{H5_STEM}"
PRETRAINED_CKPT    = PRETRAINED_RUN_DIR / "best_model.pt"
PRETRAINED_CFG     = PRETRAINED_RUN_DIR / "config.json"

CENTROID_STATS_PATH = THIAGO_ROOT / f"centroid_stats__{H5_STEM}.json"
SPLITS_DIR          = SPLITS_ROOT / H5_STEM

# ---------------------------------------------------------------------------
# Probe / waveform constants — must match thiago's pretraining schema
# ---------------------------------------------------------------------------
INPUT_CHANNELS = 10
INPUT_ROWS     = 5
INPUT_COLS     = 2
RAW_INPUT_TIME = 300
CROP_CENTER    = 150
CROP_LEN       = 90
CROP_LO        = CROP_CENTER - CROP_LEN // 2
CROP_HI        = CROP_LO + CROP_LEN
INPUT_TIME     = CROP_LEN

PREPROC_SCALE = 100.0
PREPROC_CLAMP = 10.0

FS = 30_000.0      # sampling frequency (Hz)
BIN_S = 1.0        # time bin width (seconds) for histograms + DREDGE

# ---------------------------------------------------------------------------
# Voxel grid (xy plane) for soft histograms
# ---------------------------------------------------------------------------
# x: probe centroid is ~24 µm with spike offsets ~±20 µm; bounds [-40, 100]
#    capture the bulk while keeping the grid coarse enough for fast histograms.
#    Plan said [-40, 80] but our recordings have wider lateral spread; +20 µm
#    on the high side keeps the same 4 µm pitch and adds 5 voxels.
# y: probe extent is 40-3780 µm; [0, 3840] @ 4 µm = 961 voxels.
VOXEL_PITCH_UM = 4.0
X_LO, X_HI = -40.0, 100.0
Y_LO, Y_HI = 0.0, 3840.0
KERNEL_SIGMA_UM = 4.0           # σ for soft histogram Gaussian
KERNEL_TRUNC_SIGMAS = 3         # truncation at ±3σ → 7 voxels per axis

# ---------------------------------------------------------------------------
# Loss weights (plan §4.4)
# ---------------------------------------------------------------------------
LAMBDA_CORR = 1.0       # primary: maximize pairwise NCC
LAMBDA_ENT  = 0.1       # regularize: maintain entropy
LAMBDA_TETH = 0.01      # stabilize: tether to pretrained baseline GL

# ---------------------------------------------------------------------------
# Iterative training (plan §5)
# ---------------------------------------------------------------------------
K_OUTER       = 8       # outer iterations (DREDGE ↔ SLN)
SLN_EPOCHS    = 5       # network epochs per outer iter
BATCH_BINS    = 32      # time bins per minibatch
NCC_WINDOW    = 30      # |i-j| ≤ W for pairwise NCC
MIN_BIN_SPIKES = 50     # bins with fewer spikes are masked from loss

LR             = 1e-4
WEIGHT_DECAY   = 1e-5
GRAD_CLIP      = 5.0

VAL_FRAC = 0.10                         # held-out validation fraction
EARLY_STOP_RHO_DROPS = 2                # stop if ρ̄_val drops 2 epochs in a row
ENTROPY_COLLAPSE_FLOOR = 5.0            # ē_val < 5 nats → guardrail trip

# ---------------------------------------------------------------------------
# DREDGE hyperparameters (plan §7.3)
# ---------------------------------------------------------------------------
DREDGE_METHOD      = "dredge_ap"
DREDGE_WIN_STEP_UM = 400.0
DREDGE_WIN_SCALE_UM = 450.0
DREDGE_RIGID       = False
DREDGE_BIN_S       = BIN_S
X_DRIFT_MAX_UM     = 30.0       # max ±x shift for 1D x-drift estimator

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def resolve_raw_bin(stem: str = None) -> Path:
    """Find dataset{N}/{p1|p2}_g{G}_t0.imec0.ap.bin (the g index varies)."""
    stem = stem or H5_STEM
    dataset, part = stem.split("_")
    base = RAW_BIN_ROOT / dataset
    matches = sorted(base.glob(f"{part}_g*_t0.imec0.ap.bin"))
    if not matches:
        raise FileNotFoundError(f"no raw.bin under {base} for {stem}")
    if len(matches) > 1:
        raise RuntimeError(f"multiple raw.bin candidates for {stem}: {matches}")
    return matches[0]


def load_centroid_stats(stem: str = None) -> dict:
    p = THIAGO_ROOT / f"centroid_stats__{stem or H5_STEM}.json"
    return json.loads(p.read_text())


def voxel_centers():
    import numpy as np
    xs = np.arange(X_LO + VOXEL_PITCH_UM / 2, X_HI, VOXEL_PITCH_UM,
                   dtype=np.float32)
    ys = np.arange(Y_LO + VOXEL_PITCH_UM / 2, Y_HI, VOXEL_PITCH_UM,
                   dtype=np.float32)
    return xs, ys


def n_voxels():
    xs, ys = voxel_centers()
    return len(xs), len(ys)
