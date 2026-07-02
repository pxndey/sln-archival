"""Configuration for the AL036 SLN ↔ DREDGE iterative refinement pipeline.

AL036 is 4-shank NP2.0 (PRB2_4_2_0640_0, stripe240). The fan-out unit is a
(session, shank) chain: each chain filters the H5 to one shank's first-600 s
of spikes and runs the full single-shank pipeline (DREDGE per shank falls
out for free since each chain only sees one shank).

Driven by env vars (set in sbatch --export):
    H5_STEM   the SESSION (e.g. AL036_2020-02-14); resolves H5_PATH.
    SHANK     0..3
    MAX_TIME_S  duration clip in seconds (default 600.0)
    H5_PATH   optional explicit path; defaults to H5_DIR / f"{H5_STEM}.h5".

The chain id (used for run names, splits dir, centroid stats path) is
    STEM = f"{H5_STEM}_s{SHANK}".

Histogram bounds (X_LO/X_HI/Y_LO/Y_HI) auto-derive from the per-chain
centroid_stats__<STEM>.json that compute_centroid_stats.py writes at prep
time. Defaults are placeholders for module import before prep runs.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT          = Path(__file__).resolve().parent.parent     # 05_proposed_al036/
CODE_DIR      = ROOT / "code"
FIGS_DIR      = ROOT / "figs"
RUNS_DIR      = ROOT / "runs"
MISC_DIR      = ROOT / "misc"
CACHE_DIR     = MISC_DIR / "cache"
DREDGE_CACHE  = MISC_DIR / "dredge"
SLURM_LOG_DIR = Path("/scratch/ap7151/neurips-week/slurm_logs")

H5_DIR        = Path("/scratch/ap7151/neurips-week/01_localization/h5")
RAW_BIN_ROOT  = Path("/scratch/ap7151/neurips-week/00_raw")
SPLITS_ROOT   = ROOT / "splits"

H5_STEM = os.environ.get("H5_STEM", "AL036_2020-02-14")    # session
SHANK   = int(os.environ.get("SHANK", "0"))                # 0..3
STEM    = f"{H5_STEM}_s{SHANK}"                            # chain id
H5_PATH = Path(os.environ.get("H5_PATH", str(H5_DIR / f"{H5_STEM}.h5")))

# Raw .cbin lookup (00_raw/<session>/*.imec0.ap.cbin). dredge_ap mode does
# NOT need raw — this is here for future raw-mode hooks.
DATASET_DIR = RAW_BIN_ROOT / H5_STEM

PRETRAINED_RUN_DIR = RUNS_DIR / f"raw2tpca_{STEM}"
PRETRAINED_CKPT    = PRETRAINED_RUN_DIR / "best_model.pt"
PRETRAINED_CFG     = PRETRAINED_RUN_DIR / "config.json"

CENTROID_STATS_PATH = ROOT / f"centroid_stats__{STEM}.json"
SPLITS_DIR          = SPLITS_ROOT / STEM

# ---------------------------------------------------------------------------
# Probe / waveform constants — match the localizer's pretraining schema.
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

FS = 30_000.0
BIN_S = 1.0

# Localizer port (from 05_thiago-e2e/config.py).
TARGET_FIELD        = "xyz_local_tpca"
INPUT_FIELD_DEFAULT = "waveforms"
MAX_TIME_S          = float(os.environ.get("MAX_TIME_S", "600.0"))

# Centroid z-score constants — populated lazily from the per-chain JSON
# written by compute_centroid_stats.py; None until prep has run.
CENTROID_X_MEAN = None
CENTROID_X_STD  = None
CENTROID_Y_MEAN = None
CENTROID_Y_STD  = None

# ---------------------------------------------------------------------------
# Voxel grid (xy plane) for soft histograms — placeholders, overridden by
# per-chain centroid_stats__<STEM>.json once prep has run.
# ---------------------------------------------------------------------------
VOXEL_PITCH_UM      = 4.0
KERNEL_SIGMA_UM     = 4.0
KERNEL_TRUNC_SIGMAS = 3
X_LO, X_HI = -40.0, 100.0
Y_LO, Y_HI = 0.0, 3840.0

# Lazy population from per-chain JSON.
if CENTROID_STATS_PATH.exists():
    _s = json.loads(CENTROID_STATS_PATH.read_text())
    CENTROID_X_MEAN = float(_s["x_mean"])
    CENTROID_X_STD  = float(_s["x_std"])
    CENTROID_Y_MEAN = float(_s["y_mean"])
    CENTROID_Y_STD  = float(_s["y_std"])
    if "x_lo" in _s and "x_hi" in _s:
        X_LO = float(_s["x_lo"]); X_HI = float(_s["x_hi"])
    if "y_lo" in _s and "y_hi" in _s:
        Y_LO = float(_s["y_lo"]); Y_HI = float(_s["y_hi"])

# ---------------------------------------------------------------------------
# Loss weights (plan §4.4)
# ---------------------------------------------------------------------------
LAMBDA_CORR = 1.0
LAMBDA_ENT  = 0.1
LAMBDA_TETH = 0.01

# ---------------------------------------------------------------------------
# Iterative training (plan §5)
# ---------------------------------------------------------------------------
K_OUTER       = 8
SLN_EPOCHS    = 5
BATCH_BINS    = 32
NCC_WINDOW    = 30
MIN_BIN_SPIKES = 50

LR             = 1e-4
WEIGHT_DECAY   = 1e-5
GRAD_CLIP      = 5.0

VAL_FRAC = 0.10
EARLY_STOP_RHO_DROPS   = 2
ENTROPY_COLLAPSE_FLOOR = 5.0

# ---------------------------------------------------------------------------
# DREDGE hyperparameters (plan §7.3)
# ---------------------------------------------------------------------------
DREDGE_METHOD       = "dredge_ap"
DREDGE_WIN_STEP_UM  = 400.0
DREDGE_WIN_SCALE_UM = 450.0
DREDGE_RIGID        = False
DREDGE_BIN_S        = BIN_S
X_DRIFT_MAX_UM      = 30.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def resolve_raw_cbin(session: str = None) -> Path:
    """Find the SpikeGLX compressed .cbin under 00_raw/<session>/."""
    session = session or H5_STEM
    base = RAW_BIN_ROOT / session
    matches = sorted(base.glob("*.imec0.ap.cbin"))
    if not matches:
        raise FileNotFoundError(f"no .imec0.ap.cbin under {base}")
    if len(matches) > 1:
        raise RuntimeError(f"multiple .cbin candidates under {base}: {matches}")
    return matches[0]


def load_centroid_stats(stem: str = None) -> dict:
    p = ROOT / f"centroid_stats__{stem or STEM}.json"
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
