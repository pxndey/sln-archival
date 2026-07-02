"""Encoder-pretrain config for the Steinmetz dataset*_p* H5s.

Trains a TransformerRowColCentroidXY10 (vendored at localization_model/)
on a single dataset*_p*.h5 chunk under
/scratch/ap7151/neurips-week/01_localization/h5/. The 10-channel grid is
5 rows × 2 cols for both NP 1.0 and NP 2.0 thanks to the upstream sliding
neighbor table — see neurips-week README.

H5_PATH is overridable via the `H5_PATH` env var so a single sbatch
template can fan out across all six recordings:
    sbatch --export=ALL,H5_PATH=$H5_DIR/dataset2_p1.h5,RUN_NAME=raw2tpca_d2p1 ...
"""
import os
from pathlib import Path

ROOT    = Path(__file__).resolve().parent
_DEFAULT_H5 = "/scratch/ap7151/neurips-week/01_localization/h5/dataset1_p1.h5"
H5_PATH = Path(os.environ.get("H5_PATH", _DEFAULT_H5))

INPUT_CHANNELS = 10
INPUT_ROWS     = 5
INPUT_COLS     = 2

# (10, 300) waveforms, peak nominally at sample 150 (5 ms before / 5 ms after
# at 30 kHz). Crop a 90-sample window symmetric around 150 to match AL032.
RAW_INPUT_TIME = 300
CROP_CENTER    = 150
CROP_LEN       = 90
CROP_LO        = CROP_CENTER - CROP_LEN // 2   # 105
CROP_HI        = CROP_LO + CROP_LEN            # 195
INPUT_TIME     = CROP_LEN                       # 90

PREPROC_SCALE = 100.0
PREPROC_CLAMP = 10.0

# Target — TPCA-cleaned local localization is the canonical label for the
# Steinmetz files (raw `xyz_local` exists too but is noisier).
TARGET_FIELD = "xyz_local_tpca"

# Input waveform field — overridden per-run by --input-field.
# Options: "waveforms" (raw bandpass+CMR) or "waveforms_tpca" (TPCA-denoised).
INPUT_FIELD_DEFAULT = "waveforms_tpca"

# Centroid (x, y) z-score constants — recomputed for dataset1_p1 by
# compute_centroid_stats.py. PLACEHOLDERS until that script writes back.
# Run: python compute_centroid_stats.py --write
CENTROID_X_MEAN = None
CENTROID_X_STD  = None
CENTROID_Y_MEAN = None
CENTROID_Y_STD  = None

# Per-H5 namespacing so multiple recordings can train in parallel without
# clobbering each other's stats / splits. Falls back to the legacy
# unnamespaced filename if the per-stem one doesn't exist (so existing
# dataset1_p1 runs keep working during the migration).
SPLITS_DIR = ROOT / "splits" / H5_PATH.stem
_stats_path = ROOT / f"centroid_stats__{H5_PATH.stem}.json"
if not _stats_path.exists() and (ROOT / "centroid_stats.json").exists():
    _stats_path = ROOT / "centroid_stats.json"
if _stats_path.exists():
    import json as _json
    _s = _json.loads(_stats_path.read_text())
    CENTROID_X_MEAN = float(_s["x_mean"]); CENTROID_X_STD = float(_s["x_std"])
    CENTROID_Y_MEAN = float(_s["y_mean"]); CENTROID_Y_STD = float(_s["y_std"])
