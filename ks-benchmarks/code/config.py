"""Paths, sessions, and parameters for the ks-benchmarks pipeline.

Stripped subset of /scratch/ap7151/neurips-week/01_localization/code/config.py
focused on the 6 Steinmetz extra-motion sessions. Adds bench_out_dir() helpers
that route per-config + per-session outputs into ks-benchmarks/outputs/.
"""
from pathlib import Path


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT         = Path("/scratch/ap7151/neurips-week/ks-benchmarks")
CODE_DIR     = ROOT / "code"
OUTPUTS_ROOT = ROOT / "outputs"
PREP_ROOT    = OUTPUTS_ROOT / "prep"
FIG_ROOT     = OUTPUTS_ROOT / "figures"
LOGS_DIR     = Path("/scratch/ap7151/neurips-week/slurm_logs")

# Where the H5 files (per-session monopolar localizations) live. We re-use the
# canonical pipeline's H5s so configs 2 & 4 don't need to recompute monopolar
# localizations from scratch. If 01_localization is moved, update this.
LOCALIZATION_H5_DIR = Path("/scratch/ap7151/neurips-week/01_localization/h5")

EXTRA_MOTION_ROOT = Path("/scratch/ap7151/data/neurips-26-extra-motion")

SLURM_ACCOUNT_GPU = "torch_pr_62_tandon_priority"
SLURM_ACCOUNT_CPU = "torch_pr_60_general"

# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------
SESSIONS_EXTRA_MOTION = [
    "dataset1_p1", "dataset1_p2",
    "dataset2_p1", "dataset2_p2",
    "dataset3_p1", "dataset3_p2",
]
# Single canonical list — the benchmark targets only extra-motion.
SESSIONS = SESSIONS_EXTRA_MOTION

# Bench config names — must match the directory names under outputs/.
CONFIG_NAMES = ("01_stock", "02_ext_loc", "03_ext_drift", "05_sln_full")
# Config 04_full_external is documented + has run_ks_04_full_external.py + an
# sbatch but was never run (user cancelled mid-investigation when realising
# config 4 wasn't NN-driven by default). Re-add to CONFIG_NAMES if you want it
# in the auto-iterated plot.

# Where 05_proposed/ writes its SLN inference cache (one dir per session,
# each holding gl_sln_corrected.npy / amplitude.npy / time_s.npy /
# final_motion.npz). Read by prep_sln.py.
SLN_INFERENCE_ROOT = Path("/scratch/ap7151/neurips-week/05_proposed/inference")

# ---------------------------------------------------------------------------
# Probe / signal
# ---------------------------------------------------------------------------
N_CHAN_BIN = 385          # 384 AP + 1 sync (SpikeGLX layout)
FS         = 30_000.0


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------
def extra_motion_paths(session: str) -> tuple[Path, str]:
    """For an extra-motion session ``dataset{N}_p{M}``, return
    (dataset_dir, probe_basename) where probe_basename is the SpikeGLX run
    prefix (e.g. ``p1_g0_t0`` or ``p1_g1_t0``)."""
    assert session.startswith("dataset"), f"not an extra-motion session: {session}"
    dataset, probe = session.split("_", 1)
    dataset_dir = EXTRA_MOTION_ROOT / dataset
    matches = sorted(dataset_dir.glob(f"{probe}_g*_t0.imec0.ap.bin"))
    assert len(matches) == 1, (
        f"expected exactly 1 .bin for {session} in {dataset_dir}, got {matches}"
    )
    return dataset_dir, matches[0].name.removesuffix(".imec0.ap.bin")


def raw_bin_path(session: str) -> Path:
    """Raw SpikeGLX .bin that iblsorter consumes."""
    dataset_dir, probe_basename = extra_motion_paths(session)
    return dataset_dir / f"{probe_basename}.imec0.ap.bin"


def session_h5_path(session: str) -> Path:
    """Per-session H5 from the 01_localization pipeline."""
    return LOCALIZATION_H5_DIR / f"{session}.h5"


def bench_out_dir(config_name: str, session: str) -> Path:
    """KS output dir for a given config × session.

    Layout: outputs/{config_name}/{session}/  ← phy-format KS + qMetrics/
    """
    assert config_name in CONFIG_NAMES, (
        f"unknown config {config_name!r}; expected one of {CONFIG_NAMES}"
    )
    return OUTPUTS_ROOT / config_name / session


def bench_qmetrics_dir(config_name: str, session: str) -> Path:
    return bench_out_dir(config_name, session) / "qMetrics"


def prep_dir(session: str) -> Path:
    """Per-session prep dir holding ext_loc.npz and ext_drift/."""
    return PREP_ROOT / session


def ext_loc_npz(session: str) -> Path:
    return prep_dir(session) / "ext_loc.npz"


def ext_drift_dir(session: str) -> Path:
    return prep_dir(session) / "ext_drift"


def sln_inference_dir(session: str) -> Path:
    return SLN_INFERENCE_ROOT / session


def ext_loc_sln_npz(session: str) -> Path:
    return prep_dir(session) / "ext_loc_sln.npz"


def ext_drift_sln_dir(session: str) -> Path:
    return prep_dir(session) / "ext_drift_sln"


def session_probe(session: str) -> int:
    """0 for p1, 1 for p2 — used to filter shank arrays in H5."""
    _, probe = session.split("_", 1)
    return {"p1": 0, "p2": 1}[probe]


BOMBCELL_THRESHOLDS_JSON = CODE_DIR / "bombcell_thresholds.json"
