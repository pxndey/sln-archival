"""Paths, sessions, and parameters for the per-session H5 builder."""
import sys
from pathlib import Path

# Sibling-package import (al032_manual.paths is self-contained on purpose
# so this doesn't circular-import).
sys.path.insert(0, str(Path(__file__).parent))
from al032_manual.paths import (  # noqa: E402
    SESSIONS_AL032_MANUAL,
    AL032_MANUAL_RAW_ROOT,
    is_manual_al032,
    manual_to_al032,
    manual_al032_raw_dir,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT       = Path("/scratch/ap7151/neurips-week/01_localization")
CODE_DIR   = ROOT / "code"
H5_DIR     = ROOT / "h5"

RAW_ROOT   = Path("/scratch/ap7151/neurips-week/00_raw")
LOGS_DIR   = Path("/scratch/ap7151/neurips-week/slurm_logs")

MISHI_ROOT = Path("/scratch/ap7151/mishi-dataset")

UM_ROOT_AL032   = Path(
    "/scratch/ap7151/am15577-paths/UnitMatch/old/"
    "match_raw_unitmatch/outputs/unitmatch_raw_12session"
)
UM_ROOT_AL036   = Path("/scratch/ap7151/neurips-week/03_preloc-unitmatch/al036")

UM_OUTPUTS_BY_MOUSE: dict[str, tuple[Path, Path]] = {
    "AL032": (UM_ROOT_AL032 / "ClusInfo.pickle",
              UM_ROOT_AL032 / "MatchTable.csv"),
    "AL036": (UM_ROOT_AL036 / "ClusInfo.pickle",
              UM_ROOT_AL036 / "MatchTable.csv"),
}

# Back-compat: legacy code points at AL032 paths via these names.
CLUSINFO_PATH, MATCHTABLE_PATH = UM_OUTPUTS_BY_MOUSE["AL032"]

SLURM_ACCOUNT = "torch_pr_60_general"

# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------
SESSIONS_AL032 = [
    "AL032_2019-11-21", "AL032_2019-11-22", "AL032_2019-12-03", "AL032_2019-12-13",
    "AL032_2020-01-07", "AL032_2020-01-16", "AL032_2020-02-04", "AL032_2020-02-19",
    "AL032_2020-03-06", "AL032_2020-03-19", "AL032_2020-03-31", "AL032_2020-06-03",
]
SESSIONS_AL036 = [
    "AL036_2020-02-14", "AL036_2020-02-19", "AL036_2020-02-20", "AL036_2020-02-24",
    "AL036_2020-02-25", "AL036_2020-02-27", "AL036_2020-03-05", "AL036_2020-03-11",
    "AL036_2020-03-19", "AL036_2020-03-31", "AL036_2020-04-15", "AL036_2020-05-15",
    "AL036_2020-06-03", "AL036_2020-07-01", "AL036_2020-08-04", "AL036_2020-08-05",
]
SESSIONS_EXTRA_MOTION = [
    "dataset1_p1", "dataset1_p2",
    "dataset2_p1", "dataset2_p2",
    "dataset3_p1", "dataset3_p2",
]

# mishi-dataset — NPx 2.0 4-shank multi-bank recordings, no KS sort.
# 11 non-empty sessions across 3 cohorts (3DAYS / 4DAYS / 5DAYS).
# 4DAYS_M03_20240624 skipped — directory is empty.
SESSIONS_MISHI = [
    "mishi_3D_M05_20241016", "mishi_3D_M05_20241017", "mishi_3D_M05_20241018",
    "mishi_4D_M03_20240621", "mishi_4D_M03_20240622", "mishi_4D_M03_20240623",
    "mishi_5D_M05_20240729", "mishi_5D_M05_20240730", "mishi_5D_M05_20240731",
    "mishi_5D_M05_20241014", "mishi_5D_M05_20241015",
]

SESSIONS = (
    SESSIONS_AL032 + SESSIONS_AL036 + SESSIONS_EXTRA_MOTION + SESSIONS_MISHI
    + SESSIONS_AL032_MANUAL
)

# extra-motion datasets — SpikeGLX raw, no KS sort
EXTRA_MOTION_ROOT = Path("/scratch/ap7151/data/neurips-26-extra-motion")

# AL032_2019-11-21 mtscomp corruption — frame-slice at sample 52_800_000
SESSION_SAFE_END_SAMPLE: dict[str, int] = {
    "AL032_2019-11-21": 52_800_000,
}

# ---------------------------------------------------------------------------
# Probe geometry — AL032 NPx 2.0 4-shank
# ---------------------------------------------------------------------------
N_SHANKS     = 4
N_CHAN_TOTAL = 384
N_CHAN_BIN   = 385         # 384 AP + 1 sync (SpikeGLX layout)
SHANK_X_THRESHOLD = 100.0  # px gap > 100 µm signals a new shank

# Multi-bank probe configs (e.g. mishi-dataset) record from disjoint y-bands
# on a single shank. A y-gap larger than this threshold signals a band
# boundary; the neighbor-table builder slides within a band. Wider than the
# 15/20 µm row pitch on any supported probe but narrower than the smallest
# observed inter-band gap (~615 µm on mishi).
BAND_Y_GAP_THRESHOLD = 50.0

# ---------------------------------------------------------------------------
# Signal / acquisition
# ---------------------------------------------------------------------------
FS         = 30_000.0
FREQ_MIN   = 300.0
FREQ_MAX   = 6_000.0

# ---------------------------------------------------------------------------
# Localization (SI's monopolar triangulation)
# Uses a small window — the localizer only needs the spike itself for amplitude
# estimation. Mirrors 03_localized/code/config.py defaults.
# ---------------------------------------------------------------------------
RADIUS_UM       = 75.0
MAX_DISTANCE_UM = 150.0
LOCALIZE_N_JOBS         = 8
LOCALIZE_CHUNK_DURATION = "1s"
LOCALIZE_MP_CONTEXT     = "spawn"
MS_BEFORE_LOC = 1.0
MS_AFTER_LOC  = 2.0

# ---------------------------------------------------------------------------
# Saved-waveform window — 5 ms before, 5 ms after the peak  →  T = 300 samples
# ---------------------------------------------------------------------------
MS_BEFORE = 5.0
MS_AFTER  = 5.0

# ---------------------------------------------------------------------------
# H5 schema
# ---------------------------------------------------------------------------
N_NEIGHBOR_CHANNELS  = 10   # 5 rows × 2 cols
N_ROWS_EACH_SIDE     = 2
H5_COMPRESSION       = "gzip"
H5_COMPRESSION_OPTS  = 4
H5_CHUNK_SPIKES      = 1024
BATCH_WRITE_SPIKES   = 1024
CHUNK_DURATION_S     = 10.0


# ---------------------------------------------------------------------------
# Convenience accessors
# ---------------------------------------------------------------------------
def raw_session_dir(session: str) -> Path:
    return RAW_ROOT / session


def ks_dir(session: str) -> Path:
    return RAW_ROOT / session / "ks"


def qmetrics_dir(session: str) -> Path:
    return ks_dir(session) / "qMetrics"


def session_h5_path(session: str) -> Path:
    return H5_DIR / f"{session}.h5"


def mouse_of(session: str) -> str:
    if session.startswith("dataset"):
        return "extra_motion"
    if session.startswith("mishi_"):
        # "mishi_3D_M05_20241016" → "mishi_3D" (cohort label per-mouse)
        parts = session.split("_")
        return "_".join(parts[:2])
    if is_manual_al032(session):
        # Distinct mouse label so clusinfo_for() returns None and the existing
        # AL032 (KS-driven) UnitMatch lookup isn't reused for these spikes.
        return "AL032_manual"
    return session.split("_", 1)[0]


def clusinfo_for(session: str) -> tuple[Path, Path] | None:
    """Return (ClusInfo.pickle, MatchTable.csv) for the session's mouse, or
    None if the session has no UnitMatch run (e.g. extra-motion datasets)."""
    return UM_OUTPUTS_BY_MOUSE.get(mouse_of(session))


def is_no_ks_session(session: str) -> bool:
    """True for sessions that have no KS sort (extra-motion + mishi +
    manual_AL032 — the manual cohort detect-drives spikes from raw .cbin
    rather than reading AL032's KS sort)."""
    return (session.startswith("dataset")
            or session.startswith("mishi_")
            or is_manual_al032(session))


def extra_motion_paths(session: str) -> tuple[Path, str]:
    """For an extra-motion session ``dataset{N}_p{M}``, return
    (dataset_dir, probe_basename) where probe_basename is the SpikeGLX run
    prefix (e.g. ``p1_g0_t0`` or ``p1_g1_t0``). The full filename is
    ``{dataset_dir}/{probe_basename}.imec0.ap.{bin,meta}``."""
    assert session.startswith("dataset"), f"not an extra-motion session: {session}"
    dataset, probe = session.split("_", 1)   # ('dataset1', 'p1')
    dataset_dir = EXTRA_MOTION_ROOT / dataset
    # Find the actual filename — gate index `g0` for ds1/ds3, `g1` for ds2.
    matches = sorted(dataset_dir.glob(f"{probe}_g*_t0.imec0.ap.bin"))
    assert len(matches) == 1, f"expected exactly 1 .bin for {session} in {dataset_dir}, got {matches}"
    return dataset_dir, matches[0].name.removesuffix(".imec0.ap.bin")


def mishi_paths(session: str) -> tuple[Path, Path, str]:
    """For a mishi session ``mishi_{cohort}_{mouse}_{date}``, return
    ``(session_dir, meta_path, meta_basename)``. The data file is
    ``session_dir / TES_sResp_{mouse}_{date}.dat`` (CellExplorer-style
    rename of the SpikeGLX raw .bin); the meta is the standard
    ``linear_maze_g*_t0.imec0.ap.meta`` next to it. ``meta_basename`` is
    e.g. ``linear_maze_g0_t0.imec0.ap`` — used to symlink the .dat as
    ``{meta_basename}.bin`` so SI's ``read_spikeglx`` can pair them.

    Cohort tag mapping: ``3D``→``3DAYS``, ``4D``→``4DAYS``, ``5D``→``5DAYS``.
    """
    assert session.startswith("mishi_"), f"not a mishi session: {session}"
    parts = session.split("_")
    assert len(parts) == 4, f"unexpected mishi session name: {session}"
    _, cohort_short, mouse, date = parts
    cohort_dir = {"3D": "3DAYS", "4D": "4DAYS", "5D": "5DAYS"}[cohort_short]
    session_dir = MISHI_ROOT / cohort_dir / f"TES_sResp_{mouse}_{date}"
    metas = sorted(session_dir.glob("linear_maze_g*_t0.imec0.ap.meta"))
    assert len(metas) == 1, f"expected 1 meta in {session_dir}, got {metas}"
    meta_path = metas[0]
    dat_path = session_dir / f"TES_sResp_{mouse}_{date}.dat"
    assert dat_path.exists(), f"missing .dat: {dat_path}"
    meta_basename = meta_path.name.removesuffix(".meta")
    return session_dir, meta_path, meta_basename


# ---------------------------------------------------------------------------
# iblsorter (KS2.5) + bombcell — dataset-agnostic dispatch
# ---------------------------------------------------------------------------
def raw_bin_path(session: str) -> Path:
    """Raw SpikeGLX binary path that iblsorter consumes.

    AL032/AL036:  00_raw/{session}/{filename}.imec0.ap.cbin   (mtscomp-compressed)
    Steinmetz:    {EXTRA_MOTION_ROOT}/{ds}/{p}_g*_t0.imec0.ap.bin (raw .bin)
    """
    if is_no_ks_session(session):
        dataset_dir, probe_basename = extra_motion_paths(session)
        return dataset_dir / f"{probe_basename}.imec0.ap.bin"
    sess_dir = raw_session_dir(session)
    cands = sorted(sess_dir.glob("*.imec0.ap.cbin")) or sorted(sess_dir.glob("*.imec0.ap.bin"))
    assert len(cands) == 1, f"expected exactly 1 .cbin/.bin for {session} in {sess_dir}, got {cands}"
    return cands[0]


def needs_probe_symlink(session: str) -> bool:
    """True iff the source dir contains another probe's .bin alongside
    (would trip SI/spikeglx multi-stream collision). Only Steinmetz dual-probe
    dirs as currently configured."""
    return is_no_ks_session(session)


def iblsorter_ks_dir(session: str) -> Path:
    """Where this session's iblsorter+bombcell output lives. Sibling to .bin.

    AL032/AL036:  00_raw/{session}/ks_iblsorter/
    Steinmetz:    {EXTRA_MOTION_ROOT}/{ds}/ks_iblsorter_{probe}/
    """
    if is_no_ks_session(session):
        dataset, probe = session.split("_", 1)
        return EXTRA_MOTION_ROOT / dataset / f"ks_iblsorter_{probe}"
    return raw_session_dir(session) / "ks_iblsorter"


def iblsorter_qmetrics_dir(session: str) -> Path:
    return iblsorter_ks_dir(session) / "qMetrics"


BOMBCELL_THRESHOLDS_JSON = CODE_DIR / "bombcell_thresholds.json"
