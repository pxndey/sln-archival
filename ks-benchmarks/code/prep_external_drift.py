"""Build the external-drift sidecar that configs 03_ext_drift and
04_full_external feed into iblsorter via ks_patches.install_external_drift.

Loads peaks + peak_locations from the per-session H5 produced by
01_localization (xyz_global_tpca for spike y-coord, sample_index for time,
amplitude for DREDge weighting). Runs spikeinterface's `dredge_ap` using
iblsorter's MotionEstimationParams defaults so configs 1 and 3 use the SAME
DREDge settings — the only difference between them is whose spikes drive
the estimate (DARTsort-detected vs. monopolar TPCA from H5).

Output: SpikeInterface Motion folder at
    outputs/prep/{session}/ext_drift/

Usage
-----
    python prep_external_drift.py --session dataset1_p1
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py
import numpy as np

import spikeinterface.extractors as se
import spikeinterface.preprocessing as sp
from spikeinterface.sortingcomponents.motion.dredge import dredge_ap

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import config as cfg

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


PEAKS_DTYPE = np.dtype([
    ("sample_index",  "i8"),
    ("channel_index", "i8"),
    ("amplitude",     "f4"),
    ("segment_index", "i8"),
])

LOCATIONS_DTYPE = np.dtype([("x", "f8"), ("y", "f8"), ("z", "f8")])


# Mirror iblsorter.params.MotionEstimationParams defaults so configs 1 and 3
# share DREDge settings. bin_s = NT/fs = (64*1024 + 64)/30000 ≈ 2.187s
# (computed in iblsorter.params.KilosortParams.__init__).
NT_DEFAULT = 64 * 1024 + 64
DREDGE_PARAMS = dict(
    direction="y",
    rigid=False,
    win_shape="gaussian",
    win_step_um=400.0,
    win_scale_um=450.0,
    bin_um=1.0,
    bin_s=NT_DEFAULT / cfg.FS,
    time_horizon_s=1000.0,
    mincorr=0.5,
    progress_bar=True,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True, choices=cfg.SESSIONS)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def stage_probe_symlinks(session: str, tmpdir: Path) -> Path:
    """Symlink the chosen probe's .bin + .meta into ``tmpdir`` so SI's
    read_spikeglx sees only one probe stream (the dataset dir contains both
    p1 and p2)."""
    dataset_dir, probe_basename = cfg.extra_motion_paths(session)
    for ext in ("bin", "meta"):
        src = dataset_dir / f"{probe_basename}.imec0.ap.{ext}"
        dst = tmpdir / f"{probe_basename}.imec0.ap.{ext}"
        dst.symlink_to(src)
    return tmpdir


def load_recording(session: str, tmpdir: Path):
    """SpikeGLX → bandpass + global CMR. Same preproc chain that
    01_localization uses to build its H5s, so the spike coordinate frame is
    consistent between the loaded recording and the peaks/locations the H5
    holds."""
    stage_probe_symlinks(session, tmpdir)
    raw = se.read_spikeglx(str(tmpdir), stream_id="imec0.ap",
                           load_sync_channel=False)
    rec = sp.bandpass_filter(raw, freq_min=300.0, freq_max=6000.0)
    rec = sp.common_reference(rec, reference="global", operator="median")
    return rec


def load_peaks_and_locations(h5_path: Path):
    """Read sample_index + peak_channel + amplitude + xyz_global_tpca and
    build SI-shaped structured arrays."""
    with h5py.File(h5_path, "r", locking=False) as h:
        sample_index = h["sample_index"][:].astype(np.int64)
        peak_channel = h["peak_channel"][:].astype(np.int64)
        amplitude    = h["amplitude"][:].astype(np.float32)
        xyz          = h["xyz_global_tpca"][:].astype(np.float64)

    n = len(sample_index)
    peaks = np.zeros(n, dtype=PEAKS_DTYPE)
    peaks["sample_index"]  = sample_index
    peaks["channel_index"] = peak_channel
    peaks["amplitude"]     = amplitude
    peaks["segment_index"] = 0

    peak_locations = np.zeros(n, dtype=LOCATIONS_DTYPE)
    peak_locations["x"] = xyz[:, 0]
    peak_locations["y"] = xyz[:, 1]
    peak_locations["z"] = xyz[:, 2]
    return peaks, peak_locations


def main():
    args = parse_args()
    session = args.session

    out_dir = cfg.ext_drift_dir(session)
    if out_dir.exists() and not args.overwrite:
        raise FileExistsError(f"{out_dir} exists; pass --overwrite to replace.")
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    h5_path = cfg.session_h5_path(session)
    if not h5_path.exists():
        raise FileNotFoundError(f"H5 missing: {h5_path}")

    log.info("=" * 60)
    log.info("prep_external_drift  |  %s", session)
    log.info("  H5  → %s", h5_path)
    log.info("  out → %s", out_dir)
    log.info("=" * 60)
    wall0 = time.time()

    log.info("Loading peaks + locations from H5")
    peaks, peak_locations = load_peaks_and_locations(h5_path)
    log.info("  N spikes = %d", len(peaks))

    with tempfile.TemporaryDirectory(prefix=f"prep_ext_drift_{session}_") as td:
        log.info("Loading recording")
        rec = load_recording(session, Path(td))
        fs = rec.get_sampling_frequency()
        log.info("  fs=%.0f  n_samples=%d  n_chan=%d  duration=%.1fs",
                 fs, rec.get_num_samples(segment_index=0),
                 rec.get_num_channels(), rec.get_total_duration())

        log.info("Calling dredge_ap with iblsorter MotionEstimationParams "
                 "defaults: %s", DREDGE_PARAMS)
        t0 = time.time()
        motion = dredge_ap(rec, peaks, peak_locations, **DREDGE_PARAMS)
        log.info("dredge_ap done in %.1fs", time.time() - t0)

    motion.save(out_dir, overwrite=args.overwrite)

    summary = {
        "session":      session,
        "n_spikes":     int(len(peaks)),
        "fs":           float(fs),
        "wall_time_s":  round(time.time() - wall0, 2),
        "h5_path":      str(h5_path),
        "dredge_kwargs": {k: v for k, v in DREDGE_PARAMS.items() if k != "progress_bar"},
    }
    with open(out_dir / "run_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    log.info("Saved Motion → %s  (wall=%.1fs)", out_dir, time.time() - wall0)


if __name__ == "__main__":
    main()
