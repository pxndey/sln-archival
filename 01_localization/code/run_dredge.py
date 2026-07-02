"""
Run DREDge AP drift estimation on one (session, method, shank) tuple, given
spikes + per-method localizations stored in the session H5.

Inputs come from
``/scratch/ap7151/neurips-week/01_localization/h5/{session}.h5`` and the
recording loader chosen by `cfg.is_no_ks_session` / `cfg.is_manual_al032`.

Localization sources per method:
    monopolar_tpca → xyz_global_tpca   (from relocalize_clean.py)
    com            → xy_global_com     (from relocalize_com.py; z=0)
    avi            → xyz_global_avi    (from relocalize_avi.py)

Output: a SpikeInterface ``Motion`` folder at
    /scratch/ap7151/neurips-week/drift-correction-benchmarks/
       {session}/{method}/shank{shank_id}/

Usage
-----
    python run_dredge.py --session AL032_2020-06-03 --method com --shank 0
"""
from __future__ import annotations
import argparse
import logging
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py  # noqa: E402
import numpy as np  # noqa: E402

from spikeinterface.sortingcomponents.motion.dredge import dredge_ap  # noqa: E402

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import config as cfg  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


METHODS = ("monopolar_tpca", "com", "avi")

OUT_ROOT = Path("/scratch/ap7151/neurips-week/drift-correction-benchmarks")


# Match SI peak structured dtype used elsewhere in the pipeline.
PEAKS_DTYPE = np.dtype([
    ("sample_index",  "i8"),
    ("channel_index", "i8"),
    ("amplitude",     "f4"),
    ("segment_index", "i8"),
])

LOCATIONS_DTYPE = np.dtype([("x", "f8"), ("y", "f8"), ("z", "f8")])


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True, choices=cfg.SESSIONS)
    p.add_argument("--method",  required=True, choices=METHODS)
    p.add_argument("--shank",   required=True, type=int)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def load_recording(session: str):
    """Cohort-aware recording loader matching relocalize_clean.py."""
    if cfg.is_no_ks_session(session):
        if cfg.is_manual_al032(session):
            from al032_manual.build_h5 import load_and_preprocess_cbin_native
            return load_and_preprocess_cbin_native(session)
        from build_session_h5_detect import load_and_preprocess_spikeglx
        import tempfile
        tmpdir = Path(tempfile.mkdtemp(prefix=f"dredge_{session}_"))
        return load_and_preprocess_spikeglx(session, tmpdir)
    from build_session_h5 import load_and_preprocess
    ks_channel_positions = np.load(
        cfg.ks_dir(session) / "channel_positions.npy"
    ).astype(np.float64)
    safe_end = cfg.SESSION_SAFE_END_SAMPLE.get(session)
    return load_and_preprocess(cfg.raw_session_dir(session), safe_end,
                               ks_channel_positions)


def read_h5_positions(h: h5py.File, method: str) -> np.ndarray:
    """Return (N, 3) global positions for the requested method.

    CoM stores 2D (x, y); we pad z=0 since DREDge only reads y for direction='y'.
    """
    if method == "monopolar_tpca":
        if "xyz_global_tpca" not in h:
            raise RuntimeError("xyz_global_tpca missing — run relocalize_clean.py first.")
        return h["xyz_global_tpca"][:].astype(np.float64)
    if method == "com":
        if "xy_global_com" not in h:
            raise RuntimeError("xy_global_com missing — run relocalize_com.py first.")
        xy = h["xy_global_com"][:].astype(np.float64)
        xyz = np.zeros((xy.shape[0], 3), dtype=np.float64)
        xyz[:, :2] = xy
        return xyz
    if method == "avi":
        if "xyz_global_avi" not in h:
            raise RuntimeError("xyz_global_avi missing — run relocalize_avi.py first.")
        return h["xyz_global_avi"][:].astype(np.float64)
    raise ValueError(f"unknown method {method!r}")


def main():
    args = parse_args()
    session, method, shank_id = args.session, args.method, args.shank

    log.info("=" * 60)
    log.info("dredge_ap  |  session=%s method=%s shank=%d", session, method, shank_id)
    log.info("=" * 60)
    wall0 = time.time()

    out_dir = OUT_ROOT / session / method / f"shank{shank_id}"
    if out_dir.exists() and not args.overwrite:
        raise FileExistsError(f"{out_dir} exists; pass --overwrite to replace.")
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    h5_path = cfg.session_h5_path(session)
    if not h5_path.exists():
        raise FileNotFoundError(f"H5 missing: {h5_path}")

    with h5py.File(h5_path, "r", locking=False) as h:
        sample_index = h["sample_index"][:].astype(np.int64)
        peak_channel = h["peak_channel"][:].astype(np.int64)
        amplitude    = h["amplitude"][:].astype(np.float32)
        shank_arr    = h["shank"][:].astype(np.int8)
        positions    = read_h5_positions(h, method)

    unique_shanks = np.unique(shank_arr).tolist()
    if shank_id not in unique_shanks:
        raise ValueError(
            f"shank id {shank_id} not in H5 (unique shanks={unique_shanks})"
        )

    mask = shank_arr == shank_id
    n_keep = int(mask.sum())
    if n_keep == 0:
        raise RuntimeError(f"no spikes on shank {shank_id} for {session}")
    log.info("Filtered to shank %d: %d / %d spikes", shank_id, n_keep, len(shank_arr))

    peaks = np.zeros(n_keep, dtype=PEAKS_DTYPE)
    peaks["sample_index"]  = sample_index[mask]
    peaks["channel_index"] = peak_channel[mask]
    peaks["amplitude"]     = amplitude[mask]
    peaks["segment_index"] = 0

    peak_locations = np.zeros(n_keep, dtype=LOCATIONS_DTYPE)
    peak_locations["x"] = positions[mask, 0]
    peak_locations["y"] = positions[mask, 1]
    peak_locations["z"] = positions[mask, 2]

    log.info("Loading recording...")
    rec = load_recording(session)
    fs = rec.get_sampling_frequency()
    log.info("Recording loaded: fs=%.0f n_samples=%d n_chan=%d",
             fs, rec.get_num_samples(segment_index=0), rec.get_num_channels())

    log.info("Calling dredge_ap (direction='y', nonrigid)")
    t0 = time.time()
    motion = dredge_ap(
        rec,
        peaks,
        peak_locations,
        direction="y",
        rigid=False,
        win_shape="gaussian",
        win_step_um=400.0,
        win_scale_um=450.0,
        bin_um=1.0,
        bin_s=1.0,
        time_horizon_s=1000.0,
        mincorr=0.1,
        progress_bar=True,
    )
    log.info("dredge_ap done in %.1f s", time.time() - t0)

    motion.save(out_dir, overwrite=args.overwrite)

    # Drop a small JSON next to the Motion folder summarizing inputs for
    # reproducibility — not part of SI's Motion schema, but useful for the
    # benchmark layout.
    summary = {
        "session":    session,
        "method":     method,
        "shank":      int(shank_id),
        "n_spikes":   n_keep,
        "fs":         float(fs),
        "wall_time_s": round(time.time() - wall0, 2),
        "h5_path":    str(h5_path),
        "dredge_kwargs": {
            "direction": "y", "rigid": False,
            "win_shape": "gaussian", "win_step_um": 400.0, "win_scale_um": 450.0,
            "bin_um": 1.0, "bin_s": 1.0, "time_horizon_s": 1000.0, "mincorr": 0.1,
        },
    }
    import json
    with open(out_dir / "run_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    log.info("Saved Motion → %s", out_dir)
    log.info("Wall time: %.1f s", time.time() - wall0)


if __name__ == "__main__":
    main()
