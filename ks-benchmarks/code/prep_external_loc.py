"""Build the external-localizations sidecar that configs 02_ext_loc and
04_full_external feed into iblsorter via ks_patches.install_external_localizations.

Reads the per-session H5 produced by 01_localization (xyz_global_tpca for
the y-coord, sample_index for time, amplitude for DREDge weighting), and
writes outputs/prep/{session}/ext_loc.npz with three 1-D arrays:
    depths  (float32, µm along probe y axis)
    amps    (float32, positive PTP amplitude in arbitrary units)
    times   (float64, seconds from session start)

The Steinmetz extra-motion H5s are single-shank per probe (shank == 0
everywhere), so no per-shank filtering is needed. We do drop NaN rows
defensively.

Usage
-----
    python prep_external_loc.py --session dataset1_p1
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import config as cfg

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True, choices=cfg.SESSIONS)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    session = args.session
    out_path = cfg.ext_loc_npz(session)
    if out_path.exists() and not args.overwrite:
        raise FileExistsError(f"{out_path} exists; pass --overwrite to replace.")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    h5_path = cfg.session_h5_path(session)
    if not h5_path.exists():
        raise FileNotFoundError(
            f"H5 missing: {h5_path} — run 01_localization for {session} first."
        )

    log.info("Reading %s", h5_path)
    t0 = time.time()
    with h5py.File(h5_path, "r", locking=False) as h:
        fs = float(h.attrs["fs"])
        sample_index = h["sample_index"][:].astype(np.int64)
        amplitude    = h["amplitude"][:].astype(np.float32)
        # xyz_global_tpca columns: (x, y, z). y is depth along the probe.
        depths_y     = h["xyz_global_tpca"][:, 1].astype(np.float32)
    log.info("Loaded %d spikes in %.1fs (fs=%.0f)", len(sample_index),
             time.time() - t0, fs)

    times = sample_index.astype(np.float64) / fs
    amps  = np.abs(amplitude)  # DREDge expects positive weights

    keep = (
        np.isfinite(depths_y)
        & np.isfinite(amps)
        & np.isfinite(times)
        & (amps > 0)
    )
    n_in, n_keep = len(depths_y), int(keep.sum())
    log.info("Filtered: %d → %d (drop %d non-finite / zero-amp)",
             n_in, n_keep, n_in - n_keep)
    if n_keep == 0:
        raise RuntimeError(f"no usable spikes for {session}")

    np.savez(
        out_path,
        depths=depths_y[keep],
        amps=amps[keep],
        times=times[keep],
    )
    log.info(
        "Wrote %s  (depth_range=[%.1f, %.1f]µm  amp_range=[%.2f, %.2f]  "
        "duration=%.1fs)",
        out_path,
        float(depths_y[keep].min()), float(depths_y[keep].max()),
        float(amps[keep].min()),     float(amps[keep].max()),
        float(times[keep].max()),
    )


if __name__ == "__main__":
    main()
