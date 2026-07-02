"""Build the SLN sidecars that config 05_sln_full feeds into iblsorter:

  outputs/prep/{session}/ext_loc_sln.npz       (depths, amps, times)
  outputs/prep/{session}/ext_drift_sln/        (SI Motion folder)

Reads from /scratch/ap7151/neurips-week/05_proposed/inference/{session}/
which holds the cached SLN forward pass + the SLN+DREDGE co-trained motion:
  gl_sln_corrected.npy   (N, 3) float32  — motion-corrected (x, y, z) µm
  amplitude.npy          (N,)   float32  — waveform PTP amplitude
  time_s.npy             (N,)   float64  — spike time in seconds
  final_motion.npz       keys: time_bins_s (T,), spatial_bins_um (B,),
                                displacement_y (T, B), delta_x_per_bin (T,)

This is a pure file-shuffle — no model inference, no recording load. Should
finish in seconds per session.

Usage
-----
    python prep_sln.py --session dataset1_p1
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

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


def write_loc(sln_dir: Path, out_npz: Path) -> int:
    gl   = np.load(sln_dir / "gl_sln_corrected.npy")     # (N, 3) float32
    amps = np.load(sln_dir / "amplitude.npy")            # (N,)   float32
    t_s  = np.load(sln_dir / "time_s.npy")               # (N,)   float64

    if not (len(gl) == len(amps) == len(t_s)):
        raise ValueError(
            f"length mismatch: gl={len(gl)}  amps={len(amps)}  t_s={len(t_s)}"
        )

    depths = gl[:, 1].astype(np.float32, copy=False)
    amps   = np.abs(amps).astype(np.float32, copy=False)
    times  = t_s.astype(np.float64, copy=False)

    keep = (
        np.isfinite(depths)
        & np.isfinite(amps)
        & np.isfinite(times)
        & (amps > 0)
    )
    n_in, n_keep = len(depths), int(keep.sum())
    log.info("[loc]  N=%d → %d (drop %d non-finite/zero-amp)",
             n_in, n_keep, n_in - n_keep)
    if n_keep == 0:
        raise RuntimeError(f"no usable spikes in {sln_dir}")

    np.savez(out_npz,
             depths=depths[keep], amps=amps[keep], times=times[keep])
    log.info("[loc]  wrote %s  (depth_range=[%.1f, %.1f]µm  "
             "amp_range=[%.2f, %.2f]  duration=%.1fs)",
             out_npz,
             float(depths[keep].min()), float(depths[keep].max()),
             float(amps[keep].min()),   float(amps[keep].max()),
             float(times[keep].max()))
    return n_keep


def write_drift(sln_dir: Path, out_dir: Path) -> tuple[int, int]:
    """Convert final_motion.npz → SI Motion folder format. The SLN motion
    keys (time_bins_s, spatial_bins_um, displacement_y) map 1:1 onto the
    SI Motion sidecars (temporal_bins_s_seg0, spatial_bins_um, displacement_seg0)."""
    pkg = np.load(sln_dir / "final_motion.npz")
    time_bins_s    = np.asarray(pkg["time_bins_s"],    dtype=np.float64)
    spatial_bins_um = np.asarray(pkg["spatial_bins_um"], dtype=np.float64)
    displacement_y  = np.asarray(pkg["displacement_y"],  dtype=np.float32)

    if displacement_y.shape != (time_bins_s.shape[0], spatial_bins_um.shape[0]):
        raise ValueError(
            f"shape mismatch: displacement_y={displacement_y.shape} vs "
            f"(T={time_bins_s.shape[0]}, B={spatial_bins_um.shape[0]})"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "displacement_seg0.npy",    displacement_y)
    np.save(out_dir / "temporal_bins_s_seg0.npy", time_bins_s)
    np.save(out_dir / "spatial_bins_um.npy",      spatial_bins_um)
    info = {
        "version": "0.104.1",
        "dev_mode": True,
        "object": "Motion",
        "num_segments": 1,
        "direction": "y",
        "interpolation_method": "linear",
    }
    with open(out_dir / "spikeinterface_info.json", "w") as f:
        json.dump(info, f, indent=4)
    log.info("[drift] wrote %s  (T=%d, B=%d, disp_range=[%.2f, %.2f]µm)",
             out_dir, time_bins_s.shape[0], spatial_bins_um.shape[0],
             float(displacement_y.min()), float(displacement_y.max()))
    return time_bins_s.shape[0], spatial_bins_um.shape[0]


def main():
    args = parse_args()
    session = args.session

    sln_dir = cfg.sln_inference_dir(session)
    if not sln_dir.exists():
        raise FileNotFoundError(
            f"SLN inference cache missing: {sln_dir} — re-run "
            f"05_proposed/code/cache_inference.py for {session} first."
        )

    out_npz   = cfg.ext_loc_sln_npz(session)
    out_drift = cfg.ext_drift_sln_dir(session)

    if out_npz.exists() and not args.overwrite:
        raise FileExistsError(f"{out_npz} exists; pass --overwrite to replace.")
    if out_drift.exists() and not args.overwrite:
        raise FileExistsError(f"{out_drift} exists; pass --overwrite to replace.")
    out_npz.parent.mkdir(parents=True, exist_ok=True)

    log.info("=" * 60)
    log.info("prep_sln  |  %s", session)
    log.info("  SLN dir   = %s", sln_dir)
    log.info("  loc npz   = %s", out_npz)
    log.info("  drift dir = %s", out_drift)
    log.info("=" * 60)

    n_spikes = write_loc(sln_dir, out_npz)
    T, B     = write_drift(sln_dir, out_drift)
    log.info("DONE  |  %s  N=%d  motion grid=%d×%d", session, n_spikes, T, B)


if __name__ == "__main__":
    main()
