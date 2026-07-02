"""Shared core for the 4 ks-benchmark configs.

Each config wrapper imports `run_one_session(session, config_name, scratch,
overwrite)` and decides which patches to install before calling it.

Mirrors the structure of 01_localization/code/run_iblsorter.py:
  - Stage raw .bin/.cbin sidecars to local NVMe ($SLURM_TMPDIR) so the GPU
    isn't stalled on GPFS reads during template matching.
  - Build IBL KS2.5 params with **drift correction ON** (nblocks=5,
    perform_drift_registration=True). This differs from 01_localization
    which forces drift OFF.
  - Run run_spike_sorting_ibl into a scratch dir, then copy the phy-style
    outputs to cfg.bench_out_dir(config_name, session).
"""
from __future__ import annotations

import logging
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import config as cfg

log = logging.getLogger(__name__)


def local_scratch(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    if "SLURM_TMPDIR" in os.environ:
        return Path(os.environ["SLURM_TMPDIR"])
    return Path("/tmp")


def stage_bin(session: str, dst_dir: Path) -> Path:
    """Copy the session's .bin (+ sidecars) into ``dst_dir``."""
    src = cfg.raw_bin_path(session)
    src_dir = src.parent
    stem = src.name.removesuffix(".bin").removesuffix(".cbin")
    sidecars = sorted(src_dir.glob(f"{stem}.*"))
    log.info("Staging %d sidecar(s) for %s into %s",
             len(sidecars), session, dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for f in sidecars:
        out = dst_dir / f.name
        if out.exists():
            continue
        log.info("  cp %s  (%.1f GB)", f.name, f.stat().st_size / 1e9)
        t0 = time.time()
        shutil.copy(f, out)
        log.info("    done in %.1f s", time.time() - t0)
    return dst_dir / src.name


def build_params(staged_bin: Path):
    """Build iblsorter params with drift correction ON. nblocks=5, the IBL /
    KS2.5 default for non-rigid drift correction. Other params left at IBL
    defaults so configs are reproducible from the params class alone."""
    from iblsorter.ibl import ibl_pykilosort_params

    params = ibl_pykilosort_params(staged_bin)
    params.nblocks = 5
    params.perform_drift_registration = True
    params.save_drift_estimates = False
    params.save_drift_spike_detections = False
    return params


def run_sort(staged_bin: Path, scratch_dir: Path, output_dir: Path):
    from iblsorter.ibl import run_spike_sorting_ibl

    params = build_params(staged_bin)
    log.info(
        "iblsorter run start  |  bin=%s  scratch=%s  out=%s\n"
        "  NP=%d  nblocks=%d  perform_drift_registration=%s  Th=%s  spkTh=%s",
        staged_bin.name, scratch_dir, output_dir,
        params.n_channels, params.nblocks,
        params.perform_drift_registration, params.Th, params.spkTh,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    run_spike_sorting_ibl(
        bin_file=str(staged_bin),
        scratch_dir=scratch_dir,
        ks_output_dir=output_dir,
        params=params,
        delete=True,
    )
    log.info("iblsorter run done in %.1f min", (time.time() - t0) / 60)


def run_one_session(session: str, config_name: str,
                    scratch: str | None, overwrite: bool):
    # Apply the SI/dartsort version compat shim for every KS config — even
    # 01_stock needs it since iblsorter's dartsort_detector hits the
    # `_recording_segments` access regardless of which patches we install.
    import ks_patches
    ks_patches.install_si_compat_for_dartsort()

    out_dir = cfg.bench_out_dir(config_name, session)
    if out_dir.exists():
        if overwrite:
            log.info("--overwrite: removing %s", out_dir)
            shutil.rmtree(out_dir)
        else:
            existing = sorted(out_dir.iterdir()) if out_dir.exists() else []
            if existing:
                raise FileExistsError(
                    f"{out_dir} non-empty ({len(existing)} entries); "
                    "pass --overwrite to replace."
                )

    scratch_root = local_scratch(scratch)
    stage_dir = scratch_root / f"ksbench_{config_name}_{session}_stage"
    work_dir  = scratch_root / f"ksbench_{config_name}_{session}_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    staged_bin = stage_bin(session, stage_dir)
    run_sort(staged_bin, work_dir, out_dir)

    log.info("DONE  |  %s | %s → %s", config_name, session, out_dir)
