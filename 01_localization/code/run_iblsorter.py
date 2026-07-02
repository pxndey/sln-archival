"""
Dataset-agnostic Kilosort 2.5 (iblsorter) wrapper.

For any session in cfg.SESSIONS:
  1. Resolve raw .bin / .cbin via cfg.raw_bin_path(session).
  2. Pre-stage the binary + sidecars to $SLURM_TMPDIR (local NVMe) so the
     GPU isn't stalled on GPFS reads during template matching.
  3. Symlink-into-tmpdir if the session lives in a multi-probe directory
     (Steinmetz dual-probe — see build_session_h5_detect.py:66).
  4. Build IBL KS2.5 params; force nblocks=0 and perform_drift_registration=False
     (drift correction disabled per project decision).
  5. Run run_spike_sorting_ibl into a $SLURM_TMPDIR/output dir, then copy the
     phy-style outputs to cfg.iblsorter_ks_dir(session) on GPFS.

Usage
-----
    python run_iblsorter.py --session dataset1_p1
"""
from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
import time
from pathlib import Path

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
    p.add_argument("--scratch", default=None,
                   help="Local NVMe scratch dir. Default: $SLURM_TMPDIR or /tmp.")
    p.add_argument("--overwrite", action="store_true",
                   help="Wipe existing iblsorter_ks_dir before sorting.")
    return p.parse_args()


def local_scratch(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    if "SLURM_TMPDIR" in os.environ:
        return Path(os.environ["SLURM_TMPDIR"])
    return Path("/tmp")


def stage_bin(session: str, dst_dir: Path) -> Path:
    """Copy the session's .bin (or .cbin + .ch) and .meta into ``dst_dir``.

    For Steinmetz dual-probe dirs we only copy the chosen probe's files —
    the other probe's .bin is left behind, which is exactly the
    SI-stream-collision dodge that build_session_h5_detect.stage_probe_into_tmpdir
    achieves with symlinks.
    """
    src = cfg.raw_bin_path(session)
    src_dir = src.parent
    stem = src.name.removesuffix(".bin").removesuffix(".cbin")
    sidecars = sorted(src_dir.glob(f"{stem}.*"))
    log.info("Staging %d sidecar(s) for %s into %s", len(sidecars), session, dst_dir)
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


def run_sort(staged_bin: Path, scratch_dir: Path, output_dir: Path):
    """Invoke iblsorter with drift correction disabled (nblocks=0)."""
    from iblsorter.ibl import run_spike_sorting_ibl, ibl_pykilosort_params

    log.info("Building iblsorter params for %s", staged_bin.name)
    params = ibl_pykilosort_params(staged_bin)

    # Drift correction OFF — project decision.
    params.nblocks = 0
    params.perform_drift_registration = False
    params.save_drift_estimates = False
    params.save_drift_spike_detections = False

    log.info(
        "iblsorter run start  |  bin=%s  scratch=%s  out=%s\n"
        "  NP=%d  nblocks=%d  perform_drift_registration=%s  Th=%s  spkTh=%s",
        staged_bin, scratch_dir, output_dir,
        params.probe.neuropixel_version, params.nblocks,
        params.perform_drift_registration, params.Th, params.spkTh,
    )

    t0 = time.time()
    run_spike_sorting_ibl(
        staged_bin,
        scratch_dir=scratch_dir,
        ks_output_dir=output_dir,
        params=params,
        delete=True,
    )
    log.info("iblsorter run done  |  wall=%.1f min", (time.time() - t0) / 60)


def publish_outputs(staged_output: Path, final_dir: Path, *, overwrite: bool):
    """Move staged output (on local NVMe) to its final location on GPFS."""
    if final_dir.exists():
        if overwrite:
            log.info("--overwrite: removing existing %s", final_dir)
            shutil.rmtree(final_dir)
        else:
            raise FileExistsError(
                f"{final_dir} already exists. Pass --overwrite to clobber."
            )
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    log.info("Copying staged output  →  %s", final_dir)
    t0 = time.time()
    shutil.copytree(staged_output, final_dir)
    log.info("  done in %.1f s  |  size=%s",
             time.time() - t0,
             _human_du(final_dir))


def _human_du(p: Path) -> str:
    n = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def main():
    args = parse_args()
    session = args.session

    log.info("=" * 60)
    log.info("run_iblsorter  |  %s", session)
    log.info("=" * 60)

    final_dir = cfg.iblsorter_ks_dir(session)
    if final_dir.exists() and not args.overwrite:
        log.info("Output exists: %s — skipping (use --overwrite to redo).", final_dir)
        return

    scratch_root = local_scratch(args.scratch)
    job_root = scratch_root / f"iblsorter_{session}"
    stage_dir = job_root / "stage"
    work_dir = job_root / "work"
    output_dir = job_root / "output"
    job_root.mkdir(parents=True, exist_ok=True)

    staged_bin = stage_bin(session, stage_dir)

    try:
        run_sort(staged_bin, scratch_dir=work_dir, output_dir=output_dir)
        publish_outputs(output_dir, final_dir, overwrite=args.overwrite)
    finally:
        # Best-effort cleanup of local NVMe; SLURM auto-clears $SLURM_TMPDIR
        # on job exit anyway.
        for d in (work_dir, stage_dir, output_dir):
            try:
                shutil.rmtree(d, ignore_errors=True)
            except Exception:
                pass

    log.info("DONE  |  %s  →  %s", session, final_dir)


if __name__ == "__main__":
    main()
