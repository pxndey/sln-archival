"""Config 3 — EXTERNAL drift estimate fed into iblsorter.

Keeps iblsorter's internal DARTsort spike localizer, but replaces the
DREDge drift estimate with one computed externally via spikeinterface
(prep_external_drift.py uses iblsorter's own DREDge defaults so configs 1
and 3 only differ in whose spikes drive the estimate).

Requires outputs/prep/{session}/ext_drift/ to exist.

Usage
-----
    python run_ks_03_ext_drift.py --session dataset1_p1
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import config as cfg
import ks_patches
from _run_ks_core import run_one_session

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True, choices=cfg.SESSIONS)
    p.add_argument("--scratch", default=None)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    motion_dir = cfg.ext_drift_dir(args.session)
    if not motion_dir.exists():
        raise FileNotFoundError(
            f"missing {motion_dir} — run prep_external_drift.py --session "
            f"{args.session} first"
        )
    ks_patches.install_external_drift(motion_dir)

    run_one_session(args.session, "03_ext_drift", args.scratch, args.overwrite)


if __name__ == "__main__":
    main()
