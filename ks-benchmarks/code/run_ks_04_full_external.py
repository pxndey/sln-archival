"""Config 4 — FULLY EXTERNAL: both spike localizations AND drift estimate
are loaded from sidecar files instead of being computed by iblsorter.

This is the script users would invoke when bringing their own algorithms
for both stages. The default sidecar paths point at the prep outputs from
01_localization (via prep_external_loc.py and prep_external_drift.py); to
substitute your own, just write the same-format files at those paths
(see README.md for the exact format).

Requires:
    outputs/prep/{session}/ext_loc.npz
    outputs/prep/{session}/ext_drift/

Usage
-----
    python run_ks_04_full_external.py --session dataset1_p1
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
    p.add_argument("--ext-loc-npz", default=None,
                   help="Override path to ext_loc.npz. Default: cfg.ext_loc_npz(session).")
    p.add_argument("--ext-drift-dir", default=None,
                   help="Override path to ext_drift/. Default: cfg.ext_drift_dir(session).")
    return p.parse_args()


def main():
    args = parse_args()

    npz_path = Path(args.ext_loc_npz) if args.ext_loc_npz else cfg.ext_loc_npz(args.session)
    motion_dir = Path(args.ext_drift_dir) if args.ext_drift_dir else cfg.ext_drift_dir(args.session)
    for p in (npz_path, motion_dir):
        if not p.exists():
            raise FileNotFoundError(
                f"missing prep artifact: {p}.  See README.md for the expected "
                "format if you are providing it manually."
            )

    ks_patches.install_external_localizations(npz_path)
    ks_patches.install_external_drift(motion_dir)

    run_one_session(args.session, "04_full_external",
                    args.scratch, args.overwrite)


if __name__ == "__main__":
    main()
