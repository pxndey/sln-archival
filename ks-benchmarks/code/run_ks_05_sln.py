"""Config 5 — FULL SLN: spike localizations + drift estimate both come from
the SLN+DREDGE co-trained model in 05_proposed/.

Same patches as config 4 (external loc + external drift) but pointed at the
SLN-derived sidecars by default:
    outputs/prep/{session}/ext_loc_sln.npz
    outputs/prep/{session}/ext_drift_sln/

These are produced by prep_sln.py from
/scratch/ap7151/neurips-week/05_proposed/inference/{session}/.

Usage
-----
    python run_ks_05_sln.py --session dataset1_p1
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

    npz_path   = cfg.ext_loc_sln_npz(args.session)
    motion_dir = cfg.ext_drift_sln_dir(args.session)
    for p in (npz_path, motion_dir):
        if not p.exists():
            raise FileNotFoundError(
                f"missing SLN prep artifact: {p} — run prep_sln.py "
                f"--session {args.session} first."
            )

    ks_patches.install_external_localizations(npz_path)
    ks_patches.install_external_drift(motion_dir)

    run_one_session(args.session, "05_sln_full", args.scratch, args.overwrite)


if __name__ == "__main__":
    main()
