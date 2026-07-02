"""Config 2 — EXTERNAL spike localizer fed into iblsorter.

Replaces iblsorter's DARTsort detector with the monopolar TPCA
localizations from 01_localization's H5 (read via prep_external_loc.py).
KS still runs its internal DREDge drift estimation, but on these external
spikes instead of DARTsort-detected ones.

Requires outputs/prep/{session}/ext_loc.npz to exist (run prep_external_loc.py
first).

Usage
-----
    python run_ks_02_ext_loc.py --session dataset1_p1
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

    npz_path = cfg.ext_loc_npz(args.session)
    if not npz_path.exists():
        raise FileNotFoundError(
            f"missing {npz_path} — run prep_external_loc.py --session "
            f"{args.session} first"
        )
    ks_patches.install_external_localizations(npz_path)

    run_one_session(args.session, "02_ext_loc", args.scratch, args.overwrite)


if __name__ == "__main__":
    main()
