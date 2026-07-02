"""Config 1 — STOCK iblsorter (KS2.5).

Runs run_spike_sorting_ibl with iblsorter defaults:
  - Internal DARTsort spike detection + monopolar localization
  - Internal DREDge non-rigid drift estimation (nblocks=5)

Usage
-----
    python run_ks_01_stock.py --session dataset1_p1
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import config as cfg
from _run_ks_core import run_one_session

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True, choices=cfg.SESSIONS)
    p.add_argument("--scratch", default=None,
                   help="Local NVMe scratch dir. Default: $SLURM_TMPDIR or /tmp.")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    run_one_session(args.session, "01_stock", args.scratch, args.overwrite)


if __name__ == "__main__":
    main()
