"""
Bombcell curation wrapper for one (config × session) of the ks-benchmarks
pipeline.

Looks up the KS output dir via cfg.bench_out_dir(config_name, session) — or
takes an explicit --ks-dir override. Loads bombcell defaults + applies the
canonical threshold dict from code/bombcell_thresholds.json (snapshot of
AL032/AL036's settings, kept identical across configs so curation is
comparable). Writes qMetrics/ + cluster_group.tsv next to the KS output.

Usage
-----
    python run_bombcell.py --session dataset1_p1 --config-name 01_stock
    python run_bombcell.py --session dataset1_p1 --ks-dir /path/to/ks/dir
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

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
    p.add_argument("--config-name", default=None, choices=cfg.CONFIG_NAMES,
                   help="Bench config (01_stock | 02_ext_loc | …). "
                        "Resolves to cfg.bench_out_dir(config_name, session). "
                        "Mutually exclusive with --ks-dir.")
    p.add_argument("--ks-dir", default=None,
                   help="Explicit KS output dir; overrides --config-name.")
    p.add_argument("--thresholds", default=str(cfg.BOMBCELL_THRESHOLDS_JSON),
                   help="Path to bombcell threshold JSON. Default: AL032/AL036 snapshot.")
    p.add_argument("--overwrite", action="store_true",
                   help="Wipe existing qMetrics/ before running.")
    args = p.parse_args()
    if args.ks_dir is None and args.config_name is None:
        p.error("must pass --config-name or --ks-dir")
    return args


def load_thresholds(path: Path) -> dict:
    with open(path) as f:
        d = json.load(f)
    d.pop("_doc", None)
    return d


# Keys that bombcell-py auto-derives from other params at init (e.g. tauR_values
# is computed from tauR_valuesMin/Max/Step). Overriding the inputs after init
# leaves the derived array stale, so downstream code path
# (get_all_quality_metrics) gets a shape mismatch. Skip them entirely; the
# bombcell-py default of single tauR=0.002 is the canonical 2 ms refractory.
SKIP_OVERRIDE_KEYS = {
    "tauR_valuesMin",
    "tauR_valuesMax",
    "tauR_valuesStep",
}


def apply_threshold_overrides(param: dict, overrides: dict) -> dict:
    """Apply our canonical threshold dict on top of bombcell's defaults.

    Only override keys that already exist in ``param``; cast each override to
    the type of the existing default value so int-valued knobs (n_spikes_to_extract,
    waveform_baseline_window_*, etc.) don't get clobbered with float64s loaded
    from the parquet-derived JSON snapshot.
    """
    unknown, casted, skipped = [], [], []
    for k, v in overrides.items():
        if k in SKIP_OVERRIDE_KEYS:
            skipped.append(k)
            continue
        if k not in param:
            unknown.append(k)
            continue
        cur = param[k]
        if v is None:
            param[k] = None
            continue
        if isinstance(cur, bool):
            param[k] = bool(v)
        elif isinstance(cur, int) and not isinstance(cur, bool):
            new = int(v)
            if float(new) != float(v):
                log.warning("Override %s=%s would lose precision casting to int (default %s); using int %d",
                            k, v, cur, new)
            param[k] = new
            casted.append(k)
        elif isinstance(cur, float):
            param[k] = float(v)
        else:
            param[k] = v
    if unknown:
        log.info("Threshold keys not in bombcell-py defaults (skipped — MATLAB-only): %s", unknown)
    if skipped:
        log.info("Threshold keys explicitly skipped (auto-derived in bombcell-py): %s", skipped)
    if casted:
        log.info("Cast %d override(s) to int to match bombcell defaults", len(casted))
    return param


def summarize_bombcell(qmetrics_dir: Path, ks_dir: Path):
    qm_parquet = qmetrics_dir / "templates._bc_qMetrics.parquet"
    cluster_group = ks_dir / "cluster_group.tsv"
    log.info("=== bombcell summary ===")
    if qm_parquet.exists():
        qm = pd.read_parquet(qm_parquet)
        log.info("templates._bc_qMetrics.parquet  shape=%s  cols=%d",
                 qm.shape, len(qm.columns))
    else:
        log.warning("MISSING %s", qm_parquet)
    if cluster_group.exists():
        cg = pd.read_csv(cluster_group, sep="\t")
        if "group" in cg.columns:
            counts = cg["group"].value_counts().to_dict()
            log.info("cluster_group.tsv  total=%d  %s", len(cg), counts)
        else:
            log.warning("cluster_group.tsv has no 'group' column: %s", cg.columns.tolist())
    else:
        log.warning("MISSING %s", cluster_group)


def find_meta_file(ks_dir: Path, session: str) -> Path:
    """bombcell needs the .meta to read gain / spikeglx params. Use the original
    one (next to the .bin) since the staged-bin tmpdir is gone after sort."""
    bin_path = cfg.raw_bin_path(session)
    meta = bin_path.with_suffix(".meta")
    assert meta.exists(), f"missing .meta for {session}: {meta}"
    return meta


def compute_gain_to_uV(bin_path: Path) -> float:
    """Compute uV/bit conversion via spikeglx.Reader (same path iblsorter uses).

    Bombcell's get_gain_spikeglx looks for `imChan0apGain` in the .meta, which
    isn't present in the older Cortex Lab SpikeGLX format (Steinmetz, AL032,
    AL036). spikeglx.Reader parses the imroTbl's per-channel gain field and
    handles both formats, so we feed bombcell the value directly.
    """
    import spikeglx
    sr = spikeglx.Reader(str(bin_path))
    return float(sr.sample2volts[0] * 1e6)


def main():
    args = parse_args()
    session = args.session

    ks_dir = Path(args.ks_dir) if args.ks_dir else cfg.bench_out_dir(args.config_name, session)
    qmetrics_dir = ks_dir / "qMetrics"
    thresholds_path = Path(args.thresholds)

    log.info("=" * 60)
    log.info("run_bombcell  |  %s", session)
    log.info("  ks_dir       = %s", ks_dir)
    log.info("  qMetrics_dir = %s", qmetrics_dir)
    log.info("  thresholds   = %s", thresholds_path)
    log.info("=" * 60)

    if not ks_dir.exists():
        raise FileNotFoundError(f"KS dir missing: {ks_dir}. Run iblsorter first.")

    if qmetrics_dir.exists() and not args.overwrite:
        log.info("qMetrics/ exists — re-running anyway (bombcell rewrites in place).")
    elif qmetrics_dir.exists() and args.overwrite:
        import shutil
        log.info("--overwrite: removing %s", qmetrics_dir)
        shutil.rmtree(qmetrics_dir)

    overrides = load_thresholds(thresholds_path)
    log.info("Loaded %d threshold overrides from %s", len(overrides), thresholds_path)

    import bombcell

    raw_file = cfg.raw_bin_path(session)
    meta_file = find_meta_file(ks_dir, session)

    gain_to_uV = compute_gain_to_uV(raw_file)
    log.info("Computed gain_to_uV via spikeglx.Reader: %.6f µV/bit", gain_to_uV)

    log.info("Building bombcell default parameters")
    param = bombcell.get_default_parameters(
        kilosort_path=str(ks_dir),
        raw_file=str(raw_file),
        kilosort_version=2.5,
        meta_file=str(meta_file),
        gain_to_uV=gain_to_uV,
    )
    log.info("Default param has %d keys", len(param))

    param = apply_threshold_overrides(param, overrides)

    log.info("Running bombcell.run_bombcell …")
    t0 = time.time()
    bombcell.run_bombcell(
        ks_dir=str(ks_dir),
        save_path=str(qmetrics_dir),
        param=param,
        save_figures=False,
        return_figures=False,
    )
    log.info("bombcell done  |  wall=%.1f min", (time.time() - t0) / 60)

    summarize_bombcell(qmetrics_dir, ks_dir)
    log.info("DONE  |  %s", session)


if __name__ == "__main__":
    main()
