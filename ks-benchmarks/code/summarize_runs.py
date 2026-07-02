"""Per-session summary CSV: rows = sort method, columns = sort metrics.

For each session in cfg.SESSIONS_EXTRA_MOTION, reads the 4 KS sort outputs
under outputs/{config}/{session}/ + the bombcell cluster_group.tsv, and
writes outputs/summary/{session}.csv with one row per config.

Also writes outputs/summary/all.csv with every row from every session.

Columns:
    config          — sort config name (01_stock, 02_ext_loc, ...)
    session         — redundant copy of session name (helps when concatenating)
    status          — 'ok' if spike_times.npy exists, 'missing' otherwise
    n_spikes        — total detected spike count from KS
    duration_s      — recording duration (max spike time / fs)
    spike_rate_hz   — n_spikes / duration_s
    n_units         — number of unique cluster IDs in spike_clusters.npy
    n_good          — bombcell good count
    n_mua           — bombcell mua count
    n_noise         — bombcell noise count
    n_unassigned    — clusters not in cluster_group.tsv (rare; unknown to bombcell)

Run inline (CPU, ~seconds):
    singularity exec --overlay /scratch/ap7151/envs/pytorch.ext3:ro \\
        /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \\
        /bin/bash -c "source /ext3/env.sh && python3 \\
        /scratch/ap7151/neurips-week/ks-benchmarks/code/summarize_runs.py"
"""
from __future__ import annotations

import logging
import sys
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

OUT_DIR = cfg.OUTPUTS_ROOT / "summary"

COLUMNS = [
    "config", "session", "status",
    "n_spikes", "duration_s", "spike_rate_hz",
    "n_units", "n_good", "n_mua", "n_noise", "n_unassigned",
]


def summarize(config_name: str, session: str) -> dict:
    row = {"config": config_name, "session": session}
    ks_dir = cfg.bench_out_dir(config_name, session)
    spike_times_p    = ks_dir / "spike_times.npy"
    spike_clusters_p = ks_dir / "spike_clusters.npy"
    cluster_group_p  = ks_dir / "cluster_group.tsv"

    if not spike_times_p.exists():
        row["status"] = "missing"
        for k in ("n_spikes", "duration_s", "spike_rate_hz",
                  "n_units", "n_good", "n_mua", "n_noise", "n_unassigned"):
            row[k] = pd.NA
        return row

    spike_times    = np.load(spike_times_p).astype(np.int64).ravel()
    spike_clusters = np.load(spike_clusters_p).astype(np.int64).ravel()
    n_spikes = int(len(spike_times))
    duration_s = float(spike_times.max() / cfg.FS) if n_spikes else 0.0
    n_units = int(np.unique(spike_clusters).size)

    n_good = n_mua = n_noise = n_unassigned = 0
    if cluster_group_p.exists():
        cg = pd.read_csv(cluster_group_p, sep="\t")
        if "cluster_id" in cg.columns and "group" in cg.columns:
            cluster_ids_in_data = set(np.unique(spike_clusters).tolist())
            cg_known = cg[cg["cluster_id"].isin(cluster_ids_in_data)]
            counts = cg_known["group"].astype(str).value_counts().to_dict()
            n_good  = int(counts.get("good",  0))
            n_mua   = int(counts.get("mua",   0))
            n_noise = int(counts.get("noise", 0))
            n_unassigned = int(n_units - (n_good + n_mua + n_noise))
        else:
            n_unassigned = n_units
    else:
        n_unassigned = n_units

    row.update({
        "status": "ok",
        "n_spikes": n_spikes,
        "duration_s": round(duration_s, 2),
        "spike_rate_hz": round(n_spikes / duration_s, 2) if duration_s else 0.0,
        "n_units": n_units,
        "n_good": n_good,
        "n_mua": n_mua,
        "n_noise": n_noise,
        "n_unassigned": n_unassigned,
    })
    return row


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for session in cfg.SESSIONS:
        rows = [summarize(c, session) for c in cfg.CONFIG_NAMES]
        df = pd.DataFrame(rows, columns=COLUMNS)
        out = OUT_DIR / f"{session}.csv"
        df.to_csv(out, index=False)
        log.info("[%s] wrote %s", session, out)
        for r in rows:
            log.info(
                "    %-15s status=%-7s n_spikes=%10s n_units=%5s good/mua/noise/?=%s/%s/%s/%s",
                r["config"], r["status"],
                r.get("n_spikes", "—"), r.get("n_units", "—"),
                r.get("n_good", "—"), r.get("n_mua", "—"),
                r.get("n_noise", "—"), r.get("n_unassigned", "—"),
            )
        all_rows.extend(rows)

    all_df = pd.DataFrame(all_rows, columns=COLUMNS)
    all_out = OUT_DIR / "all.csv"
    all_df.to_csv(all_out, index=False)
    log.info("wrote %s (%d rows: %d sessions × %d configs)",
             all_out, len(all_df), len(cfg.SESSIONS), len(cfg.CONFIG_NAMES))


if __name__ == "__main__":
    main()
