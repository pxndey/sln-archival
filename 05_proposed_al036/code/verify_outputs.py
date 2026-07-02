"""Verify per-chain outputs across all (session, shank) chains for AL036.

Walks all 60 chains, checks that every expected artifact exists and has
non-zero size. Prints a PASS/FAIL summary; exits 0 if all OK, 1 otherwise.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path("/scratch/ap7151/neurips-week/05_proposed_al036")

SESSIONS = [
    "AL036_2020-02-14", "AL036_2020-02-20", "AL036_2020-02-24",
    "AL036_2020-02-25", "AL036_2020-02-27", "AL036_2020-03-05",
    "AL036_2020-03-11", "AL036_2020-03-19", "AL036_2020-03-31",
    "AL036_2020-04-15", "AL036_2020-05-15", "AL036_2020-06-03",
    "AL036_2020-07-01", "AL036_2020-08-04", "AL036_2020-08-05",
]
SHANKS = (0, 1, 2, 3)

REQUIRED = {
    "centroid_stats": [
        "centroid_stats__{stem}.json",
    ],
    "splits": [
        "splits/{stem}/train.npy",
        "splits/{stem}/val.npy",
        "splits/{stem}/test.npy",
        "splits/{stem}/meta.json",
    ],
    "localizer": [
        "runs/raw2tpca_{stem}/best_model.pt",
        "runs/raw2tpca_{stem}/last_model.pt",
        "runs/raw2tpca_{stem}/config.json",
        "runs/raw2tpca_{stem}/metrics_train.csv",
        "runs/raw2tpca_{stem}/metrics_val.csv",
        "runs/raw2tpca_{stem}/metrics_test.csv",
    ],
    "ssl": [
        "runs/sln_dredge_{stem}/sln_best.pt",
        "runs/sln_dredge_{stem}/sln_last.pt",
        "runs/sln_dredge_{stem}/history.csv",
        "runs/sln_dredge_{stem}/config.json",
        "runs/sln_dredge_{stem}/final_motion.npz",
    ],
    "inference": [
        "inference/{stem}/gl_raw.npy",
        "inference/{stem}/gl_sln.npy",
        "inference/{stem}/gl_sln_corrected.npy",
        "inference/{stem}/time_s.npy",
        "inference/{stem}/amplitude.npy",
        "inference/{stem}/peak_channel.npy",
        "inference/{stem}/bin_id.npy",
        "inference/{stem}/manifest.json",
        "inference/{stem}/final_motion.npz",
    ],
    "plots": [
        "figs/sln_dredge_{stem}/raster_top_bottom.png",
        "figs/sln_dredge_{stem}/entropy_timeseries.png",
    ],
    "compare": [
        "figs/sln_dredge_{stem}/comparison/acceptance.json",
        "figs/sln_dredge_{stem}/comparison/raw/raster.png",
        "figs/sln_dredge_{stem}/comparison/raw/pairwise_corr.png",
        "figs/sln_dredge_{stem}/comparison/raw/pairwise_corr.npy",
        "figs/sln_dredge_{stem}/comparison/raw/entropy_timeseries.png",
        "figs/sln_dredge_{stem}/comparison/mp_dredge/raster.png",
        "figs/sln_dredge_{stem}/comparison/mp_dredge/pairwise_corr.png",
        "figs/sln_dredge_{stem}/comparison/mp_dredge/pairwise_corr.npy",
        "figs/sln_dredge_{stem}/comparison/mp_dredge/entropy_timeseries.png",
        "figs/sln_dredge_{stem}/comparison/sln_iter/raster.png",
        "figs/sln_dredge_{stem}/comparison/sln_iter/pairwise_corr.png",
        "figs/sln_dredge_{stem}/comparison/sln_iter/pairwise_corr.npy",
        "figs/sln_dredge_{stem}/comparison/sln_iter/entropy_timeseries.png",
    ],
}


def check_chain(stem: str) -> tuple[bool, list[str], dict]:
    missing: list[str] = []
    sizes: dict[str, int] = {}
    for stage, paths in REQUIRED.items():
        for tpl in paths:
            p = ROOT / tpl.format(stem=stem)
            if not p.exists():
                missing.append(f"{stage}: {p}")
                continue
            sz = p.stat().st_size
            if sz == 0:
                missing.append(f"{stage} (empty): {p}")
                continue
            sizes[str(p.relative_to(ROOT))] = sz
    return (len(missing) == 0), missing, sizes


def main():
    chains = [f"{s}_s{k}" for s in SESSIONS for k in SHANKS]
    n_total = len(chains)
    n_pass = 0
    failures: dict[str, list[str]] = {}
    val_rho_summary: list[tuple[str, float]] = []

    print(f"=== verifying {n_total} chains under {ROOT} ===")
    for stem in chains:
        ok, missing, _sizes = check_chain(stem)
        if ok:
            n_pass += 1
            try:
                manifest = json.loads(
                    (ROOT / f"inference/{stem}/manifest.json").read_text())
                val_rho_summary.append(
                    (stem, float(manifest.get("ckpt_val_rho", float("nan")))))
            except Exception:
                pass
        else:
            failures[stem] = missing

    print(f"\n=== summary ===")
    print(f"PASS: {n_pass} / {n_total}")
    print(f"FAIL: {len(failures)} / {n_total}")
    if failures:
        print("\n--- failed chains ---")
        for stem, miss in sorted(failures.items()):
            print(f"\n  {stem}:")
            for m in miss[:8]:
                print(f"    {m}")
            if len(miss) > 8:
                print(f"    ... +{len(miss) - 8} more")

    if val_rho_summary:
        rhos = sorted(val_rho_summary, key=lambda r: r[1])
        print(f"\n--- ckpt_val_rho across {len(rhos)} chains ---")
        print(f"  worst:  {rhos[0][0]} = {rhos[0][1]:.4f}")
        print(f"  median: {rhos[len(rhos)//2][0]} = {rhos[len(rhos)//2][1]:.4f}")
        print(f"  best:   {rhos[-1][0]} = {rhos[-1][1]:.4f}")
        rho_vals = [r[1] for r in rhos]
        print(f"  mean = {sum(rho_vals)/len(rho_vals):.4f}, "
              f"min = {min(rho_vals):.4f}, max = {max(rho_vals):.4f}")

    sys.exit(0 if n_pass == n_total else 1)


if __name__ == "__main__":
    main()
