"""Compose within-recording + cross-recording translations into bin_to_global.

For each recording r and each 1 s bin k, emit a single (tx, ty) translation
that maps the spike cloud of (r, k) into the reference recording's bin 0
frame:

    tx_global[r, k] = tx_within[r, k] + tx_cross[r → ref]
    ty_global[r, k] = ty_within[r, k] + ty_cross[r → ref]

Inputs:
  --within-root        e.g. results/within/  (one subdir per recording stem,
                       each containing icp_anchor_metrics.csv)
  --cross-csv          results/cross/cross_recording_alignment.csv
  --out                results/composed/bin_to_global.csv

The reference recording itself gets tx_cross = ty_cross = 0 (so
tx_global == tx_within for the reference).

Schema of bin_to_global.csv:
  recording_h5, recording_stem, bin,
  tx_within_um, ty_within_um, rmse_within_um,
  tx_cross_um,  ty_cross_um,  rmse_cross_um,
  tx_um_to_global, ty_um_to_global
"""
from __future__ import annotations

import argparse, csv, sys
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--within-root", required=True, type=Path,
                    help="dir holding <recording_stem>/icp_anchor_metrics.csv")
    ap.add_argument("--cross-csv", required=True, type=Path,
                    help="cross_recording_alignment.csv from icp_cross_recording.py")
    ap.add_argument("--out", required=True, type=Path,
                    help="output bin_to_global.csv path")
    args = ap.parse_args()

    cross = pd.read_csv(args.cross_csv)
    if "other_h5" not in cross.columns:
        sys.exit(f"unexpected schema in {args.cross_csv}: cols={list(cross.columns)}")
    cross["recording_stem"] = cross["other_h5"].apply(lambda p: Path(p).stem)
    cross_idx = cross.set_index("recording_stem")

    rows_out = []
    sub_dirs = sorted(p for p in args.within_root.iterdir() if p.is_dir())
    if not sub_dirs:
        sys.exit(f"no recording subdirs found under {args.within_root}")

    for sub in sub_dirs:
        stem = sub.name
        anchor_csv = sub / "icp_anchor_metrics.csv"
        if not anchor_csv.exists():
            print(f"  SKIP {stem}: missing {anchor_csv.name}", flush=True)
            continue
        within = pd.read_csv(anchor_csv)
        if stem not in cross_idx.index:
            print(f"  SKIP {stem}: no row in cross-recording CSV", flush=True)
            continue
        c = cross_idx.loc[stem]
        recording_h5 = c["other_h5"]
        tx_c = float(c["tx_um"])
        ty_c = float(c["ty_um"])
        rmse_c = float(c["rmse_um"])
        for _, w in within.iterrows():
            tx_w = float(w["tx_um"])
            ty_w = float(w["ty_um"])
            rmse_w = float(w["rmse_um"])
            rows_out.append({
                "recording_h5": recording_h5,
                "recording_stem": stem,
                "bin": int(w["session"]),
                "tx_within_um": tx_w,
                "ty_within_um": ty_w,
                "rmse_within_um": rmse_w,
                "tx_cross_um": tx_c,
                "ty_cross_um": ty_c,
                "rmse_cross_um": rmse_c,
                "tx_um_to_global": tx_w + tx_c,
                "ty_um_to_global": ty_w + ty_c,
            })
        print(f"  {stem}: {len(within)} bins composed "
              f"(cross Δy={ty_c:+.2f}µm)", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not rows_out:
        sys.exit("no rows composed; nothing written")
    cols = list(rows_out[0].keys())
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows_out)
    print(f"wrote {args.out}  ({len(rows_out):,} rows)", flush=True)


if __name__ == "__main__":
    main()
