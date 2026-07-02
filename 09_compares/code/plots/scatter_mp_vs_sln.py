"""1x3 scatter: MP+DREDGE vs SLN+DREDGE windowed pairwise NCC.

For every session/shank we extract two numbers, both computed via
pairwise NCC of time-binned spike-density histograms (windowed):

  x = rho_mp_dredge — using the MP+DREDGE drift correction
  y = rho_sln_iter  — using the SLN+DREDGE drift correction

Sources (per dataset family):

  AL036, ZigZag — `comparison/acceptance.json::per_method.{mp,sln}.rho_mean_windowed`
  AL032         — `runs/<sess>/history.csv` first row (k=0, epoch=0) = MP+DREDGE
                  init validation rho, last row = SLN+DREDGE converged val rho

A dashed y = x line is drawn in every panel; titles, xticks, yticks
are stripped.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------- paths ----
AL032_RUNS  = Path("/scratch/tjv235/lab_research/zigzag/al032_pipeline/per_session_xy_aware/runs")
AL036_FIGS  = Path("/scratch/ap7151/neurips-week/05_proposed_al036/figs")
ZIGZAG_FIGS = Path("/scratch/ap7151/neurips-week/05_proposed/figs")

# ---------------------------------------------------------------- colors ----
SHANK_COLOR = {  # AL036 NP2.0 4-shank
    "s0": "#1f77b4",  # blue
    "s1": "#ff7f0e",  # orange
    "s2": "#2ca02c",  # green
    "s3": "#d62728",  # red
}
PROBE_COLOR = {  # ZigZag
    "NP1.0": "#9467bd",  # purple
    "NP2.0": "#17becf",  # teal
}
AL032_COLOR = "#555555"


# -------------------------------------------------------------- AL032 ----
def _read_history(history_csv: Path) -> tuple[float, float]:
    rows = []
    with history_csv.open() as f:
        for row in csv.DictReader(f):
            rows.append(row)
    if not rows:
        return float("nan"), float("nan")
    rho_mp = float(rows[0]["rho_val"])
    rho_sln = float(rows[-1]["rho_val"])
    return rho_mp, rho_sln


def gather_al032():
    rows = []
    for sess_dir in sorted(AL032_RUNS.iterdir()):
        if not sess_dir.is_dir() or sess_dir.name.startswith("smoke"):
            continue
        history = sess_dir / "history.csv"
        if not history.exists():
            continue
        rho_mp, rho_sln = _read_history(history)
        rows.append(dict(
            session=sess_dir.name, shank=None, probe="NP1.0",
            color=AL032_COLOR, rho_mp=rho_mp, rho_sln=rho_sln,
        ))
    return rows


# -------------------------------------------------- AL036 / ZigZag ----
def _read_acceptance(path: Path) -> tuple[float, float]:
    with path.open() as f:
        d = json.load(f)
    pm = d["per_method"]
    return (
        float(pm["mp_dredge"]["rho_mean_windowed"]),
        float(pm["sln_iter"]["rho_mean_windowed"]),
    )


def gather_al036():
    rows = []
    pat = re.compile(r"^sln_dredge_(AL036_\d{4}-\d{2}-\d{2})_(s\d)$")
    for sess_dir in sorted(AL036_FIGS.iterdir()):
        m = pat.match(sess_dir.name)
        if not m:
            continue
        acc = sess_dir / "comparison" / "acceptance.json"
        if not acc.exists():
            continue
        date_id, shank = m.group(1), m.group(2)
        rho_mp, rho_sln = _read_acceptance(acc)
        rows.append(dict(
            session=f"{date_id}_{shank}", shank=shank, probe="NP2.0",
            color=SHANK_COLOR[shank], rho_mp=rho_mp, rho_sln=rho_sln,
        ))
    return rows


def gather_zigzag():
    rows = []
    pat = re.compile(r"^sln_dredge_(dataset\d_p\d)$")
    for sess_dir in sorted(ZIGZAG_FIGS.iterdir()):
        m = pat.match(sess_dir.name)
        if not m:
            continue
        acc = sess_dir / "comparison" / "acceptance.json"
        if not acc.exists():
            continue
        stem = m.group(1)
        probe = "NP1.0" if stem.endswith("_p1") else "NP2.0"
        rho_mp, rho_sln = _read_acceptance(acc)
        rows.append(dict(
            session=stem, shank=None, probe=probe,
            color=PROBE_COLOR[probe], rho_mp=rho_mp, rho_sln=rho_sln,
        ))
    return rows


# -------------------------------------------------------------- plotting ----
def style_panel(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("")


def plot_panel(ax, rows, lo, hi):
    if rows:
        xs = [r["rho_mp"] for r in rows]
        ys = [r["rho_sln"] for r in rows]
        cs = [r["color"] for r in rows]
        ax.scatter(xs, ys, c=cs, s=42, edgecolor="black", linewidth=0.4,
                   alpha=0.95)
    ax.plot([lo, hi], [lo, hi], "--", color="black", lw=1.0, alpha=0.6,
            zorder=0)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    style_panel(ax)


def render(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    al032 = gather_al032()
    al036 = gather_al036()
    zig = gather_zigzag()

    print(f"AL032: {len(al032)} dots; AL036: {len(al036)} dots; "
          f"ZigZag: {len(zig)} dots")
    for label, rows in (("AL032", al032), ("AL036", al036), ("ZigZag", zig)):
        for r in rows[:6]:
            print(f"  {label:>6s} {r['session']:>30s} "
                  f"shank={r['shank']} probe={r['probe']} "
                  f"rho_mp={r['rho_mp']:+.3f} rho_sln={r['rho_sln']:+.3f}")
        if len(rows) > 6:
            print(f"  ... +{len(rows) - 6} more")

    all_vals = np.array(
        [r[k] for rows in (al032, al036, zig) for r in rows
         for k in ("rho_mp", "rho_sln")],
        dtype=np.float64,
    )
    all_vals = all_vals[np.isfinite(all_vals)]
    pad = 0.02
    lo = float(max(0.0, all_vals.min() - pad))
    hi = float(min(1.0, all_vals.max() + pad))
    if hi <= lo:
        lo, hi = -0.05, 1.05

    fig, axes = plt.subplots(
        nrows=1, ncols=3, figsize=(12.0, 4.2), constrained_layout=True
    )
    plot_panel(axes[0], al032, lo, hi)
    plot_panel(axes[1], al036, lo, hi)
    plot_panel(axes[2], zig,   lo, hi)

    fig.savefig(out_dir / "scatter_mp_vs_sln.png", dpi=800, format="png")
    fig.savefig(out_dir / "scatter_mp_vs_sln.svg", format="svg")
    plt.close(fig)


if __name__ == "__main__":
    render(Path("/scratch/ap7151/neurips-week/09_compares/plots/scatter"))
