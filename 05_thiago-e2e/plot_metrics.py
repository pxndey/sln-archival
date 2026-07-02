"""Plot training curves for one (or more) encoder runs.

Reads metrics_train.csv / metrics_val.csv / metrics_test.csv from each
run dir under encoder_pretrain/runs/<name>/ and writes:
  <run_dir>/plots/curves.png        loss + 3D rmse over epochs
  <run_dir>/plots/per_axis_rmse.png x/y/z rmse train vs val
  <run_dir>/plots/per_axis_mae.png  x/y/z mae train vs val

If multiple --runs are passed, also writes a side-by-side comparison
to encoder_pretrain/runs/_compare_<a>_vs_<b>.png.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _read(run_dir: Path):
    out = {}
    for k in ("train", "val", "test"):
        p = run_dir / f"metrics_{k}.csv"
        out[k] = pd.read_csv(p) if p.exists() else None
    cfg_path = run_dir / "config.json"
    out["config"] = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    return out


def plot_one(run_dir: Path):
    d = _read(run_dir)
    plots_dir = run_dir / "plots"; plots_dir.mkdir(exist_ok=True)
    tr, va, te = d["train"], d["val"], d["test"]
    cfg = d["config"]
    label = f"{run_dir.name}  ({cfg.get('input_field','?')} → {cfg.get('target_field','?')})"

    # ---- curves: loss + rmse3d ----
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    if tr is not None:
        ax[0].plot(tr["epoch"], tr["loss"], "-o", lw=1, ms=3, label="train")
        ax[1].plot(tr["epoch"], tr["rmse_3d_local"], "-o", lw=1, ms=3, label="train")
    if va is not None:
        ax[0].plot(va["epoch"], va["loss"], "-s", lw=1, ms=3, label="val")
        ax[1].plot(va["epoch"], va["rmse_3d_local"], "-s", lw=1, ms=3, label="val")
        best_idx = va["rmse_3d_local"].idxmin()
        be, bv = int(va.loc[best_idx, "epoch"]), float(va.loc[best_idx, "rmse_3d_local"])
        ax[1].axvline(be, color="grey", ls="--", lw=0.8)
        ax[1].annotate(f"best ep={be}\n3D rmse={bv:.2f}",
                       xy=(be, bv), xytext=(8, -8), textcoords="offset points",
                       fontsize=9, color="dimgrey")
    if te is not None and len(te):
        # test row uses the best-epoch number
        e = int(te.iloc[0]["epoch"]); v = float(te.iloc[0]["rmse_3d_local"])
        ax[1].plot([e], [v], "*", ms=14, color="C3",
                   label=f"test (ep {e}): {v:.2f}")
    for a, ttl, ylab in (
        (ax[0], "loss",        "SmoothL1"),
        (ax[1], "3D rmse",     "rmse_3d_local (µm)"),
    ):
        a.set_xlabel("epoch"); a.set_ylabel(ylab); a.set_title(ttl)
        a.grid(alpha=0.3); a.legend(fontsize=9)
    fig.suptitle(label, y=1.02)
    fig.tight_layout()
    fig.savefig(plots_dir / "curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # ---- per-axis RMSE ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for axis, color in (("x", "C0"), ("y", "C1"), ("z", "C2")):
        col = f"rmse_{axis}_local"
        if tr is not None and col in tr:
            ax.plot(tr["epoch"], tr[col], "-",  lw=1, color=color, alpha=0.6,
                    label=f"train {axis}")
        if va is not None and col in va:
            ax.plot(va["epoch"], va[col], "--", lw=1.4, color=color,
                    label=f"val {axis}")
    ax.set_xlabel("epoch"); ax.set_ylabel("RMSE (µm)")
    ax.set_title(f"{label}  —  per-axis RMSE")
    ax.grid(alpha=0.3); ax.legend(fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(plots_dir / "per_axis_rmse.png", dpi=160)
    plt.close(fig)

    # ---- per-axis MAE ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for axis, color in (("x", "C0"), ("y", "C1"), ("z", "C2")):
        col = f"mae_{axis}_local"
        if tr is not None and col in tr:
            ax.plot(tr["epoch"], tr[col], "-",  lw=1, color=color, alpha=0.6,
                    label=f"train {axis}")
        if va is not None and col in va:
            ax.plot(va["epoch"], va[col], "--", lw=1.4, color=color,
                    label=f"val {axis}")
    ax.set_xlabel("epoch"); ax.set_ylabel("MAE (µm)")
    ax.set_title(f"{label}  —  per-axis MAE")
    ax.grid(alpha=0.3); ax.legend(fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(plots_dir / "per_axis_mae.png", dpi=160)
    plt.close(fig)
    print(f"  wrote {plots_dir}/{{curves,per_axis_rmse,per_axis_mae}}.png")
    return d


def plot_compare(runs):
    """runs: list of (run_dir, dict-from-_read)."""
    if len(runs) < 2:
        return
    out_root = runs[0][0].parent
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    summary = []
    for run_dir, d in runs:
        cfg = d["config"]
        nm = run_dir.name
        lbl = f"{nm}  ({cfg.get('input_field','?')})"
        tr, va, te = d["train"], d["val"], d["test"]
        if va is not None:
            ax[0].plot(va["epoch"], va["loss"], "-o", ms=3, lw=1.2, label=lbl)
            ax[1].plot(va["epoch"], va["rmse_3d_local"], "-o", ms=3, lw=1.2, label=lbl)
        if te is not None and len(te):
            v = float(te.iloc[0]["rmse_3d_local"])
            summary.append((nm, v))
            ax[1].axhline(v, ls=":", lw=1, alpha=0.6,
                          label=f"{nm} test: {v:.2f}")
    for a, ttl, ylab in (
        (ax[0], "val loss",   "SmoothL1"),
        (ax[1], "val 3D rmse","rmse_3d_local (µm)"),
    ):
        a.set_xlabel("epoch"); a.set_ylabel(ylab); a.set_title(ttl)
        a.grid(alpha=0.3); a.legend(fontsize=9)
    title = " vs ".join(r[0].name for r in runs)
    fig.suptitle(f"comparison: {title}", y=1.02)
    fig.tight_layout()
    # Cap the filename — many runs would blow past Linux's 255-char limit.
    fname = f"_compare_{'_'.join(r[0].name for r in runs)}.png"
    if len(fname) > 200:
        import hashlib
        h = hashlib.md5("_".join(r[0].name for r in runs).encode()).hexdigest()[:10]
        fname = f"_compare_{len(runs)}runs_{h}.png"
    out = out_root / fname
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}")
    if summary:
        print("  test rmse_3d_local:")
        for nm, v in summary:
            print(f"    {nm}: {v:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True,
                    help="one or more run dirs under encoder_pretrain/runs/")
    args = ap.parse_args()
    pairs = []
    for r in args.runs:
        rd = Path(r)
        if not rd.is_absolute():
            rd = Path(__file__).parent / "runs" / r
        d = plot_one(rd)
        pairs.append((rd, d))
    if len(pairs) >= 2:
        plot_compare(pairs)


if __name__ == "__main__":
    main()
