"""Pred-vs-true scatter (3 panels: x, y, z) for an encoder pretrain run.

Loads <run>/best_model.pt, runs inference over a split (val by default),
and writes <run>/plots/pred_vs_true_<split>.png.

Usage:
    python plot_pred_vs_true.py --runs raw2tpca tpca2tpca [--split val|test|train]
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import config as cfg
from dataset import ChunkedH5Dataset, collate_fn
from models import build_model
from train import preprocess_waveform, normalize_centroid_xy, _centroid_tensors

MODEL_NAME = "transformer_rowcol_centroidxy"


@torch.no_grad()
def collect_predictions(run_dir: Path, split: str, batch_size: int,
                        num_workers: int, max_points: int | None,
                        device: torch.device, amp: bool, seed: int):
    cfg_run = json.loads((run_dir / "config.json").read_text())
    input_field = cfg_run.get("input_field", cfg.INPUT_FIELD_DEFAULT)

    splits_dir = ROOT / "splits"
    idx_path = splits_dir / f"{split}.npy"
    if not idx_path.exists():
        raise FileNotFoundError(idx_path)

    ds = ChunkedH5Dataset(index_path=idx_path, input_field=input_field,
                          shuffle=False, seed=seed)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=batch_size, num_workers=num_workers,
        pin_memory=True, collate_fn=collate_fn,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )

    model = build_model(MODEL_NAME).to(device)
    ckpt = torch.load(run_dir / "best_model.pt", map_location=device,
                      weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    mean, std = _centroid_tensors()

    preds, trues, cents = [], [], []
    n_seen = 0
    t0 = time.time()
    for waves, ys, cs, _sess, _si in loader:
        waves = waves.to(device, non_blocking=True)
        cs_d  = cs.to(device, non_blocking=True)
        x     = preprocess_waveform(waves)
        c_xy  = normalize_centroid_xy(cs_d, mean, std)
        with torch.amp.autocast("cuda", enabled=amp):
            y_pred = model(x, c_xy)
        preds.append(y_pred.float().cpu().numpy())
        trues.append(ys.numpy())
        cents.append(cs.numpy())
        n_seen += ys.shape[0]
        if max_points is not None and n_seen >= max_points:
            break

    P = np.concatenate(preds, axis=0)
    T = np.concatenate(trues, axis=0)
    C = np.concatenate(cents, axis=0)
    if max_points is not None and len(P) > max_points:
        P, T, C = P[:max_points], T[:max_points], C[:max_points]
    # Promote local x, y to global (probe frame) by adding centroid xy.
    # z has no centroid component, so it stays as-is.
    P[:, 0] += C[:, 0]; P[:, 1] += C[:, 1]
    T[:, 0] += C[:, 0]; T[:, 1] += C[:, 1]
    print(f"  inferred {len(P):,} spikes from {split} in {time.time()-t0:.1f}s "
          f"(best ep {ckpt.get('epoch','?')})")
    return P, T, ckpt.get("epoch", None), input_field


def _axis_panel(ax, p, t, name):
    lo = float(min(p.min(), t.min()))
    hi = float(max(p.max(), t.max()))
    pad = 0.02 * (hi - lo + 1e-9)
    lo -= pad; hi += pad
    ax.scatter(t, p, s=0.5, c="C0", alpha=0.15, linewidths=0,
               rasterized=True)
    ax.plot([lo, hi], [lo, hi], color="k", lw=1.0, ls="--", alpha=0.8)
    err = p - t
    rmse = float(np.sqrt(np.mean(err * err)))
    mae  = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    # Pearson R^2
    pt = np.corrcoef(p, t)[0, 1]
    r2 = pt * pt
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"true {name} (µm)")
    ax.set_ylabel(f"pred {name} (µm)")
    ax.set_title(f"{name}: rmse={rmse:.2f}  mae={mae:.2f}  "
                 f"bias={bias:+.2f}  R²={r2:.3f}")
    ax.grid(alpha=0.2)
    return None


def plot_run(run_dir: Path, split: str, P: np.ndarray, T: np.ndarray,
             best_epoch, input_field: str):
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4))
    for ax, k, name in zip(axes, range(3), ("x", "y", "z")):
        _axis_panel(ax, P[:, k], T[:, k], name)
    fig.suptitle(
        f"{run_dir.name}  ({input_field} → {cfg.TARGET_FIELD})  "
        f"split={split}  n={len(P):,}  best_ep={best_epoch}",
        y=1.02,
    )
    out = plots_dir / f"pred_vs_true_{split}.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--max-points", type=int, default=400_000,
                    help="cap on # spikes loaded for the scatter; set <=0 for all")
    ap.add_argument("--no-amp", dest="amp", action="store_false", default=True)
    ap.add_argument("--seed", type=int, default=20260502)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[plot_pred_vs_true] device={device}")
    max_pts = None if args.max_points is None or args.max_points <= 0 else args.max_points

    for r in args.runs:
        rd = Path(r)
        if not rd.is_absolute():
            rd = ROOT / "runs" / r
        print(f"[plot_pred_vs_true] run={rd}")
        P, T, ep, inp = collect_predictions(
            rd, args.split, args.batch_size, args.num_workers,
            max_pts, device, args.amp, args.seed)
        plot_run(rd, args.split, P, T, ep, inp)


if __name__ == "__main__":
    main()
