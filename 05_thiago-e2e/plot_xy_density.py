"""Side-by-side 2D density maps (true vs predicted) for any axis pair.

Left:  tPCA monopolar localizations (the targets, `xyz_local_tpca` + centroid),
       rendered as a 2D histogram in black/greys.
Right: NN predictions from <run>/best_model.pt over the same spikes,
       rendered as a 2D histogram in reds.

By default plots **global** (probe-frame) coordinates: centroid + local,
so the figure shows where on the probe the spikes localize. Use
`--coords local` for raw target/prediction local offsets instead.

Centroid covers x, y only (z has no centroid offset — it is already
absolute distance-from-probe-face), so global z = local z.

Use `--axes-pairs xy,yz` to emit both probe-face (xy) and depth-vs-axial
(yz) views; one PNG per pair.

Usage:
    python plot_xy_density.py --runs raw2tpca tpca2tpca --split test \
                              --axes-pairs xy,yz
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import config as cfg
from dataset import ChunkedH5Dataset, collate_fn
from models import build_model
from train import preprocess_waveform, normalize_centroid_xy, _centroid_tensors

MODEL_NAME = "transformer_rowcol_centroidxy"


@torch.no_grad()
def collect(run_dir: Path, split: str, batch_size: int, num_workers: int,
            max_points: int | None, device: torch.device, amp: bool, seed: int):
    cfg_run = json.loads((run_dir / "config.json").read_text())
    input_field = cfg_run.get("input_field", cfg.INPUT_FIELD_DEFAULT)

    idx_path = ROOT / "splits" / f"{split}.npy"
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
    n_seen = 0; t0 = time.time()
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
    print(f"  inferred {len(P):,} spikes from {split} in {time.time()-t0:.1f}s "
          f"(best ep {ckpt.get('epoch','?')})")
    return P, T, C, ckpt.get("epoch", None), input_field


AXIS_IDX = {"x": 0, "y": 1, "z": 2}


def _hist_panel(ax, x, y, extent, bins, cmap, title, xlabel, ylabel):
    h = ax.hist2d(x, y, bins=bins, range=[[extent[0], extent[1]],
                                          [extent[2], extent[3]]],
                  cmap=cmap, norm=LogNorm(vmin=1))
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    return h


def _global_coords(P, T, C, coords):
    """Return (true_xyz, pred_xyz) in chosen frame.
    Centroid only has xy (z has no centroid offset)."""
    if coords == "global":
        # Pad centroid with zero z so addition is well-defined for 3D arrays.
        cz = np.zeros((C.shape[0], 1), dtype=C.dtype)
        Cxyz = np.concatenate([C[:, :2], cz], axis=1)
        return T[:, :3] + Cxyz, P[:, :3] + Cxyz, "global probe (centroid + local; z=local z)"
    return T[:, :3], P[:, :3], "local (centroid frame)"


def plot_run(run_dir: Path, split: str, coords: str, bins: int,
             axes_pair: str,
             P: np.ndarray, T: np.ndarray, C: np.ndarray,
             best_epoch, input_field: str):
    a, b = axes_pair[0], axes_pair[1]
    ia, ib = AXIS_IDX[a], AXIS_IDX[b]
    true_xyz, pred_xyz, coord_lbl = _global_coords(P, T, C, coords)
    true_ab = np.column_stack([true_xyz[:, ia], true_xyz[:, ib]])
    pred_ab = np.column_stack([pred_xyz[:, ia], pred_xyz[:, ib]])

    # Shared extent so the two panels are directly comparable.
    xs = np.concatenate([true_ab[:, 0], pred_ab[:, 0]])
    ys = np.concatenate([true_ab[:, 1], pred_ab[:, 1]])
    x_lo, x_hi = np.percentile(xs, [0.1, 99.9])
    y_lo, y_hi = np.percentile(ys, [0.1, 99.9])
    pad_x = 0.02 * (x_hi - x_lo + 1e-9)
    pad_y = 0.02 * (y_hi - y_lo + 1e-9)
    extent = (x_lo - pad_x, x_hi + pad_x, y_lo - pad_y, y_hi + pad_y)

    plots_dir = run_dir / "plots"; plots_dir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.5), sharex=True, sharey=True)
    xlabel = f"{a} (µm)"; ylabel = f"{b} (µm)"
    h_true = _hist_panel(axes[0], true_ab[:, 0], true_ab[:, 1],
                         extent, bins, "Greys",
                         f"tPCA monopolar (target)  n={len(true_ab):,}",
                         xlabel, ylabel)
    h_pred = _hist_panel(axes[1], pred_ab[:, 0], pred_ab[:, 1],
                         extent, bins, "Reds",
                         f"NN prediction  n={len(pred_ab):,}",
                         xlabel, ylabel)
    fig.colorbar(h_true[3], ax=axes[0], fraction=0.046, pad=0.02,
                 label="count (log)")
    fig.colorbar(h_pred[3], ax=axes[1], fraction=0.046, pad=0.02,
                 label="count (log)")
    fig.suptitle(
        f"{run_dir.name}  ({input_field} → {cfg.TARGET_FIELD})  "
        f"split={split}  axes={axes_pair}  coords={coord_lbl}  best_ep={best_epoch}",
        y=1.00,
    )
    fig.tight_layout()
    out = plots_dir / f"{axes_pair}_density_{coords}_{split}.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--coords", default="global", choices=["global", "local"])
    ap.add_argument("--axes-pairs", default="xy",
                    help="comma-separated 2-letter axis pairs from {x,y,z}, "
                         "e.g. 'xy,yz' (one PNG per pair)")
    ap.add_argument("--bins", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--max-points", type=int, default=0,
                    help="cap on # spikes (0 = use all in split)")
    ap.add_argument("--no-amp", dest="amp", action="store_false", default=True)
    ap.add_argument("--seed", type=int, default=20260502)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[plot_xy_density] device={device}")
    max_pts = None if args.max_points <= 0 else args.max_points

    pairs = [p.strip() for p in args.axes_pairs.split(",") if p.strip()]
    for p in pairs:
        if len(p) != 2 or p[0] not in AXIS_IDX or p[1] not in AXIS_IDX:
            raise SystemExit(f"bad axes pair {p!r} — expected two of {{x,y,z}}")

    for r in args.runs:
        rd = Path(r)
        if not rd.is_absolute():
            rd = ROOT / "runs" / r
        print(f"[plot_xy_density] run={rd}")
        P, T, C, ep, inp = collect(
            rd, args.split, args.batch_size, args.num_workers,
            max_pts, device, args.amp, args.seed)
        for p in pairs:
            plot_run(rd, args.split, args.coords, args.bins, p,
                     P, T, C, ep, inp)


if __name__ == "__main__":
    main()
