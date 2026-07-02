"""Per-(session, shank) base localizer pretraining for AL036.

Port of 05_thiago-e2e/train.py. Trains TransformerRowColCentroidXY10 on the
chain's filtered spikes (first --max-time-s seconds, single shank, written
into cfg.SPLITS_DIR by build_splits.py).

Output: runs/raw2tpca_<STEM>/{best_model.pt, last_model.pt, config.json,
metrics_train.csv, metrics_val.csv, metrics_test.csv}
"""
from __future__ import annotations

import argparse, csv, json, math, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import config as cfg
from localizer_dataset import ChunkedH5Dataset, collate_fn
from model import TransformerRowColCentroidXY10

MODEL_NAME = "transformer_rowcol_centroidxy"


def build_model(name: str):
    if name == MODEL_NAME:
        return TransformerRowColCentroidXY10()
    raise ValueError(f"unknown model name: {name}")


def _centroid_tensors():
    if cfg.CENTROID_X_MEAN is None:
        raise RuntimeError(
            "Centroid stats not computed. Run: "
            "python compute_centroid_stats.py --write")
    mean = torch.tensor([cfg.CENTROID_X_MEAN, cfg.CENTROID_Y_MEAN],
                        dtype=torch.float32)
    std  = torch.tensor([cfg.CENTROID_X_STD,  cfg.CENTROID_Y_STD],
                        dtype=torch.float32)
    return mean, std


def preprocess_waveform(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(x / cfg.PREPROC_SCALE, -cfg.PREPROC_CLAMP, cfg.PREPROC_CLAMP)


def normalize_centroid_xy(c: torch.Tensor, mean, std) -> torch.Tensor:
    m = mean.to(c.device, c.dtype); s = std.to(c.device, c.dtype)
    return (c[:, :2] - m) / s


class GPUStatsAccum:
    def __init__(self, device):
        self.n        = torch.zeros((), dtype=torch.long,    device=device)
        self.sum_loss = torch.zeros((), dtype=torch.float64, device=device)
        self.sum_sq   = torch.zeros(3,  dtype=torch.float64, device=device)
        self.sum_abs  = torch.zeros(3,  dtype=torch.float64, device=device)
        self.sum_sq3d = torch.zeros((), dtype=torch.float64, device=device)

    @torch.no_grad()
    def update(self, y_pred, y_true, loss_scalar):
        n_b = y_pred.shape[0]
        err = (y_pred.detach() - y_true.detach()).to(torch.float64)
        self.n        += n_b
        self.sum_loss += loss_scalar.detach().to(torch.float64) * n_b
        self.sum_sq   += (err * err).sum(dim=0)
        self.sum_abs  += err.abs().sum(dim=0)
        self.sum_sq3d += (err * err).sum()

    def snapshot(self):
        n = max(int(self.n.item()), 1)
        return n, float(self.sum_loss.item() / n), math.sqrt(self.sum_sq3d.item() / n)

    def finalize(self):
        n = max(int(self.n.item()), 1)
        sum_sq  = self.sum_sq.detach().cpu().numpy()
        sum_abs = self.sum_abs.detach().cpu().numpy()
        rmse = np.sqrt(sum_sq / n); mae = sum_abs / n
        return {
            "n": int(n),
            "loss": float(self.sum_loss.item() / n),
            "rmse_x_local": float(rmse[0]),
            "rmse_y_local": float(rmse[1]),
            "rmse_z_local": float(rmse[2]),
            "rmse_3d_local": float(math.sqrt(self.sum_sq3d.item() / n)),
            "mae_x_local": float(mae[0]),
            "mae_y_local": float(mae[1]),
            "mae_z_local": float(mae[2]),
        }


def build_loader(index_path: Path, input_field: str, batch_size: int,
                 num_workers: int, shuffle: bool, seed: int):
    ds = ChunkedH5Dataset(index_path=index_path, input_field=input_field,
                          shuffle=shuffle, seed=seed)
    loader = DataLoader(
        ds, batch_size=batch_size, num_workers=num_workers,
        pin_memory=True, collate_fn=collate_fn,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )
    return loader, ds


def train_one_epoch(model, loader, dataset, optimizer, loss_fn, scaler, device,
                    grad_clip, amp, epoch, log_every, mean, std):
    model.train()
    dataset.set_epoch(epoch)
    acc = GPUStatsAccum(device)
    step = 0; t0 = time.time()
    for waves, ys, cs, _sess, _si in loader:
        waves = waves.to(device, non_blocking=True)
        ys    = ys.to(device,    non_blocking=True)
        cs    = cs.to(device,    non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        x = preprocess_waveform(waves)
        c_xy = normalize_centroid_xy(cs, mean, std)
        with torch.amp.autocast("cuda", enabled=amp):
            y_pred = model(x, c_xy)
            loss = loss_fn(y_pred, ys)
        if amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer); scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        acc.update(y_pred, ys, loss); step += 1
        if step % log_every == 0:
            n, mean_loss, rmse3d = acc.snapshot()
            sps = n / max(time.time() - t0, 1e-9)
            print(f"  [ep {epoch:02d} step {step:>6d}] loss={mean_loss:.4f} "
                  f"rmse3d={rmse3d:.3f} sps={sps:.0f}", flush=True)
    out = acc.finalize(); out["epoch_time_sec"] = time.time() - t0; out["steps"] = step
    return out


@torch.no_grad()
def evaluate(model, loader, loss_fn, device, amp, mean, std):
    model.eval()
    acc = GPUStatsAccum(device)
    for waves, ys, cs, _sess, _si in loader:
        waves = waves.to(device, non_blocking=True)
        ys    = ys.to(device,    non_blocking=True)
        cs    = cs.to(device,    non_blocking=True)
        x = preprocess_waveform(waves)
        c_xy = normalize_centroid_xy(cs, mean, std)
        with torch.amp.autocast("cuda", enabled=amp):
            y_pred = model(x, c_xy); loss = loss_fn(y_pred, ys)
        acc.update(y_pred, ys, loss)
    return acc.finalize()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input-field", default=cfg.INPUT_FIELD_DEFAULT,
                   choices=["waveforms", "waveforms_tpca"])
    p.add_argument("--run-name",  required=True)
    p.add_argument("--run-root",  type=Path, default=cfg.RUNS_DIR)
    p.add_argument("--splits-dir", type=Path, default=cfg.SPLITS_DIR)
    p.add_argument("--epochs",       type=int,   default=50)
    p.add_argument("--batch-size",   type=int,   default=2048)
    p.add_argument("--num-workers",  type=int,   default=4)
    p.add_argument("--lr",           type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--smooth-l1-beta", type=float, default=5.0)
    p.add_argument("--grad-clip",    type=float, default=5.0)
    p.add_argument("--amp",          action="store_true", default=True)
    p.add_argument("--no-amp",       dest="amp", action="store_false")
    p.add_argument("--early-stop-patience", type=int, default=8)
    p.add_argument("--sched-patience", type=int, default=3)
    p.add_argument("--sched-factor", type=float, default=0.5)
    p.add_argument("--min-lr",       type=float, default=1e-5)
    p.add_argument("--seed",         type=int, default=20260502)
    p.add_argument("--log-every",    type=int, default=200)
    return p.parse_args()


def append_metrics_csv(path: Path, row: dict) -> None:
    write_header = not path.exists()
    with path.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row.keys()))
        if write_header:
            w.writeheader()
        w.writerow(row)


def main():
    args = parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    run_dir = args.run_root / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[train_loc] run_dir = {run_dir}", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train_loc] device  = {device}", flush=True)
    print(f"[train_loc] STEM    = {cfg.STEM}", flush=True)
    print(f"[train_loc] H5      = {cfg.H5_PATH}", flush=True)
    print(f"[train_loc] input_field  = {args.input_field}", flush=True)
    print(f"[train_loc] target_field = {cfg.TARGET_FIELD}", flush=True)

    mean, std = _centroid_tensors()

    train_loader, train_ds = build_loader(
        args.splits_dir / "train.npy", args.input_field,
        args.batch_size, args.num_workers, shuffle=True, seed=args.seed)
    val_loader, val_ds = build_loader(
        args.splits_dir / "val.npy", args.input_field,
        args.batch_size, args.num_workers, shuffle=False, seed=args.seed)
    print(f"[train_loc] train n={train_ds.total_spikes():,}  "
          f"val n={val_ds.total_spikes():,}", flush=True)

    model = build_model(MODEL_NAME).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[train_loc] model={MODEL_NAME}  params={n_params:,}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=args.sched_factor,
        patience=args.sched_patience, min_lr=args.min_lr,
    )
    loss_fn = nn.SmoothL1Loss(beta=args.smooth_l1_beta)
    scaler  = torch.amp.GradScaler("cuda", enabled=args.amp)

    cfg_out = {
        "input_field": args.input_field, "target_field": cfg.TARGET_FIELD,
        "h5_path": str(cfg.H5_PATH), "h5_stem": cfg.H5_STEM,
        "shank": int(cfg.SHANK), "stem": cfg.STEM,
        "max_time_s": float(cfg.MAX_TIME_S),
        "splits_dir": str(args.splits_dir),
        "epochs": args.epochs, "batch_size": args.batch_size,
        "lr": args.lr, "weight_decay": args.weight_decay,
        "smooth_l1_beta": args.smooth_l1_beta, "grad_clip": args.grad_clip,
        "early_stop_patience": args.early_stop_patience,
        "sched_patience": args.sched_patience, "sched_factor": args.sched_factor,
        "min_lr": args.min_lr, "seed": args.seed,
        "input_channels": cfg.INPUT_CHANNELS, "input_time": cfg.INPUT_TIME,
        "centroid_mean_xy": [cfg.CENTROID_X_MEAN, cfg.CENTROID_Y_MEAN],
        "centroid_std_xy":  [cfg.CENTROID_X_STD,  cfg.CENTROID_Y_STD],
        "n_params": n_params,
    }
    (run_dir / "config.json").write_text(json.dumps(cfg_out, indent=2))

    best_val = float("inf"); best_epoch = -1; no_improve = 0
    train_metrics_csv = run_dir / "metrics_train.csv"
    val_metrics_csv   = run_dir / "metrics_val.csv"

    for epoch in range(1, args.epochs + 1):
        tm = train_one_epoch(model, train_loader, train_ds, optimizer, loss_fn,
                             scaler, device, args.grad_clip, args.amp,
                             epoch, args.log_every, mean, std)
        tm["epoch"] = epoch
        append_metrics_csv(train_metrics_csv, tm)

        vm = evaluate(model, val_loader, loss_fn, device, args.amp, mean, std)
        vm["epoch"] = epoch
        append_metrics_csv(val_metrics_csv, vm)
        scheduler.step(vm["rmse_3d_local"])
        cur_lr = optimizer.param_groups[0]["lr"]
        print(f"[train_loc] ep {epoch:02d} train_loss={tm['loss']:.4f} "
              f"train_rmse3d={tm['rmse_3d_local']:.3f} | "
              f"val_loss={vm['loss']:.4f} val_rmse3d={vm['rmse_3d_local']:.3f} "
              f"| lr={cur_lr:.2e}", flush=True)

        if vm["rmse_3d_local"] < best_val - 1e-5:
            best_val = vm["rmse_3d_local"]; best_epoch = epoch; no_improve = 0
            torch.save({"epoch": epoch, "model_state": model.state_dict(),
                        "val_rmse_3d_local": best_val,
                        "input_field": args.input_field,
                        "model_name": MODEL_NAME},
                       run_dir / "best_model.pt")
            print(f"  → new best @ ep {epoch}: val_rmse3d={best_val:.3f}",
                  flush=True)
            stop = False
        else:
            no_improve += 1
            print(f"  no improvement ({no_improve}/{args.early_stop_patience}) "
                  f"best={best_val:.3f}@{best_epoch}", flush=True)
            stop = no_improve >= args.early_stop_patience

        torch.save({
            "epoch": epoch, "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict() if args.amp else None,
            "best_val": best_val, "best_epoch": best_epoch,
            "no_improve": no_improve,
            "input_field": args.input_field, "model_name": MODEL_NAME,
        }, run_dir / "last_model.pt")

        if stop:
            print(f"[train_loc] early stop at ep {epoch}", flush=True); break

    test_idx = args.splits_dir / "test.npy"
    if not test_idx.exists():
        print(f"[train_loc] WARNING: {test_idx} missing — skipping test eval.",
              flush=True)
    else:
        print(f"[train_loc] loading best checkpoint (ep {best_epoch})", flush=True)
        ckpt = torch.load(run_dir / "best_model.pt", map_location=device,
                          weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        loader, _ = build_loader(test_idx, args.input_field,
                                 args.batch_size, args.num_workers,
                                 shuffle=False, seed=args.seed)
        m = evaluate(model, loader, loss_fn, device, args.amp, mean, std)
        m["epoch"] = best_epoch
        append_metrics_csv(run_dir / "metrics_test.csv", m)
        print(f"  test: rmse3d={m['rmse_3d_local']:.3f} "
              f"mae_y={m['mae_y_local']:.3f}", flush=True)

    print(f"[train_loc] DONE  run_dir={run_dir}", flush=True)


if __name__ == "__main__":
    main()
