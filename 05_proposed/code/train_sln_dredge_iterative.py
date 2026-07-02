"""SLN ↔ DREDGE iterative refinement (outer loop over K iterations).

Per outer iter:
  1. Run DREDGE on the *current* spike global localization (GL) → motion T^(k).
  2. Freeze T^(k); train the network for E epochs minimizing
        L = −λ_corr · ρ̄  −  λ_ent · Ē  +  λ_teth · MSE(GL, GL_baseline)
     over contiguous batches of B time bins.
  3. Validate on held-out bins; save best/last checkpoints; append history.

GL_baseline is the pretrained model's GL frozen at outer iter 0; it does not
update with k. The tether keeps the network from drifting too far from a
sane initialization.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config as cfg
import dredge_wrapper as dw
from h5_dataset import H5InMemory, bin_split, build_batch, iter_contiguous_bin_batches
from histogram_losses import combined_loss, pairwise_ncc, spatial_entropy, tether_loss
from model import (TransformerRowColCentroidXY10, chunked_forward,
                   load_pretrained, normalize_centroid_xy, preprocess_waveform)
from soft_histogram import soft_histogram_2d


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _centroid_tensors():
    s = cfg.load_centroid_stats()
    mean = torch.tensor([s["x_mean"], s["y_mean"]], dtype=torch.float32)
    std  = torch.tensor([s["x_std"],  s["y_std"]],  dtype=torch.float32)
    return mean, std


@torch.no_grad()
def compute_full_gl(model: nn.Module, mem: H5InMemory,
                    centroid_mean: torch.Tensor, centroid_std: torch.Tensor,
                    device: torch.device, batch_size: int = 4096) -> np.ndarray:
    """Forward pass over all N spikes; returns (N, 3) global xyz on CPU/numpy."""
    model.eval()
    N = mem.n_spikes
    out_gl = np.empty((N, 3), dtype=np.float32)

    waveforms = torch.from_numpy(mem.waveforms)
    centroid  = torch.from_numpy(mem.centroid)
    cen_norm = (centroid[:, :2] - centroid_mean) / centroid_std

    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        w = preprocess_waveform(waveforms[s:e].to(device, non_blocking=True))
        c = cen_norm[s:e].to(device, non_blocking=True)
        cl = chunked_forward(model, w, c)
        gl = centroid[s:e].to(device) + cl
        out_gl[s:e] = gl.detach().cpu().numpy()
    return out_gl


def motion_lookup_from_package(pkg: dw.MotionPackage,
                               device: torch.device) -> dict:
    """Move a saved MotionPackage to torch tensors on `device` for fast batched
    motion application (bilinear interp on the (T, Y) grid).
    """
    return {
        "dy_grid":     torch.from_numpy(pkg.displacement_y.astype(np.float32)).to(device),
        "y_grid":      torch.from_numpy(pkg.spatial_bins_um.astype(np.float32)).to(device),
        "dx":          torch.from_numpy(pkg.delta_x_per_bin.astype(np.float32)).to(device),
        "time_bins_s": torch.from_numpy(pkg.time_bins_s.astype(np.float32)).to(device),
    }


def apply_motion_to_batch(gl: torch.Tensor,             # (N, 3) requires grad
                          time_s: torch.Tensor,         # (N,) seconds
                          motion_lkp: dict) -> torch.Tensor:
    """Subtract (Δx_t, Δy_t(y), 0) from gl. Motion is treated as a constant."""
    tb = motion_lkp["time_bins_s"]
    bin_s = float(tb[1] - tb[0]) if tb.shape[0] >= 2 else 1.0
    bin_id = ((time_s - tb[0] + bin_s / 2) / bin_s).long().clamp_(0, tb.shape[0] - 1)

    # Δy: bilinear-interp the (T, Y) grid at (bin_id, gl[:,1]).
    yg = motion_lkp["y_grid"]                            # (Y,)
    dy_grid = motion_lkp["dy_grid"]                      # (T, Y)
    y_pitch = float(yg[1] - yg[0])
    y_ix_f = (gl[:, 1].detach() - yg[0]) / y_pitch
    y_lo = y_ix_f.floor().long().clamp_(0, yg.shape[0] - 2)
    y_hi = y_lo + 1
    w_hi = (y_ix_f - y_lo.to(y_ix_f.dtype)).clamp_(0, 1)
    w_lo = 1.0 - w_hi
    dy = dy_grid[bin_id, y_lo] * w_lo + dy_grid[bin_id, y_hi] * w_hi   # (N,)
    dx = motion_lkp["dx"][bin_id]                                       # (N,)

    out = gl.clone()
    out[:, 0] = out[:, 0] - dx
    out[:, 1] = out[:, 1] - dy
    return out


# ---------------------------------------------------------------------------
# Training step
# ---------------------------------------------------------------------------
def train_one_epoch(model, mem, grouping, train_bins, motion_lkp,
                    centroid_mean, centroid_std, gl_baseline, optimizer,
                    device, args, epoch, k_outer):
    model.train()
    metrics = {"rho": [], "entropy": [], "tether": [], "loss": [],
               "n_batches": 0, "n_spikes": 0}
    rng_seed = args.seed * 1000003 + k_outer * 991 + epoch * 7
    t0 = time.time()
    for batch_bins in iter_contiguous_bin_batches(
            train_bins, args.batch_bins, shuffle=True, seed=rng_seed):
        batch = build_batch(mem, grouping, batch_bins,
                            centroid_mean.numpy(), centroid_std.numpy(),
                            gl_baseline=gl_baseline, device=device)
        if batch["empty"]:
            continue
        # Valid mask in batch-local index space.
        valid = batch["n_spikes_per_bin"] >= cfg.MIN_BIN_SPIKES

        x = preprocess_waveform(batch["waveforms"])
        cl = chunked_forward(model, x, batch["centroid_xy_normed"])                # (N, 3)
        gl = batch["centroid_xyz"] + cl                            # (N, 3) global
        gl_corr = apply_motion_to_batch(gl, batch["time_s"], motion_lkp)

        H = soft_histogram_2d(
            gl_corr[:, :2], batch["bin_local"], n_t=len(batch_bins),
            x_lo=cfg.X_LO, x_hi=cfg.X_HI,
            y_lo=cfg.Y_LO, y_hi=cfg.Y_HI,
            pitch=cfg.VOXEL_PITCH_UM,
            sigma_x=cfg.KERNEL_SIGMA_UM, sigma_y=cfg.KERNEL_SIGMA_UM,
            trunc=cfg.KERNEL_TRUNC_SIGMAS,
        )
        rho = pairwise_ncc(H, valid_mask=valid, window=args.ncc_window)
        ent = spatial_entropy(H, valid_mask=valid)
        teth = tether_loss(gl, batch["gl_baseline"])
        loss = combined_loss(rho, ent, teth,
                             cfg.LAMBDA_CORR, cfg.LAMBDA_ENT, cfg.LAMBDA_TETH)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
        optimizer.step()

        metrics["rho"].append(float(rho.detach())); metrics["entropy"].append(float(ent.detach()))
        metrics["tether"].append(float(teth.detach())); metrics["loss"].append(float(loss.detach()))
        metrics["n_batches"] += 1
        metrics["n_spikes"]  += int(batch["n_spikes_per_bin"].sum())

    metrics["epoch_time_sec"] = time.time() - t0
    for k in ("rho", "entropy", "tether", "loss"):
        metrics[k] = float(np.mean(metrics[k])) if metrics[k] else float("nan")
    return metrics


# ---------------------------------------------------------------------------
# Validation step
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, mem, grouping, val_bins, motion_lkp,
             centroid_mean, centroid_std, gl_baseline, device, args):
    """Compute ρ̄, Ē, tether MSE on val bins, in chunks of args.val_chunk_bins."""
    model.eval()
    rhos, ents, teths = [], [], []
    chunk = args.val_chunk_bins
    val_bins = np.asarray(val_bins, dtype=np.int64)
    for s in range(0, len(val_bins), chunk):
        chunk_bins = val_bins[s:s + chunk]
        if len(chunk_bins) < 2:
            continue
        batch = build_batch(mem, grouping, chunk_bins,
                            centroid_mean.numpy(), centroid_std.numpy(),
                            gl_baseline=gl_baseline, device=device)
        if batch["empty"]:
            continue
        valid = batch["n_spikes_per_bin"] >= cfg.MIN_BIN_SPIKES

        x = preprocess_waveform(batch["waveforms"])
        cl = chunked_forward(model, x, batch["centroid_xy_normed"])
        gl = batch["centroid_xyz"] + cl
        gl_corr = apply_motion_to_batch(gl, batch["time_s"], motion_lkp)
        H = soft_histogram_2d(
            gl_corr[:, :2], batch["bin_local"], n_t=len(chunk_bins),
            x_lo=cfg.X_LO, x_hi=cfg.X_HI, y_lo=cfg.Y_LO, y_hi=cfg.Y_HI,
            pitch=cfg.VOXEL_PITCH_UM,
            sigma_x=cfg.KERNEL_SIGMA_UM, sigma_y=cfg.KERNEL_SIGMA_UM,
            trunc=cfg.KERNEL_TRUNC_SIGMAS,
        )
        rho  = pairwise_ncc(H, valid_mask=valid, window=None)
        ent  = spatial_entropy(H, valid_mask=valid)
        teth = tether_loss(gl, batch["gl_baseline"])
        rhos.append(float(rho)); ents.append(float(ent)); teths.append(float(teth))
    return {
        "rho_val":      float(np.mean(rhos))  if rhos  else float("nan"),
        "entropy_val":  float(np.mean(ents))  if ents  else float("nan"),
        "tether_val":   float(np.mean(teths)) if teths else float("nan"),
        "n_val_chunks": len(rhos),
    }


# ---------------------------------------------------------------------------
# History logging
# ---------------------------------------------------------------------------
def append_history(path: Path, row: dict):
    new = not path.exists()
    with path.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--run-root", type=Path, default=cfg.RUNS_DIR)
    p.add_argument("--k-outer", type=int, default=cfg.K_OUTER)
    p.add_argument("--epochs",  type=int, default=cfg.SLN_EPOCHS)
    p.add_argument("--batch-bins", type=int, default=cfg.BATCH_BINS)
    p.add_argument("--val-chunk-bins", type=int, default=64)
    p.add_argument("--ncc-window", type=int, default=cfg.NCC_WINDOW)
    p.add_argument("--lr", type=float, default=cfg.LR)
    p.add_argument("--weight-decay", type=float, default=cfg.WEIGHT_DECAY)
    p.add_argument("--input-field", default="waveforms",
                   choices=["waveforms", "waveforms_tpca"])
    p.add_argument("--seed", type=int, default=20260505)
    p.add_argument("--smoke", action="store_true",
                   help="Smoke test: clip to ~100 s of bins, K=2, E=1.")
    p.add_argument("--no-dredge", action="store_true",
                   help="Skip DREDGE; use zero motion (debug only).")
    p.add_argument("--resume", action="store_true",
                   help="Load runs/<run-name>/sln_last.pt and continue training.")
    return p.parse_args()


def main():
    print("[train] entered main(), parsing args …", flush=True)
    args = parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    if args.smoke:
        args.k_outer = 2; args.epochs = 1; args.batch_bins = 16

    run_dir = args.run_root / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[train] run_dir = {run_dir}", flush=True)

    print("[train] checking CUDA availability …", flush=True)
    cuda_ok = torch.cuda.is_available()
    print(f"[train] cuda.is_available() = {cuda_ok}", flush=True)
    device = torch.device("cuda" if cuda_ok else "cpu")
    print(f"[train] device  = {device}", flush=True)
    if cuda_ok:
        print(f"[train] cuda device name: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"[train] H5      = {cfg.H5_PATH}", flush=True)

    # 1) Data
    print("[train] loading H5 into RAM …", flush=True)
    t0 = time.time()
    mem = H5InMemory(cfg.H5_PATH, input_field=args.input_field)
    print(f"  done in {time.time() - t0:.1f}s — {mem.n_spikes:,} spikes, "
          f"{mem.duration_s:.1f}s", flush=True)

    grouping = mem.group_by_bin(bin_s=cfg.BIN_S, min_spikes=cfg.MIN_BIN_SPIKES)
    train_bins, val_bins = bin_split(grouping.n_bins, cfg.VAL_FRAC, args.seed)
    if args.smoke:
        train_bins = train_bins[:80]; val_bins = val_bins[:20]
    print(f"[train] bins: total={grouping.n_bins}, train={len(train_bins)}, "
          f"val={len(val_bins)}, valid={int(grouping.valid_bins.sum())}", flush=True)

    # 2) Model + optimizer
    centroid_mean, centroid_std = _centroid_tensors()
    model = load_pretrained(cfg.PRETRAINED_CKPT, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    print(f"[train] loaded pretrained from {cfg.PRETRAINED_CKPT}", flush=True)

    # 3) Cache pretrained baseline GL (one-time; for tether loss).
    cache_path = cfg.CACHE_DIR / f"baseline_GL__{cfg.H5_STEM}.npy"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        gl_baseline = np.load(cache_path)
        print(f"[train] loaded cached baseline GL: {cache_path}", flush=True)
    else:
        print("[train] computing pretrained baseline GL (one-time pass) …", flush=True)
        t0 = time.time()
        gl_baseline = compute_full_gl(model, mem, centroid_mean, centroid_std, device)
        np.save(cache_path, gl_baseline)
        print(f"  done in {time.time() - t0:.1f}s; saved to {cache_path}", flush=True)

    # 4) Persist config
    (run_dir / "config.json").write_text(json.dumps({
        "h5_path": str(cfg.H5_PATH), "h5_stem": cfg.H5_STEM,
        "pretrained_ckpt": str(cfg.PRETRAINED_CKPT),
        "n_spikes": int(mem.n_spikes), "n_bins": int(grouping.n_bins),
        "n_train_bins": int(len(train_bins)), "n_val_bins": int(len(val_bins)),
        "k_outer": args.k_outer, "epochs": args.epochs,
        "batch_bins": args.batch_bins, "ncc_window": args.ncc_window,
        "lambda_corr": cfg.LAMBDA_CORR, "lambda_ent": cfg.LAMBDA_ENT,
        "lambda_teth": cfg.LAMBDA_TETH,
        "voxel_pitch_um": cfg.VOXEL_PITCH_UM, "x_lo": cfg.X_LO, "x_hi": cfg.X_HI,
        "y_lo": cfg.Y_LO, "y_hi": cfg.Y_HI,
        "kernel_sigma_um": cfg.KERNEL_SIGMA_UM,
        "lr": args.lr, "weight_decay": args.weight_decay,
        "smoke": args.smoke, "no_dredge": args.no_dredge,
        "seed": args.seed,
    }, indent=2))
    np.save(run_dir / "train_bins.npy", train_bins)
    np.save(run_dir / "val_bins.npy", val_bins)

    history_csv = run_dir / "history.csv"
    best_rho = -1e9; rho_drops = 0
    start_k = 0; start_ep = 0

    # Resume: pick up from saved (k_outer, epoch) in sln_last.pt.
    # The saved state is end-of-epoch, so we restart at (k, ep+1) — or
    # roll over to (k+1, 0) if we already finished all epochs of that k.
    # For the resume's first outer iter we still re-run DREDGE on the current
    # model's GL (cheaper than relying on the older saved motion field).
    if args.resume:
        ckpt_path = run_dir / "sln_last.pt"
        if not ckpt_path.exists():
            print(f"[resume] no sln_last.pt at {ckpt_path}; starting fresh.", flush=True)
        else:
            ck = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ck["model_state"])
            if "optimizer_state" in ck:
                optimizer.load_state_dict(ck["optimizer_state"])
            saved_k  = int(ck["k_outer"])
            saved_ep = int(ck["epoch"])
            if saved_ep + 1 < args.epochs:
                start_k, start_ep = saved_k, saved_ep + 1
            else:
                start_k, start_ep = saved_k + 1, 0
            best_rho = float(ck.get("best_rho", ck.get("val_rho", -1e9)))
            print(f"[resume] loaded {ckpt_path}: saved (k={saved_k}, ep={saved_ep}, "
                  f"val_rho={float(ck['val_rho']):.4f}, best_rho={best_rho:.4f}); "
                  f"continuing at (k={start_k}, ep={start_ep})", flush=True)

    # 5) Outer loop
    for k in range(start_k, args.k_outer):
        print(f"\n[k={k}] ────────────────────────────────────────", flush=True)

        # 5a) Build motion package + torch lookup for this iter.
        ygrid = np.linspace(cfg.Y_LO, cfg.Y_HI, 192).astype(np.float64)
        if args.no_dredge:
            T = grouping.n_bins
            tb = np.arange(T) * cfg.BIN_S + cfg.BIN_S / 2
            pkg = dw.MotionPackage(
                time_bins_s=tb,
                spatial_bins_um=ygrid,
                displacement_y=np.zeros((T, len(ygrid)), dtype=np.float32),
                delta_x_per_bin=np.zeros(T, dtype=np.float64),
            )
            print("[k] no-dredge: zero motion", flush=True)
        else:
            t0 = time.time()
            gl_input = gl_baseline if k == 0 else compute_full_gl(
                model, mem, centroid_mean, centroid_std, device)
            print(f"[k={k}] running DREDGE on current GL …", flush=True)
            dred = dw.run_dredge(
                cfg.H5_PATH, gl_input,
                win_step_um=cfg.DREDGE_WIN_STEP_UM,
                win_scale_um=cfg.DREDGE_WIN_SCALE_UM,
                rigid=cfg.DREDGE_RIGID, bin_s=cfg.DREDGE_BIN_S,
                x_lo=cfg.X_LO, x_hi=cfg.X_HI, x_pitch_um=cfg.VOXEL_PITCH_UM,
                x_max_shift_um=cfg.X_DRIFT_MAX_UM, method=cfg.DREDGE_METHOD,
                progress=False,
            )
            pkg = dw.motion_package_from_dredge(dred, ygrid)
            print(f"  DREDGE done in {time.time() - t0:.1f}s; "
                  f"|Δx| max={np.abs(pkg.delta_x_per_bin).max():.1f} µm  "
                  f"|Δy| max={np.abs(pkg.displacement_y).max():.1f} µm",
                  flush=True)
        # Persist FULL motion package (not just diagnostics) — runs are
        # expensive to recompute and compare/plotting downstream needs the
        # exact field this iter trained against.
        pkg.save(run_dir / f"motion_iter{k:02d}.npz")
        # Final-iter alias for downstream consumers (compare, plotting).
        pkg.save(run_dir / "final_motion.npz")
        motion_lkp = motion_lookup_from_package(pkg, device)

        # 5b) Inner loop: SLN training. On resume, the first outer iter
        # (k == start_k) skips the epochs already completed.
        ep_start = start_ep if k == start_k else 0
        for ep in range(ep_start, args.epochs):
            tm = train_one_epoch(model, mem, grouping, train_bins, motion_lkp,
                                 centroid_mean, centroid_std, gl_baseline,
                                 optimizer, device, args, epoch=ep, k_outer=k)
            vm = evaluate(model, mem, grouping, val_bins, motion_lkp,
                          centroid_mean, centroid_std, gl_baseline, device, args)
            row = {"k": k, "epoch": ep, **{f"train_{kk}": vv for kk, vv in tm.items()},
                   **vm}
            append_history(history_csv, row)
            print(f"[k={k} ep={ep}] train ρ={tm['rho']:.4f} E={tm['entropy']:.3f} "
                  f"teth={tm['tether']:.2f} | val ρ={vm['rho_val']:.4f} "
                  f"E={vm['entropy_val']:.3f} teth={vm['tether_val']:.2f} "
                  f"({tm['epoch_time_sec']:.1f}s)", flush=True)

            # last checkpoint: full state (model + optimizer) so a USR1 signal
            # mid-run can resume without losing AdamW momentum.
            torch.save({"model_state":     model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "k_outer": k, "epoch": ep,
                        "val_rho": vm["rho_val"],
                        "best_rho": best_rho},
                       run_dir / "sln_last.pt")
            if vm["rho_val"] > best_rho + 1e-5:
                best_rho = vm["rho_val"]; rho_drops = 0
                # best: model only (smaller, easier to ship to compare script).
                torch.save({"model_state": model.state_dict(),
                            "k_outer": k, "epoch": ep,
                            "val_rho": best_rho},
                           run_dir / "sln_best.pt")
                print(f"  → new best ρ_val={best_rho:.4f}", flush=True)
            else:
                rho_drops += 1

            # Guardrails
            if vm["entropy_val"] < cfg.ENTROPY_COLLAPSE_FLOOR:
                print(f"  ⚠ entropy collapse: E_val={vm['entropy_val']:.3f} "
                      f"< floor={cfg.ENTROPY_COLLAPSE_FLOOR}; stopping.", flush=True)
                return

    print(f"\n[train] DONE  best ρ_val={best_rho:.4f}  → {run_dir}", flush=True)


if __name__ == "__main__":
    main()
