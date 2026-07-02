"""End-to-end fine-tuning: raw waveforms -> anchor-frame local xyz.

Initializes from a pretrained run (default: raw2tpca) and fine-tunes the
encoder so its output, interpreted as **local xyz in the anchor session's
frame**, matches H_j @ true_global_xyz - centroid_pad, where:

  global_xyz_true   = (xyz_local_tpca + centroid_padded_to_3d)
  H_j               = per-bin 4x4 from transforms_icp.py (anchor 0,
                      rigid family by default) — bins missing from the
                      JSON are treated as identity.
  target_local      = (H_j @ [global_xyz_true, 1])[:3] - centroid_padded

The model architecture is unchanged (TransformerRowColCentroidXY10); the
loss target is reinterpreted. At inference, the model's output + centroid
gives the corrected global position.

Two ablations on what to fine-tune (--unfreeze):
  head            : just `head` and `centroid_mlp` (output side)
  head_plus_last  : also unfreezes `encoder.layers[-1]`

Anchor 0 (full recording) is the only supported anchor going forward;
anchor 578 was dropped 2026-05-04. The coverage filter (spikes with
session_id < anchor_bin) is a no-op for anchor 0.
"""
from __future__ import annotations

import argparse, csv, json, math, sys, time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import config as cfg
from dataset import ChunkedH5Dataset, collate_fn
from models import build_model
from train import (_centroid_tensors, preprocess_waveform,
                   normalize_centroid_xy, GPUStatsAccum, append_metrics_csv)
from losses import sw3d_temporal, variance_hinge
from losses.variance_hinge import trace_cov

MODEL_NAME = "transformer_rowcol_centroidxy"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_h_tensor(json_path: Path, n_bins: int, family: str, device):
    """Load anchor JSON -> (n_bins, 4, 4) tensor + anchor int.
    Missing bins (and the anchor itself) -> identity 4x4."""
    with open(json_path) as f:
        d = json.load(f)
    anchor = int(d["anchor"])
    H = np.tile(np.eye(4, dtype=np.float32), (n_bins, 1, 1))
    n_present = 0
    for sj, fams in d["pairs"].items():
        H[int(sj)] = np.asarray(fams[family], dtype=np.float32)
        n_present += 1
    print(f"[e2e] loaded {n_present}/{n_bins} matrices from "
          f"{json_path.name} (family={family}, anchor={anchor}; "
          f"missing → identity)")
    return torch.from_numpy(H).to(device), anchor


def load_session_index(device):
    """Compute (n_bins, sid_np, sid_full_gpu) from cfg.H5_PATH on the fly.

    Replaces the chunked-H5's pre-materialized `session_id` dataset and
    `n_sessions` attr — see h5_index.compute_session_index. ~300 ms for
    N ~ 4M spikes (single CPU pass), called once at startup."""
    from h5_index import compute_session_index
    idx = compute_session_index(cfg.H5_PATH, chunk_size_s=1.0,
                                keep_gaps=False)
    sid_np = idx["session_id"]
    return idx["n_sessions"], sid_np, torch.from_numpy(sid_np).to(device)


def filter_split(in_path: Path, out_path: Path, sid_np: np.ndarray,
                 anchor_bin: int):
    """Keep only spikes whose session_id >= anchor_bin (ICP coverage)."""
    idx = np.load(in_path).astype(np.int64)
    if anchor_bin == 0:
        np.save(out_path, idx); return len(idx), len(idx)
    keep = sid_np[idx] >= anchor_bin
    np.save(out_path, idx[keep])
    return int(keep.sum()), len(idx)


def freeze_layers(model: nn.Module, mode: str):
    for p in model.parameters():
        p.requires_grad = False
    # Always train the output side.
    for p in model.head.parameters():
        p.requires_grad = True
    for p in model.centroid_mlp.parameters():
        p.requires_grad = True
    if mode == "head_plus_last":
        for p in model.encoder.layers[-1].parameters():
            p.requires_grad = True
    elif mode == "head":
        pass
    else:
        raise ValueError(f"unknown unfreeze mode: {mode}")
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total     = sum(p.numel() for p in model.parameters())
    print(f"[e2e] freeze mode={mode}  trainable={n_trainable:,}/{n_total:,}")
    return n_trainable, n_total


def load_dredge_motion(npz_path: Path, device):
    """Load DREDge motion.npz and return a dict of CPU/GPU tensors.

    Schema: displacement (T, ny_w), temporal_bins_s (T,), spatial_bins_um (ny_w,).
    For 1D rigid: ny_w == 1. For non-rigid: ny_w > 1, bilinear interp in y.
    """
    z = np.load(npz_path)
    return dict(
        displacement=torch.from_numpy(z["displacement"].astype(np.float32)).to(device),
        t=torch.from_numpy(z["temporal_bins_s"].astype(np.float32)).to(device),
        y=torch.from_numpy(z["spatial_bins_um"].astype(np.float32)).to(device),
    )


def compute_dredge_target(ys_local, cs_xy, t_spike, dred):
    """y-only per-spike target from DREDge motion field.

    target_y = ys_local_y - dredge_dy_at(t_spike, ys_local_y + cs_y)
    target_x, target_z = ys_local_x, ys_local_z   (DREDge doesn't move x/z)
    """
    # Convert to global y for spatial interp (DREDge is fit on global y).
    global_y = ys_local[:, 1] + cs_xy[:, 1]
    disp = dred["displacement"]; tb = dred["t"]; yw = dred["y"]
    # time interp
    tb_cpu = tb.cpu().numpy(); ts_cpu = t_spike.detach().cpu().numpy()
    if disp.shape[1] == 1:
        per_t = np.interp(ts_cpu, tb_cpu, disp[:, 0].cpu().numpy())
        dy = torch.from_numpy(per_t.astype(np.float32)).to(ys_local.device)
    else:
        nw = disp.shape[1]
        per_win = np.empty((len(ts_cpu), nw), dtype=np.float32)
        disp_np = disp.cpu().numpy()
        for i in range(nw):
            per_win[:, i] = np.interp(ts_cpu, tb_cpu, disp_np[:, i])
        yw_cpu = yw.cpu().numpy(); gy_cpu = global_y.detach().cpu().numpy()
        dy_np = np.array([np.interp(yq, yw_cpu, per_win[i])
                          for i, yq in enumerate(gy_cpu)], dtype=np.float32)
        dy = torch.from_numpy(dy_np).to(ys_local.device)
    target = ys_local.clone()
    target[:, 1] = ys_local[:, 1] - dy
    return target


def compute_anchor_target(ys_local: torch.Tensor, cs_xy: torch.Tensor,
                          H_batch: torch.Tensor) -> torch.Tensor:
    """
    ys_local : (B, 3)  original xyz_local_tpca target
    cs_xy    : (B, 2)  centroid xy (un-normalized)
    H_batch  : (B, 4, 4) per-spike anchor-frame transform

    Returns target_local_anchor (B, 3) =
       (H @ [global_xyz, 1])[:3] / w  -  cs_pad
    where global_xyz = ys_local + cs_pad, cs_pad = (cs_x, cs_y, 0).
    """
    B = ys_local.shape[0]
    cs_pad = torch.cat([cs_xy, torch.zeros(B, 1, device=cs_xy.device,
                                            dtype=cs_xy.dtype)], dim=1)
    global_pos = ys_local + cs_pad                              # (B, 3)
    homo = torch.cat([global_pos,
                      torch.ones(B, 1, device=cs_xy.device,
                                  dtype=cs_xy.dtype)], dim=1)   # (B, 4)
    transformed = torch.bmm(H_batch, homo.unsqueeze(-1)).squeeze(-1)  # (B,4)
    w = transformed[:, 3:4].clamp(min=1e-12)
    g_anchor = transformed[:, :3] / w                                # (B,3)
    return g_anchor - cs_pad


# ---------------------------------------------------------------------------
# Train / eval loops
# ---------------------------------------------------------------------------
def build_loader(index_path, input_field, batch_size, num_workers,
                 shuffle, seed):
    ds = ChunkedH5Dataset(index_path=index_path, input_field=input_field,
                           shuffle=shuffle, seed=seed)
    loader = DataLoader(
        ds, batch_size=batch_size, num_workers=num_workers,
        pin_memory=True, collate_fn=collate_fn,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )
    return loader, ds


def step_batch(model, waves, ys, cs, spike_idx, mean, std, sid_full, H_tensor,
               loss_fn, amp, target_source="icp_json", dred=None,
               t_per_spike=None, predict_residual=False,
               alpha_y_dredge=1.0, lambda_sw3d=0.0, beta_var=0.0,
               var_tau=0.0, n_bins_t=30, n_slices=64, sw3d_p=2,
               sw3d_mode="adjacent", sw3d_min_spikes_per_bin=16):
    """One forward + composed loss.

    Loss = α · SmoothL1(Δ_pred, target − ys)        # existing y-DREDge term
         + λ · SW3D(per-time-bin clouds of y_pred_abs)
         + β · max(0, τ − tr(Cov(y_pred_abs)))      # anti-collapse hinge

    Returns (y_pred_abs, target, loss_total, components_dict). The dict carries
    detached scalars for per-step CSV logging.
    """
    waves = waves.to(sid_full.device, non_blocking=True)
    ys    = ys.to(sid_full.device,    non_blocking=True)
    cs    = cs.to(sid_full.device,    non_blocking=True)
    spike_idx = spike_idx.to(sid_full.device, non_blocking=True)
    if target_source == "icp_json":
        sid_b = sid_full[spike_idx]                         # (B,)
        H_b   = H_tensor[sid_b]                              # (B, 4, 4)
        target = compute_anchor_target(ys, cs[:, :2], H_b)   # (B, 3)
    elif target_source == "dredge_npz":
        ts = t_per_spike[spike_idx]
        target = compute_dredge_target(ys, cs[:, :2], ts, dred)
    else:
        raise ValueError(f"unknown target_source: {target_source}")
    x    = preprocess_waveform(waves)
    c_xy = normalize_centroid_xy(cs, mean, std)
    with torch.amp.autocast("cuda", enabled=amp):
        out = model(x, c_xy)
        if predict_residual:
            l_dredge = loss_fn(out, target - ys)
            y_pred_abs = ys + out                  # absolute prediction
        else:
            l_dredge = loss_fn(out, target)
            y_pred_abs = out
        # SW3D needs autocast off to keep sort/scatter numerics sane on fp32.
        # Always compute on fp32 promoted tensors regardless of AMP.
    n_dropped = 0
    if lambda_sw3d > 0.0:
        ts_for_bin = t_per_spike[spike_idx]
        l_sw3d, n_dropped = sw3d_temporal(
            y_pred_abs.float(), ts_for_bin.float(),
            n_bins=n_bins_t, n_slices=n_slices, p=sw3d_p,
            mode=sw3d_mode, min_spikes_per_bin=sw3d_min_spikes_per_bin)
    else:
        l_sw3d = y_pred_abs.new_zeros(())
    if beta_var > 0.0:
        l_var = variance_hinge(y_pred_abs.float(), float(var_tau))
    else:
        l_var = y_pred_abs.new_zeros(())
    loss_total = (alpha_y_dredge * l_dredge
                  + lambda_sw3d * l_sw3d
                  + beta_var * l_var)
    components = {
        "L_dredge": l_dredge.detach(),
        "L_sw3d": l_sw3d.detach(),
        "L_var": l_var.detach(),
        "tr_cov": trace_cov(y_pred_abs.detach().float()),
        "n_bins_dropped": int(n_dropped),
    }
    return y_pred_abs, target, loss_total, components


def train_one_epoch(model, loader, dataset, optimizer, loss_fn, scaler,
                    device, grad_clip, amp, epoch, log_every,
                    mean, std, sid_full, H_tensor,
                    target_source="icp_json", dred=None, t_per_spike=None,
                    predict_residual=False,
                    alpha_y_dredge=1.0, lambda_sw3d=0.0, beta_var=0.0,
                    var_tau=0.0, n_bins_t=30, n_slices=64, sw3d_p=2,
                    sw3d_mode="adjacent", sw3d_min_spikes_per_bin=16,
                    per_step_csv=None, max_steps=-1, step_state=None):
    """One pass through the train loader.

    step_state is a dict with key "global_step" so the caller can carry the
    running step counter across epochs and use it for max-steps early-exit.
    """
    model.train()
    dataset.set_epoch(epoch)
    acc = GPUStatsAccum(device)
    step = 0; t0 = time.time()
    comp_sum = {"L_dredge": 0.0, "L_sw3d": 0.0, "L_var": 0.0,
                "tr_cov": 0.0, "n_bins_dropped": 0}
    comp_n = 0
    if step_state is None:
        step_state = {"global_step": 0}
    early_stop = False
    for waves, ys, cs, _sess, spike_idx in loader:
        optimizer.zero_grad(set_to_none=True)
        y_pred, target, loss, comps = step_batch(
            model, waves, ys, cs, spike_idx, mean, std,
            sid_full, H_tensor, loss_fn, amp,
            target_source=target_source, dred=dred,
            t_per_spike=t_per_spike, predict_residual=predict_residual,
            alpha_y_dredge=alpha_y_dredge, lambda_sw3d=lambda_sw3d,
            beta_var=beta_var, var_tau=var_tau,
            n_bins_t=n_bins_t, n_slices=n_slices, sw3d_p=sw3d_p,
            sw3d_mode=sw3d_mode,
            sw3d_min_spikes_per_bin=sw3d_min_spikes_per_bin)
        if amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], grad_clip)
            scaler.step(optimizer); scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], grad_clip)
            optimizer.step()
        acc.update(y_pred, target, loss); step += 1
        step_state["global_step"] += 1

        l_dredge_s = float(comps["L_dredge"].item())
        l_sw3d_s   = float(comps["L_sw3d"].item())
        l_var_s    = float(comps["L_var"].item())
        tr_cov_s   = float(comps["tr_cov"].item())
        n_dropped  = int(comps["n_bins_dropped"])
        comp_sum["L_dredge"] += l_dredge_s
        comp_sum["L_sw3d"]   += l_sw3d_s
        comp_sum["L_var"]    += l_var_s
        comp_sum["tr_cov"]   += tr_cov_s
        comp_sum["n_bins_dropped"] += n_dropped
        comp_n += 1

        if per_step_csv is not None:
            append_metrics_csv(per_step_csv, {
                "global_step": int(step_state["global_step"]),
                "epoch": int(epoch),
                "loss": float(loss.detach().item()),
                "L_dredge": l_dredge_s,
                "L_sw3d": l_sw3d_s,
                "L_var": l_var_s,
                "tr_cov": tr_cov_s,
                "n_bins_dropped": n_dropped,
            })

        if step % log_every == 0:
            n, ml, rmse3d = acc.snapshot()
            sps = n / max(time.time() - t0, 1e-9)
            print(f"  [ep {epoch:02d} step {step:>6d} gs {step_state['global_step']:>6d}] "
                  f"loss={ml:.4f} rmse3d={rmse3d:.3f} "
                  f"L_d={l_dredge_s:.3f} L_sw={l_sw3d_s:.3f} "
                  f"L_v={l_var_s:.3f} trC={tr_cov_s:.2f} "
                  f"drop={n_dropped} sps={sps:.0f}", flush=True)

        if max_steps > 0 and step_state["global_step"] >= max_steps:
            early_stop = True
            break
    out = acc.finalize(); out["epoch_time_sec"] = time.time() - t0
    out["steps"] = step
    out["global_step"] = int(step_state["global_step"])
    if comp_n > 0:
        out["mean_L_dredge"]      = comp_sum["L_dredge"] / comp_n
        out["mean_L_sw3d"]        = comp_sum["L_sw3d"]   / comp_n
        out["mean_L_var"]         = comp_sum["L_var"]    / comp_n
        out["mean_tr_cov"]        = comp_sum["tr_cov"]   / comp_n
        out["mean_n_bins_dropped"] = comp_sum["n_bins_dropped"] / comp_n
    out["early_stop"] = bool(early_stop)
    return out


@torch.no_grad()
def evaluate(model, loader, loss_fn, device, amp, mean, std,
             sid_full, H_tensor, target_source="icp_json", dred=None,
             t_per_spike=None, predict_residual=False):
    """Validation: only the existing SmoothL1 term, no SW3D / variance hinge.

    The headline tracker is val rmse_3d_local, which is unaffected by which
    train-time loss combination we used. SW3D / variance hinge are training-
    side regularizers — adding them to val would make val_loss incomparable
    across variants for no diagnostic gain."""
    model.eval()
    acc = GPUStatsAccum(device)
    for waves, ys, cs, _sess, spike_idx in loader:
        y_pred, target, loss, _ = step_batch(
            model, waves, ys, cs, spike_idx, mean, std,
            sid_full, H_tensor, loss_fn, amp,
            target_source=target_source, dred=dred,
            t_per_spike=t_per_spike, predict_residual=predict_residual,
            alpha_y_dredge=1.0, lambda_sw3d=0.0, beta_var=0.0)
        acc.update(y_pred, target, loss)
    return acc.finalize()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input-field", default=cfg.INPUT_FIELD_DEFAULT,
                   choices=["waveforms", "waveforms_tpca"])
    p.add_argument("--pretrained-run", default="raw2tpca",
                   help="run name under runs/ to init from "
                        "(loads <run>/best_model.pt)")
    p.add_argument("--target-source", default="icp_json",
                   choices=["icp_json", "dredge_npz"],
                   help="icp_json: per-bin 4x4 from --anchor-json (default). "
                        "dredge_npz: per-spike y-shift from DREDge motion.npz "
                        "given by --dredge-motion (x/z target = monopole).")
    p.add_argument("--anchor-json", default=None, type=Path,
                   help="path to pairwise_transform_matrices.json "
                        "(required if --target-source=icp_json)")
    p.add_argument("--anchor-family", default="affine",
                   choices=["translation","rigid","similarity","affine","projective"])
    p.add_argument("--dredge-motion", default=None, type=Path,
                   help="path to DREDge motion.npz "
                        "(required if --target-source=dredge_npz)")
    p.add_argument("--predict-residual", action="store_true",
                   help="model output is interpreted as Δxyz; final = "
                        "xyz_local_tpca + Δ. Head is zero-inited after "
                        "loading pretrain (so initial Δ ≈ 0 ⇒ final ≈ "
                        "monopole). Loss is on (Δ_pred, target − ys).")
    p.add_argument("--unfreeze", default="head",
                   choices=["head", "head_plus_last"])
    p.add_argument("--run-name",  required=True)
    p.add_argument("--run-root",  type=Path, default=cfg.ROOT / "runs")
    p.add_argument("--splits-dir", type=Path, default=cfg.SPLITS_DIR)
    p.add_argument("--epochs",       type=int,   default=20)
    p.add_argument("--batch-size",   type=int,   default=2048)
    p.add_argument("--num-workers",  type=int,   default=4)
    p.add_argument("--lr",           type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--smooth-l1-beta", type=float, default=5.0)
    p.add_argument("--grad-clip",    type=float, default=5.0)
    p.add_argument("--amp",          action="store_true", default=True)
    p.add_argument("--no-amp",       dest="amp", action="store_false")
    p.add_argument("--early-stop-patience", type=int, default=6)
    p.add_argument("--sched-patience", type=int, default=2)
    p.add_argument("--sched-factor", type=float, default=0.5)
    p.add_argument("--min-lr",       type=float, default=1e-6)
    p.add_argument("--seed",         type=int, default=20260503)
    p.add_argument("--log-every",    type=int, default=200)
    # --- exp03b: composed loss flags ---
    p.add_argument("--alpha-y-dredge", type=float, default=1.0,
                   help="weight on the existing SmoothL1(Δ, target-ys) term")
    p.add_argument("--lambda-sw3d", type=float, default=0.0,
                   help="weight on Sliced Wasserstein 3D loss")
    p.add_argument("--beta-var", type=float, default=0.0,
                   help="weight on the variance-hinge anti-collapse term")
    p.add_argument("--var-tau", type=float, default=-1.0,
                   help="anti-collapse threshold; if <0 auto-init from "
                        "tr(Cov(ys)) on the first batch")
    p.add_argument("--n-bins-t", type=int, default=30,
                   help="number of time-bins per batch for SW3D")
    p.add_argument("--n-slices", type=int, default=64,
                   help="number of random projections for SW3D")
    p.add_argument("--sw3d-p", type=int, default=2,
                   help="exponent for SW3D (2 = squared)")
    p.add_argument("--sw3d-mode", default="adjacent",
                   choices=["adjacent", "all_pairs"])
    p.add_argument("--sw3d-min-spikes-per-bin", type=int, default=16)
    p.add_argument("--max-steps", type=int, default=-1,
                   help="if >0, stop training after this many optimizer "
                        "steps (smoke test); val/test still run on best")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    run_dir = args.run_root / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[e2e] run_dir = {run_dir}", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[e2e] device  = {device}", flush=True)

    mean, std = _centroid_tensors()

    # --- session_id and target source ---
    print(f"[e2e] computing session index from {cfg.H5_PATH.name}...",
          flush=True)
    n_bins, sid_np, sid_full = load_session_index(device)
    print(f"[e2e] n_bins={n_bins}  N_spikes={len(sid_np):,}", flush=True)

    H_tensor = None; anchor_bin = 0
    dred = None; t_per_spike = None
    if args.target_source == "icp_json":
        if args.anchor_json is None:
            raise SystemExit("--anchor-json required when --target-source=icp_json")
        H_tensor, anchor_bin = load_h_tensor(
            args.anchor_json, n_bins, args.anchor_family, device)
    elif args.target_source == "dredge_npz":
        if args.dredge_motion is None:
            raise SystemExit("--dredge-motion required when --target-source=dredge_npz")
        dred = load_dredge_motion(args.dredge_motion, device)
        print(f"[e2e] loaded DREDge motion ({args.dredge_motion.name}) "
              f"disp.shape={dred['displacement'].shape}", flush=True)
        anchor_bin = 0  # DREDge corrects relative to t=0 by construction

    # Always build per-spike time tensor — used by both DREDge target
    # construction and the SW3D temporal binning.
    with h5py.File(cfg.H5_PATH, "r") as f:
        sample = f["sample_index"][:].astype(np.int64)
        fs = float(f.attrs.get("fs", 30000.0))
    t_per_spike = torch.from_numpy(
        (sample / fs).astype(np.float32)).to(device)
    print(f"[e2e] t_per_spike: N={len(t_per_spike):,} fs={fs} "
          f"span={float(t_per_spike.max()-t_per_spike.min()):.1f}s", flush=True)

    # --- filtered splits (only spikes with session_id >= anchor_bin) ---
    fsplits = run_dir / "splits_filtered"
    fsplits.mkdir(exist_ok=True)
    for name in ("train", "val", "test"):
        src = args.splits_dir / f"{name}.npy"
        if not src.exists():
            print(f"[e2e] WARNING: {src} missing"); continue
        kept, total = filter_split(src, fsplits / f"{name}.npy",
                                    sid_np, anchor_bin)
        print(f"[e2e]   {name}: {kept:,}/{total:,} spikes "
              f"(session_id >= {anchor_bin})", flush=True)

    train_loader, train_ds = build_loader(
        fsplits / "train.npy", args.input_field,
        args.batch_size, args.num_workers, shuffle=True, seed=args.seed)
    val_loader, val_ds = build_loader(
        fsplits / "val.npy", args.input_field,
        args.batch_size, args.num_workers, shuffle=False, seed=args.seed)
    print(f"[e2e] train n={train_ds.total_spikes():,}  "
          f"val n={val_ds.total_spikes():,}", flush=True)

    # --- model + load pretrained ---
    model = build_model(MODEL_NAME).to(device)
    pre_path = args.run_root / args.pretrained_run / "best_model.pt"
    if not pre_path.exists():
        raise SystemExit(f"pretrained checkpoint not found: {pre_path}")
    ckpt = torch.load(pre_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    print(f"[e2e] loaded pretrained {pre_path} (ep {ckpt.get('epoch','?')})",
          flush=True)

    if args.predict_residual:
        # head is a nn.Sequential ending in Linear(head_dim2, 3). Zero that
        # final layer so initial Δ = 0 ⇒ final = monopole. SKIP this if
        # the loaded checkpoint was already trained with residual head —
        # zeroing it would discard learned Δ predictions.
        already_residual = bool(ckpt.get("predict_residual", False))
        if already_residual:
            print("[e2e] resuming from residual-trained checkpoint — keeping "
                  "head[-1] weights (skipping zero-init).", flush=True)
        else:
            final_lin = model.head[-1]
            if not isinstance(final_lin, nn.Linear):
                raise SystemExit(f"expected Linear at head[-1], got {type(final_lin)}")
            nn.init.zeros_(final_lin.weight)
            nn.init.zeros_(final_lin.bias)
            print("[e2e] zero-init head[-1] (Linear) — residual interpretation "
                  "(model output Δxyz, final = monopole + Δ)", flush=True)

    n_trainable, n_total = freeze_layers(model, args.unfreeze)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=args.sched_factor,
        patience=args.sched_patience, min_lr=args.min_lr)
    loss_fn = nn.SmoothL1Loss(beta=args.smooth_l1_beta)
    scaler  = torch.amp.GradScaler("cuda", enabled=args.amp)

    # tau auto-init for the variance-hinge term: read one batch, compute
    # tr(Cov(ys[:, :3])) as the floor. Skipped (set to 0) if --beta-var is 0.
    var_tau = float(args.var_tau)
    if args.beta_var > 0.0 and var_tau < 0.0:
        first_iter = iter(train_loader)
        _, ys0, _, _, _ = next(first_iter)
        ys0 = ys0.to(device)
        var_tau = float(trace_cov(ys0[:, :3].float()).item())
        print(f"[e2e] var_tau auto-initialized from first batch: {var_tau:.3f}",
              flush=True)
        del first_iter, ys0
    elif args.beta_var <= 0.0:
        var_tau = 0.0

    cfg_out = {
        "input_field": args.input_field,
        "pretrained_run": args.pretrained_run,
        "target_source": args.target_source,
        "anchor_json": str(args.anchor_json) if args.anchor_json else None,
        "anchor_bin": int(anchor_bin),
        "anchor_family": args.anchor_family,
        "dredge_motion": str(args.dredge_motion) if args.dredge_motion else None,
        "predict_residual": bool(args.predict_residual),
        "unfreeze": args.unfreeze,
        "n_trainable": n_trainable, "n_total": n_total,
        "epochs": args.epochs, "batch_size": args.batch_size,
        "lr": args.lr, "weight_decay": args.weight_decay,
        "smooth_l1_beta": args.smooth_l1_beta, "grad_clip": args.grad_clip,
        "early_stop_patience": args.early_stop_patience,
        "sched_patience": args.sched_patience, "sched_factor": args.sched_factor,
        "min_lr": args.min_lr, "seed": args.seed,
        "n_bins": n_bins,
        # exp03b composed loss
        "alpha_y_dredge": float(args.alpha_y_dredge),
        "lambda_sw3d":    float(args.lambda_sw3d),
        "beta_var":       float(args.beta_var),
        "var_tau":        float(var_tau),
        "n_bins_t":       int(args.n_bins_t),
        "n_slices":       int(args.n_slices),
        "sw3d_p":         int(args.sw3d_p),
        "sw3d_mode":      str(args.sw3d_mode),
        "sw3d_min_spikes_per_bin": int(args.sw3d_min_spikes_per_bin),
        "max_steps":      int(args.max_steps),
    }
    (run_dir / "config.json").write_text(json.dumps(cfg_out, indent=2))

    best_val = float("inf"); best_epoch = -1; no_improve = 0
    train_csv    = run_dir / "metrics_train.csv"
    val_csv      = run_dir / "metrics_val.csv"
    per_step_csv = run_dir / "metrics_per_step.csv"
    step_state   = {"global_step": 0}

    for epoch in range(1, args.epochs + 1):
        tm = train_one_epoch(model, train_loader, train_ds, optimizer, loss_fn,
                             scaler, device, args.grad_clip, args.amp,
                             epoch, args.log_every, mean, std,
                             sid_full, H_tensor,
                             target_source=args.target_source, dred=dred,
                             t_per_spike=t_per_spike,
                             predict_residual=args.predict_residual,
                             alpha_y_dredge=args.alpha_y_dredge,
                             lambda_sw3d=args.lambda_sw3d,
                             beta_var=args.beta_var,
                             var_tau=var_tau,
                             n_bins_t=args.n_bins_t,
                             n_slices=args.n_slices,
                             sw3d_p=args.sw3d_p,
                             sw3d_mode=args.sw3d_mode,
                             sw3d_min_spikes_per_bin=args.sw3d_min_spikes_per_bin,
                             per_step_csv=per_step_csv,
                             max_steps=args.max_steps,
                             step_state=step_state)
        tm["epoch"] = epoch
        append_metrics_csv(train_csv, tm)

        vm = evaluate(model, val_loader, loss_fn, device, args.amp,
                      mean, std, sid_full, H_tensor,
                      target_source=args.target_source, dred=dred,
                      t_per_spike=t_per_spike,
                      predict_residual=args.predict_residual)
        vm["epoch"] = epoch
        append_metrics_csv(val_csv, vm)
        scheduler.step(vm["rmse_3d_local"])
        cur_lr = optimizer.param_groups[0]["lr"]
        print(f"[e2e] ep {epoch:02d} train_loss={tm['loss']:.4f} "
              f"train_rmse3d={tm['rmse_3d_local']:.3f} | "
              f"val_loss={vm['loss']:.4f} val_rmse3d={vm['rmse_3d_local']:.3f} "
              f"| lr={cur_lr:.2e}", flush=True)

        if vm["rmse_3d_local"] < best_val - 1e-5:
            best_val = vm["rmse_3d_local"]; best_epoch = epoch; no_improve = 0
            torch.save({"epoch": epoch, "model_state": model.state_dict(),
                        "val_rmse_3d_local": best_val,
                        "input_field": args.input_field,
                        "model_name": MODEL_NAME,
                        "anchor_bin": anchor_bin,
                        "anchor_family": args.anchor_family,
                        "unfreeze": args.unfreeze,
                        "target_source": args.target_source,
                        "predict_residual": bool(args.predict_residual)},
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
            "anchor_bin": anchor_bin, "anchor_family": args.anchor_family,
            "unfreeze": args.unfreeze,
        }, run_dir / "last_model.pt")
        if stop:
            print(f"[e2e] early stop at ep {epoch}", flush=True); break
        if tm.get("early_stop", False):
            print(f"[e2e] max-steps reached ({step_state['global_step']}); "
                  f"stopping at ep {epoch}", flush=True); break

    test_idx = fsplits / "test.npy"
    if test_idx.exists():
        print(f"[e2e] loading best checkpoint (ep {best_epoch})", flush=True)
        ckpt = torch.load(run_dir / "best_model.pt", map_location=device,
                          weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        loader, _ = build_loader(test_idx, args.input_field,
                                 args.batch_size, args.num_workers,
                                 shuffle=False, seed=args.seed)
        m = evaluate(model, loader, loss_fn, device, args.amp, mean, std,
                     sid_full, H_tensor,
                     target_source=args.target_source, dred=dred,
                     t_per_spike=t_per_spike,
                     predict_residual=args.predict_residual)
        m["epoch"] = best_epoch
        append_metrics_csv(run_dir / "metrics_test.csv", m)
        print(f"  test: rmse3d={m['rmse_3d_local']:.3f} "
              f"mae_y={m['mae_y_local']:.3f}", flush=True)

    print(f"[e2e] DONE  run_dir={run_dir}", flush=True)


if __name__ == "__main__":
    main()
