"""One-shot expensive cache for plotting.

Runs the SLN forward pass over the entire spike set (the only operation that
genuinely needs a GPU) and persists everything any future plot would need:

    inference/<H5_STEM>/
        manifest.json          provenance + which checkpoint / motion file
        gl_raw.npy             (N, 3)   raw monopolar (xyz_global_tpca)
        gl_sln.npy             (N, 3)   SLN best forward output
        gl_sln_corrected.npy   (N, 3)   gl_sln − final_motion
        time_s.npy             (N,)     spike time (sample_index / fs)
        amplitude.npy          (N,)     for color encoding
        peak_channel.npy       (N,)     for per-channel slicing
        bin_id.npy             (N,)     1 s time bin index
        final_motion.npz       copy of the run's final motion package

After this runs once per dataset, every downstream plot is CPU-cheap:
mmap the .npy files, no H5 / model / DREDGE re-run.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config as cfg
import dredge_wrapper as dw
from h5_dataset import H5InMemory
from model import (chunked_forward, load_pretrained, preprocess_waveform)


@torch.no_grad()
def gl_from_sln(ckpt_path: Path, mem: H5InMemory,
                cmean: np.ndarray, cstd: np.ndarray,
                device: torch.device, batch_size: int = 4096) -> np.ndarray:
    model = load_pretrained(ckpt_path, device); model.eval()
    waves = torch.from_numpy(mem.waveforms)
    cen   = torch.from_numpy(mem.centroid)
    cm = torch.tensor(cmean, dtype=torch.float32)
    cs = torch.tensor(cstd,  dtype=torch.float32)
    cen_norm = (cen[:, :2] - cm) / cs
    out = np.empty((mem.n_spikes, 3), dtype=np.float32)
    for s in range(0, mem.n_spikes, batch_size):
        e = min(s + batch_size, mem.n_spikes)
        x = preprocess_waveform(waves[s:e].to(device, non_blocking=True))
        c = cen_norm[s:e].to(device, non_blocking=True)
        cl = chunked_forward(model, x, c)
        gl = cen[s:e].to(device) + cl
        out[s:e] = gl.detach().cpu().numpy()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True,
                   help="Run dir under runs/ holding sln_best.pt + final_motion.npz.")
    p.add_argument("--ckpt", choices=["best", "last"], default="best")
    p.add_argument("--input-field", default="waveforms",
                   choices=["waveforms", "waveforms_tpca"])
    p.add_argument("--out-root", type=Path,
                   default=cfg.ROOT / "inference",
                   help="Default: <project>/inference/")
    args = p.parse_args()

    run_dir = cfg.RUNS_DIR / args.run_name
    ckpt = run_dir / f"sln_{args.ckpt}.pt"
    if not ckpt.exists():
        alt = run_dir / "sln_last.pt"
        if alt.exists():
            print(f"[cache] {ckpt.name} missing; using {alt.name}", flush=True)
            ckpt = alt
        else:
            raise FileNotFoundError(f"no sln_*.pt under {run_dir}")
    motion_npz = run_dir / "final_motion.npz"

    out_dir = args.out_root / cfg.STEM
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[cache] H5={cfg.H5_PATH.name}  ckpt={ckpt.name}  device={device}",
          flush=True)
    print(f"[cache] out_dir={out_dir}", flush=True)

    t0 = time.time()
    mem = H5InMemory(cfg.H5_PATH, input_field=args.input_field)
    print(f"[cache] H5 loaded in {time.time() - t0:.1f}s", flush=True)

    s = cfg.load_centroid_stats()
    cmean = np.array([s["x_mean"], s["y_mean"]], dtype=np.float32)
    cstd  = np.array([s["x_std"],  s["y_std"]],  dtype=np.float32)

    t0 = time.time()
    gl_sln = gl_from_sln(ckpt, mem, cmean, cstd, device)
    print(f"[cache] SLN forward done in {time.time() - t0:.1f}s", flush=True)

    if motion_npz.exists():
        pkg = dw.MotionPackage.load(motion_npz)
        gl_sln_corr = dw.apply_motion_from_package(pkg, gl_sln, mem.time_s)
        shutil.copyfile(motion_npz, out_dir / "final_motion.npz")
        motion_used = motion_npz.name
    else:
        print(f"[cache] WARN: {motion_npz} missing — saving uncorrected gl_sln only.",
              flush=True)
        gl_sln_corr = gl_sln.copy()
        motion_used = None

    bin_id = np.clip(np.floor(mem.time_s / cfg.BIN_S).astype(np.int64),
                     0, int(np.ceil(mem.duration_s / cfg.BIN_S)) - 1)

    np.save(out_dir / "gl_raw.npy",            mem.xyz_global_tpca)
    np.save(out_dir / "gl_sln.npy",            gl_sln)
    np.save(out_dir / "gl_sln_corrected.npy",  gl_sln_corr)
    np.save(out_dir / "time_s.npy",            mem.time_s)
    np.save(out_dir / "amplitude.npy",         mem.amplitude)
    np.save(out_dir / "peak_channel.npy",      mem.peak_channel)
    np.save(out_dir / "bin_id.npy",            bin_id)

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    manifest = {
        "h5_stem":       cfg.H5_STEM,
        "shank":         int(cfg.SHANK),
        "stem":          cfg.STEM,
        "max_time_s":    float(cfg.MAX_TIME_S),
        "h5_path":       str(cfg.H5_PATH),
        "run_name":      args.run_name,
        "ckpt_file":     ckpt.name,
        "ckpt_k_outer":  int(ck.get("k_outer", -1)),
        "ckpt_epoch":    int(ck.get("epoch", -1)),
        "ckpt_val_rho":  float(ck.get("val_rho", float("nan"))),
        "input_field":   args.input_field,
        "motion_used":   motion_used,
        "n_spikes":      int(mem.n_spikes),
        "duration_s":    float(mem.duration_s),
        "fs":            float(mem.fs),
        "bin_s":         float(cfg.BIN_S),
        "voxel_pitch_um": cfg.VOXEL_PITCH_UM,
        "x_lo": cfg.X_LO, "x_hi": cfg.X_HI,
        "y_lo": cfg.Y_LO, "y_hi": cfg.Y_HI,
        "computed_at":   datetime.utcnow().isoformat() + "Z",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[cache] DONE  → {out_dir}", flush=True)
    for f in sorted(out_dir.iterdir()):
        sz = f.stat().st_size
        print(f"  {f.name:30s}  {sz / 1e6:8.2f} MB")


if __name__ == "__main__":
    main()
