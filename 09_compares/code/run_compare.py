"""ZigZag drift-correction comparison harness.

For one (session, probe, method) tuple:
  1. Get peak locations (x, y, z) per spike.
  2. Run SpikeInterface DREDGe (`estimate_motion(method="dredge_ap")`) on
     those peaks to get a Motion object.
  3. Save peaks, peak_locations, and the Motion to disk.

Inputs:
  --h5         path to /scratch/ap7151/neurips-week/01_localization/h5/<stem>.h5
  --method     monopolar | com | grid_convolution | ours
  --out-root   /scratch/tjv235/zigzag_compare/out
  --inference-root  (only for method=ours) /scratch/ap7151/neurips-week/05_proposed/inference

Localization sources:
  monopolar:        H5["xyz_global"]    (Boussard monopolar triangulation,
                    already produced by ap7151's localization pipeline)
  com:              center-of-mass over the 10 neighbor_channels per peak,
                    weighted by per-channel peak amplitude
  grid_convolution: SpikeInterface-style grid_convolution scoring over a
                    fine xy grid using the 10 neighbor amplitudes; argmax
                    pick in (x,y), depth z=median(neighbor x).
                    Implemented locally because raw .bin reads for SI's
                    `localize_peaks` would be prohibitively I/O-heavy
                    (~15 TB read per 2 M-peak session).
  ours:             load gl_sln_corrected.npy + final_motion.npz from
                    ap7151's 05_proposed/inference/<stem>/

DREDGe is run on a stub recording that exposes only the channel geometry
and num_samples (no raw voltage required), following the existing
ap7151 dredge_wrapper pattern.

Output layout:
  out/<stem>/<method>/
      peak_locations.npy      (N, 3) float32  (x, y, z) in µm
      peak_sample_index.npy   (N,)  int64
      peak_channel.npy        (N,)  int64
      peak_amplitude.npy      (N,)  float32
      motion/                 SpikeInterface Motion folder
      manifest.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np

ZIGZAG_ROOT = Path("/scratch/tjv235/zigzag_compare")
sys.path.insert(0, str(ZIGZAG_ROOT / "code"))

from probe_geom import derive_channel_locations  # noqa: E402


# ---------------------------------------------------------------------------
# Localization back-ends
# ---------------------------------------------------------------------------
def _localize_monopolar(h5_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(h5_path, "r") as f:
        xyz = f["xyz_global"][:].astype(np.float64)
        si  = f["sample_index"][:].astype(np.int64)
        pc  = f["peak_channel"][:].astype(np.int64)
        amp = np.abs(f["amplitude"][:]).astype(np.float32)
    return xyz, si, pc, amp


def _localize_com(h5_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Center-of-mass over each spike's 10 neighbor_channels."""
    with h5py.File(h5_path, "r") as f:
        si  = f["sample_index"][:].astype(np.int64)
        pc  = f["peak_channel"][:].astype(np.int64)
        amp = np.abs(f["amplitude"][:]).astype(np.float32)
        nbr = f["neighbor_channels"][:].astype(np.int64)            # (N, 10)
        wfm = f["waveforms"]                                         # (N, 10, T)
        N, K, T = wfm.shape
        # Per-(spike, neighbor) amplitude = max-abs over time
        # Stream in chunks to avoid loading 14 GB at once.
        per_ch_amp = np.empty((N, K), dtype=np.float32)
        chunk = 200_000
        for s in range(0, N, chunk):
            e = min(s + chunk, N)
            w = wfm[s:e]
            per_ch_amp[s:e] = np.max(np.abs(w), axis=2)

    locs2d = derive_channel_locations(h5_path)                       # (n_ch, 2) -> x,y
    n_ch = locs2d.shape[0]
    # Some neighbor entries can be -1 (boundary padding); mask them.
    valid = (nbr >= 0) & (nbr < n_ch)
    xy = np.where(valid[..., None], locs2d[np.clip(nbr, 0, n_ch - 1)],
                  np.zeros(2, dtype=np.float32))                     # (N, K, 2)
    w = (per_ch_amp * valid).astype(np.float64)                       # (N, K)
    w_sum = w.sum(axis=1)                                            # (N,)
    safe = w_sum > 0
    com = np.zeros((per_ch_amp.shape[0], 2), dtype=np.float64)
    com[safe] = (w[safe, :, None] * xy[safe]).sum(axis=1) / w_sum[safe, None]
    com[~safe] = locs2d[pc[~safe]]
    z = np.zeros(per_ch_amp.shape[0], dtype=np.float64)               # depth ≡ 0
    xyz = np.stack([com[:, 0], com[:, 1], z], axis=1)
    return xyz, si, pc, amp


def _localize_grid_convolution(h5_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Grid-convolution style localization.

    For each spike: build a 2D Gaussian-decay template on a fine xy grid
    centered around the peak channel, score against the 10-channel
    amplitude vector, take argmax. Mirrors the spirit of SpikeInterface's
    `grid_convolution` localizer but implemented from H5 waveforms.
    """
    with h5py.File(h5_path, "r") as f:
        si  = f["sample_index"][:].astype(np.int64)
        pc  = f["peak_channel"][:].astype(np.int64)
        amp = np.abs(f["amplitude"][:]).astype(np.float32)
        nbr = f["neighbor_channels"][:].astype(np.int64)
        wfm = f["waveforms"]
        N, K, T = wfm.shape
        per_ch_amp = np.empty((N, K), dtype=np.float32)
        chunk = 200_000
        for s in range(0, N, chunk):
            e = min(s + chunk, N)
            per_ch_amp[s:e] = np.max(np.abs(wfm[s:e]), axis=2)

    locs2d = derive_channel_locations(h5_path)
    n_ch = locs2d.shape[0]

    # Grid: ±25 µm around peak channel in x, ±35 µm in y, 5 µm pitch.
    gx = np.arange(-25.0, 25.001, 5.0)                                # 11
    gy = np.arange(-35.0, 35.001, 5.0)                                # 15
    GX, GY = np.meshgrid(gx, gy, indexing="ij")                       # (Gx, Gy)
    grid_xy = np.stack([GX.ravel(), GY.ravel()], axis=1)              # (G, 2)
    sigma = 20.0                                                       # µm

    valid = (nbr >= 0) & (nbr < n_ch)
    nbr_safe = np.clip(nbr, 0, n_ch - 1)
    nbr_xy = locs2d[nbr_safe]                                          # (N, K, 2)

    out = np.empty((N, 2), dtype=np.float64)
    chunk = 50_000
    pc_xy = locs2d[pc]                                                 # (N, 2)
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        # Candidate sources = peak_channel xy + grid offsets.   (e-s, G, 2)
        cand = pc_xy[s:e, None, :] + grid_xy[None, :, :]
        # Distances cand <-> neighbors:                          (e-s, G, K)
        dx = cand[:, :, None, 0] - nbr_xy[s:e, None, :, 0]
        dy = cand[:, :, None, 1] - nbr_xy[s:e, None, :, 1]
        d2 = dx * dx + dy * dy
        tmpl = np.exp(-d2 / (2.0 * sigma * sigma))
        # Mask invalid neighbors:
        v = valid[s:e, None, :]
        tmpl = tmpl * v
        # Score = dot(template, observed_amplitudes), normalized by ||tmpl||.
        obs = per_ch_amp[s:e, None, :]                                # (b, 1, K)
        num = (tmpl * obs).sum(axis=2)
        den = np.sqrt((tmpl * tmpl).sum(axis=2)) + 1e-9
        score = num / den
        best = np.argmax(score, axis=1)
        out[s:e] = cand[np.arange(e - s), best]

    z = np.zeros(out.shape[0], dtype=np.float64)
    xyz = np.stack([out[:, 0], out[:, 1], z], axis=1)
    return xyz, si, pc, amp


def _localize_ours(h5_path: Path, inference_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    stem = h5_path.stem
    inf = inference_root / stem
    # gl_sln is the network's predicted GL (no motion subtracted),
    # which is the proper "localization" output to compare against the
    # other methods. (gl_sln_corrected = gl_sln − motion is the
    # post-correction location.)
    gl = np.load(inf / "gl_sln.npy")
    # Pad (N,2) -> (N,3)
    if gl.shape[1] == 2:
        gl = np.concatenate([gl, np.zeros((gl.shape[0], 1), dtype=gl.dtype)], axis=1)
    with h5py.File(h5_path, "r") as f:
        si  = f["sample_index"][:].astype(np.int64)
        pc  = f["peak_channel"][:].astype(np.int64)
        amp = np.abs(f["amplitude"][:]).astype(np.float32)
    return gl.astype(np.float64), si, pc, amp


LOCALIZERS = {
    "monopolar":        _localize_monopolar,
    "com":              _localize_com,
    "grid_convolution": _localize_grid_convolution,
    "ours":             _localize_ours,
}


# ---------------------------------------------------------------------------
# DREDGe via SpikeInterface
# ---------------------------------------------------------------------------
def run_dredge(h5_path: Path, peak_xyz: np.ndarray, peak_si: np.ndarray,
               peak_ch: np.ndarray, peak_amp: np.ndarray,
               win_step_um: float = 400.0, win_scale_um: float = 450.0,
               bin_s: float = 1.0, rigid: bool = False):
    """Wrap spikeinterface.estimate_motion(method='dredge_ap')."""
    from spikeinterface.core import NumpyRecording
    from spikeinterface.sortingcomponents.motion.motion_estimation import estimate_motion

    with h5py.File(h5_path, "r") as f:
        fs = float(f.attrs["fs"])
        num_samples = int(peak_si.max()) + 1

    locs2d = derive_channel_locations(h5_path)
    n_ch = locs2d.shape[0]
    dummy = np.zeros((1, n_ch), dtype=np.int16)
    rec = NumpyRecording([dummy], sampling_frequency=fs)
    rec.set_dummy_probe_from_locations(locs2d)
    rec._segments[0].num_samples = num_samples

    peak_dtype = np.dtype([
        ("sample_index", "i8"), ("channel_index", "i8"),
        ("amplitude", "f8"),    ("segment_index", "i8"),
    ])
    loc_dtype  = np.dtype([("x", "f8"), ("y", "f8"), ("z", "f8")])

    peaks = np.zeros(peak_si.shape[0], dtype=peak_dtype)
    peaks["sample_index"]  = peak_si
    peaks["channel_index"] = peak_ch
    peaks["amplitude"]     = peak_amp.astype(np.float64)
    peaks["segment_index"] = 0

    pl = np.zeros(peak_si.shape[0], dtype=loc_dtype)
    pl["x"] = peak_xyz[:, 0]
    pl["y"] = peak_xyz[:, 1]
    pl["z"] = peak_xyz[:, 2]

    motion = estimate_motion(
        recording=rec, peaks=peaks, peak_locations=pl,
        direction="y", method="dredge_ap",
        rigid=rigid, win_step_um=win_step_um, win_scale_um=win_scale_um,
        bin_s=bin_s, progress_bar=False, verbose=False,
    )
    return motion


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True, type=Path)
    ap.add_argument("--method", required=True, choices=list(LOCALIZERS))
    ap.add_argument("--out-root", type=Path,
                    default=Path("/scratch/tjv235/zigzag_compare/out"))
    ap.add_argument("--inference-root", type=Path,
                    default=Path("/scratch/ap7151/neurips-week/05_proposed/inference"))
    ap.add_argument("--rigid", action="store_true")
    ap.add_argument("--bin-s", type=float, default=1.0)
    args = ap.parse_args()

    stem = args.h5.stem
    out  = args.out_root / stem / args.method
    out.mkdir(parents=True, exist_ok=True)
    print(f"[{stem}/{args.method}] start", flush=True)

    t0 = time.time()
    if args.method == "ours":
        xyz, si, pc, amp = _localize_ours(args.h5, args.inference_root)
    else:
        xyz, si, pc, amp = LOCALIZERS[args.method](args.h5)
    print(f"[{stem}/{args.method}] localize done "
          f"(N={xyz.shape[0]}, {time.time()-t0:.1f}s)", flush=True)

    np.save(out / "peak_locations.npy",   xyz.astype(np.float32))
    np.save(out / "peak_sample_index.npy", si)
    np.save(out / "peak_channel.npy",     pc)
    np.save(out / "peak_amplitude.npy",   amp.astype(np.float32))

    t1 = time.time()
    motion = run_dredge(args.h5, xyz, si, pc, amp,
                        rigid=args.rigid, bin_s=args.bin_s)
    print(f"[{stem}/{args.method}] DREDGe done ({time.time()-t1:.1f}s)",
          flush=True)

    # SpikeInterface Motion has .save (or save_to_folder depending on version)
    motion_dir = out / "motion"
    if motion_dir.exists():
        import shutil; shutil.rmtree(motion_dir)
    if hasattr(motion, "save"):
        motion.save(motion_dir)
    else:
        motion.save_to_folder(motion_dir)

    manifest = {
        "stem":            stem,
        "method":          args.method,
        "h5_path":         str(args.h5),
        "n_spikes":        int(xyz.shape[0]),
        "rigid":           bool(args.rigid),
        "bin_s":           float(args.bin_s),
        "win_step_um":     400.0,
        "win_scale_um":    450.0,
        "elapsed_s":       float(time.time() - t0),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[{stem}/{args.method}] DONE in {manifest['elapsed_s']:.1f}s",
          flush=True)


if __name__ == "__main__":
    main()
