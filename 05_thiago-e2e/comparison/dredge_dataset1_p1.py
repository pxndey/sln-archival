"""SpikeInterface DREDge (Boussard/Varol/Windolf 2021) motion estimation
on dataset1_p1.

Pipeline:
  1. Symlink dataset1's p1 .bin/.meta into a fresh tmpdir to avoid the
     SI stream-name collision (p1 + p2 in same dir).
  2. Load via se.read_spikeglx(tmpdir, stream_id="imec0.ap").
  3. Build `peaks` and `peak_locations` from dataset1_p1_chunked.h5.
  4. Run `estimate_motion(..., method='dredge_ap', ...)` — both rigid
     (single drift trace) and non-rigid (per-depth-window).
  5. Save Motion objects + drift CSVs + figures.

Outputs (under motion_estimation/):
  rigid/motion.npz, rigid/drift.csv, rigid/drift.png
  nonrigid/motion.npz, nonrigid/drift.csv, nonrigid/drift_heatmap.png
  compare_estimators.png   (DREDge rigid vs ICP-anchor vs xcorr-anchor)
"""
import argparse, json, os, shutil, tempfile, time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import spikeinterface.extractors as se
from spikeinterface.sortingcomponents.motion import estimate_motion

import sys
ROOT     = Path(__file__).resolve().parent.parent
COMP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import config as cfg                                                  # noqa: E402

# Per-dataset retargeting points. Override by editing these lines or by
# wrapping the script with a CLI argparse layer. Defaults are dataset1_p1.
H5        = cfg.H5_PATH                                                # via H5_PATH env
RAW_DIR   = Path("/scratch/ap7151/neurips-week/00_raw/data/"
                 "neurips-26-extra-motion/dataset1")
PROBE     = "p1"
ICP_CSV   = Path("/scratch/ap7151/neurips-week/04_matching/results/within/"
                 "dataset1_p1/icp_anchor_metrics.csv")
# session_shift_metrics.csv is xcorr-based — out of scope per project policy
# (KS4 internal drift only). Set to None to skip the xcorr overlay.
XCORR_CSV = None

OUT_DIR   = COMP_DIR / "dredge_outputs" / cfg.H5_PATH.stem
OUT_DIR.mkdir(parents=True, exist_ok=True)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def symlink_probe_into_tmpdir(raw_dir: Path, probe: str) -> Path:
    """Symlink only this probe's .bin/.meta into a tmpdir so SI's
    read_spikeglx doesn't collide with the second probe in the same dir.
    """
    tmp = Path(tempfile.mkdtemp(prefix=f"sglx_{probe}_"))
    log(f"tmpdir: {tmp}")
    for ext in (".bin", ".meta"):
        src = raw_dir / f"{probe}_g0_t0.imec0.ap{ext}"
        dst = tmp / src.name
        os.symlink(src, dst)
        log(f"  ln -s {src.name}")
    return tmp


def build_peaks_and_locations():
    """Load fields from chunked H5 and pack into the SI dtypes."""
    with h5py.File(H5, "r", rdcc_nbytes=256 * 1024 * 1024) as f:
        N = f["sample_index"].shape[0]
        log(f"N spikes: {N:,}")
        sample_index = f["sample_index"][:].astype(np.int64)
        peak_channel = f["peak_channel"][:].astype(np.int64)
        amplitude    = f["amplitude"][:].astype(np.float32)
        x = f["xyz_global_tpca"][:, 0].astype(np.float32)
        y = f["xyz_global_tpca"][:, 1].astype(np.float32)
        z = f["xyz_global_tpca"][:, 2].astype(np.float32)
        alpha = f["alpha_tpca"][:].astype(np.float32)

    peaks_dtype = np.dtype([
        ("sample_index", "int64"),
        ("channel_index", "int64"),
        ("amplitude", "float32"),
        ("segment_index", "int64"),
    ])
    peaks = np.zeros(N, dtype=peaks_dtype)
    peaks["sample_index"]  = sample_index
    peaks["channel_index"] = peak_channel
    peaks["amplitude"]     = amplitude
    peaks["segment_index"] = 0

    loc_dtype = np.dtype([
        ("x", "float32"), ("y", "float32"),
        ("z", "float32"), ("alpha", "float32"),
    ])
    peak_locations = np.zeros(N, dtype=loc_dtype)
    peak_locations["x"] = x
    peak_locations["y"] = y
    peak_locations["z"] = z
    peak_locations["alpha"] = alpha
    return peaks, peak_locations


def load_recording():
    tmp = symlink_probe_into_tmpdir(RAW_DIR, PROBE)
    log("loading SpikeGLX recording (lazy/memmapped)")
    rec = se.read_spikeglx(folder_path=str(tmp), stream_id="imec0.ap",
                           load_sync_channel=False)
    log(f"recording: fs={rec.get_sampling_frequency()}  "
        f"n_chan={rec.get_num_channels()}  "
        f"dur={rec.get_total_duration():.1f} s")
    return rec, tmp


def save_motion(motion, out_dir: Path, label: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    # Motion has .displacement (T, n_windows), .temporal_bins_s (T,),
    # .spatial_bins_um (n_windows,)
    disp = motion.displacement[0]                    # segment 0
    t    = motion.temporal_bins_s[0]                 # (T,)
    y_w  = motion.spatial_bins_um                    # (n_windows,) — depths
    if disp.ndim == 1:
        disp = disp[:, None]
    np.savez(out_dir / "motion.npz",
             displacement=disp, temporal_bins_s=t, spatial_bins_um=y_w)
    df = pd.DataFrame(disp, columns=[f"y={float(y):.0f}um" for y in y_w])
    df.insert(0, "t_s", t)
    df.to_csv(out_dir / "drift.csv", index=False)
    log(f"  wrote {out_dir/'motion.npz'}")
    log(f"  wrote {out_dir/'drift.csv'}  "
        f"(T={len(t)}  n_windows={len(y_w)}  "
        f"disp_range={disp.min():.2f}..{disp.max():.2f} µm)")
    return disp, t, y_w


def plot_rigid(disp, t, out_dir: Path):
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(t, disp[:, 0], lw=1)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("time (s)"); ax.set_ylabel("Δy (µm)")
    ax.set_title("DREDge rigid drift estimate (single trace)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "drift.png", dpi=160)
    plt.close(fig)
    log(f"  wrote {out_dir/'drift.png'}")


def plot_nonrigid(disp, t, y_w, out_dir: Path):
    fig, ax = plt.subplots(figsize=(12, 5))
    im = ax.imshow(disp.T, aspect="auto", origin="lower",
                   extent=[t[0], t[-1], y_w[0], y_w[-1]],
                   cmap="RdBu_r",
                   vmin=-np.max(np.abs(disp)), vmax=np.max(np.abs(disp)))
    plt.colorbar(im, ax=ax, label="Δy (µm)")
    ax.set_xlabel("time (s)"); ax.set_ylabel("depth window center (µm)")
    ax.set_title(f"DREDge non-rigid drift estimate "
                 f"({len(y_w)} depth windows)")
    fig.tight_layout()
    fig.savefig(out_dir / "drift_heatmap.png", dpi=160)
    plt.close(fig)
    log(f"  wrote {out_dir/'drift_heatmap.png'}")


def plot_compare(rigid_disp, rigid_t):
    """Overlay DREDge rigid vs ICP-anchor and xcorr-anchor estimates."""
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(rigid_t, rigid_disp[:, 0], lw=1.2,
            label="DREDge rigid (SpikeInterface)", color="C3")
    if ICP_CSV.exists():
        df = pd.read_csv(ICP_CSV).sort_values("session")
        ax.plot(df["session"], df["ty_um"], lw=0.7, alpha=0.6,
                label="ICP anchor (translation Δy)")
    if XCORR_CSV is not None and XCORR_CSV.exists():
        df = pd.read_csv(XCORR_CSV).sort_values("session")
        ax.plot(df["session"], df["best_shift_y_um"], lw=0.7, alpha=0.6,
                label="xcorr anchor (5 µm bins)")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("time (s)  [≈ 1 s session]")
    ax.set_ylabel("Δy vs reference (µm)")
    ax.set_title("dataset1_p1 — drift estimates: DREDge vs ICP vs xcorr")
    ax.grid(alpha=0.3); ax.legend(fontsize=9)
    fig.tight_layout()
    out = OUT_DIR / "compare_estimators.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    log(f"wrote {out}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["rigid", "nonrigid", "both"],
                   default="both")
    p.add_argument("--bin-s", type=float, default=1.0,
                   help="time bin (s) for histograms")
    p.add_argument("--bin-um", type=float, default=1.0,
                   help="depth bin (µm) for histograms")
    p.add_argument("--win-step-um", type=float, default=400.0)
    p.add_argument("--win-scale-um", type=float, default=450.0)
    p.add_argument("--max-disp-um", type=float, default=200.0,
                   help="max plausible displacement; passed as method_kwarg")
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.time()
    rec, tmp = load_recording()
    try:
        peaks, peak_locations = build_peaks_and_locations()

        # --- rigid ---
        if args.mode in ("rigid", "both"):
            log("estimate_motion: dredge_ap rigid")
            motion_r = estimate_motion(
                rec, peaks=peaks, peak_locations=peak_locations,
                direction="y", rigid=True, method="dredge_ap",
                bin_s=args.bin_s, bin_um=args.bin_um,
                max_disp_um=args.max_disp_um,
                progress_bar=True, verbose=True,
            )
            disp_r, t_r, y_r = save_motion(motion_r, OUT_DIR / "rigid",
                                           "rigid")
            plot_rigid(disp_r, t_r, OUT_DIR / "rigid")
            plot_compare(disp_r, t_r)

        # --- non-rigid ---
        if args.mode in ("nonrigid", "both"):
            log("estimate_motion: dredge_ap non-rigid")
            motion_nr = estimate_motion(
                rec, peaks=peaks, peak_locations=peak_locations,
                direction="y", rigid=False, method="dredge_ap",
                win_step_um=args.win_step_um,
                win_scale_um=args.win_scale_um,
                bin_s=args.bin_s, bin_um=args.bin_um,
                max_disp_um=args.max_disp_um,
                progress_bar=True, verbose=True,
            )
            disp_nr, t_nr, y_nr = save_motion(motion_nr,
                                              OUT_DIR / "nonrigid",
                                              "nonrigid")
            plot_nonrigid(disp_nr, t_nr, y_nr, OUT_DIR / "nonrigid")
    finally:
        try:
            shutil.rmtree(tmp)
            log(f"cleaned up {tmp}")
        except Exception as e:
            log(f"WARN: failed to clean tmpdir {tmp}: {e}")

    log(f"DONE  elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
