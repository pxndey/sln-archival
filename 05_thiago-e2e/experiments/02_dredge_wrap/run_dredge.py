"""Parameterized DREDge fit per recording.

Adapts comparison/dredge_dataset1_p1.py to derive RAW_DIR + probe from
cfg.H5_PATH.stem (e.g. "dataset2_p1" -> /scratch/ap7151/data/neurips-26-extra-motion/dataset2/, probe=p1).

Outputs land at comparison/dredge_outputs/<stem>/{rigid,nonrigid}/{motion.npz,
drift.csv, drift{,_heatmap}.png}.

Submit one job per recording missing from comparison/dredge_outputs/.
"""
from __future__ import annotations
import argparse, json, os, re, shutil, sys, tempfile, time
from pathlib import Path

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import spikeinterface.extractors as se
from spikeinterface.sortingcomponents.motion import estimate_motion

THIS = Path(__file__).resolve().parent
ROOT = THIS.parent.parent       # 05_thiago-e2e/
COMP = ROOT / "comparison"
sys.path.insert(0, str(ROOT))
import config as cfg                                                    # noqa

H5      = cfg.H5_PATH
STEM    = cfg.H5_PATH.stem                                              # e.g. dataset2_p1
m       = re.match(r"(dataset\d+)_(p\d+)", STEM)
if m is None:
    raise SystemExit(f"H5 stem '{STEM}' must be 'dataset<N>_p<M>'")
DSDIR   = m.group(1)            # dataset1, dataset2, dataset3
PROBE   = m.group(2)            # p1, p2

RAW_BASE = Path(f"/scratch/ap7151/data/neurips-26-extra-motion/{DSDIR}")
# .bin filename varies in g0/g1 — glob to find it
BIN_HITS = sorted(RAW_BASE.glob(f"{PROBE}_g*_t0.imec0.ap.bin"))
if not BIN_HITS:
    raise SystemExit(f"no .bin found for {PROBE} under {RAW_BASE}")
BIN_FILE = BIN_HITS[0]
META_FILE = BIN_FILE.with_suffix(".meta")
if not META_FILE.exists():
    raise SystemExit(f"missing meta: {META_FILE}")

OUT_DIR = COMP / "dredge_outputs" / STEM
OUT_DIR.mkdir(parents=True, exist_ok=True)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def symlink_probe_into_tmpdir() -> Path:
    tmp = Path(tempfile.mkdtemp(prefix=f"sglx_{STEM}_"))
    log(f"tmpdir: {tmp}")
    for src in (BIN_FILE, META_FILE):
        dst = tmp / src.name
        os.symlink(src, dst)
        log(f"  ln -s {src.name}")
    return tmp


def build_peaks_and_locations():
    with h5py.File(H5, "r", rdcc_nbytes=256 * 1024 * 1024) as f:
        N = f["sample_index"].shape[0]
        log(f"N spikes: {N:,}")
        sample_index = f["sample_index"][:].astype(np.int64)
        peak_channel = f["peak_channel"][:].astype(np.int64)
        amplitude    = f["amplitude"][:].astype(np.float32)
        xyz_global   = f["xyz_global_tpca"][:].astype(np.float64)
    peaks_dt = np.dtype([
        ("sample_index", np.int64), ("channel_index", np.int64),
        ("amplitude", np.float32), ("segment_index", np.int64),
    ])
    peaks = np.empty(N, dtype=peaks_dt)
    peaks["sample_index"]  = sample_index
    peaks["channel_index"] = peak_channel
    peaks["amplitude"]     = amplitude
    peaks["segment_index"] = 0
    peak_loc_dt = np.dtype([("x", np.float32), ("y", np.float32),
                            ("z", np.float32)])
    peak_locations = np.empty(N, dtype=peak_loc_dt)
    peak_locations["x"] = xyz_global[:, 0].astype(np.float32)
    peak_locations["y"] = xyz_global[:, 1].astype(np.float32)
    peak_locations["z"] = xyz_global[:, 2].astype(np.float32)
    return peaks, peak_locations


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="both",
                   choices=["rigid", "nonrigid", "both"])
    args = p.parse_args()

    log(f"H5={H5}  STEM={STEM}  RAW={BIN_FILE}")
    log(f"OUT_DIR={OUT_DIR}  mode={args.mode}")

    tmpdir = symlink_probe_into_tmpdir()
    rec    = se.read_spikeglx(str(tmpdir), stream_id="imec0.ap")
    log(f"recording: dur={rec.get_total_duration():.1f}s "
        f"fs={rec.sampling_frequency:.0f}  n_chan={rec.get_num_channels()}")
    peaks, peak_locations = build_peaks_and_locations()

    runs = []
    if args.mode in ("rigid", "both"):
        runs.append(("rigid", dict(rigid=True)))
    if args.mode in ("nonrigid", "both"):
        runs.append(("nonrigid", dict(rigid=False)))

    for tag, kwargs in runs:
        log(f"=== estimating {tag} motion ===")
        t0 = time.time()
        motion = estimate_motion(rec, peaks, peak_locations,
                                 method="dredge_ap", **kwargs)
        # SI API: displacement and temporal_bins_s are list-per-segment;
        # spatial_bins_um is shared across segments (1D ndarray). Index
        # the first two with [0]; leave spatial_bins_um un-indexed.
        disp = motion.displacement[0]
        tb   = motion.temporal_bins_s[0]
        yw   = np.atleast_1d(motion.spatial_bins_um)
        log(f"  done {tag} in {time.time()-t0:.1f}s  "
            f"disp.shape={disp.shape}  yw.shape={yw.shape}")
        sub = OUT_DIR / tag
        sub.mkdir(parents=True, exist_ok=True)
        np.savez(sub / "motion.npz",
                 displacement=disp,
                 temporal_bins_s=tb,
                 spatial_bins_um=yw)
        log(f"  wrote {sub/'motion.npz'}")
        # quick drift plot
        if tag == "rigid":
            fig, ax = plt.subplots(figsize=(11, 4))
            ax.plot(tb, disp[:, 0], lw=1.2)
            ax.set_xlabel("time (s)"); ax.set_ylabel("Δy (µm)")
            ax.set_title(f"{STEM} — DREDge rigid (raw output, not zeroed)")
            ax.grid(alpha=0.3)
            fig.tight_layout(); fig.savefig(sub / "drift.png", dpi=160)
            plt.close(fig)
        else:
            fig, ax = plt.subplots(figsize=(11, 4))
            im = ax.imshow(disp.T, aspect="auto", origin="lower",
                            extent=(float(tb[0]), float(tb[-1]),
                                    float(yw[0]), float(yw[-1])),
                            cmap="RdBu_r")
            fig.colorbar(im, label="Δy (µm)")
            ax.set_xlabel("time (s)"); ax.set_ylabel("y window center (µm)")
            ax.set_title(f"{STEM} — DREDge nonrigid drift heatmap")
            fig.tight_layout(); fig.savefig(sub / "drift_heatmap.png", dpi=160)
            plt.close(fig)
        # csv
        if tag == "rigid":
            with open(sub / "drift.csv", "w") as out:
                out.write("session,ty_um\n")
                for t, dy in zip(tb, disp[:, 0]):
                    out.write(f"{t:.6f},{dy:.4f}\n")
        else:
            with open(sub / "drift.csv", "w") as out:
                cols = ",".join(f"y{c:.0f}" for c in yw)
                out.write(f"session,{cols}\n")
                for t, row in zip(tb, disp):
                    vals = ",".join(f"{v:.4f}" for v in row)
                    out.write(f"{t:.6f},{vals}\n")

    shutil.rmtree(tmpdir, ignore_errors=True)
    log("done")


if __name__ == "__main__":
    main()
