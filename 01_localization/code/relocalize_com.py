"""
Re-localize a session with **Center of Mass** (CoM) on TPCA-cleaned dense
waveforms. Spike times, peak channels, and TPCA basis are reused from the
existing monopolar-triangulation pipeline (`relocalize_clean.py`) so the
only thing that varies between methods is the localizer node itself.

Pipeline per shank:
    PeakRetriever
      → ExtractDenseWaveforms(ms_before=5.0, ms_after=5.0)
        → TemporalPCADenoising(pca_model=<reused from relocalize_clean>)
          → LocalizeCenterOfMass(radius_um=75, feature='ptp')

Reusing the saved TPCA basis (rather than refitting) is intentional: it
keeps the denoised waveforms identical across methods, so DREDge differences
downstream reflect localizer differences alone.

Usage
-----
    python relocalize_com.py --session AL032_2020-06-03 [--overwrite]
"""
from __future__ import annotations
import argparse
import logging
import os
import pickle
import sys
import time
from pathlib import Path

# Lustre/GPFS — disable HDF5 file locking before h5py import.
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py  # noqa: E402
import numpy as np  # noqa: E402

from spikeinterface.sortingcomponents.peak_localization.center_of_mass import LocalizeCenterOfMass  # noqa: E402
from spikeinterface.sortingcomponents.waveforms.temporal_pca import TemporalPCADenoising  # noqa: E402
from spikeinterface.core.node_pipeline import (  # noqa: E402
    run_node_pipeline, PeakRetriever, ExtractDenseWaveforms,
)

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import config as cfg  # noqa: E402
from build_session_h5 import (  # noqa: E402
    PEAKS_DTYPE,
    load_and_preprocess,
    load_ks_arrays,
    compute_geometry,
)
from unitmatch_lookup import build_lookup  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


N_JOBS_RELOC    = 20
MS_BEFORE_RELOC = cfg.MS_BEFORE
MS_AFTER_RELOC  = cfg.MS_AFTER

# Same TPCA basis path written by relocalize_clean.py.
FIT_WINDOW_SECONDS = 300.0
FIT_N_TRAIN        = 10_000


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True, choices=cfg.SESSIONS)
    p.add_argument("--overwrite", action="store_true",
                   help="Overwrite existing xy_global_com / xy_local_com if present.")
    return p.parse_args()


def tpca_path_for(session: str) -> Path:
    return cfg.ROOT / "models" / "tpca_fresh" / (
        f"{session}_k7_n{FIT_N_TRAIN}_recordingslice{int(FIT_WINDOW_SECONDS)}s.pkl"
    )


def localize_per_shank_com(rec, spikes: dict, pca_model) -> np.ndarray:
    """Per-shank CoM localizer reading TPCA-denoised dense waveforms."""
    n_total = len(spikes["sample_index"])
    locations = np.zeros(n_total, dtype=[("x", "f8"), ("y", "f8")])

    shank_arr = spikes["shank"]
    for shank in np.unique(shank_arr):
        mask = shank_arr == shank
        if not mask.any():
            continue
        idx = np.flatnonzero(mask)
        n_this = len(idx)
        log.info("[shank %d] CoM localizing %d spikes", int(shank), n_this)

        peaks = np.zeros(n_this, dtype=PEAKS_DTYPE)
        peaks["sample_index"]  = spikes["sample_index"][idx]
        peaks["channel_index"] = spikes["peak_channel"][idx].astype(np.int64)
        peaks["amplitude"]     = spikes["amplitude"][idx]
        peaks["segment_index"] = 0

        peak_source = PeakRetriever(rec, peaks)
        dense_wf    = ExtractDenseWaveforms(
            rec,
            ms_before     = MS_BEFORE_RELOC,
            ms_after      = MS_AFTER_RELOC,
            parents       = [peak_source],
            return_output = False,
        )
        tpca_node   = TemporalPCADenoising(
            rec,
            parents       = [peak_source, dense_wf],
            pca_model     = pca_model,
            return_output = False,
        )
        localize    = LocalizeCenterOfMass(
            rec,
            parents       = [peak_source, tpca_node],
            return_output = True,
            radius_um     = cfg.RADIUS_UM,
            feature       = "ptp",
        )

        t0 = time.time()
        locs = run_node_pipeline(
            rec,
            nodes      = [peak_source, dense_wf, tpca_node, localize],
            job_kwargs = dict(
                n_jobs         = N_JOBS_RELOC,
                chunk_duration = cfg.LOCALIZE_CHUNK_DURATION,
                mp_context     = cfg.LOCALIZE_MP_CONTEXT,
                progress_bar   = True,
            ),
        )
        log.info("[shank %d] CoM done in %.1f s", int(shank), time.time() - t0)
        locations["x"][idx] = locs["x"]
        locations["y"][idx] = locs["y"]

    return locations


def write_h5_additions(h5_path: Path,
                       xy_global_com: np.ndarray,
                       xy_local_com: np.ndarray,
                       pca_model_path: Path,
                       overwrite: bool):
    gz = dict(compression=cfg.H5_COMPRESSION, compression_opts=cfg.H5_COMPRESSION_OPTS)
    with h5py.File(h5_path, "a", locking=False) as h:
        N_h5 = int(h.attrs["n_spikes"])
        if xy_global_com.shape != (N_h5, 2):
            raise RuntimeError(
                f"xy_global_com shape {xy_global_com.shape} does not match n_spikes={N_h5}"
            )

        for name in ("xy_global_com", "xy_local_com"):
            if name in h:
                if not overwrite:
                    raise FileExistsError(
                        f"{name!r} already exists in {h5_path}; pass --overwrite to force"
                    )
                del h[name]

        h.create_dataset("xy_global_com", data=xy_global_com.astype(np.float64),
                         chunks=(min(16384, N_h5), 2), **gz)
        h.create_dataset("xy_local_com",  data=xy_local_com.astype(np.float64),
                         chunks=(min(16384, N_h5), 2), **gz)

        h.attrs["com_relocalize_done"]              = True
        h.attrs["com_relocalize_pca_path"]          = str(pca_model_path)
        h.attrs["com_relocalize_window_ms_before"]  = float(MS_BEFORE_RELOC)
        h.attrs["com_relocalize_window_ms_after"]   = float(MS_AFTER_RELOC)
        h.attrs["com_relocalize_n_jobs"]            = np.int32(N_JOBS_RELOC)
        h.attrs["com_relocalize_radius_um"]         = float(cfg.RADIUS_UM)
        h.attrs["com_relocalize_feature"]           = "ptp"


def load_session_recording_and_spikes(session: str):
    """Cohort-aware recording + spike-list loader, identical to
    `relocalize_clean.run_session` up through the boundary filter."""
    h5_path = cfg.session_h5_path(session)
    if not h5_path.exists():
        raise FileNotFoundError(f"H5 missing: {h5_path}")

    if cfg.is_no_ks_session(session):
        if cfg.is_manual_al032(session):
            from al032_manual.build_h5 import load_and_preprocess_cbin_native
            rec = load_and_preprocess_cbin_native(session)
        else:
            from build_session_h5_detect import load_and_preprocess_spikeglx
            import tempfile
            tmpdir = Path(tempfile.mkdtemp(prefix=f"reloc_com_{session}_"))
            rec = load_and_preprocess_spikeglx(session, tmpdir)
        fs              = rec.get_sampling_frequency()
        n_total_samples = rec.get_num_samples(segment_index=0)
        assert fs == cfg.FS, f"fs mismatch: {fs} vs {cfg.FS}"
        with h5py.File(h5_path, "r", locking=False) as h:
            sample_index  = h["sample_index"][:].astype(np.int64)
            peak_channel  = h["peak_channel"][:].astype(np.int32)
            amplitude     = h["amplitude"][:].astype(np.float32)
            ks_cluster_id = h["ks_cluster_id"][:].astype(np.int64)
            shank_arr     = h["shank"][:].astype(np.int8)
        cp = rec.get_channel_locations().astype(np.float64)
        from utils.neighbors import build_shank_layout
        shank_of, *_ = build_shank_layout(
            cp[:, 0], cp[:, 1], shank_x_threshold=cfg.SHANK_X_THRESHOLD,
        )
        spikes = dict(
            sample_index      = sample_index,
            ks_cluster_id     = ks_cluster_id,
            amplitude         = amplitude,
            peak_channel      = peak_channel,
            shank             = shank_arr,
            channel_positions = cp,
            channel_map       = np.arange(rec.get_num_channels(), dtype=np.int64),
            shank_of          = shank_of,
        )
    else:
        ks_channel_positions = np.load(
            cfg.ks_dir(session) / "channel_positions.npy"
        ).astype(np.float64)
        safe_end = cfg.SESSION_SAFE_END_SAMPLE.get(session)
        rec = load_and_preprocess(cfg.raw_session_dir(session), safe_end,
                                  ks_channel_positions)
        fs              = rec.get_sampling_frequency()
        n_total_samples = rec.get_num_samples(segment_index=0)
        assert fs == cfg.FS, f"fs mismatch: {fs} vs {cfg.FS}"
        ci_path, mt_path = cfg.clusinfo_for(session)
        um = build_lookup(ci_path, mt_path)
        sess_idx = um["sess_idx_of"][session]
        with open(ci_path, "rb") as f:
            ci = pickle.load(f)
        good_units = np.asarray(ci["good_units"][sess_idx]).reshape(-1).astype(np.int64)
        spikes = load_ks_arrays(session, good_units)

    nbefore_full = int(cfg.MS_BEFORE * fs / 1000)
    nafter_full  = int(cfg.MS_AFTER  * fs / 1000)
    si_arr = spikes["sample_index"]
    in_bounds = (si_arr >= nbefore_full) & (si_arr < n_total_samples - nafter_full)
    if not in_bounds.all():
        n_drop = int((~in_bounds).sum())
        log.warning("Dropping %d / %d spikes outside bounds.", n_drop, len(si_arr))
        L = len(in_bounds)
        spikes = {
            k: (v[in_bounds] if isinstance(v, np.ndarray) and len(v) == L else v)
            for k, v in spikes.items()
        }
    return rec, spikes


def main():
    args    = parse_args()
    session = args.session

    log.info("=" * 60)
    log.info("relocalize_com  |  %s", session)
    log.info("=" * 60)
    wall0 = time.time()

    h5_path  = cfg.session_h5_path(session)
    pca_path = tpca_path_for(session)
    if not pca_path.exists():
        raise FileNotFoundError(
            f"TPCA basis missing: {pca_path}\n"
            f"Run relocalize_clean.py for {session} first to fit the basis."
        )
    with open(pca_path, "rb") as f:
        pca_model = pickle.load(f)["pca"]
    log.info("Loaded TPCA basis from %s (k=%d, evr_sum=%.4f)",
             pca_path, pca_model.n_components_,
             float(pca_model.explained_variance_ratio_.sum()))

    rec, spikes = load_session_recording_and_spikes(session)

    locations_xy = localize_per_shank_com(rec, spikes, pca_model)

    # Build a 3-field locations array so compute_geometry's xyz_local math runs
    # — but we throw the z column away and only keep (x, y) locally.
    locations_3 = np.zeros(len(locations_xy), dtype=[
        ("x", "f8"), ("y", "f8"), ("z", "f8"),
    ])
    locations_3["x"] = locations_xy["x"]
    locations_3["y"] = locations_xy["y"]
    _, _, xyz_local_3 = compute_geometry(spikes, locations_3)

    xy_global_com = np.stack([locations_xy["x"], locations_xy["y"]], axis=1)
    xy_local_com  = xyz_local_3[:, :2]   # drop z-zero column

    write_h5_additions(
        h5_path,
        xy_global_com,
        xy_local_com,
        pca_path,
        overwrite=args.overwrite,
    )

    log.info("Wrote xy_global_com, xy_local_com → %s", h5_path)
    log.info("Wall time: %.1f s (%.1f min)",
             time.time() - wall0, (time.time() - wall0) / 60)


if __name__ == "__main__":
    main()
