"""
Re-localize a session using TPCA-cleaned dense waveforms inside SI's node
pipeline. Does NOT re-extract waveforms — only writes new localizations
(`xyz_global_tpca`, `alpha_tpca`, `xyz_local_tpca`) into the existing H5.

Pipeline per shank:
    PeakRetriever
      → ExtractDenseWaveforms(ms_before=5.0, ms_after=5.0)
        → TemporalPCADenoising(pca_model=<freshly fit on first 5 min>)
          → LocalizeMonopolarTriangulation(radius_um=75, max_distance_um=150,
                                           feature='ptp')

The TPCA basis is fit fresh per session on a 5-minute slice of the
bandpass+CMR'd recording — keeps I/O bounded (~3 min) while training on
~10 k spikes drawn from the same recording the localizer will read.

Usage
-----
    python relocalize_clean.py --session AL032_2020-06-03 [--overwrite]
"""
from __future__ import annotations
import argparse
import json
import logging
import pickle
import sys
import time
from pathlib import Path

import h5py
import numpy as np

from sklearn.decomposition import PCA
from spikeinterface.sortingcomponents.peak_localization.monopolar import LocalizeMonopolarTriangulation
from spikeinterface.sortingcomponents.waveforms.temporal_pca import TemporalPCADenoising
from spikeinterface.core.node_pipeline import (
    run_node_pipeline, PeakRetriever, ExtractDenseWaveforms,
)

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import config as cfg
from build_session_h5 import (
    PEAKS_DTYPE,
    load_and_preprocess,
    load_ks_arrays,
    compute_geometry,
)
from utils.neighbors import build_neighbor_table_sliding
from unitmatch_lookup import build_lookup, lookup_triplets

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# Bumped from cfg.LOCALIZE_N_JOBS=8 — sbatch grants 24 cores, leave 4 for
# the parent + mtscomp decompression + OS overhead.
N_JOBS_RELOC = 20

# Window must match the PCA basis. Smoke-test PCA models were fit on 5+5 ms.
MS_BEFORE_RELOC = cfg.MS_BEFORE   # 5.0
MS_AFTER_RELOC  = cfg.MS_AFTER    # 5.0


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True, choices=cfg.SESSIONS)
    p.add_argument("--overwrite", action="store_true",
                   help="Overwrite existing xyz_global_tpca / alpha_tpca / xyz_local_tpca datasets if present.")
    return p.parse_args()


FIT_WINDOW_SECONDS = 300.0     # fit TPCA on the first 5 min of the recording
FIT_N_TRAIN        = 10_000    # spikes to use for the fit (×10 ch = 100 k rows)


def fit_tpca_from_recording_slice(
    rec,
    spikes: dict,
    nbr_table: np.ndarray,
    fit_window_seconds: float = FIT_WINDOW_SECONDS,
    n_train: int = FIT_N_TRAIN,
    n_components: int = 7,
    n_jobs: int = None,
):
    """
    Fit a TPCA basis on a time-slice of the (already-preprocessed) recording.

    Bounds I/O cost: only the first `fit_window_seconds` of the recording are
    decompressed for this step. All localization-eligible spikes in that
    window are randomly subsampled to `n_train`, dense waveforms are
    extracted via SI's node pipeline, then subset to each spike's 10-channel
    neighborhood and stacked as `(n_train * 10, T)` per-channel temporal
    rows for `sklearn.decomposition.PCA.fit`.

    Returns the fitted sklearn PCA.
    """
    if n_jobs is None:
        n_jobs = N_JOBS_RELOC
    fs        = rec.get_sampling_frequency()
    n_total   = rec.get_num_samples(segment_index=0)
    fit_end   = min(int(fit_window_seconds * fs), n_total)
    rec_slice = rec.frame_slice(start_frame=0, end_frame=fit_end)
    log.info("Fitting TPCA on first %.1fs of the recording (%d / %d samples)",
             fit_window_seconds, fit_end, n_total)

    si = spikes["sample_index"]
    in_window = si < fit_end
    if not in_window.any():
        raise RuntimeError("no spikes in the fit window — pick a larger window")
    pool_idx = np.flatnonzero(in_window)
    rng = np.random.default_rng(42)
    n_take = min(n_train, len(pool_idx))
    sel = np.sort(rng.choice(pool_idx, size=n_take, replace=False))
    log.info("  pool=%d  selected=%d for fit", len(pool_idx), n_take)

    samp = spikes["sample_index"][sel]
    pc   = spikes["peak_channel"][sel].astype(np.int64)
    amp  = spikes["amplitude"][sel]
    nbrs = nbr_table[pc]   # (n_take, 10)

    peaks = np.zeros(n_take, dtype=PEAKS_DTYPE)
    peaks["sample_index"]  = samp
    peaks["channel_index"] = pc
    peaks["amplitude"]     = amp
    peaks["segment_index"] = 0

    peak_source = PeakRetriever(rec_slice, peaks)
    dense_wf    = ExtractDenseWaveforms(
        rec_slice,
        ms_before     = MS_BEFORE_RELOC,
        ms_after      = MS_AFTER_RELOC,
        parents       = [peak_source],
        return_output = True,
    )

    t0 = time.time()
    waveforms = run_node_pipeline(
        rec_slice,
        nodes      = [peak_source, dense_wf],
        job_kwargs = dict(
            n_jobs         = n_jobs,
            chunk_duration = cfg.LOCALIZE_CHUNK_DURATION,
            mp_context     = cfg.LOCALIZE_MP_CONTEXT,
            progress_bar   = True,
        ),
    )
    log.info("  extracted %s waveforms in %.1fs", waveforms.shape, time.time() - t0)
    # SI returns (n_peaks, n_samples, n_channels) shape; we want each spike's
    # 10 neighbor channels as the per-channel rows for PCA training.
    n_take_real, T, _ = waveforms.shape
    flat = np.empty((n_take_real * 10, T), dtype=np.float32)
    for i in range(n_take_real):
        # waveforms[i] is (T, n_total_chan); fancy-indexing the channel axis
        # while basic-slicing the time axis returns (n_chan_picked, T) per
        # numpy's advanced-indexing rules — exactly the (C, T) we want.
        flat[i*10:(i+1)*10] = waveforms[i, :, nbrs[i]].astype(np.float32, copy=False)
    log.info("  flat shape for PCA: %s", flat.shape)

    t0 = time.time()
    pca = PCA(n_components=n_components, copy=False, svd_solver="auto")
    pca.fit(flat)
    log.info("  PCA fit in %.1fs  evr=%s  sum=%.4f",
             time.time() - t0,
             np.round(pca.explained_variance_ratio_, 4),
             float(pca.explained_variance_ratio_.sum()))
    return pca


def localize_per_shank_with_tpca(rec, spikes: dict, pca_model) -> np.ndarray:
    """Same as build_session_h5.localize_per_shank, but with TPCA inserted."""
    n_total = len(spikes["sample_index"])
    locations = np.zeros(n_total, dtype=[
        ("x", "f8"), ("y", "f8"), ("z", "f8"), ("alpha", "f8"),
    ])

    for shank in range(cfg.N_SHANKS):
        mask = spikes["shank"] == shank
        if not mask.any():
            log.info("[shank %d] no spikes — skipping localizer.", shank)
            continue
        idx = np.flatnonzero(mask)
        n_this = len(idx)
        log.info("[shank %d] localizing %d spikes (with TPCA)", shank, n_this)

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
        # TemporalPCADenoising IS-A WaveformsNode, so it provides waveforms
        # downstream; do NOT also list dense_wf as a parent of localize or
        # SI passes both → "compute() takes 4 positional arguments but 5 were given".
        localize    = LocalizeMonopolarTriangulation(
            rec,
            parents         = [peak_source, tpca_node],
            return_output   = True,
            radius_um       = cfg.RADIUS_UM,
            max_distance_um = cfg.MAX_DISTANCE_UM,
            feature         = "ptp",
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
        log.info("[shank %d] localized in %.1f s", shank, time.time() - t0)
        locations["x"][idx]     = locs["x"]
        locations["y"][idx]     = locs["y"]
        locations["z"][idx]     = locs["z"]
        locations["alpha"][idx] = locs["alpha"]

    return locations


def write_h5_additions(session: str, h5_path: Path,
                        spikes_keep_mask: np.ndarray,
                        xyz_global_tpca: np.ndarray,
                        alpha_tpca: np.ndarray,
                        xyz_local_tpca: np.ndarray,
                        pca_model_path: Path,
                        overwrite: bool):
    """
    Add the three new datasets to the existing H5. The shapes must match the
    H5's existing n_spikes (i.e. the post-boundary-filter count, since the
    H5 itself was written post-filter).
    """
    gz = dict(compression=cfg.H5_COMPRESSION, compression_opts=cfg.H5_COMPRESSION_OPTS)
    with h5py.File(h5_path, "a") as h:
        N_h5 = int(h.attrs["n_spikes"])
        N_new = int(spikes_keep_mask.sum())
        if N_new != N_h5:
            raise RuntimeError(
                f"shape mismatch vs existing H5: kept {N_new} spikes here, "
                f"existing H5 has n_spikes={N_h5}. Same boundary filter "
                f"should produce identical counts — investigate before writing."
            )

        for name in ("xyz_global_tpca", "alpha_tpca", "xyz_local_tpca"):
            if name in h:
                if not overwrite:
                    raise FileExistsError(
                        f"{name!r} already exists in {h5_path}; pass --overwrite to force"
                    )
                del h[name]

        h.create_dataset("xyz_global_tpca", data=xyz_global_tpca.astype(np.float64),
                         chunks=(min(16384, N_h5), 3), **gz)
        h.create_dataset("alpha_tpca",      data=alpha_tpca.astype(np.float64), **gz)
        h.create_dataset("xyz_local_tpca",  data=xyz_local_tpca.astype(np.float64),
                         chunks=(min(16384, N_h5), 3), **gz)

        h.attrs["tpca_relocalize_done"]              = True
        h.attrs["tpca_relocalize_pca_path"]          = str(pca_model_path)
        h.attrs["tpca_relocalize_window_ms_before"]  = float(MS_BEFORE_RELOC)
        h.attrs["tpca_relocalize_window_ms_after"]   = float(MS_AFTER_RELOC)
        h.attrs["tpca_relocalize_n_jobs"]            = np.int32(N_JOBS_RELOC)
        h.attrs["tpca_relocalize_radius_um"]         = float(cfg.RADIUS_UM)
        h.attrs["tpca_relocalize_max_distance_um"]   = float(cfg.MAX_DISTANCE_UM)


def main():
    args    = parse_args()
    session = args.session

    log.info("=" * 60)
    log.info("relocalize_clean  |  %s", session)
    log.info("=" * 60)
    wall0 = time.time()

    h5_path = cfg.session_h5_path(session)
    if not h5_path.exists():
        raise FileNotFoundError(f"H5 missing: {h5_path}")

    pca_path = cfg.ROOT / "models" / "tpca_fresh" / f"{session}_k7_n{FIT_N_TRAIN}_recordingslice{int(FIT_WINDOW_SECONDS)}s.pkl"
    pca_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Recording — branch on whether session has KS sort, and within
    # the no-KS branch on the recording format (.cbin vs SpikeGLX).
    if cfg.is_no_ks_session(session):
        if cfg.is_manual_al032(session):
            # manual_AL032 cohort: mtscomp .cbin via IBL reader, SI native
            # geometry, optional SAFE_END_SAMPLE clip — all handled by the
            # build script's helper. Spike list comes from the existing H5
            # (filled in Stage 1 by detect_peaks).
            from al032_manual.build_h5 import load_and_preprocess_cbin_native
            rec = load_and_preprocess_cbin_native(session)
        else:
            # Extra-motion: SpikeGLX dual-probe; symlink chosen probe into
            # tmpdir, use SI's native geometry, read the spike list from the
            # existing H5.
            from build_session_h5_detect import load_and_preprocess_spikeglx
            import tempfile
            tmpdir = Path(tempfile.mkdtemp(prefix=f"reloc_{session}_"))
            rec = load_and_preprocess_spikeglx(session, tmpdir)
        fs              = rec.get_sampling_frequency()
        n_total_samples = rec.get_num_samples(segment_index=0)
        assert fs == cfg.FS, f"fs mismatch: {fs} vs {cfg.FS}"
        # Read existing H5's spike list (sample_index, peak_channel, amplitude, ks_cluster_id).
        with h5py.File(h5_path, "r") as h:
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
        ks_channel_positions = cp
        good_units = None  # not used; kept for symmetry with KS branch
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

        # 2. UnitMatch lookup tables — get GOOD-cluster list for this session.
        ci_path, mt_path = cfg.clusinfo_for(session)
        log.info("Loading UnitMatch lookup tables  ci=%s", ci_path)
        um = build_lookup(ci_path, mt_path)
        if session not in um["sess_idx_of"]:
            raise RuntimeError(f"Session {session} not in ClusInfo.session_names ({ci_path})")
        sess_idx = um["sess_idx_of"][session]

        with open(ci_path, "rb") as f:
            ci = pickle.load(f)
        good_units = np.asarray(ci["good_units"][sess_idx]).reshape(-1).astype(np.int64)
        log.info("Session idx=%d  GOOD clusters=%d", sess_idx, len(good_units))

        spikes = load_ks_arrays(session, good_units)

    # 3. Apply the SAME pre-localization boundary filter as build_session_h5
    # so the resulting per-spike count matches the existing H5's n_spikes.
    nbefore_full = int(cfg.MS_BEFORE * fs / 1000)
    nafter_full  = int(cfg.MS_AFTER  * fs / 1000)
    si_arr = spikes["sample_index"]
    in_bounds = (si_arr >= nbefore_full) & (si_arr < n_total_samples - nafter_full)
    if not in_bounds.all():
        n_drop = int((~in_bounds).sum())
        log.warning("Pre-localization: dropping %d / %d spikes outside bounds [%d, %d).",
                    n_drop, len(si_arr), nbefore_full, n_total_samples - nafter_full)
        L = len(in_bounds)
        spikes = {
            k: (v[in_bounds] if isinstance(v, np.ndarray) and len(v) == L else v)
            for k, v in spikes.items()
        }

    # 4. Fit TPCA fresh on first 5 min of the recording.
    nbr_table = build_neighbor_table_sliding(
        channel_x         = ks_channel_positions[:, 0],
        channel_y         = ks_channel_positions[:, 1],
        n_rows_each_side  = cfg.N_ROWS_EACH_SIDE,
        shank_x_threshold = cfg.SHANK_X_THRESHOLD,
    )  # (n_ch, 10)
    pca_model = fit_tpca_from_recording_slice(rec, spikes, nbr_table)
    with open(pca_path, "wb") as f:
        pickle.dump({"pca": pca_model}, f)
    log.info("Saved fresh TPCA model → %s", pca_path)

    # 5. Localize-with-TPCA per shank.
    locations = localize_per_shank_with_tpca(rec, spikes, pca_model)

    # 5. Compute centroid + xyz_local from the cleaned localizations.
    nbr, centroid, xyz_local = compute_geometry(spikes, locations)

    # 6. The H5 was written post-boundary-filter, but it might have ALSO
    # dropped a few additional spikes via apply_boundary_filter (which uses
    # the SAVED-window margins). Apply that filter again to keep parity.
    sample_index = spikes["sample_index"]
    h5_filter = (sample_index >= nbefore_full) & (sample_index < n_total_samples - nafter_full)
    keep_mask = h5_filter   # already in-bounds, keep full set

    # The pre-localization filter above already did this exact check, so
    # `keep_mask` is all-True. Define it explicitly so write_h5_additions
    # can compare against H5's n_spikes for safety.
    log.info("Spikes for write: %d", int(keep_mask.sum()))

    xyz_global_tpca = np.stack([locations["x"], locations["y"], locations["z"]], axis=1)
    alpha_tpca      = locations["alpha"]
    xyz_local_tpca  = xyz_local

    write_h5_additions(
        session, h5_path,
        keep_mask,
        xyz_global_tpca,
        alpha_tpca,
        xyz_local_tpca,
        pca_path,
        overwrite=args.overwrite,
    )

    log.info("Wrote xyz_global_tpca, alpha_tpca, xyz_local_tpca → %s", h5_path)
    log.info("Wall time: %.1f s (%.1f min)",
             time.time() - wall0, (time.time() - wall0) / 60)


if __name__ == "__main__":
    main()
