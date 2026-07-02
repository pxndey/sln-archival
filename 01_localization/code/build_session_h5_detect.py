"""
Per-session H5 builder for the extra-motion datasets (no KS sort).

Same H5 schema as `build_session_h5.py`, but:
  - Recording is a SpikeGLX dual-probe directory; one probe per "session"
    (e.g. ``dataset1_p1``). We symlink the chosen probe's .bin/.meta into a
    temp dir so SI's `read_spikeglx` doesn't collide on stream `imec0.ap`.
  - The spike list comes from SI's `detect_peaks` (locally_exclusive,
    SI defaults), NOT from KS.
  - There is no UnitMatch run, so the three UM columns + `ks_cluster_id`
    are written as `-1`.

All localization, geometry, boundary-filter, H5-write, and waveform-extract
helpers are imported verbatim from `build_session_h5.py`.

Usage
-----
    python build_session_h5_detect.py --session dataset1_p1 [--overwrite]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import h5py
import numpy as np

import spikeinterface.extractors    as se
import spikeinterface.preprocessing as sp
from spikeinterface.sortingcomponents.peak_detection.main import detect_peaks

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import config as cfg
from utils.neighbors import build_shank_layout, describe_band_layout
from build_session_h5 import (
    PEAKS_DTYPE,
    localize_per_shank,
    compute_geometry,
    apply_boundary_filter,
    open_h5_and_write_meta,
    extract_waveforms,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True,
                    choices=cfg.SESSIONS_EXTRA_MOTION + cfg.SESSIONS_MISHI)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def stage_probe_into_tmpdir(session: str, tmpdir: Path) -> Path:
    """Symlink the chosen probe's .bin + .meta into `tmpdir` so
    `read_spikeglx(tmpdir, ...)` sees only one stream.

    For Steinmetz extra-motion sessions: directly symlink the .bin/.meta
    pair from the raw dataset dir (avoids dual-probe stream collision).

    For mishi sessions: the on-disk file is `<session>.dat` (CellExplorer
    rename of the SpikeGLX raw .bin) plus a SpikeGLX-format meta with a
    different basename (`linear_maze_g{0,1}_t0.imec0.ap.meta`). We symlink
    the .dat as `<meta_basename>.bin` and the meta as
    `<meta_basename>.meta` so SI's `read_spikeglx` pairs them.
    """
    if session.startswith("dataset"):
        dataset_dir, probe_basename = cfg.extra_motion_paths(session)
        for ext in ("bin", "meta"):
            src = dataset_dir / f"{probe_basename}.imec0.ap.{ext}"
            dst = tmpdir / f"{probe_basename}.imec0.ap.{ext}"
            dst.symlink_to(src)
        return tmpdir

    if session.startswith("mishi_"):
        session_dir, meta_path, meta_basename = cfg.mishi_paths(session)
        # The .dat file (any name) → tmpdir/<meta_basename>.bin
        dat_path = next(session_dir.glob("TES_sResp_*.dat"))
        (tmpdir / f"{meta_basename}.bin").symlink_to(dat_path)
        (tmpdir / f"{meta_basename}.meta").symlink_to(meta_path)
        return tmpdir

    raise ValueError(f"unknown no-KS session prefix: {session}")


def load_and_preprocess_spikeglx(session: str, tmpdir: Path):
    """SpikeGLX recording → bandpass + global CMR. No probe-frame override."""
    stage_probe_into_tmpdir(session, tmpdir)
    log.info("Loading SpikeGLX recording from %s", tmpdir)
    raw = se.read_spikeglx(str(tmpdir), stream_id="imec0.ap",
                            load_sync_channel=False)
    assert raw.get_num_segments() == 1
    cp = raw.get_channel_locations()
    log.info("  %d ch | %.0f Hz | %.1f s | x_unique=%s | y_pitch=%.1f µm | y_range=[%.1f, %.1f]",
             raw.get_num_channels(),
             raw.get_sampling_frequency(),
             raw.get_total_duration(),
             sorted(set(cp[:, 0].tolist())),
             float(np.diff(np.unique(cp[:, 1]))[0]) if len(np.unique(cp[:, 1])) > 1 else 0.0,
             float(cp[:, 1].min()), float(cp[:, 1].max()))
    log.info("Per-shank band layout:\n%s",
             describe_band_layout(cp[:, 0], cp[:, 1],
                                  shank_x_threshold=cfg.SHANK_X_THRESHOLD,
                                  band_y_threshold=cfg.BAND_Y_GAP_THRESHOLD))
    rec = sp.bandpass_filter(raw, freq_min=cfg.FREQ_MIN, freq_max=cfg.FREQ_MAX)
    rec = sp.common_reference(rec, reference="global", operator="median")
    return rec


def detect_spikes(rec) -> np.ndarray:
    """SI locally-exclusive peak detection. Returns SI peaks struct
    `(sample_index, channel_index, amplitude, segment_index)`.

    Uses the new SI API: method_kwargs and job_kwargs as separate dicts.
    The previous (flat-kwarg) API is now deprecated + asserts on conflict.
    """
    log.info("Running detect_peaks (locally_exclusive)…")
    peaks = detect_peaks(
        rec,
        method="locally_exclusive",
        method_kwargs=dict(
            peak_sign="neg",
            detect_threshold=5,
            exclude_sweep_ms=1.0,
            radius_um=50,
        ),
        job_kwargs=dict(
            n_jobs=cfg.LOCALIZE_N_JOBS,
            chunk_duration=cfg.LOCALIZE_CHUNK_DURATION,
            mp_context=cfg.LOCALIZE_MP_CONTEXT,
            progress_bar=True,
        ),
    )
    log.info("  detected %d peaks (%.1f peaks/s)", len(peaks),
             len(peaks) / max(rec.get_total_duration(), 1.0))
    return peaks


def spikes_dict_from_peaks(peaks: np.ndarray, rec) -> dict:
    """Build the same-shape dict that `localize_per_shank` / `compute_geometry`
    expect, from a fresh-detection peaks array."""
    cp = rec.get_channel_locations().astype(np.float64)
    shank_of, *_ = build_shank_layout(
        cp[:, 0], cp[:, 1], shank_x_threshold=cfg.SHANK_X_THRESHOLD,
    )

    sample_index = peaks["sample_index"].astype(np.int64)
    peak_channel = peaks["channel_index"].astype(np.int32)
    amplitude    = peaks["amplitude"].astype(np.float32)
    spike_shank  = shank_of[peak_channel].astype(np.int8)

    # Sort by sample_index — SI requires this for run_node_pipeline downstream.
    order = np.argsort(sample_index, kind="stable")
    sample_index = sample_index[order]
    peak_channel = peak_channel[order]
    amplitude    = amplitude[order]
    spike_shank  = spike_shank[order]

    # `ks_cluster_id` is required by open_h5_and_write_meta downstream — fill -1.
    ks_cluster_id = np.full(len(sample_index), -1, dtype=np.int64)

    # Channel arrays (used by compute_geometry).
    n_ch = rec.get_num_channels()
    channel_map = np.arange(n_ch, dtype=np.int64)

    return dict(
        sample_index      = sample_index,
        ks_cluster_id     = ks_cluster_id,
        amplitude         = amplitude,
        peak_channel      = peak_channel,
        shank             = spike_shank,
        channel_positions = cp,
        channel_map       = channel_map,
        shank_of          = shank_of,
    )


def main():
    args = parse_args()
    session = args.session

    log.info("=" * 60)
    log.info("build_session_h5_detect  |  %s", session)
    log.info("=" * 60)
    wall0 = time.time()

    out_path = cfg.session_h5_path(session)
    if out_path.exists() and not args.overwrite:
        log.info("%s exists — skipping (--overwrite to force).", out_path)
        return

    import tempfile
    with tempfile.TemporaryDirectory(prefix=f"build_h5_detect_{session}_") as td:
        tmpdir = Path(td)

        # 1. Load + preprocess recording
        rec = load_and_preprocess_spikeglx(session, tmpdir)
        fs              = rec.get_sampling_frequency()
        n_total_samples = rec.get_num_samples(segment_index=0)
        assert fs == cfg.FS, f"fs mismatch: {fs} vs {cfg.FS}"

        # 2. Detect peaks (SI defaults)
        peaks = detect_spikes(rec)
        spikes = spikes_dict_from_peaks(peaks, rec)

        # 3. Pre-localization boundary filter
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

        # 4. Localize per shank (single shank for these probes, but loop is generic)
        locations = localize_per_shank(rec, spikes)

        # 5. Geometry
        nbr, centroid, xyz_local = compute_geometry(spikes, locations)

        # 6. UnitMatch IDs — uniformly -1 (no UM run for these datasets)
        N = len(spikes["sample_index"])
        uid = np.full(N, -1, dtype=np.int64)
        lib = np.full(N, -1, dtype=np.int64)
        con = np.full(N, -1, dtype=np.int64)
        log.info("UM IDs: all -1 (no UnitMatch run for extra-motion datasets)")

        # 7. Apply boundary filter (defensive — most spikes already in bounds)
        spikes, locations, nbr, centroid, xyz_local, um_uids = apply_boundary_filter(
            spikes, locations, nbr, centroid, xyz_local, (uid, lib, con),
            n_total_samples, fs,
        )

        # 8. Open H5 + write metadata datasets
        h5, wf_ds, T, nbefore = open_h5_and_write_meta(
            session, spikes, locations, nbr, centroid, xyz_local, um_uids,
            fs, out_path,
        )
        # Add a flag so downstream code knows the spikes came from detect_peaks.
        h5.attrs["source_pipeline"] = "detect_peaks_locally_exclusive"

        # 9. Stream extraction
        try:
            extract_waveforms(rec, wf_ds, spikes["sample_index"], nbr, T, nbefore, fs)
        finally:
            h5.flush()
            h5.close()

    out_size_mb = out_path.stat().st_size / 1e6
    log.info("Wrote %s (%.1f MB)", out_path, out_size_mb)
    log.info("Wall time: %.1f s (%.1f min)",
             time.time() - wall0, (time.time() - wall0) / 60)


if __name__ == "__main__":
    main()
