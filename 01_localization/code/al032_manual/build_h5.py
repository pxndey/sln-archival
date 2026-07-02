"""
Per-session H5 builder for the manual_AL032 cohort (no KS, no UnitMatch).

Same H5 schema as ``code/build_session_h5.py``, but:
  - Recording is mtscomp ``.cbin`` under ``/scratch/am15577/UnitMatch/RawData_AL032``;
    opened via ``read_cbin_ibl``.
  - SI native NPx 2.0 4-shank geometry — NO probe override. Localizations
    therefore live in the IBL frame (250 µm shank pitch), not the KS frame
    (200 µm) used by the KS-driven AL032 H5s.
  - Spike list comes from SI's ``detect_peaks(method="locally_exclusive")``
    with the same defaults as the extra-motion pipeline.
  - No UnitMatch run → ``ks_cluster_id`` and the three UM columns are all ``-1``.
  - ``AL032_2019-11-21`` mtscomp chunk #1769 is corrupt — ``frame_slice`` to
    ``cfg.SESSION_SAFE_END_SAMPLE`` before any processing.

Usage
-----
    python build_h5.py --session manual_AL032_2019-11-21 [--overwrite]
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np

import spikeinterface.extractors    as se
import spikeinterface.preprocessing as sp

# Sibling-import dance: code/ is on sys.path so we can pull in the shared
# helpers (build_session_h5, build_session_h5_detect, config).
HERE = Path(__file__).parent
CODE_DIR = HERE.parent
sys.path.insert(0, str(CODE_DIR))

import config as cfg                                                  # noqa: E402
from al032_manual.paths import (                                       # noqa: E402
    SESSIONS_AL032_MANUAL,
    manual_to_al032,
    manual_al032_raw_dir,
)
from build_session_h5 import (                                         # noqa: E402
    localize_per_shank,
    compute_geometry,
    apply_boundary_filter,
    open_h5_and_write_meta,
    extract_waveforms,
)
from build_session_h5_detect import detect_spikes, spikes_dict_from_peaks  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True, choices=SESSIONS_AL032_MANUAL)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def load_and_preprocess_cbin_native(session: str):
    """Open the AL032 ``.cbin`` recording with SI native probe geometry,
    apply the SAFE_END_SAMPLE clip if needed, then bandpass + global CMR.

    Returns the preprocessed SI recording.
    """
    raw_dir = manual_al032_raw_dir(session)
    log.info("Loading recording from %s", raw_dir)
    raw = se.read_cbin_ibl(raw_dir, stream_name="ap")
    assert raw.get_num_segments() == 1
    cp = raw.get_channel_locations()
    log.info(
        "  %d ch | %.0f Hz | %.1f s | x_unique=%s | x_range=[%.1f, %.1f]",
        raw.get_num_channels(),
        raw.get_sampling_frequency(),
        raw.get_total_duration(),
        sorted(set(cp[:, 0].tolist())),
        float(cp[:, 0].min()), float(cp[:, 0].max()),
    )

    base_session = manual_to_al032(session)
    safe_end = cfg.SESSION_SAFE_END_SAMPLE.get(base_session)
    if safe_end is not None:
        raw = raw.frame_slice(start_frame=0, end_frame=safe_end)
        log.info(
            "  frame_slice → [0, %d) samples (mtscomp corruption clip for %s)",
            safe_end, base_session,
        )

    rec = sp.bandpass_filter(raw, freq_min=cfg.FREQ_MIN, freq_max=cfg.FREQ_MAX)
    rec = sp.common_reference(rec, reference="global", operator="median")
    return rec


def main():
    args    = parse_args()
    session = args.session

    log.info("=" * 60)
    log.info("manual_AL032 build_h5  |  %s", session)
    log.info("=" * 60)
    wall0 = time.time()

    out_path = cfg.session_h5_path(session)
    if out_path.exists() and not args.overwrite:
        log.info("%s exists — skipping (--overwrite to force).", out_path)
        return

    # 1. Load + preprocess (SI native geometry, optional safe_end clip).
    rec = load_and_preprocess_cbin_native(session)
    fs              = rec.get_sampling_frequency()
    n_total_samples = rec.get_num_samples(segment_index=0)
    assert fs == cfg.FS, f"fs mismatch: {fs} vs {cfg.FS}"

    # 2. detect_peaks → SI peaks struct → spikes dict.
    peaks  = detect_spikes(rec)
    spikes = spikes_dict_from_peaks(peaks, rec)

    # 3. Pre-localization boundary filter — same logic as the other Stage-1
    # scripts so SI's localizer doesn't silently drop edge spikes and we
    # avoid a per-shank shape-mismatch downstream.
    nbefore_full = int(cfg.MS_BEFORE * fs / 1000)
    nafter_full  = int(cfg.MS_AFTER  * fs / 1000)
    si_arr = spikes["sample_index"]
    in_bounds = (si_arr >= nbefore_full) & (si_arr < n_total_samples - nafter_full)
    if not in_bounds.all():
        n_drop = int((~in_bounds).sum())
        log.warning(
            "Pre-localization: dropping %d / %d spikes outside bounds [%d, %d).",
            n_drop, len(si_arr), nbefore_full, n_total_samples - nafter_full,
        )
        L = len(in_bounds)
        spikes = {
            k: (v[in_bounds] if isinstance(v, np.ndarray) and len(v) == L else v)
            for k, v in spikes.items()
        }

    # 4. Per-shank monopolar localize + geometry.
    locations = localize_per_shank(rec, spikes)
    nbr, centroid, xyz_local = compute_geometry(spikes, locations)

    # 5. UnitMatch IDs — uniformly -1 (no UM run for this cohort).
    N = len(spikes["sample_index"])
    uid = np.full(N, -1, dtype=np.int64)
    lib = np.full(N, -1, dtype=np.int64)
    con = np.full(N, -1, dtype=np.int64)
    log.info("UM IDs: all -1 (no UnitMatch run for manual_AL032 cohort)")

    # 6. Apply the saved-window boundary filter (defensive — most spikes are
    # already in bounds after step 3).
    spikes, locations, nbr, centroid, xyz_local, um_uids = apply_boundary_filter(
        spikes, locations, nbr, centroid, xyz_local, (uid, lib, con),
        n_total_samples, fs,
    )

    # 7. Open H5, write metadata + allocations.
    h5, wf_ds, T, nbefore = open_h5_and_write_meta(
        session, spikes, locations, nbr, centroid, xyz_local, um_uids,
        fs, out_path,
    )
    h5.attrs["source_pipeline"] = "detect_peaks_locally_exclusive"
    # open_h5_and_write_meta keys SAFE_END on the literal session name; for
    # the manual_ prefix we record the clip applied (if any) here instead.
    base_session = manual_to_al032(session)
    if base_session in cfg.SESSION_SAFE_END_SAMPLE:
        h5.attrs["safe_end_sample"] = np.int64(
            cfg.SESSION_SAFE_END_SAMPLE[base_session]
        )

    # 8. Stream-extract 10ch × 300sample raw waveforms.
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
