"""
Per-session H5 builder for the 12 AL032 sessions.

For a given session:
  1. Open the .cbin recording → bandpass + global CMR (single pass).
  2. Pull KS arrays from `00_raw/{session}/ks/`.
  3. Filter to bombcell-GOOD spikes (good_units from UnitMatch ClusInfo).
  4. Per shank, run SI's monopolar triangulation → (x, y, z, alpha).
  5. Compute neighbor channels (10 per spike), centroid, and xyz_local.
  6. Look up the three UnitMatch IDs per spike.
  7. Drop spikes too close to recording boundary.
  8. Open H5; pre-allocate `waveforms` dataset and write all metadata datasets.
  9. Single-pass chunked extraction of (10, 300) waveform windows.

Usage
-----
    python build_session_h5.py --session AL032_2019-11-21 [--overwrite]
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import pickle
import sys
import time
from pathlib import Path

import h5py
import numpy as np

import spikeinterface.extractors    as se
import spikeinterface.preprocessing as sp
from spikeinterface.sortingcomponents.peak_localization.monopolar import LocalizeMonopolarTriangulation
from spikeinterface.core.node_pipeline import (
    run_node_pipeline, PeakRetriever, ExtractDenseWaveforms,
)

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import config as cfg
from utils.neighbors import build_neighbor_table_sliding, build_shank_layout
from unitmatch_lookup import build_lookup, lookup_triplets

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


PEAKS_DTYPE = np.dtype([
    ("sample_index",  np.int64),
    ("channel_index", np.int64),
    ("amplitude",     np.float32),
    ("segment_index", np.int64),
])


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True, choices=cfg.SESSIONS)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------
def _override_probe_with_ks_positions(raw, ks_channel_positions: np.ndarray):
    """
    `read_cbin_ibl` returns NPx 2.0 4-shank with 250 µm shank pitch (x_max=782).
    KS sorted this data with 200 µm shank pitch (x_max=632), so the bombcell
    peak channels and our downstream xy frame are in the KS frame. Override
    the SI probe's contact positions to match KS's `channel_positions.npy`
    before localization runs, so `LocalizeMonopolarTriangulation` outputs in
    the same frame.
    """
    probe_old = raw.get_probe()
    probe_new = copy.deepcopy(probe_old)
    new_pos = probe_new.contact_positions.copy()
    assert new_pos.shape[0] == ks_channel_positions.shape[0], \
        f"channel count mismatch: probe={new_pos.shape[0]} ks={ks_channel_positions.shape[0]}"
    new_pos[:, :2] = ks_channel_positions
    probe_new.set_contacts(
        positions=new_pos,
        shapes=probe_new.contact_shapes,
        shape_params=probe_new.contact_shape_params,
        plane_axes=probe_new.contact_plane_axes,
    )
    probe_new.set_device_channel_indices(probe_old.device_channel_indices)
    return raw.set_probe(probe_new)


def load_and_preprocess(session_dir: Path, safe_end_sample: int | None,
                        ks_channel_positions: np.ndarray):
    log.info("Loading recording from %s", session_dir)
    raw = se.read_cbin_ibl(session_dir, stream_name="ap")
    assert raw.get_num_segments() == 1
    raw = _override_probe_with_ks_positions(raw, ks_channel_positions)
    log.info("  probe overridden to KS frame (x range now %.1f..%.1f)",
             raw.get_channel_locations()[:, 0].min(),
             raw.get_channel_locations()[:, 0].max())
    if safe_end_sample is not None:
        raw = raw.frame_slice(start_frame=0, end_frame=safe_end_sample)
        log.info("  frame_slice → [0, %d) samples (%.1f s)",
                 safe_end_sample, safe_end_sample / raw.get_sampling_frequency())
    log.info("  %d ch | %.0f Hz | %.1f s",
             raw.get_num_channels(),
             raw.get_sampling_frequency(),
             raw.get_total_duration())
    rec = sp.bandpass_filter(raw, freq_min=cfg.FREQ_MIN, freq_max=cfg.FREQ_MAX)
    rec = sp.common_reference(rec, reference="global", operator="median")
    return rec


# ---------------------------------------------------------------------------
# KS load + GOOD-spike filter
# ---------------------------------------------------------------------------
def load_ks_arrays(session: str, good_ids: np.ndarray) -> dict:
    ks = cfg.ks_dir(session)
    spike_times    = np.load(ks / "spike_times.npy").astype(np.int64).reshape(-1)
    spike_clusters = np.load(ks / "spike_clusters.npy").astype(np.int64).reshape(-1)
    spike_templates = np.load(ks / "spike_templates.npy").astype(np.int64).reshape(-1)
    ks_amplitudes  = np.load(ks / "amplitudes.npy").astype(np.float32).reshape(-1)
    channel_positions = np.load(ks / "channel_positions.npy").astype(np.float64)
    channel_map       = np.load(ks / "channel_map.npy").astype(np.int64).reshape(-1)

    qm = cfg.qmetrics_dir(session)
    peak_ch_per_template = np.load(
        qm / "templates._bc_rawWaveformPeakChannels.npy"
    ).astype(np.float64).reshape(-1)

    log.info("KS: %d spikes | %d clusters | %d templates | %d ch",
             len(spike_times), len(np.unique(spike_clusters)),
             len(peak_ch_per_template), channel_positions.shape[0])

    # Bombcell rawWaveformPeakChannels can contain fractional values like 0.5
    # for clusters where the peak couldn't be resolved unambiguously — round
    # to nearest int and mask anything still out-of-range.
    peak_ch_int = np.round(peak_ch_per_template).astype(np.int64)
    invalid_t   = (peak_ch_int < 0) | (peak_ch_int >= cfg.N_CHAN_TOTAL)
    if invalid_t.any():
        log.warning("%d / %d templates have out-of-range peak channels — "
                    "spikes from those templates will be dropped",
                    int(invalid_t.sum()), len(peak_ch_int))
        peak_ch_int = np.where(invalid_t, -1, peak_ch_int)

    good_ids = np.asarray(good_ids, dtype=np.int64).reshape(-1)
    sel = np.flatnonzero(np.isin(spike_clusters, good_ids))
    log.info("GOOD spikes: %d / %d (%.1f%%)",
             len(sel), len(spike_times),
             100 * len(sel) / max(1, len(spike_times)))

    sample_index  = spike_times[sel]
    ks_cluster_id = spike_clusters[sel]
    template_id   = spike_templates[sel]
    amplitude     = ks_amplitudes[sel]
    peak_channel  = peak_ch_int[template_id]

    keep_pc = peak_channel >= 0
    if not keep_pc.all():
        n_drop = int((~keep_pc).sum())
        log.warning("Dropping %d spikes with invalid template peak channels", n_drop)
        sample_index  = sample_index[keep_pc]
        ks_cluster_id = ks_cluster_id[keep_pc]
        amplitude     = amplitude[keep_pc]
        peak_channel  = peak_channel[keep_pc]

    order = np.argsort(sample_index, kind="stable")
    sample_index  = sample_index[order]
    ks_cluster_id = ks_cluster_id[order]
    amplitude     = amplitude[order]
    peak_channel  = peak_channel[order]

    shank_of, *_ = build_shank_layout(
        channel_positions[:, 0], channel_positions[:, 1],
        shank_x_threshold=cfg.SHANK_X_THRESHOLD,
    )
    spike_shank = shank_of[peak_channel]

    return dict(
        sample_index      = sample_index,
        ks_cluster_id     = ks_cluster_id,
        amplitude         = amplitude,
        peak_channel      = peak_channel.astype(np.int32),
        shank             = spike_shank.astype(np.int8),
        channel_positions = channel_positions,
        channel_map       = channel_map,
        shank_of          = shank_of,
    )


# ---------------------------------------------------------------------------
# Localization (per shank, results merged back to per-spike)
# ---------------------------------------------------------------------------
def localize_per_shank(rec, spikes: dict) -> np.ndarray:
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
        log.info("[shank %d] localizing %d spikes", shank, n_this)

        peaks = np.zeros(n_this, dtype=PEAKS_DTYPE)
        peaks["sample_index"]  = spikes["sample_index"][idx]
        peaks["channel_index"] = spikes["peak_channel"][idx].astype(np.int64)
        peaks["amplitude"]     = spikes["amplitude"][idx]
        peaks["segment_index"] = 0
        # subset of sorted array → still sorted

        peak_source = PeakRetriever(rec, peaks)
        dense_wf    = ExtractDenseWaveforms(
            rec,
            ms_before     = cfg.MS_BEFORE_LOC,
            ms_after      = cfg.MS_AFTER_LOC,
            parents       = [peak_source],
            return_output = False,
        )
        localize    = LocalizeMonopolarTriangulation(
            rec,
            parents         = [peak_source, dense_wf],
            return_output   = True,
            radius_um       = cfg.RADIUS_UM,
            max_distance_um = cfg.MAX_DISTANCE_UM,
        )
        t0 = time.time()
        locs = run_node_pipeline(
            rec,
            nodes      = [peak_source, dense_wf, localize],
            job_kwargs = dict(
                n_jobs         = cfg.LOCALIZE_N_JOBS,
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


# ---------------------------------------------------------------------------
# Geometry: 10-channel neighborhood, centroid, centered (local) coords
# ---------------------------------------------------------------------------
def compute_geometry(spikes: dict, locations: np.ndarray):
    cp = spikes["channel_positions"]
    nbr_table = build_neighbor_table_sliding(
        channel_x        = cp[:, 0],
        channel_y        = cp[:, 1],
        n_rows_each_side = cfg.N_ROWS_EACH_SIDE,
        shank_x_threshold = cfg.SHANK_X_THRESHOLD,
    )  # (n_ch, 10)
    assert nbr_table.shape == (cfg.N_CHAN_TOTAL, cfg.N_NEIGHBOR_CHANNELS)

    spike_nbr = nbr_table[spikes["peak_channel"]]   # (N, 10)
    assert (spike_nbr >= 0).all(), "neighbor table has -1 entries"

    nbr_xy = cp[spike_nbr]                           # (N, 10, 2)
    cxy    = nbr_xy.mean(axis=1)                     # (N, 2)
    N = len(spikes["sample_index"])
    centroid = np.zeros((N, 3), dtype=np.float64)
    centroid[:, 0] = cxy[:, 0]
    centroid[:, 1] = cxy[:, 1]

    xyz_local = np.stack([
        locations["x"] - cxy[:, 0],
        locations["y"] - cxy[:, 1],
        locations["z"],
    ], axis=1)

    return spike_nbr.astype(np.int32), centroid, xyz_local


# ---------------------------------------------------------------------------
# Boundary filter
# ---------------------------------------------------------------------------
def apply_boundary_filter(spikes, locations, nbr, centroid, xyz_local, um_uids,
                          n_total_samples, fs):
    nbefore = int(cfg.MS_BEFORE * fs / 1000)
    nafter  = int(cfg.MS_AFTER  * fs / 1000)
    sample_index = spikes["sample_index"]
    boundary_valid = (sample_index >= nbefore) & (sample_index < n_total_samples - nafter)
    if boundary_valid.all():
        return spikes, locations, nbr, centroid, xyz_local, um_uids

    n_drop = int((~boundary_valid).sum())
    log.warning("Dropping %d / %d spikes outside recording boundary [%d, %d).",
                n_drop, len(sample_index), nbefore, n_total_samples - nafter)

    keep = boundary_valid
    L = len(boundary_valid)
    spikes_filt = {
        k: (v[keep] if isinstance(v, np.ndarray) and len(v) == L else v)
        for k, v in spikes.items()
    }
    return (spikes_filt,
            locations[keep],
            nbr[keep],
            centroid[keep],
            xyz_local[keep],
            tuple(u[keep] for u in um_uids))


# ---------------------------------------------------------------------------
# H5 write (metadata datasets + waveforms allocation)
# ---------------------------------------------------------------------------
def open_h5_and_write_meta(session, spikes, locations, nbr, centroid, xyz_local,
                            um_uids, fs, out_path):
    nbefore = int(cfg.MS_BEFORE * fs / 1000)
    nafter  = int(cfg.MS_AFTER  * fs / 1000)
    T       = nbefore + nafter
    C       = cfg.N_NEIGHBOR_CHANNELS

    sample_index = spikes["sample_index"]
    N            = len(sample_index)

    out_path.parent.mkdir(parents=True, exist_ok=True)

    gz = dict(compression=cfg.H5_COMPRESSION, compression_opts=cfg.H5_COMPRESSION_OPTS)
    um_paths = cfg.clusinfo_for(session)
    if um_paths is not None:
        ci_path, mt_path = um_paths
        unitmatch_source = json.dumps(dict(
            clusinfo   = str(ci_path),
            matchtable = str(mt_path),
        ))
    else:
        # Extra-motion / no-KS sessions — no UnitMatch run.
        unitmatch_source = json.dumps(dict(clusinfo=None, matchtable=None))
    h5 = h5py.File(out_path, "w")
    h5.attrs.update(dict(
        session          = session,
        mouse            = cfg.mouse_of(session),
        n_spikes         = np.int64(N),
        fs               = float(fs),
        n_chan           = np.int32(C),
        n_t              = np.int32(T),
        ms_before        = float(cfg.MS_BEFORE),
        ms_after         = float(cfg.MS_AFTER),
        n_rows_each_side = np.int32(cfg.N_ROWS_EACH_SIDE),
        radius_um        = float(cfg.RADIUS_UM),
        max_distance_um  = float(cfg.MAX_DISTANCE_UM),
        freq_min         = float(cfg.FREQ_MIN),
        freq_max         = float(cfg.FREQ_MAX),
        unitmatch_source = unitmatch_source,
    ))
    if session in cfg.SESSION_SAFE_END_SAMPLE:
        h5.attrs["safe_end_sample"] = np.int64(cfg.SESSION_SAFE_END_SAMPLE[session])

    xyz_global = np.stack([locations["x"], locations["y"], locations["z"]], axis=1)
    alpha      = locations["alpha"]
    uid, lib, con = um_uids

    h5.create_dataset("sample_index",        data=sample_index.astype(np.int64), **gz)
    h5.create_dataset("ks_cluster_id",       data=spikes["ks_cluster_id"].astype(np.int64), **gz)
    h5.create_dataset("um_uid",              data=uid.astype(np.int64), **gz)
    h5.create_dataset("um_uid_liberal",      data=lib.astype(np.int64), **gz)
    h5.create_dataset("um_uid_conservative", data=con.astype(np.int64), **gz)
    h5.create_dataset("shank",               data=spikes["shank"].astype(np.int8), **gz)
    h5.create_dataset("peak_channel",        data=spikes["peak_channel"].astype(np.int32), **gz)
    h5.create_dataset("amplitude",           data=spikes["amplitude"].astype(np.float32), **gz)
    h5.create_dataset("alpha",               data=alpha.astype(np.float64), **gz)
    h5.create_dataset("xyz_global",          data=xyz_global.astype(np.float64),
                      chunks=(min(16384, N), 3), **gz)
    h5.create_dataset("centroid",            data=centroid.astype(np.float64),
                      chunks=(min(16384, N), 3), **gz)
    h5.create_dataset("xyz_local",           data=xyz_local.astype(np.float64),
                      chunks=(min(16384, N), 3), **gz)
    h5.create_dataset("neighbor_channels",   data=nbr.astype(np.int32),
                      chunks=(min(8192, N), C), **gz)

    wf_ds = h5.create_dataset(
        "waveforms",
        shape=(N, C, T),
        dtype=np.float32,
        chunks=(min(cfg.H5_CHUNK_SPIKES, N), C, T),
        compression=cfg.H5_COMPRESSION,
        compression_opts=cfg.H5_COMPRESSION_OPTS,
        fillvalue=np.float32(np.nan),
    )

    return h5, wf_ds, T, nbefore


# ---------------------------------------------------------------------------
# Streaming waveform extraction
# ---------------------------------------------------------------------------
def extract_waveforms(rec, wf_ds, sample_index, nbr, T, nbefore, fs):
    n_total_samples = rec.get_num_samples(segment_index=0)
    chunk_sz = int(cfg.CHUNK_DURATION_S * fs)
    nafter   = T - nbefore

    N = len(sample_index)
    if N == 0:
        log.warning("No spikes to extract.")
        return

    min_s = int(sample_index.min())
    max_s = int(sample_index.max())
    first_ck = max(0, min_s - nbefore) // chunk_sz
    last_ck  = (max_s + nafter) // chunk_sz
    n_chunks = last_ck - first_ck + 1
    log.info("Extracting %d spikes over %d × %.0f s chunks",
             N, n_chunks, cfg.CHUNK_DURATION_S)

    C = nbr.shape[1]
    buf_wf   = np.full((cfg.BATCH_WRITE_SPIKES, C, T), np.nan, dtype=np.float32)
    buf_rows = np.empty(cfg.BATCH_WRITE_SPIKES, dtype=np.int64)
    buf_fill = 0

    def flush():
        nonlocal buf_fill
        if buf_fill == 0:
            return
        order = np.argsort(buf_rows[:buf_fill])
        wf_ds[buf_rows[:buf_fill][order]] = buf_wf[:buf_fill][order]
        buf_wf[:buf_fill] = np.nan
        buf_fill = 0

    ptr = 0
    t0 = time.time()
    for ci in range(n_chunks):
        chunk_start = (first_ck + ci) * chunk_sz
        chunk_end   = chunk_start + chunk_sz

        while ptr < N and sample_index[ptr] < chunk_start:
            ptr += 1
        be = ptr
        while be < N and sample_index[be] < chunk_end:
            be += 1
        if be == ptr:
            continue

        load_start = max(0, chunk_start - nbefore)
        load_end   = min(n_total_samples, chunk_end + nafter)
        traces = rec.get_traces(
            start_frame   = load_start,
            end_frame     = load_end,
            segment_index = 0,
            return_in_uV  = True,
        )

        for bi in range(ptr, be):
            s = int(sample_index[bi])
            t_local = s - nbefore - load_start
            nids    = nbr[bi]

            if buf_fill == cfg.BATCH_WRITE_SPIKES:
                flush()

            buf_wf[buf_fill] = traces[t_local: t_local + T, :][:, nids].T.astype(
                np.float32, copy=False
            )
            buf_rows[buf_fill] = bi
            buf_fill += 1

        ptr = be

        if (ci + 1) % 20 == 0 or ci == n_chunks - 1:
            log.info("  chunk %d/%d | %.1f s | buf=%d",
                     ci + 1, n_chunks, time.time() - t0, buf_fill)

    flush()
    log.info("Extraction done in %.1f s", time.time() - t0)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args    = parse_args()
    session = args.session

    log.info("=" * 60)
    log.info("build_session_h5  |  %s", session)
    log.info("=" * 60)
    wall0 = time.time()

    out_path = cfg.session_h5_path(session)
    if out_path.exists() and not args.overwrite:
        log.info("%s exists — skipping (use --overwrite to force).", out_path)
        return

    # Load KS channel_positions early so we can override the SI probe's
    # 250 µm shank pitch with KS's 200 µm pitch before any preprocessing runs.
    ks_channel_positions = np.load(
        cfg.ks_dir(session) / "channel_positions.npy"
    ).astype(np.float64)
    assert ks_channel_positions.shape == (cfg.N_CHAN_TOTAL, 2)

    safe_end = cfg.SESSION_SAFE_END_SAMPLE.get(session)
    rec = load_and_preprocess(cfg.raw_session_dir(session), safe_end,
                              ks_channel_positions)
    fs              = rec.get_sampling_frequency()
    n_total_samples = rec.get_num_samples(segment_index=0)
    assert fs == cfg.FS, f"fs mismatch: {fs} vs {cfg.FS}"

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

    # Pre-localization boundary filter — drops spikes whose sample_index is
    # past the (possibly frame_slice-clipped) recording end, or too close to
    # either edge for the saved 5+5 ms waveform window. SI's localizer
    # silently skips out-of-bounds peaks, which causes a shape mismatch when
    # we try to merge per-shank locations back into a per-spike array. For
    # AL032_2019-11-21 this drops ~10% of GOOD spikes that live past sample
    # 52_800_000.
    nbefore_full = int(cfg.MS_BEFORE * fs / 1000)
    nafter_full  = int(cfg.MS_AFTER  * fs / 1000)
    si_arr = spikes["sample_index"]
    in_bounds = (si_arr >= nbefore_full) & (si_arr < n_total_samples - nafter_full)
    if not in_bounds.all():
        n_drop = int((~in_bounds).sum())
        log.warning(
            "Pre-localization: dropping %d / %d spikes outside recording bounds [%d, %d).",
            n_drop, len(si_arr), nbefore_full, n_total_samples - nafter_full,
        )
        L = len(in_bounds)
        spikes = {
            k: (v[in_bounds] if isinstance(v, np.ndarray) and len(v) == L else v)
            for k, v in spikes.items()
        }

    locations = localize_per_shank(rec, spikes)
    nbr, centroid, xyz_local = compute_geometry(spikes, locations)
    uid, lib, con = lookup_triplets(um, session, spikes["ks_cluster_id"])
    log.info("UM IDs: assigned=%d / %d  (lib_assigned=%d, con_assigned=%d)",
             int((uid >= 0).sum()), len(uid),
             int((lib >= 0).sum()), int((con >= 0).sum()))

    spikes, locations, nbr, centroid, xyz_local, um_uids = apply_boundary_filter(
        spikes, locations, nbr, centroid, xyz_local, (uid, lib, con),
        n_total_samples, fs,
    )

    h5, wf_ds, T, nbefore = open_h5_and_write_meta(
        session, spikes, locations, nbr, centroid, xyz_local, um_uids,
        fs, out_path,
    )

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
