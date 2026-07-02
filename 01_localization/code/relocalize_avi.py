"""
Re-localize a session with **Grid Convolution** (a.k.a. amortized
variational inference / Boussard et al.) on TPCA-cleaned dense waveforms.
Reuses the same TPCA basis fit by `relocalize_clean.py` so the only thing
that varies between methods is the localizer node itself.

Pipeline per shank:
    PeakRetriever
      → ExtractDenseWaveforms(ms_before=5.0, ms_after=5.0)
        → TemporalPCADenoising(pca_model=<reused from relocalize_clean>)
          → LocalizeGridConvolution(SI defaults: radius_um=40,
              upsampling_um=5, sigma_ms=0.25, margin_um=50, percentile=5)

Usage
-----
    python relocalize_avi.py --session AL032_2020-06-03 [--overwrite]
"""
from __future__ import annotations
import argparse
import logging
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py  # noqa: E402
import numpy as np  # noqa: E402

from spikeinterface.sortingcomponents.peak_localization.grid import LocalizeGridConvolution  # noqa: E402
from spikeinterface.sortingcomponents.waveforms.temporal_pca import TemporalPCADenoising  # noqa: E402
from spikeinterface.core.node_pipeline import (  # noqa: E402
    run_node_pipeline, PeakRetriever, ExtractDenseWaveforms,
)

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import config as cfg  # noqa: E402
from build_session_h5 import (  # noqa: E402
    PEAKS_DTYPE,
    compute_geometry,
)
from relocalize_com import (  # noqa: E402
    load_session_recording_and_spikes,
    tpca_path_for,
    N_JOBS_RELOC,
    MS_BEFORE_RELOC,
    MS_AFTER_RELOC,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# LocalizeGridConvolution defaults — kept explicit so they end up in H5 attrs.
AVI_RADIUS_UM     = 40.0
AVI_UPSAMPLING_UM = 5.0
AVI_SIGMA_MS      = 0.25
AVI_MARGIN_UM     = 50.0
AVI_PERCENTILE    = 5.0
AVI_PEAK_SIGN     = "neg"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True, choices=cfg.SESSIONS)
    p.add_argument("--overwrite", action="store_true",
                   help="Overwrite existing xyz_global_avi / xyz_local_avi if present.")
    return p.parse_args()


def localize_per_shank_avi(rec, spikes: dict, pca_model) -> np.ndarray:
    n_total = len(spikes["sample_index"])
    locations = np.zeros(n_total, dtype=[
        ("x", "f8"), ("y", "f8"), ("z", "f8"),
    ])

    shank_arr = spikes["shank"]
    for shank in np.unique(shank_arr):
        mask = shank_arr == shank
        if not mask.any():
            continue
        idx = np.flatnonzero(mask)
        n_this = len(idx)
        log.info("[shank %d] AVI localizing %d spikes", int(shank), n_this)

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
        localize    = LocalizeGridConvolution(
            rec,
            parents       = [peak_source, tpca_node],
            return_output = True,
            radius_um     = AVI_RADIUS_UM,
            upsampling_um = AVI_UPSAMPLING_UM,
            sigma_ms      = AVI_SIGMA_MS,
            margin_um     = AVI_MARGIN_UM,
            prototype     = None,
            percentile    = AVI_PERCENTILE,
            peak_sign     = AVI_PEAK_SIGN,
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
        log.info("[shank %d] AVI done in %.1f s", int(shank), time.time() - t0)
        locations["x"][idx] = locs["x"]
        locations["y"][idx] = locs["y"]
        locations["z"][idx] = locs["z"]

    return locations


def write_h5_additions(h5_path: Path,
                       xyz_global_avi: np.ndarray,
                       xyz_local_avi: np.ndarray,
                       pca_model_path: Path,
                       overwrite: bool):
    gz = dict(compression=cfg.H5_COMPRESSION, compression_opts=cfg.H5_COMPRESSION_OPTS)
    with h5py.File(h5_path, "a", locking=False) as h:
        N_h5 = int(h.attrs["n_spikes"])
        if xyz_global_avi.shape != (N_h5, 3):
            raise RuntimeError(
                f"xyz_global_avi shape {xyz_global_avi.shape} does not match n_spikes={N_h5}"
            )

        for name in ("xyz_global_avi", "xyz_local_avi"):
            if name in h:
                if not overwrite:
                    raise FileExistsError(
                        f"{name!r} already exists in {h5_path}; pass --overwrite to force"
                    )
                del h[name]

        h.create_dataset("xyz_global_avi", data=xyz_global_avi.astype(np.float64),
                         chunks=(min(16384, N_h5), 3), **gz)
        h.create_dataset("xyz_local_avi",  data=xyz_local_avi.astype(np.float64),
                         chunks=(min(16384, N_h5), 3), **gz)

        h.attrs["avi_relocalize_done"]              = True
        h.attrs["avi_relocalize_pca_path"]          = str(pca_model_path)
        h.attrs["avi_relocalize_window_ms_before"]  = float(MS_BEFORE_RELOC)
        h.attrs["avi_relocalize_window_ms_after"]   = float(MS_AFTER_RELOC)
        h.attrs["avi_relocalize_n_jobs"]            = np.int32(N_JOBS_RELOC)
        h.attrs["avi_relocalize_radius_um"]         = float(AVI_RADIUS_UM)
        h.attrs["avi_relocalize_upsampling_um"]     = float(AVI_UPSAMPLING_UM)
        h.attrs["avi_relocalize_sigma_ms"]          = float(AVI_SIGMA_MS)
        h.attrs["avi_relocalize_margin_um"]         = float(AVI_MARGIN_UM)
        h.attrs["avi_relocalize_percentile"]        = float(AVI_PERCENTILE)
        h.attrs["avi_relocalize_peak_sign"]         = AVI_PEAK_SIGN


def main():
    args    = parse_args()
    session = args.session

    log.info("=" * 60)
    log.info("relocalize_avi  |  %s", session)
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

    locations = localize_per_shank_avi(rec, spikes, pca_model)
    _, _, xyz_local = compute_geometry(spikes, locations)

    xyz_global_avi = np.stack([locations["x"], locations["y"], locations["z"]], axis=1)
    xyz_local_avi  = xyz_local

    write_h5_additions(
        h5_path,
        xyz_global_avi,
        xyz_local_avi,
        pca_path,
        overwrite=args.overwrite,
    )

    log.info("Wrote xyz_global_avi, xyz_local_avi → %s", h5_path)
    log.info("Wall time: %.1f s (%.1f min)",
             time.time() - wall0, (time.time() - wall0) / 60)


if __name__ == "__main__":
    main()
