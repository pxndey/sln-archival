"""Runtime monkey-patches for iblsorter so we can swap its internal spike
localizer (DARTsort) and/or its internal drift estimator (DREDge on DARTsort
spikes) for externally-provided arrays.

iblsorter's `datashift2()` calls `dartsort_detector(ctx, probe, params)` and
`get_dredge_drift(spikes, params, motion_params)` in sequence — neither has a
public hook. We replace the module-level symbols with shims that load the
sidecar arrays and return objects matching the original contracts.

Patches must be installed BEFORE `iblsorter.ibl.run_spike_sorting_ibl` is
called. Each installer is idempotent and logs one line on success.

Risk: if iblsorter's datashift2 internals change shape (Bunch fields,
dshift sign convention, yblk units), these patches silently produce wrong
sorts. If you bump iblsorter, re-read iblsorter/datashift2.py:431 and :586
to confirm.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

# Lazy import — iblsorter is heavy (drags in cupy + dartsort + torch).
# Imported on first installer call so unit tests / docs builds don't trip.
_iblsorter_datashift2 = None


def _import_datashift2():
    global _iblsorter_datashift2
    if _iblsorter_datashift2 is None:
        import iblsorter.datashift2 as ds  # type: ignore
        _iblsorter_datashift2 = ds
    return _iblsorter_datashift2


def install_si_compat_for_dartsort() -> None:
    """SI 0.104 renamed BaseRecording._recording_segments → _segments. dartsort
    0.1.1 (the version pinned in the iblsorter overlay) still references the
    old name in `peel_base.py:293` and dies with AttributeError. Alias the old
    name to the new one as a class-level property so every recording — including
    SI's WhitenRecording wrapped around iblsorter's proc.dat — has both.

    Idempotent. Must be called before ``run_spike_sorting_ibl``.
    """
    from spikeinterface.core.baserecording import BaseRecording  # type: ignore

    if hasattr(BaseRecording, "_recording_segments") and isinstance(
        BaseRecording.__dict__.get("_recording_segments"), property
    ):
        return  # already patched
    if hasattr(BaseRecording, "_recording_segments"):
        # Real attribute exists (older SI) — nothing to do.
        return

    BaseRecording._recording_segments = property(lambda self: self._segments)
    log.info("[ks_patches] aliased BaseRecording._recording_segments → "
             "_segments for dartsort compatibility")


def install_external_localizations(npz_path: str | Path) -> None:
    """Replace iblsorter.datashift2.dartsort_detector with a closure that
    returns a Bunch(depths, amps, times) loaded from ``npz_path``.

    The npz must have keys ``depths`` (µm along probe y axis), ``amps``
    (positive PTP amplitudes, used by DREDge for weighting), and ``times``
    (seconds from session start). All three 1-D arrays of equal length.

    The original `dartsort_detector` clips depths to ``probe.yc.range() ±
    20µm`` (datashift2.py:515-519). We mirror that clip here so external
    spikes that fall outside the probe footprint don't break drift estimation.
    """
    npz_path = Path(npz_path)
    if not npz_path.exists():
        raise FileNotFoundError(f"external localizations not found: {npz_path}")

    data = np.load(npz_path)
    for k in ("depths", "amps", "times"):
        if k not in data.files:
            raise KeyError(f"{npz_path} missing required key {k!r}; has {data.files}")

    depths = np.asarray(data["depths"], dtype=np.float64)
    amps   = np.asarray(data["amps"],   dtype=np.float64)
    times  = np.asarray(data["times"],  dtype=np.float64)

    if not (len(depths) == len(amps) == len(times)):
        raise ValueError(
            f"length mismatch in {npz_path}: depths={len(depths)} "
            f"amps={len(amps)} times={len(times)}"
        )

    n_in = len(depths)
    if n_in == 0:
        raise RuntimeError(f"{npz_path} has zero spikes — cannot estimate drift")

    ds_mod = _import_datashift2()
    Bunch = ds_mod.Bunch

    def _shim(ctx, probe, params):
        margin = 20.0
        ymin, ymax = float(np.min(probe.yc)), float(np.max(probe.yc))
        valid = (depths >= ymin - margin) & (depths <= ymax + margin)
        n_valid = int(valid.sum())
        log.info(
            "[ks_patches] external dartsort_detector → N=%d kept (of %d) "
            "depth_range=[%.1f, %.1f]µm probe_y_range=[%.1f, %.1f]µm",
            n_valid, n_in, depths[valid].min() if n_valid else float("nan"),
            depths[valid].max() if n_valid else float("nan"), ymin, ymax,
        )
        if n_valid == 0:
            raise RuntimeError(
                "all external spikes fell outside the probe — "
                "check coord systems (probe.yc vs depths)"
            )
        # Sort by time so downstream drift bin grouping is monotonic
        order = np.argsort(times[valid], kind="stable")
        return Bunch(
            depths=depths[valid][order],
            amps  =amps  [valid][order],
            times =times [valid][order],
        )

    ds_mod.dartsort_detector = _shim
    log.info("[ks_patches] installed external dartsort_detector from %s", npz_path)


def install_external_drift(motion_dir: str | Path) -> None:
    """Replace iblsorter.datashift2.get_dredge_drift with a closure that
    returns ``(motion_est_stub, dshift, yblk)`` derived from a SpikeInterface
    Motion folder at ``motion_dir``.

    Layout (per spikeinterface.core.motion.Motion.save):
      motion_dir/
        spikeinterface_info.json
        displacement_seg0.npy      (n_temporal_bins, n_spatial_bins) µm
        temporal_bins_s_seg0.npy   (n_temporal_bins,)                seconds
        spatial_bins_um.npy        (n_spatial_bins,)                 µm

    iblsorter's get_dredge_drift returns:
      dshift = -motion_est.displacement.T  → shape (n_batches, n_blocks)
      yblk   = motion_est.spatial_bin_centers_um

    We resample the SI displacement onto KS's per-batch time grid (one row
    per KS batch of ``params.NT / params.fs`` seconds), apply the same sign
    flip, and stub out motion_est with the minimum interface that
    iblsorter.qc.plot_motion_correction needs.
    """
    motion_dir = Path(motion_dir)
    disp_path = motion_dir / "displacement_seg0.npy"
    tbin_path = motion_dir / "temporal_bins_s_seg0.npy"
    sbin_path = motion_dir / "spatial_bins_um.npy"
    for p in (disp_path, tbin_path, sbin_path):
        if not p.exists():
            raise FileNotFoundError(f"missing SI Motion sidecar: {p}")

    disp_si = np.asarray(np.load(disp_path), dtype=np.float64)   # (T_si, B)
    tbin_si = np.asarray(np.load(tbin_path), dtype=np.float64)   # (T_si,)
    sbin    = np.asarray(np.load(sbin_path), dtype=np.float64)   # (B,)

    if disp_si.ndim != 2:
        raise ValueError(f"displacement must be 2-D, got shape {disp_si.shape}")
    if disp_si.shape[0] != tbin_si.shape[0] or disp_si.shape[1] != sbin.shape[0]:
        raise ValueError(
            f"shape mismatch: disp={disp_si.shape}, tbin={tbin_si.shape}, "
            f"sbin={sbin.shape}"
        )

    ds_mod = _import_datashift2()

    class _MotionStub:
        """Minimal subset of dredge.MotionEstimate used by
        iblsorter.qc.plot_motion_correction (displacement / time_bins /
        spatial_bin_centers_um). Holds the original SI grid; iblsorter only
        reads these for the QC plot."""
        def __init__(self, displacement, time_bins, spatial_bin_centers):
            self.displacement = displacement
            self.time_bins = time_bins
            self.spatial_bin_centers_um = spatial_bin_centers

    def _shim(spikes, params, motion_params):
        Nbatch_estimate = int(np.ceil(spikes.times.max() * params.fs / params.NT)) + 1
        t_centers = (np.arange(Nbatch_estimate) + 0.5) * params.NT / params.fs

        # Linear interpolation per spatial bin, holding edge values outside
        # the SI temporal range.
        disp_ks = np.empty((Nbatch_estimate, sbin.shape[0]), dtype=np.float64)
        for j in range(sbin.shape[0]):
            disp_ks[:, j] = np.interp(t_centers, tbin_si, disp_si[:, j])

        # Sign convention matches iblsorter.datashift2.get_dredge_drift:586-598
        dshift = -disp_ks
        yblk = sbin.copy()

        log.info(
            "[ks_patches] external get_dredge_drift → resampled disp from "
            "(T_si=%d × B=%d) → (Nbatch≈%d × B=%d), dshift_range=[%.2f, %.2f]µm",
            disp_si.shape[0], disp_si.shape[1], Nbatch_estimate, sbin.shape[0],
            float(dshift.min()), float(dshift.max()),
        )

        # Stub motion_est carries the ORIGINAL SI grid (not the resampled
        # one) so the iblsorter QC plot reflects what we actually computed.
        motion_est = _MotionStub(
            displacement=disp_si.T,        # iblsorter expects (B, T)
            time_bins=tbin_si,
            spatial_bin_centers=sbin,
        )
        return motion_est, dshift, yblk

    ds_mod.get_dredge_drift = _shim
    log.info("[ks_patches] installed external get_dredge_drift from %s", motion_dir)

    # Disable iblsorter's drift QC plot — it depends on dredge.MotionEstimate
    # internals that our stub does not duplicate. The benchmark deliverables
    # are sort quality + our own depth-vs-time raster, not iblsorter's QC.
    try:
        import iblsorter.qc  # type: ignore
        iblsorter.qc.plot_motion_correction = lambda motion_est, spikes, out_path=None: None
        log.info("[ks_patches] disabled iblsorter.qc.plot_motion_correction "
                 "(stub motion_est doesn't satisfy dredge.MotionEstimate API)")
    except ImportError:
        pass
