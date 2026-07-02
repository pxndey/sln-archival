"""DREDGE motion estimation wrapper + 1D x-drift estimator + motion application.

Wraps spikeinterface.estimate_motion(method="dredge_ap") for the y dimension
and adds a separate 1D rigid-shift estimator for x (DREDGE doesn't estimate x).

We do NOT load the raw .bin into memory — spikeinterface only needs a recording
shaped object with num_samples, fs, channel_locations. We derive channel
locations from the H5 by aggregating centroids per peak_channel (the 5x2
sliding window is symmetric → centroid_y == peak_channel_y at 15 µm pitch).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


# ---------------------------------------------------------------------------
# Stub recording: just enough surface for spikeinterface.estimate_motion
# ---------------------------------------------------------------------------
def _np1_4col_checkerboard(n_ch: int = 384, y_pitch: float = 20.0,
                            x_pitch: float = 16.0) -> np.ndarray:
    """NP 1.0 single-shank: 4 columns, 20 µm row pitch, checkerboard.
    H5 coords (verified against dataset1_p1):
        y[c] = (c // 2) · 20
        x[c] in {0, 16, 32, 48}; even row → {16, 48}, odd row → {0, 32}.
    """
    c = np.arange(n_ch, dtype=np.int64)
    row = c // 2
    even_row = (row % 2) == 0
    even_col = (c % 2) == 0
    y = row.astype(np.float32) * y_pitch
    x = np.where(even_row,
                 np.where(even_col, x_pitch, 3 * x_pitch),
                 np.where(even_col, 0.0,     2 * x_pitch)).astype(np.float32)
    return np.stack([x, y], axis=1)


def _np2_2col_single_shank(n_ch: int = 384, y_pitch: float = 15.0) -> np.ndarray:
    """NP 2.0 single-shank: 2 columns, 15 µm row pitch.
    H5 coords (verified against dataset1_p2 centroid: peak_ch=96 → mean 16, 720):
        y[c] = (c // 2) · 15
        x[c] = 0 if c%2==0 else 32  (mean over 10-window = 16)
    """
    c = np.arange(n_ch, dtype=np.int64)
    y = (c // 2).astype(np.float32) * y_pitch
    x = np.where(c % 2 == 0, 0.0, 32.0).astype(np.float32)
    return np.stack([x, y], axis=1)


def derive_channel_locations(h5_path: Path) -> np.ndarray:
    """Probe-aware channel position recovery, dispatched on H5 stem suffix.

    Convention for this study (verified per partition):
        *_p1 → NP 1.0 single-shank (4 cols, 20 µm row pitch)
        *_p2 → NP 2.0 single-shank (2 cols, 15 µm row pitch)

    A pure-LSQ solve from neighbor_channels + centroid is degenerate: the 5×2
    sliding window pairs channels (2k, 2k+1) in every spike's neighborhood, so
    only (pos[2k] + pos[2k+1]) is identifiable, not the individual positions.
    Hardcoding the two probe geometries with H5-centroid sanity check is the
    correct fix.
    """
    h5_path = Path(h5_path)
    stem = h5_path.stem
    if stem.endswith("_p1"):
        locs = _np1_4col_checkerboard()
    elif stem.endswith("_p2"):
        locs = _np2_2col_single_shank()
    else:
        raise ValueError(f"Unknown probe convention for stem '{stem}'; "
                         f"expected suffix _p1 or _p2.")

    with h5py.File(h5_path, "r") as f:
        pc  = f["peak_channel"][:].astype(np.int64)
        cen = f["centroid"][:, :2].astype(np.float64)
        nbr = f["neighbor_channels"][:].astype(np.int64)
    interior_pc = locs.shape[0] // 4
    mask = pc == interior_pc
    if mask.any():
        s = int(np.where(mask)[0][0])
        pred = locs[nbr[s]].mean(axis=0)
        actual = cen[s]
        if not np.allclose(pred, actual, atol=0.5):
            raise RuntimeError(
                f"channel-geometry sanity check failed at peak_ch={interior_pc} "
                f"for {stem}: predicted centroid={pred}, H5 centroid={actual}.")
    return locs


def make_stub_recording(h5_path: Path):
    """Build a minimal spikeinterface NumpyRecording from H5 metadata.

    We do not load the raw voltage; estimate_motion only uses fs, num_samples,
    and channel_locations from the recording object.
    """
    from spikeinterface.core import NumpyRecording

    with h5py.File(h5_path, "r") as f:
        fs = float(f.attrs["fs"])
        si = f["sample_index"][:]
        num_samples = int(si.max()) + 1

    locs = derive_channel_locations(h5_path)
    n_ch = locs.shape[0]

    # Zero-cost dummy traces — estimate_motion uses peaks + peak_locations,
    # not raw voltage. Pass a (1, n_ch) array; NumpyRecording will treat as
    # 1-sample but we override num_samples on the segment so DREDGE's temporal
    # binning is correct (segments live at rec._segments per spikeinterface
    # 0.104 BaseRecording.segments property).
    dummy = np.zeros((1, n_ch), dtype=np.int16)
    rec = NumpyRecording([dummy], sampling_frequency=fs)
    rec.set_dummy_probe_from_locations(locs)
    rec._segments[0].num_samples = num_samples
    return rec


# ---------------------------------------------------------------------------
# Build peaks/peak_locations structured arrays from H5 fields
# ---------------------------------------------------------------------------
PEAK_DTYPE = np.dtype([
    ("sample_index", "i8"), ("channel_index", "i8"),
    ("amplitude", "f8"),    ("segment_index", "i8"),
])
LOC_DTYPE = np.dtype([("x", "f8"), ("y", "f8"), ("z", "f8")])


def build_peaks_and_locations(h5_path: Path,
                              gl_xyz: np.ndarray | None = None,
                              ) -> tuple[np.ndarray, np.ndarray]:
    """Construct DREDGE inputs.

    If gl_xyz is None, use H5's xyz_global_tpca (monopolar baseline).
    Otherwise use the provided (N, 3) array (e.g. current SLN output).
    """
    with h5py.File(h5_path, "r") as f:
        si = f["sample_index"][:].astype(np.int64)
        pc = f["peak_channel"][:].astype(np.int64)
        amp = np.abs(f["amplitude"][:].astype(np.float64))
        if gl_xyz is None:
            gl = f["xyz_global_tpca"][:].astype(np.float64)
        else:
            gl = np.asarray(gl_xyz, dtype=np.float64)
            assert gl.shape == (si.shape[0], 3), \
                f"gl_xyz shape mismatch: {gl.shape} vs ({si.shape[0]}, 3)"

    peaks = np.zeros(si.shape[0], dtype=PEAK_DTYPE)
    peaks["sample_index"]  = si
    peaks["channel_index"] = pc
    peaks["amplitude"]     = amp
    peaks["segment_index"] = 0

    locs = np.zeros(si.shape[0], dtype=LOC_DTYPE)
    locs["x"] = gl[:, 0]
    locs["y"] = gl[:, 1]
    locs["z"] = gl[:, 2]
    return peaks, locs


# ---------------------------------------------------------------------------
# DREDGE call (y-axis, nonrigid)
# ---------------------------------------------------------------------------
@dataclass
class DredgeOutputs:
    motion: object               # spikeinterface Motion object
    delta_x_per_bin: np.ndarray  # (n_bins,) rigid x-shift per time bin (µm)
    time_bins_s: np.ndarray      # (n_bins,) 1-D time bin centers (seconds)
    spatial_bins_um: np.ndarray  # (n_y_bins,) 1-D spatial bins for y (µm)


def estimate_motion_y(recording, peaks, peak_locations,
                      win_step_um: float, win_scale_um: float,
                      rigid: bool, bin_s: float, method: str = "dredge_ap",
                      progress: bool = True) -> object:
    from spikeinterface.sortingcomponents.motion.motion_estimation import estimate_motion
    motion = estimate_motion(
        recording=recording,
        peaks=peaks,
        peak_locations=peak_locations,
        direction="y",
        method=method,
        rigid=rigid,
        win_step_um=win_step_um,
        win_scale_um=win_scale_um,
        bin_s=bin_s,
        progress_bar=progress,
        verbose=False,
    )
    return motion


def estimate_x_drift_rigid(peak_locations: np.ndarray,
                           time_s: np.ndarray,
                           time_bins_s: np.ndarray,
                           x_lo: float, x_hi: float, pitch_um: float,
                           max_shift_um: float) -> np.ndarray:
    """Per-bin rigid x-shift via 1D normalized cross-correlation.

    H_x(t) is the per-bin x-histogram; reference is the mean across all bins.
    Returns Δx_t such that x_corrected = x − Δx_t.
    """
    n_x = int(round((x_hi - x_lo) / pitch_um))
    edges = np.linspace(x_lo, x_hi, n_x + 1, dtype=np.float64)

    n_bins = len(time_bins_s)
    # Assume bin_s is uniform (DREDGE's default): infer bin_s from edges.
    bin_s = float(time_bins_s[1] - time_bins_s[0]) if len(time_bins_s) >= 2 else 1.0
    bin_id = np.floor((time_s - time_bins_s[0] + bin_s / 2) / bin_s).astype(np.int64)
    bin_id = np.clip(bin_id, 0, n_bins - 1)

    x = peak_locations["x"]
    H = np.zeros((n_bins, n_x), dtype=np.float64)
    for b in range(n_bins):
        m = bin_id == b
        if not m.any():
            continue
        H[b], _ = np.histogram(x[m], bins=edges)
    ref = H.mean(axis=0)

    # 1D NCC over integer voxel shifts in [-shift_max, +shift_max].
    shift_max = int(round(max_shift_um / pitch_um))
    delta_x = np.zeros(n_bins, dtype=np.float64)
    ref_c = ref - ref.mean()
    ref_n = ref_c / (np.linalg.norm(ref_c) + 1e-12)
    for b in range(n_bins):
        h = H[b]; total = h.sum()
        if total < 1.0:
            delta_x[b] = 0.0; continue
        h_c = h - h.mean()
        h_n = h_c / (np.linalg.norm(h_c) + 1e-12)
        # Cross-correlate: shift `h_n` by k voxels and dot with ref_n.
        # x_corrected = x - Δx_t means H(t) is ref shifted by +Δ_voxels.
        # We find k that maximizes sum(h_n[shifted] * ref_n).
        best_rho, best_k = -np.inf, 0
        for k in range(-shift_max, shift_max + 1):
            shifted = np.roll(h_n, -k)
            # zero out wrapped portion
            if k > 0:
                shifted[-k:] = 0
            elif k < 0:
                shifted[:-k] = 0
            rho = float(shifted @ ref_n)
            if rho > best_rho:
                best_rho, best_k = rho, k
        delta_x[b] = best_k * pitch_um
    return delta_x


# ---------------------------------------------------------------------------
# Persistable motion package — full displacement grid + Δx, no spikeinterface.
# ---------------------------------------------------------------------------
@dataclass
class MotionPackage:
    """Self-contained motion field, savable to .npz, no spikeinterface dep.

    displacement_y is dy on a (T, Y) grid where rows = temporal bins and
    columns = `spatial_bins_um` y-values; bilinear interp at apply time.
    """
    time_bins_s:     np.ndarray  # (T,)
    spatial_bins_um: np.ndarray  # (Y,) — y-grid where Δy is sampled
    displacement_y:  np.ndarray  # (T, Y)
    delta_x_per_bin: np.ndarray  # (T,)

    def save(self, path: Path):
        np.savez(path,
                 time_bins_s=self.time_bins_s.astype(np.float64),
                 spatial_bins_um=self.spatial_bins_um.astype(np.float64),
                 displacement_y=self.displacement_y.astype(np.float32),
                 delta_x_per_bin=self.delta_x_per_bin.astype(np.float64))

    @classmethod
    def load(cls, path: Path) -> "MotionPackage":
        z = np.load(path)
        return cls(
            time_bins_s=z["time_bins_s"],
            spatial_bins_um=z["spatial_bins_um"],
            displacement_y=z["displacement_y"],
            delta_x_per_bin=z["delta_x_per_bin"],
        )


def motion_package_from_dredge(dred: DredgeOutputs,
                               y_grid_um: np.ndarray) -> MotionPackage:
    """Sample motion.displacement onto a regular y-grid for portable storage."""
    T = len(dred.time_bins_s)
    Y = len(y_grid_um)
    times_b = np.repeat(dred.time_bins_s, Y)
    locs_b  = np.tile(y_grid_um, T)
    dy = dred.motion.get_displacement_at_time_and_depth(
        times_s=times_b, locations_um=locs_b, segment_index=0,
    ).reshape(T, Y).astype(np.float32)
    return MotionPackage(
        time_bins_s=np.asarray(dred.time_bins_s, dtype=np.float64),
        spatial_bins_um=np.asarray(y_grid_um, dtype=np.float64),
        displacement_y=dy,
        delta_x_per_bin=np.asarray(dred.delta_x_per_bin, dtype=np.float64),
    )


def apply_motion_from_package(pkg: MotionPackage,
                              gl_xyz: np.ndarray,
                              time_s: np.ndarray) -> np.ndarray:
    """GL_corrected = GL − (Δx_t, Δy_t(y), 0) using bilinear interp on (T, Y)."""
    tb = pkg.time_bins_s
    bin_s = float(tb[1] - tb[0]) if len(tb) >= 2 else 1.0
    bin_id = np.clip(np.floor((time_s - tb[0] + bin_s / 2) / bin_s).astype(np.int64),
                     0, len(tb) - 1)

    yg = pkg.spatial_bins_um
    y_pitch = float(yg[1] - yg[0])
    y_ix_f = (gl_xyz[:, 1] - yg[0]) / y_pitch
    y_lo = np.clip(np.floor(y_ix_f).astype(np.int64), 0, len(yg) - 2)
    y_hi = y_lo + 1
    w_hi = np.clip(y_ix_f - y_lo.astype(y_ix_f.dtype), 0.0, 1.0)
    w_lo = 1.0 - w_hi
    dy = pkg.displacement_y[bin_id, y_lo] * w_lo + pkg.displacement_y[bin_id, y_hi] * w_hi
    dx = pkg.delta_x_per_bin[bin_id]

    out = gl_xyz.copy()
    out[:, 0] -= dx
    out[:, 1] -= dy
    return out


# ---------------------------------------------------------------------------
# Apply motion to spike locations (numpy & torch)
# ---------------------------------------------------------------------------
def apply_motion_numpy(motion, delta_x_per_bin: np.ndarray,
                       time_bins_s: np.ndarray,
                       gl_xyz: np.ndarray, time_s: np.ndarray) -> np.ndarray:
    """Vectorized: GL_corrected = GL − (Δx_t, Δy_t(y), 0)."""
    bin_s = float(time_bins_s[1] - time_bins_s[0]) if len(time_bins_s) >= 2 else 1.0
    bin_id = np.floor((time_s - time_bins_s[0] + bin_s / 2) / bin_s).astype(np.int64)
    bin_id = np.clip(bin_id, 0, len(time_bins_s) - 1)

    dy = motion.get_displacement_at_time_and_depth(
        times_s=time_s, locations_um=gl_xyz[:, 1], segment_index=0,
    )
    dx = delta_x_per_bin[bin_id]

    out = gl_xyz.copy()
    out[:, 0] -= dx
    out[:, 1] -= dy
    return out


def apply_motion_to_locations(motion, delta_x_per_bin: np.ndarray,
                              time_bins_s: np.ndarray,
                              gl_xyz: np.ndarray, time_s: np.ndarray):
    """Same as apply_motion_numpy; returns separate (Δx, Δy) arrays for diagnostics."""
    bin_s = float(time_bins_s[1] - time_bins_s[0]) if len(time_bins_s) >= 2 else 1.0
    bin_id = np.floor((time_s - time_bins_s[0] + bin_s / 2) / bin_s).astype(np.int64)
    bin_id = np.clip(bin_id, 0, len(time_bins_s) - 1)
    dy = motion.get_displacement_at_time_and_depth(
        times_s=time_s, locations_um=gl_xyz[:, 1], segment_index=0,
    )
    dx = delta_x_per_bin[bin_id]
    return dx, dy


# ---------------------------------------------------------------------------
# End-to-end: estimate motion (y + x) given peaks/locations
# ---------------------------------------------------------------------------
def run_dredge(h5_path: Path,
               gl_xyz: np.ndarray | None,
               win_step_um: float, win_scale_um: float, rigid: bool,
               bin_s: float, x_lo: float, x_hi: float, x_pitch_um: float,
               x_max_shift_um: float, method: str = "dredge_ap",
               progress: bool = True) -> DredgeOutputs:
    """Full DREDGE step: estimate Δy nonrigid + Δx rigid for a given GL."""
    import time as _t
    t0 = _t.time()
    print("[dredge] starting dredge", flush=True)

    print("[dredge]  building stub recording + peak arrays …", flush=True)
    rec = make_stub_recording(h5_path)
    peaks, peak_locs = build_peaks_and_locations(h5_path, gl_xyz=gl_xyz)
    print(f"[dredge]  peaks: {len(peaks):,}  channels: {rec.get_num_channels()}  "
          f"({_t.time()-t0:.1f}s)", flush=True)

    print(f"[dredge]  running estimate_motion (method={method}, "
          f"win_step={win_step_um}, win_scale={win_scale_um}, rigid={rigid}, "
          f"bin_s={bin_s}) …", flush=True)
    t1 = _t.time()
    motion = estimate_motion_y(
        rec, peaks, peak_locs,
        win_step_um=win_step_um, win_scale_um=win_scale_um,
        rigid=rigid, bin_s=bin_s, method=method, progress=progress,
    )
    print(f"[dredge]  estimate_motion done ({_t.time()-t1:.1f}s)", flush=True)

    time_bins_s     = motion.temporal_bins_s[0]
    spatial_bins_um = motion.spatial_bins_um

    with h5py.File(h5_path, "r") as f:
        fs = float(f.attrs["fs"])
    time_s = peaks["sample_index"].astype(np.float64) / fs

    print(f"[dredge]  estimating rigid x-drift over {len(time_bins_s)} bins …",
          flush=True)
    t2 = _t.time()
    delta_x = estimate_x_drift_rigid(
        peak_locs, time_s, time_bins_s,
        x_lo=x_lo, x_hi=x_hi, pitch_um=x_pitch_um,
        max_shift_um=x_max_shift_um,
    )
    print(f"[dredge]  x-drift done ({_t.time()-t2:.1f}s)  "
          f"|Δx| max={np.abs(delta_x).max():.1f} µm", flush=True)
    print(f"[dredge] ending dredge — total {_t.time()-t0:.1f}s", flush=True)

    return DredgeOutputs(
        motion=motion, delta_x_per_bin=delta_x,
        time_bins_s=time_bins_s, spatial_bins_um=spatial_bins_um,
    )
