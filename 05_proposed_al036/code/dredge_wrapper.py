"""DREDGE motion estimation wrapper + 1D x-drift estimator + motion application.

Wraps spikeinterface.estimate_motion(method="dredge_ap") for the y dimension
and adds a separate 1D rigid-shift estimator for x (DREDGE doesn't estimate x).

For AL036 (4-shank NP2.0 stripe240): each (session, shank) chain reads the
full H5 and applies a shank+time mask matching `H5InMemory._load`. Per-shank
peak_channel ids are remapped to a dense [0, K) range and the dredge_ap
spike-events path uses the supplied peak_locations.y for motion estimation,
so the channel layout is a 2-col NP2.0 single-shank stub of size K.

The non-AL036 path (`*_p1` / `*_p2`) is preserved for compatibility, but no
chain in this project should hit it.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

import config as cfg


# ---------------------------------------------------------------------------
# Stub recording: just enough surface for spikeinterface.estimate_motion
# ---------------------------------------------------------------------------
def _np1_4col_checkerboard(n_ch: int = 384, y_pitch: float = 20.0,
                            x_pitch: float = 16.0) -> np.ndarray:
    """NP 1.0 single-shank: 4 columns, 20 µm row pitch, checkerboard."""
    c = np.arange(n_ch, dtype=np.int64)
    row = c // 2
    even_row = (row % 2) == 0
    even_col = (c % 2) == 0
    y = row.astype(np.float32) * y_pitch
    x = np.where(even_row,
                 np.where(even_col, x_pitch, 3 * x_pitch),
                 np.where(even_col, 0.0,     2 * x_pitch)).astype(np.float32)
    return np.stack([x, y], axis=1)


def _np2_2col_single_shank(n_ch: int = 384, y_pitch: float = 15.0,
                           y_origin: float = 0.0) -> np.ndarray:
    """NP 2.0 single-shank: 2 columns, 15 µm row pitch.

    `y_origin` shifts the whole shank so its y-extent overlaps the absolute
    spike y range. Required for AL036 stripe240 mode where peak y lives in
    ~[3500, 4500] µm — without anchoring at cfg.Y_LO, DREDGE's spatial
    windows fall entirely outside the spike y range and silently return
    zero displacement.
    """
    c = np.arange(n_ch, dtype=np.int64)
    y = (c // 2).astype(np.float32) * y_pitch + np.float32(y_origin)
    x = np.where(c % 2 == 0, 0.0, 32.0).astype(np.float32)
    return np.stack([x, y], axis=1)


def _is_al036(stem: str) -> bool:
    return stem.startswith("AL036")


def _load_al036_shank_filter(h5_path: Path, shank: int, max_time_s: float):
    """Apply (sample_index < max_time_s * fs) & (shank == SHANK) mask, build
    a dense peak_channel remap. Returns dict with fs, keep, pc_remap (length
    n_keep), n_unique_pc, max_sample.
    """
    with h5py.File(h5_path, "r") as f:
        fs = float(f.attrs["fs"])
        sample_index_full = f["sample_index"][:].astype(np.int64)
        shank_full        = f["shank"][:].astype(np.int8)
        peak_channel_full = f["peak_channel"][:].astype(np.int64)
    cutoff = int(max_time_s * fs)
    mask = (sample_index_full < cutoff) & (shank_full == shank)
    keep = np.where(mask)[0]
    if keep.size == 0:
        raise RuntimeError(
            f"no spikes match shank={shank}, max_time_s={max_time_s} in {h5_path}")
    pc_keep = peak_channel_full[keep]
    _, inverse = np.unique(pc_keep, return_inverse=True)
    n_unique_pc = int(inverse.max()) + 1
    return {
        "fs": fs,
        "keep": keep,
        "pc_remap": inverse.astype(np.int64),
        "n_unique_pc": n_unique_pc,
        "max_sample": int(sample_index_full[keep].max()),
    }


def derive_channel_locations(h5_path: Path) -> np.ndarray:
    """Probe-aware channel position recovery.

    AL036 (4-shank NP2.0 stripe240): each chain remaps peak_channels to
    a dense [0, K) range; we return a K-channel single-shank NP2.0 layout.
    K = number of unique peak_channels in the chain's filtered spikes.

    Legacy `*_p1`/`*_p2` recordings keep the original layout + sanity check.
    """
    h5_path = Path(h5_path)
    stem = h5_path.stem
    if _is_al036(stem):
        info = _load_al036_shank_filter(h5_path, cfg.SHANK, cfg.MAX_TIME_S)
        # Pad to 96 (one shank's full channel count) so DREDGE has a stable
        # spatial grid even if some channels have no peaks in this chain.
        # Anchor y at cfg.Y_LO so the probe overlaps the absolute spike
        # y range in stripe240 mode (~3.5-4.5 mm); see PATCH.md.
        n_ch = max(info["n_unique_pc"], 96)
        return _np2_2col_single_shank(n_ch=n_ch, y_origin=cfg.Y_LO)

    if stem.endswith("_p1"):
        locs = _np1_4col_checkerboard()
    elif stem.endswith("_p2"):
        locs = _np2_2col_single_shank()
    else:
        raise ValueError(f"Unknown probe convention for stem '{stem}'")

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
    """Build a minimal spikeinterface NumpyRecording from H5 metadata."""
    from spikeinterface.core import NumpyRecording

    h5_path = Path(h5_path)
    stem = h5_path.stem
    if _is_al036(stem):
        info = _load_al036_shank_filter(h5_path, cfg.SHANK, cfg.MAX_TIME_S)
        fs = info["fs"]
        num_samples = info["max_sample"] + 1
    else:
        with h5py.File(h5_path, "r") as f:
            fs = float(f.attrs["fs"])
            si = f["sample_index"][:]
            num_samples = int(si.max()) + 1

    locs = derive_channel_locations(h5_path)
    n_ch = locs.shape[0]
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

    For AL036: applies the shank+time mask before reading and remaps
    peak_channel to dense [0, K). gl_xyz must already be shank-filtered
    (matching `H5InMemory.n_spikes`) — caller provides it from `mem`.

    Legacy non-AL036 path: reads the full H5; gl_xyz is treated as full-N.
    """
    h5_path = Path(h5_path)
    stem = h5_path.stem
    if _is_al036(stem):
        info = _load_al036_shank_filter(h5_path, cfg.SHANK, cfg.MAX_TIME_S)
        keep = info["keep"]
        with h5py.File(h5_path, "r") as f:
            si  = f["sample_index"][:][keep].astype(np.int64)
            amp = np.abs(f["amplitude"][:][keep].astype(np.float64))
            if gl_xyz is None:
                gl = f["xyz_global_tpca"][:][keep].astype(np.float64)
            else:
                gl = np.asarray(gl_xyz, dtype=np.float64)
                assert gl.shape == (keep.size, 3), \
                    f"gl_xyz shape mismatch for AL036 chain: " \
                    f"got {gl.shape}, expected ({keep.size}, 3)"
        pc = info["pc_remap"]
    else:
        with h5py.File(h5_path, "r") as f:
            si  = f["sample_index"][:].astype(np.int64)
            pc  = f["peak_channel"][:].astype(np.int64)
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
    """Per-bin rigid x-shift via 1D normalized cross-correlation."""
    n_x = int(round((x_hi - x_lo) / pitch_um))
    edges = np.linspace(x_lo, x_hi, n_x + 1, dtype=np.float64)

    n_bins = len(time_bins_s)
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
        best_rho, best_k = -np.inf, 0
        for k in range(-shift_max, shift_max + 1):
            shifted = np.roll(h_n, -k)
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
    """Self-contained motion field, savable to .npz, no spikeinterface dep."""
    time_bins_s:     np.ndarray  # (T,)
    spatial_bins_um: np.ndarray  # (Y,)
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
    """Full DREDGE step: estimate Δy nonrigid + Δx rigid for a given GL.

    For AL036 chains, gl_xyz must already be shank-filtered to match
    H5InMemory's n_spikes (the build_peaks_and_locations path applies the
    same shank+time mask and asserts the shape).
    """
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

    fs = float(cfg.FS)
    if Path(h5_path).exists():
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
