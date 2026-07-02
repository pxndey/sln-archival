"""
Inline smoke test for the probe-geometry fix.

Runs the patched pipeline against the first 10 s of AL032_2020-06-03 with
`n_jobs=1` to avoid multiprocessing overhead, then plots the resulting
xy localizations beside am15577's xyz_cache (full session, 200k subsample).
"""
from __future__ import annotations
import sys, time, pickle
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import config as cfg
import spikeinterface.extractors as se
import spikeinterface.preprocessing as sp
from spikeinterface.sortingcomponents.peak_localization.monopolar import LocalizeMonopolarTriangulation
from spikeinterface.core.node_pipeline import run_node_pipeline, PeakRetriever, ExtractDenseWaveforms
from utils.neighbors import build_shank_layout
from build_session_h5 import _override_probe_with_ks_positions, PEAKS_DTYPE


def main():
    SESSION = "AL032_2020-06-03"
    T_SEC   = 10.0
    OUT_PNG = (
        "/scratch/ap7151/neurips-week/99_figures/localization/xy_scatter/"
        f"smoke_first10s_{SESSION}.png"
    )

    ks_dir = cfg.ks_dir(SESSION)
    ks_pos = np.load(ks_dir / "channel_positions.npy").astype(np.float64)

    raw = se.read_cbin_ibl(cfg.raw_session_dir(SESSION), stream_name="ap")
    raw = _override_probe_with_ks_positions(raw, ks_pos)
    print("probe x (post-override):", sorted(set(raw.get_channel_locations()[:, 0].tolist())))
    fs = raw.get_sampling_frequency()
    end_sample = int(T_SEC * fs)
    raw = raw.frame_slice(0, end_sample)
    rec = sp.bandpass_filter(raw, freq_min=cfg.FREQ_MIN, freq_max=cfg.FREQ_MAX)
    rec = sp.common_reference(rec, reference="global", operator="median")

    spike_times    = np.load(ks_dir / "spike_times.npy").astype(np.int64).reshape(-1)
    spike_clusters = np.load(ks_dir / "spike_clusters.npy").astype(np.int64).reshape(-1)
    spike_templates = np.load(ks_dir / "spike_templates.npy").astype(np.int64).reshape(-1)
    ks_amp = np.load(ks_dir / "amplitudes.npy").astype(np.float32).reshape(-1)
    peak_ch_t = np.round(
        np.load(ks_dir / "qMetrics/templates._bc_rawWaveformPeakChannels.npy").reshape(-1)
    ).astype(np.int64)

    with open(cfg.CLUSINFO_PATH, "rb") as f:
        ci = pickle.load(f)
    sess_names = [str(np.asarray(s).reshape(-1)[0]) for s in ci["session_names"]]
    sess_idx   = sess_names.index(SESSION)
    good_units = np.asarray(ci["good_units"][sess_idx]).reshape(-1).astype(np.int64)

    sel = (spike_times < end_sample) & np.isin(spike_clusters, good_units)
    print(f"first {T_SEC}s: total spikes={int((spike_times < end_sample).sum())}, "
          f"GOOD-cluster={int(sel.sum())}")

    samp = spike_times[sel]
    clus = spike_clusters[sel]
    tmpl = spike_templates[sel]
    amp  = ks_amp[sel]
    pc   = peak_ch_t[tmpl]
    keep = (pc >= 0) & (pc < cfg.N_CHAN_TOTAL)
    samp, clus, amp, pc = samp[keep], clus[keep], amp[keep], pc[keep]
    order = np.argsort(samp)
    samp, clus, amp, pc = samp[order], clus[order], amp[order], pc[order]

    shank_of, *_ = build_shank_layout(ks_pos[:, 0], ks_pos[:, 1],
                                       shank_x_threshold=cfg.SHANK_X_THRESHOLD)
    spk_shank = shank_of[pc]

    locations = np.zeros(len(samp), dtype=[("x", "f8"), ("y", "f8"),
                                            ("z", "f8"), ("alpha", "f8")])
    for sh in range(cfg.N_SHANKS):
        idx = np.flatnonzero(spk_shank == sh)
        if len(idx) == 0:
            continue
        p = np.zeros(len(idx), dtype=PEAKS_DTYPE)
        p["sample_index"]  = samp[idx]
        p["channel_index"] = pc[idx].astype(np.int64)
        p["amplitude"]     = amp[idx]
        ps = PeakRetriever(rec, p)
        dw = ExtractDenseWaveforms(rec, ms_before=cfg.MS_BEFORE_LOC, ms_after=cfg.MS_AFTER_LOC,
                                    parents=[ps], return_output=False)
        lz = LocalizeMonopolarTriangulation(rec, parents=[ps, dw], return_output=True,
                                             radius_um=cfg.RADIUS_UM,
                                             max_distance_um=cfg.MAX_DISTANCE_UM)
        t0 = time.time()
        locs = run_node_pipeline(rec, nodes=[ps, dw, lz],
                                  job_kwargs=dict(n_jobs=1, chunk_duration="1s",
                                                  progress_bar=False))
        print(f"  shank {sh}: {len(idx):>6d} spikes  {time.time() - t0:5.1f}s")
        locations["x"][idx]     = locs["x"]
        locations["y"][idx]     = locs["y"]
        locations["z"][idx]     = locs["z"]
        locations["alpha"][idx] = locs["alpha"]

    print("NEW (10s) per-shank x medians:")
    for sh in range(cfg.N_SHANKS):
        m = spk_shank == sh
        if m.any():
            ks_x_min = ks_pos[shank_of == sh, 0].min()
            ks_x_max = ks_pos[shank_of == sh, 0].max()
            print(f"  shank {sh}: median x={np.median(locations['x'][m]):7.2f}  "
                  f"(channel x range: {ks_x_min:.0f}..{ks_x_max:.0f})")

    df = pd.read_parquet(
        f"/scratch/ap7151/am15577-paths/UnitMatch/Clean run/Transformations/Monopola/"
        f"inputs/xyz_cache/{SESSION}_good_spikes_xyz.parquet"
    )
    rng = np.random.default_rng(42)
    idx_cache = rng.choice(len(df), size=min(200_000, len(df)), replace=False)
    cache_amp = df["amplitude"].iloc[idx_cache].to_numpy()
    vmin = float(np.percentile(df["amplitude"], 2))
    vmax = float(np.percentile(df["amplitude"], 98))

    fig, axes = plt.subplots(1, 2, figsize=(14, 8), sharex=True, sharey=True)
    axes[0].scatter(df["x"].iloc[idx_cache], df["y"].iloc[idx_cache], c=cache_amp,
                    cmap="viridis", s=1.5, alpha=0.5, linewidths=0,
                    vmin=vmin, vmax=vmax)
    axes[0].scatter(ks_pos[:, 0], ks_pos[:, 1], s=4, c="red", alpha=0.6, marker="s", zorder=10)
    axes[0].set_title("am15577 cache (full session, 200k subsample)")
    axes[0].set_aspect("equal", "box")
    axes[0].set_xlabel("x (µm)")
    axes[0].set_ylabel("y (µm)")

    axes[1].scatter(locations["x"], locations["y"], c=amp, cmap="viridis",
                    s=3, alpha=0.7, linewidths=0, vmin=vmin, vmax=vmax)
    axes[1].scatter(ks_pos[:, 0], ks_pos[:, 1], s=4, c="red", alpha=0.6, marker="s", zorder=10)
    axes[1].set_title(f"NEW (probe-fixed), first {T_SEC:.0f}s, N={len(samp):,}")
    axes[1].set_aspect("equal", "box")
    axes[1].set_xlabel("x (µm)")

    fig.suptitle(f"Smoke test after probe-frame fix — {SESSION}")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=800, bbox_inches="tight")
    print("wrote", OUT_PNG)


if __name__ == "__main__":
    main()
