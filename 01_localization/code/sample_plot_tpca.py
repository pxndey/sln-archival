"""
Sample-plot TPCA denoising on a few spikes WITHOUT running the full streaming
write to the H5. Loads the previously fitted PCA model, applies it in-memory
to a random sample of spikes, and writes two figures:

  1. before/after — n_examples spikes × 10 channels (raw=grey, tpca=blue)
  2. localized   — single high-amplitude spike, 5×2 probe layout, peak ch in red

Usage
-----
    python sample_plot_tpca.py --session AL032_2020-06-03 [--n-examples 6] [--seed 7]
"""
from __future__ import annotations
import argparse
import logging
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import config as cfg
from tpca_denoise import load_pca, apply_tpca

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--session", default="AL032_2020-06-03")
    p.add_argument("--n-components", type=int, default=7)
    p.add_argument("--n-train", type=int, default=50_000)
    p.add_argument("--n-examples", type=int, default=6)
    p.add_argument("--seed", type=int, default=7)
    return p.parse_args()


def plot_before_after(raw, denoised, peak_ch, nbr_ch, ks_ids, fs, ms_before,
                      out_path, session):
    n, C, T = raw.shape
    t_axis = np.arange(T) * 1000.0 / fs - ms_before
    fig, axes = plt.subplots(n, C, figsize=(C * 1.6, n * 1.5),
                              sharex=True, sharey="row")
    for r in range(n):
        for c in range(C):
            ax = axes[r, c] if n > 1 else axes[c]
            is_peak = (int(nbr_ch[r, c]) == int(peak_ch[r]))
            ax.plot(t_axis, raw[r, c],      lw=0.6, c="lightgray", label="raw")
            ax.plot(t_axis, denoised[r, c], lw=0.9,
                    c="red" if is_peak else "C0",
                    label="tpca" if (r == 0 and c == 0) else None)
            if r == 0:
                ax.set_title(f"ch {int(nbr_ch[r, c])}{'  *' if is_peak else ''}",
                             fontsize=7,
                             color="red" if is_peak else "black")
            if c == 0:
                ax.set_ylabel(f"KS{int(ks_ids[r])}\npeak{int(peak_ch[r])}",
                              fontsize=7)
            ax.tick_params(labelsize=6)
    fig.suptitle(f"TPCA sample plot — {session}  ({n} random spikes; raw=grey, tpca=blue, peak=red)")
    fig.supxlabel("time relative to peak (ms)")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=800, bbox_inches="tight")
    plt.close(fig)
    log.info("Wrote %s", out_path)


def plot_localized(raw, denoised, peak_ch, nbr_ch, ks_id, sample_i, fs,
                   ms_before, out_path, session):
    """Single spike, 5 rows × 2 cols probe layout, peak in red, others grey.
    Shows both raw (faint) and denoised (solid) per panel."""
    C, T = raw.shape
    peak_idx = int(np.where(nbr_ch == peak_ch)[0][0])
    t_axis = np.arange(T) * 1000.0 / fs - ms_before
    nrows, ncols = 5, 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.0, nrows * 1.4),
                              sharex=True, sharey=True)
    y_lo = float(min(raw.min(), denoised.min()))
    y_hi = float(max(raw.max(), denoised.max()))
    pad = 0.05 * (y_hi - y_lo + 1e-6)
    for c in range(C):
        r, col = c // ncols, c % ncols
        ax = axes[nrows - 1 - r, col]   # flip so probe-up = figure-up
        is_peak = (c == peak_idx)
        ax.plot(t_axis, raw[c], lw=0.5, c="lightgray", label="raw" if c == 0 else None)
        ax.plot(t_axis, denoised[c],
                lw=1.4 if is_peak else 0.7,
                c="red" if is_peak else "grey",
                alpha=1.0 if is_peak else 0.85,
                label="tpca" if c == 0 else None)
        ax.axvline(0, color="black", lw=0.3, alpha=0.4)
        ax.set_ylim(y_lo - pad, y_hi + pad)
        ax.set_title(f"ch {int(nbr_ch[c])}{'  (peak)' if is_peak else ''}",
                     fontsize=7, color="red" if is_peak else "black")
        ax.tick_params(labelsize=6)
        if col == 0 and r == nrows // 2:
            ax.set_ylabel("µV", fontsize=8)
        if r == 0:
            ax.set_xlabel("ms", fontsize=8)
    fig.suptitle(f"Localized 10-ch waveform — {session}  "
                 f"KS{ks_id}  sample {sample_i}  peak ch {peak_ch}",
                 fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=800, bbox_inches="tight")
    plt.close(fig)
    log.info("Wrote %s", out_path)


def main():
    args = parse_args()
    h5_path = cfg.session_h5_path(args.session)
    model_path = (cfg.ROOT / "models" / "tpca" /
                  f"{args.session}_k{args.n_components}_n{args.n_train}.pkl")
    out_dir = Path("/scratch/ap7151/neurips-week/99_figures/localization/tpca_smoke")
    ba_path  = out_dir / f"{args.session}_sample_before_after.png"
    loc_path = out_dir / f"{args.session}_sample_localized.png"

    if not model_path.exists():
        raise FileNotFoundError(f"PCA model not found at {model_path}")
    log.info("Loading PCA model: %s", model_path)
    pca = load_pca(model_path)
    log.info("  n_components=%d  explained_variance_ratio=%s  sum=%.4f",
             pca.n_components_, np.round(pca.explained_variance_ratio_, 4),
             pca.explained_variance_ratio_.sum())

    log.info("Sampling %d spikes from %s", args.n_examples, h5_path)
    with h5py.File(h5_path, "r") as h:
        N, C, T = h["waveforms"].shape
        fs = float(h.attrs["fs"])
        rng = np.random.default_rng(args.seed)
        # for the localized plot, pick the highest-amp spike from a 1024 sample
        cand_idx = np.sort(rng.choice(N, size=1024, replace=False))
        amps = h["amplitude"][cand_idx]
        loc_chosen = int(cand_idx[int(np.argmax(amps))])
        # for the panel grid, pick n_examples random spikes
        idx = np.sort(rng.choice(N, size=args.n_examples, replace=False))
        all_idx = np.unique(np.concatenate([idx, [loc_chosen]]))
        wf_raw = h["waveforms"][all_idx]
        peak_ch = h["peak_channel"][all_idx]
        nbr_ch  = h["neighbor_channels"][all_idx]
        ks_ids  = h["ks_cluster_id"][all_idx]
        sample_i = h["sample_index"][all_idx]

    t0 = time.time()
    log.info("Applying TPCA in-memory (%s)", wf_raw.shape)
    wf_d = apply_tpca(wf_raw, pca)
    log.info("  applied in %.2fs", time.time() - t0)

    # plot before/after grid
    grid_mask = np.isin(all_idx, idx)
    plot_before_after(
        wf_raw[grid_mask], wf_d[grid_mask],
        peak_ch[grid_mask], nbr_ch[grid_mask], ks_ids[grid_mask],
        fs, cfg.MS_BEFORE, ba_path, args.session,
    )
    # plot localized for the high-amp pick
    li = int(np.where(all_idx == loc_chosen)[0][0])
    plot_localized(
        wf_raw[li], wf_d[li],
        int(peak_ch[li]), nbr_ch[li], int(ks_ids[li]), int(sample_i[li]),
        fs, cfg.MS_BEFORE, loc_path, args.session,
    )

    log.info("DONE.")


if __name__ == "__main__":
    main()
