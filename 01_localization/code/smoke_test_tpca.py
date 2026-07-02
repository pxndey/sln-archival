"""
TPCA waveform-denoising smoke test on one session.

Steps:
  1. Sample n_train random spikes from the session's H5.
  2. Fit `PCA(n_components=k)` on the (n_train * C, T) per-channel traces.
  3. Save the fitted PCA to disk for reuse on other sessions.
  4. Stream-apply across all spikes, writing `waveforms_tpca` into the H5.
  5. Plot 5 random spikes' before/after on a 5-row × 2-col channel grid.
  6. Print residual-norm and explained-variance-ratio diagnostics.

Usage
-----
    python smoke_test_tpca.py --session AL032_2020-06-03 [--n-components 7]
                               [--n-train 50000]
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
from tpca_denoise import (
    fit_tpca, apply_tpca, apply_tpca_streaming,
    save_pca, load_pca, sample_training_waveforms,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--session", default="AL032_2020-06-03")
    p.add_argument("--n-components", type=int, default=7)
    p.add_argument("--n-train", type=int, default=50_000)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def plot_localized_waveform(h5_path: Path, out_path: Path, seed: int = 11,
                             dataset: str = "waveforms_tpca"):
    """
    Single-spike localized 10-channel plot, 5 rows × 2 cols (probe layout).
    Peak channel trace in red, the other 9 channels in grey.
    """
    with h5py.File(h5_path, "r") as h:
        N, C, T = h[dataset].shape
        fs = float(h.attrs["fs"])
        # Pick a high-amplitude spike from a small random sample (for visual clarity)
        rng = np.random.default_rng(seed)
        cand_idx = np.sort(rng.choice(N, size=1024, replace=False))
        amps = h["amplitude"][cand_idx]
        chosen = int(cand_idx[int(np.argmax(amps))])
        wf       = h[dataset][chosen]                # (C, T)
        peak_ch  = int(h["peak_channel"][chosen])
        nbr_ch   = h["neighbor_channels"][chosen]    # (C,)
        ks_id    = int(h["ks_cluster_id"][chosen])
        sample_i = int(h["sample_index"][chosen])

    peak_idx_in_nbr = int(np.where(nbr_ch == peak_ch)[0][0])
    t_axis = np.arange(T) * 1000.0 / fs - cfg.MS_BEFORE   # ms relative to peak

    # 5 rows × 2 cols matches probe (5 rows of 2 channels each); within nbr_ch
    # the order is row0_col0, row0_col1, row1_col0, row1_col1, ...
    nrows, ncols = 5, 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.0, nrows * 1.4),
                              sharex=True, sharey=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    y_lo, y_hi = float(wf.min()), float(wf.max())
    pad = 0.05 * (y_hi - y_lo + 1e-6)
    for c in range(C):
        r, col = c // ncols, c % ncols
        # plot row 0 = top of window (highest y) — flip so probe-up goes up in figure
        ax = axes[nrows - 1 - r, col]
        is_peak = (c == peak_idx_in_nbr)
        ax.plot(t_axis, wf[c],
                color="red" if is_peak else "grey",
                lw=1.4 if is_peak else 0.7,
                alpha=1.0 if is_peak else 0.85)
        ax.axvline(0, color="black", lw=0.3, alpha=0.4)
        ax.set_ylim(y_lo - pad, y_hi + pad)
        ax.set_title(f"ch {int(nbr_ch[c])}{'  (peak)' if is_peak else ''}",
                     fontsize=7, color="red" if is_peak else "black")
        ax.tick_params(labelsize=6)
        if col == 0 and r == nrows // 2:
            ax.set_ylabel("µV", fontsize=8)
        if r == 0:  # bottom row (probe-down)
            ax.set_xlabel("ms", fontsize=8)

    fig.suptitle(f"Localized 10-ch denoised waveform — {h5_path.stem}\n"
                 f"KS cluster {ks_id}  sample {sample_i}  peak ch {peak_ch}",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=800, bbox_inches="tight")
    plt.close(fig)
    log.info("Wrote %s", out_path)


def plot_before_after(h5_path: Path, out_path: Path, n_examples: int = 5,
                      seed: int = 7):
    """Plot n_examples spikes' raw vs denoised waveforms, one figure per spike."""
    with h5py.File(h5_path, "r") as h:
        N, C, T = h["waveforms"].shape
        fs = float(h.attrs["fs"])
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(N, size=n_examples, replace=False))
        raw      = h["waveforms"][idx]        # (n, C, T)
        denoised = h["waveforms_tpca"][idx]   # (n, C, T)
        peak_ch  = h["peak_channel"][idx]
        ks_ids   = h["ks_cluster_id"][idx]
        nbr_ch   = h["neighbor_channels"][idx]   # (n, C)

    t_axis = np.arange(T) * 1000.0 / fs - cfg.MS_BEFORE   # ms relative to peak
    fig, axes = plt.subplots(n_examples, C, figsize=(C * 1.6, n_examples * 1.5),
                              sharex=True, sharey="row")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for r in range(n_examples):
        for c in range(C):
            ax = axes[r, c] if n_examples > 1 else axes[c]
            ax.plot(t_axis, raw[r, c],      lw=0.6, c="lightgray", label="raw")
            ax.plot(t_axis, denoised[r, c], lw=0.8, c="C0",        label="tpca")
            if r == 0:
                ax.set_title(f"ch {nbr_ch[r, c]}", fontsize=7)
            if c == 0:
                ax.set_ylabel(f"KS{int(ks_ids[r])}\npeak{int(peak_ch[r])}",
                              fontsize=7)
            ax.tick_params(labelsize=6)
            if c == C - 1 and r == 0:
                ax.legend(fontsize=6, loc="upper right")
    fig.suptitle(f"TPCA smoke test — {h5_path.stem}  "
                 f"({n_examples} random spikes, raw=gray vs tpca=blue)")
    fig.supxlabel("time relative to peak (ms)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=800, bbox_inches="tight")
    plt.close(fig)
    log.info("Wrote %s", out_path)


def main():
    args = parse_args()
    h5_path  = cfg.session_h5_path(args.session)
    if not h5_path.exists():
        raise FileNotFoundError(h5_path)

    model_dir = cfg.ROOT / "models" / "tpca"
    model_path = model_dir / f"{args.session}_k{args.n_components}_n{args.n_train}.pkl"
    plot_path  = (Path("/scratch/ap7151/neurips-week/99_figures/localization/")
                  / "tpca_smoke" / f"{args.session}.png")

    log.info("=" * 60)
    log.info("TPCA smoke test  |  %s", args.session)
    log.info("  H5    = %s", h5_path)
    log.info("  model = %s", model_path)
    log.info("  plot  = %s", plot_path)
    log.info("  k=%d  n_train=%d  batch_size=%d",
             args.n_components, args.n_train, args.batch_size)
    log.info("=" * 60)

    # 1. sample training
    t0 = time.time()
    log.info("Sampling %d training spikes…", args.n_train)
    wf_train = sample_training_waveforms(h5_path, n_train=args.n_train)
    log.info("  sampled %s in %.1fs", wf_train.shape, time.time() - t0)

    # 2. fit
    t0 = time.time()
    log.info("Fitting PCA(n_components=%d) on (%d, %d) rows…",
             args.n_components, wf_train.shape[0] * wf_train.shape[1], wf_train.shape[2])
    pca = fit_tpca(wf_train, n_components=args.n_components)
    log.info("  fit done in %.1fs", time.time() - t0)
    log.info("  explained_variance_ratio_ = %s   sum=%.4f",
             np.round(pca.explained_variance_ratio_, 4),
             pca.explained_variance_ratio_.sum())

    # 3. save
    save_pca(pca, model_path)
    log.info("Saved %s", model_path)

    # 4. apply streaming
    t0 = time.time()
    log.info("Stream-applying TPCA over all spikes (batch_size=%d)…", args.batch_size)
    apply_tpca_streaming(h5_path, pca,
                          in_dataset="waveforms",
                          out_dataset="waveforms_tpca",
                          batch_size=args.batch_size,
                          overwrite=args.overwrite)
    log.info("  streaming done in %.1fs", time.time() - t0)

    # 5. write extra attrs (model path)
    with h5py.File(h5_path, "a") as h:
        h.attrs["tpca_n_train_spikes"] = np.int32(args.n_train)
        h.attrs["tpca_model_path"]     = str(model_path)

    # 6. quick residual diagnostic on 5000 random spikes
    t0 = time.time()
    log.info("Computing residual norm on 5000 random spikes…")
    with h5py.File(h5_path, "r") as h:
        N = h["waveforms"].shape[0]
        rng = np.random.default_rng(99)
        idx = np.sort(rng.choice(N, size=min(5000, N), replace=False))
        raw = h["waveforms"][idx]
        den = h["waveforms_tpca"][idx]
    diff_norm = np.linalg.norm(raw - den, axis=(1, 2))
    raw_norm  = np.linalg.norm(raw, axis=(1, 2))
    rel       = diff_norm / np.where(raw_norm > 0, raw_norm, 1.0)
    log.info("  residual norm: median rel=%.4f  p95=%.4f  p99=%.4f  (%.1fs)",
             float(np.median(rel)), float(np.percentile(rel, 95)),
             float(np.percentile(rel, 99)), time.time() - t0)

    # 7. plots
    t0 = time.time()
    log.info("Plotting before/after…")
    plot_before_after(h5_path, plot_path, n_examples=5)
    log.info("  before/after plot done in %.1fs", time.time() - t0)

    t0 = time.time()
    localized_path = plot_path.parent / f"{args.session}_localized.png"
    log.info("Plotting localized 10-ch denoised waveform (5×2 probe layout)…")
    plot_localized_waveform(h5_path, localized_path)
    log.info("  localized plot done in %.1fs", time.time() - t0)

    log.info("DONE.")


if __name__ == "__main__":
    main()
