"""
Temporal-PCA denoiser for `(N, C, T)` per-spike waveform tensors.

Same reshape recipe as SI's
`spikeinterface.sortingcomponents.waveforms.temporal_pca.TemporalPCADenoising`
but standalone — numpy + sklearn only, no SI pipeline framework.

Algorithm:
  1. Stack channels as temporal rows  →  (N, C, T) → (N*C, T).
  2. Fit `PCA(n_components=k)` on those rows (or on a sample of them).
  3. Per spike: project → low-rank coeffs (k,) per channel → inverse_transform
     reconstructs the (T,) trace; un-stack to (C, T).
"""
from __future__ import annotations

import pickle
from pathlib import Path

import h5py
import numpy as np
from sklearn.decomposition import PCA


# ---------------------------------------------------------------------------
# Reshape helpers — match SI's to_temporal_representation / from_*
# ---------------------------------------------------------------------------
def stack_channels_as_rows(wf: np.ndarray) -> np.ndarray:
    """`(N, C, T) → (N*C, T)`. Each per-channel trace is one row."""
    N, C, T = wf.shape
    return wf.reshape(N * C, T)


def unstack(flat: np.ndarray, C: int) -> np.ndarray:
    """`(N*C, T) → (N, C, T)`."""
    NC, T = flat.shape
    return flat.reshape(NC // C, C, T)


# ---------------------------------------------------------------------------
# Fit + apply
# ---------------------------------------------------------------------------
def fit_tpca(waveforms_train: np.ndarray, n_components: int = 7) -> PCA:
    """
    Fit a TPCA basis from a training tensor.

    Parameters
    ----------
    waveforms_train : (N_train, C, T) float — must fit in RAM at this scale
                      (50k spikes × 10 ch × 300 samples × 4 B = 600 MB).
    n_components    : int, top-k temporal PCs to keep.

    Returns
    -------
    pca : fitted sklearn.decomposition.PCA
    """
    flat = stack_channels_as_rows(waveforms_train.astype(np.float32, copy=False))
    pca  = PCA(n_components=n_components, copy=False, svd_solver="auto")
    pca.fit(flat)
    return pca


def apply_tpca(wf: np.ndarray, pca: PCA) -> np.ndarray:
    """Apply fitted TPCA to `(B, C, T)` → returns denoised `(B, C, T)`."""
    B, C, T = wf.shape
    flat = stack_channels_as_rows(wf.astype(np.float32, copy=False))
    flat_d = pca.inverse_transform(pca.transform(flat)).astype(np.float32, copy=False)
    return unstack(flat_d, C)


def apply_tpca_streaming(
    h5_path: Path,
    pca: PCA,
    in_dataset: str = "waveforms",
    out_dataset: str = "waveforms_tpca",
    batch_size: int = 2048,
    overwrite: bool = False,
) -> None:
    """
    Stream-apply TPCA over the H5's `waveforms` dataset, writing denoised
    output to `out_dataset` (created in-place if absent). Memory bounded by
    `batch_size` spikes × C × T × float32.
    """
    with h5py.File(h5_path, "a") as h:
        src = h[in_dataset]
        N, C, T = src.shape
        if out_dataset in h:
            if not overwrite:
                raise FileExistsError(
                    f"{out_dataset!r} already exists in {h5_path}; pass overwrite=True"
                )
            del h[out_dataset]

        # Mirror src's chunking + compression for parity with `waveforms`
        chunks = src.chunks if src.chunks is not None else (min(batch_size, N), C, T)
        dst = h.create_dataset(
            out_dataset,
            shape=(N, C, T),
            dtype=np.float32,
            chunks=chunks,
            compression="gzip",
            compression_opts=4,
            fillvalue=np.float32(np.nan),
        )

        for i in range(0, N, batch_size):
            end = min(i + batch_size, N)
            wf = src[i:end]
            dst[i:end] = apply_tpca(wf, pca)

        h.attrs["tpca_n_components"] = np.int32(pca.n_components_)
        h.attrs["tpca_explained_variance_ratio"] = pca.explained_variance_ratio_.astype(np.float64)


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def save_pca(pca: PCA, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"pca": pca}, f)


def load_pca(path: Path) -> PCA:
    with open(path, "rb") as f:
        return pickle.load(f)["pca"]


# ---------------------------------------------------------------------------
# Sampling helper for training subsets out of an H5
# ---------------------------------------------------------------------------
def sample_training_waveforms(
    h5_path: Path,
    n_train: int = 50_000,
    in_dataset: str = "waveforms",
    seed: int = 42,
) -> np.ndarray:
    """Pull `n_train` random spike rows from the H5 (sorted indexing for h5py speed)."""
    with h5py.File(h5_path, "r") as h:
        src = h[in_dataset]
        N = src.shape[0]
        n_take = min(n_train, N)
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(N, size=n_take, replace=False))
        return src[idx]
