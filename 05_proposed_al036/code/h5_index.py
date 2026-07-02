"""In-memory session index for `dataset*_p*.h5` / AL036_*.h5 files.

Mirrors `tjv235/zigzag/make_chunked_copy.py`'s materialized session index but
computes it on-the-fly from `sample_index`. Used by some downstream scripts;
the SLN trainer uses its own bin grouping in h5_dataset.py instead.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import h5py
import numpy as np

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")


def compute_session_index(h5_path,
                          chunk_size_s: float = 1.0,
                          keep_gaps: bool = False) -> dict:
    h5_path = Path(h5_path)
    with h5py.File(h5_path, "r") as f:
        if "fs" not in f.attrs:
            raise KeyError(f"{h5_path}: missing required attr 'fs'")
        fs = float(f.attrs["fs"])
        if "sample_index" not in f:
            raise KeyError(f"{h5_path}: missing required dataset 'sample_index'")
        sample_index = f["sample_index"][:].astype(np.int64)

    N = int(sample_index.shape[0])
    chunk_samples = int(round(chunk_size_s * fs))
    if N == 0:
        return dict(session_starts=np.empty(0, dtype=np.int64),
                    session_ends=np.empty(0, dtype=np.int64),
                    n_sessions=0, fs=fs, chunk_samples=chunk_samples,
                    N=0, keep_gaps=keep_gaps,
                    session_id=np.empty(0, dtype=np.int64))

    if not np.all(sample_index[1:] >= sample_index[:-1]):
        raise ValueError(f"{h5_path}: sample_index not monotonic")

    raw_sid = (sample_index // chunk_samples).astype(np.int64)
    if keep_gaps:
        session_id = raw_sid
        n_sessions = int(session_id[-1]) + 1
        session_starts = np.searchsorted(session_id, np.arange(n_sessions),
                                         side="left").astype(np.int64)
        session_ends = np.searchsorted(session_id, np.arange(n_sessions),
                                       side="right").astype(np.int64)
    else:
        _, session_id = np.unique(raw_sid, return_inverse=True)
        session_id = session_id.astype(np.int64)
        n_sessions = int(session_id[-1]) + 1
        boundaries = np.concatenate(
            ([0], np.where(np.diff(session_id) != 0)[0] + 1, [N])
        ).astype(np.int64)
        session_starts = boundaries[:-1]
        session_ends = boundaries[1:]

    return dict(session_starts=session_starts, session_ends=session_ends,
                n_sessions=n_sessions, fs=fs, chunk_samples=chunk_samples,
                N=N, keep_gaps=keep_gaps, session_id=session_id)


def _summarize(h5_path: Path, chunk_size_s: float) -> str:
    idx = compute_session_index(h5_path, chunk_size_s=chunk_size_s,
                                keep_gaps=False)
    counts = idx["session_ends"] - idx["session_starts"]
    empty = int((counts == 0).sum())
    with h5py.File(h5_path, "r") as f:
        last_sample = int(f["sample_index"][-1])
    dur_min = last_sample / idx["fs"] / 60.0
    return (f"{h5_path.stem}: N={idx['N']:,}  fs={idx['fs']:g}  "
            f"dur={dur_min:.2f} min\n"
            f"  chunk={chunk_size_s:.2f}s  n_sessions={idx['n_sessions']}  "
            f"spikes/bin median={int(np.median(counts))}  "
            f"empty_bins={empty}")


def _main():
    p = argparse.ArgumentParser()
    p.add_argument("h5", nargs="+", type=Path)
    p.add_argument("--chunk-size-s", type=float, default=1.0)
    args = p.parse_args()
    for h5 in args.h5:
        print(_summarize(h5, args.chunk_size_s))


if __name__ == "__main__":
    _main()
