"""In-memory session index for Steinmetz `dataset*_p*.h5` files.

Mirrors what `tjv235/zigzag/make_chunked_copy.py` materializes
(`session_id`, `session_starts`, `session_ends`, `n_sessions` attr) but
computes it on-the-fly from `sample_index`. This avoids the ~50 GB
rewrite per recording. All six source files
(`/scratch/ap7151/neurips-week/01_localization/h5/dataset{1,2,3}_p{1,2}.h5`)
are already time-sorted (`sample_index` monotonic) and carry `fs=30000`,
so the index is exact.

Same API surface as `04_matching/h5_index.py` — the difference is just
documentation: this file documents the per-bin window semantics that
05_thiago-e2e/dataset.py and train_e2e.py expect ("session" = 1-second
time bin, not a multi-day session).

Bin convention: bin j contains spikes with
`sample_index in [j * chunk_samples, (j+1) * chunk_samples)`.
With `keep_gaps=False` (default, matching zigzag), empty 1 s windows are
collapsed so `session_id` is dense in `[0, n_sessions)`. With
`keep_gaps=True`, raw `sample_index // chunk_samples` is preserved (so
empty seconds leave gaps in the id sequence).

Quick check from the CLI:

    python h5_index.py /scratch/ap7151/neurips-week/01_localization/h5/dataset1_p1.h5
    # dataset1_p1: N=2,332,776  fs=30000  dur=32.62 min
    #   chunk=1.00s  n_sessions=1958  spikes/bin median=1180  empty_bins=0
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
    """Build per-bin row ranges for `h5_path` from its `sample_index`.

    Returns dict with keys:
        session_starts (n_sessions,) int64
        session_ends   (n_sessions,) int64        [half-open: [start, end)]
        n_sessions     int
        fs             float
        chunk_samples  int
        N              int                        total spike count
        keep_gaps      bool
        session_id     (N,) int64                 per-spike bin id

    With `keep_gaps=False` ids are dense in `[0, n_sessions)`. With
    `keep_gaps=True`, ids = `sample_index // chunk_samples` directly
    (so n_sessions = max(id) + 1 and empty bins leave id gaps; in that
    case `session_starts/ends` are still dense in id order — empty bins
    get `session_starts[k] == session_ends[k]`).
    """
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
        raise ValueError(
            f"{h5_path}: sample_index is not monotonic. "
            "This module assumes pre-sorted H5s; sort the source first "
            "(e.g. via tjv235's make_chunked_copy.py).")

    raw_sid = (sample_index // chunk_samples).astype(np.int64)

    if keep_gaps:
        session_id = raw_sid
        n_sessions = int(session_id[-1]) + 1
        # Dense start/end array indexed by bin id, with empty bins
        # represented as zero-width [k, k) ranges.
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
        if session_starts.shape[0] != n_sessions:
            raise RuntimeError(
                f"internal: built {session_starts.shape[0]} ranges but "
                f"n_sessions={n_sessions} for {h5_path}")

    return dict(session_starts=session_starts, session_ends=session_ends,
                n_sessions=n_sessions, fs=fs, chunk_samples=chunk_samples,
                N=N, keep_gaps=keep_gaps, session_id=session_id)


def _summarize(h5_path: Path, chunk_size_s: float) -> str:
    idx = compute_session_index(h5_path, chunk_size_s=chunk_size_s,
                                keep_gaps=False)
    counts = idx["session_ends"] - idx["session_starts"]
    empty = int((counts == 0).sum())
    dur_min = idx["N"] and \
        ((idx["session_ends"][-1] / idx["fs"] / 60.0) if idx["N"] else 0.0)
    # dur is total spikes / fs / 60? No — spike_count, not samples. Use
    # last sample_index instead for duration. Re-open briefly to grab it.
    with h5py.File(h5_path, "r") as f:
        last_sample = int(f["sample_index"][-1])
    dur_min = last_sample / idx["fs"] / 60.0
    return (f"{h5_path.stem}: N={idx['N']:,}  fs={idx['fs']:g}  "
            f"dur={dur_min:.2f} min\n"
            f"  chunk={chunk_size_s:.2f}s  n_sessions={idx['n_sessions']}  "
            f"spikes/bin median={int(np.median(counts))}  "
            f"empty_bins={empty}")


def _main():
    p = argparse.ArgumentParser(
        description="Print a one-line index summary per H5.")
    p.add_argument("h5", nargs="+", type=Path,
                   help="One or more dataset*_p*.h5 files")
    p.add_argument("--chunk-size-s", type=float, default=1.0)
    args = p.parse_args()
    for h5 in args.h5:
        print(_summarize(h5, args.chunk_size_s))


if __name__ == "__main__":
    _main()
