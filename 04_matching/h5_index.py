"""In-memory session index for source H5s — replaces make_chunked_copy.py.

The zigzag pipeline assumes the H5 has been pre-processed to add `session_id`,
`session_starts`, `session_ends` datasets and an `n_sessions` attr (so each
1 s window is a contiguous row range). For our AL032 H5s those datasets do
not exist, but `sample_index` is already monotonic — so we can derive the
exact same boundaries on the fly without rewriting 50 GB of waveforms.
"""
from __future__ import annotations

import os
from pathlib import Path

import h5py
import numpy as np

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")


def compute_session_index(h5_path, chunk_size_s: float = 1.0,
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
        session_id     (N,) int64                 per-spike bin id, 0..n_sessions-1

    With keep_gaps=False (default, matching zigzag), empty 1 s windows are
    collapsed so session ids are contiguous starting at 0. With keep_gaps=True,
    raw `sample_index // chunk_samples` is preserved (so empty seconds leave
    gaps in the id sequence).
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
    if N == 0:
        return dict(session_starts=np.empty(0, dtype=np.int64),
                    session_ends=np.empty(0, dtype=np.int64),
                    n_sessions=0, fs=fs,
                    chunk_samples=int(round(chunk_size_s * fs)),
                    N=0, keep_gaps=keep_gaps,
                    session_id=np.empty(0, dtype=np.int64))

    # AL032 + dataset1_p1 are already sorted; we don't permute here. If a
    # source H5 is ever non-monotonic we want to know loudly rather than
    # silently produce wrong row ranges.
    if not np.all(sample_index[1:] >= sample_index[:-1]):
        raise ValueError(
            f"{h5_path}: sample_index is not monotonic. "
            "This module assumes pre-sorted H5s; sort the source first.")

    chunk_samples = int(round(chunk_size_s * fs))
    raw_sid = (sample_index // chunk_samples).astype(np.int64)

    if keep_gaps:
        session_id = raw_sid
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
                n_sessions=n_sessions, fs=fs,
                chunk_samples=chunk_samples, N=N, keep_gaps=keep_gaps,
                session_id=session_id)
