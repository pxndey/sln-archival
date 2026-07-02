"""Tiny loader for inference/<H5_STEM>/ caches.

All arrays are mmap-loaded so plot scripts open them lazily without copying
the whole 28 MB / 60 MB arrays into RAM. The cache is produced by
`cache_inference.py` (one expensive run per dataset, then never again).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class InferenceCache:
    root:                Path
    manifest:            dict
    gl_raw:              np.ndarray   # (N, 3)
    gl_sln:              np.ndarray   # (N, 3)
    gl_sln_corrected:    np.ndarray   # (N, 3)
    time_s:              np.ndarray   # (N,)
    amplitude:           np.ndarray   # (N,)
    peak_channel:        np.ndarray   # (N,)
    bin_id:              np.ndarray   # (N,)


def load(stem: str, root: Path = None) -> InferenceCache:
    if root is None:
        root = Path(__file__).resolve().parent.parent.parent / "inference"
    d = root / stem
    if not d.is_dir():
        raise FileNotFoundError(f"no inference cache at {d} — "
                                f"run cache_inference.py first")
    return InferenceCache(
        root=d,
        manifest=json.loads((d / "manifest.json").read_text()),
        gl_raw=           np.load(d / "gl_raw.npy",           mmap_mode="r"),
        gl_sln=           np.load(d / "gl_sln.npy",           mmap_mode="r"),
        gl_sln_corrected= np.load(d / "gl_sln_corrected.npy", mmap_mode="r"),
        time_s=           np.load(d / "time_s.npy",           mmap_mode="r"),
        amplitude=        np.load(d / "amplitude.npy",        mmap_mode="r"),
        peak_channel=     np.load(d / "peak_channel.npy",     mmap_mode="r"),
        bin_id=           np.load(d / "bin_id.npy",           mmap_mode="r"),
    )
