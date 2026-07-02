"""IterableDataset over a numpy index file into the configured H5.

At __init__ the entire input_field array is loaded into a single
in-RAM ndarray (with the (CROP_LO:CROP_HI) crop applied at load time
to drop ~70% of the bytes). DataLoader workers COW-share this array
via fork(), so we pay the H5 decompression cost ONCE per process at
job start (~30 s for 2.3M spikes) instead of per-batch on the hot
path. This eliminates the 5x-throughput-loss vs tjv's pre-row-chunked
H5 — see README "What was modified" for the rationale.

The waveform field name is configurable (waveforms vs waveforms_tpca);
the centroid + target are fixed (centroid + cfg.TARGET_FIELD).
"""
from __future__ import annotations
import logging
import os
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import IterableDataset

import config as cfg

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
log = logging.getLogger(__name__)

BLOCK_SIZE = 256  # spikes per contiguous read


class ChunkedH5Dataset(IterableDataset):
    """Yields (waveform_crop, xyz_target, centroid, "session", spike_index).

    sessions are a stub label ("dataset1_p1") to keep the collate signature
    compatible with the AL032 train.py pattern.
    """

    def __init__(self, index_path: Path, input_field: str,
                 shuffle: bool = False, seed: int = 0):
        self.index_path  = str(index_path)
        self.input_field = input_field
        self.shuffle     = shuffle
        self.seed        = seed

        idx = np.load(self.index_path).astype(np.int64)
        self._all_idx = np.sort(idx)  # sorted globally
        # Group into BLOCK_SIZE-sized contiguous blocks (by sorted idx).
        # Each block = (lo, in_block_offsets), so we read [lo:lo+B] and
        # gather offsets out of it.
        diffs = np.diff(self._all_idx)
        # naive blocking: split by absolute position so each block holds
        # spikes from the same [b*B, (b+1)*B) row range.
        block_id = self._all_idx // BLOCK_SIZE
        change = np.concatenate(([0], np.where(np.diff(block_id) != 0)[0] + 1,
                                 [len(self._all_idx)])).astype(np.int64)
        self.blocks = []
        for a, b in zip(change[:-1], change[1:]):
            lo = int((self._all_idx[a] // BLOCK_SIZE) * BLOCK_SIZE)
            offs = (self._all_idx[a:b] - lo).astype(np.int32)
            self.blocks.append((lo, offs))
        self._total = int(len(self._all_idx))
        self.epoch = 0

        # Pre-load arrays into RAM in the parent process so DataLoader
        # workers COW-share them after fork. Crop is applied at load
        # time so RAM cost is ~8.4 GB for 2.3M spikes (vs 28 GB uncropped).
        self._y = None; self._cen = None; self._wf = None
        self._ensure_arrays()

        log.info("ChunkedH5Dataset: %d blocks (%d spikes) field=%s",
                 len(self.blocks), self._total, input_field)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def total_spikes(self) -> int:
        return self._total

    def _ensure_arrays(self):
        """Load waveforms (cropped) + targets + centroid into RAM once.

        Loaded in the parent process at __init__; workers COW-share via
        fork(). If a child somehow lands here (worker spawned without
        the parent's state), this is the fallback path that re-loads.
        """
        if getattr(self, "_wf", None) is not None:
            return
        import time as _time
        t0 = _time.time()
        with h5py.File(cfg.H5_PATH, "r") as f:
            self._y   = f[cfg.TARGET_FIELD][:].astype(np.float32, copy=True)
            self._cen = f["centroid"][:].astype(np.float32, copy=True)
            # Crop applied at read time: 300 -> 90 samples, 70% byte savings.
            self._wf  = f[self.input_field][:, :, cfg.CROP_LO:cfg.CROP_HI] \
                         .astype(np.float32, copy=True)
        gb = self._wf.nbytes / 1e9
        log.info("preloaded %s shape=%s (%.2f GB) in %.1fs",
                 self.input_field, self._wf.shape, gb, _time.time() - t0)

    def _open(self):
        self._ensure_arrays()
        return self._wf, self._y, self._cen

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        if wi is None:
            blocks = list(self.blocks); wid = 0
        else:
            blocks = self.blocks[wi.id::wi.num_workers]; wid = wi.id

        rng = None
        if self.shuffle:
            import random
            rng = random.Random(self.seed + self.epoch * 1000003 + wid * 7919)
            blocks = list(blocks); rng.shuffle(blocks)

        wf, y, cen = self._open()
        B = BLOCK_SIZE
        for lo, offs in blocks:
            hi = lo + B
            W = wf[lo:hi]            # already cropped, already float32
            Y = y[lo:hi]; C = cen[lo:hi]
            order = offs
            if self.shuffle and rng is not None:
                order = order.copy(); rng.shuffle(order)
            for ic in order:
                j = int(ic)
                yield (W[j].copy(), Y[j].copy(), C[j].copy(),
                       cfg.H5_PATH.stem, int(lo + j))


def collate_fn(batch):
    waves     = torch.from_numpy(np.stack([b[0] for b in batch]))
    ys        = torch.from_numpy(np.stack([b[1] for b in batch]))
    cs        = torch.from_numpy(np.stack([b[2] for b in batch]))
    sessions  = [b[3] for b in batch]
    spike_idx = torch.tensor([b[4] for b in batch], dtype=torch.int64)
    return waves, ys, cs, sessions, spike_idx
