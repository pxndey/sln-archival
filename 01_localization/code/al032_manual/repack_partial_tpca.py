"""Repack two H5s whose partial `waveforms_tpca` was left after disk-full
crash. Drops the `waveforms_tpca` dataset and rewrites the file to reclaim
its freelist (h5py `del` alone doesn't shrink the file).

Usage
-----
    python repack_partial_tpca.py SESSION1 [SESSION2 ...]
"""
from __future__ import annotations
import shutil
import sys
import time
from pathlib import Path

import h5py


def repack_one(h5_path: Path) -> None:
    if not h5_path.exists():
        print(f"  [skip] {h5_path} not found")
        return
    size_before = h5_path.stat().st_size / 1e9
    tmp_path = h5_path.with_suffix(".h5.repacked")
    print(f"  [start] {h5_path.name}  size={size_before:.1f} GB")
    t0 = time.time()
    with h5py.File(h5_path, "r") as fin, h5py.File(tmp_path, "w") as fout:
        for k, v in fin.attrs.items():
            fout.attrs[k] = v
        for name in fin.keys():
            if name == "waveforms_tpca":
                print(f"    drop {name} ({fin[name].shape})")
                continue
            fin.copy(name, fout)
            print(f"    copy {name}")
    shutil.move(str(tmp_path), str(h5_path))
    size_after = h5_path.stat().st_size / 1e9
    print(f"  [done]  {h5_path.name}  {size_before:.1f} GB → {size_after:.1f} GB "
          f"({time.time() - t0:.1f}s)")


def main():
    sessions = sys.argv[1:]
    assert sessions, "pass one or more session names, e.g. manual_AL032_2020-01-07"
    H5_DIR = Path("/scratch/ap7151/neurips-week/01_localization/h5")
    for s in sessions:
        repack_one(H5_DIR / f"{s}.h5")


if __name__ == "__main__":
    main()
