import sys
import h5py
import numpy as np

path = "/scratch/ap7151/neurips-week/01_localization/h5/AL032_2019-11-21.h5"

def walk(name, obj):
    if isinstance(obj, h5py.Dataset):
        all_dsets.append((name, obj))

with h5py.File(path, "r") as f:
    print(f"file: {path}")
    print(f"root keys: {list(f.keys())}")
    print(f"root attrs: {dict(f.attrs)}")
    print()

    all_dsets = []
    f.visititems(walk)

    print(f"{'dataset':<60s} {'shape':<25s} {'dtype':<12s} {'nan_count':>15s} {'nan_frac':>10s}")
    print("-" * 130)
    total_nans = 0
    total_floats = 0
    for name, dset in all_dsets:
        shape = str(dset.shape)
        dtype = str(dset.dtype)
        if not np.issubdtype(dset.dtype, np.floating):
            print(f"{name:<60s} {shape:<25s} {dtype:<12s} {'(non-float)':>15s} {'-':>10s}")
            continue

        nan_count = 0
        n_elems = int(np.prod(dset.shape)) if dset.shape else 1
        # chunked scan to avoid loading enormous datasets in one go
        if dset.ndim == 0:
            arr = dset[()]
            nan_count = int(np.isnan(arr).sum())
        else:
            chunk_axis0 = max(1, min(dset.shape[0], 1_000_000 // max(1, int(np.prod(dset.shape[1:]))) ))
            for i in range(0, dset.shape[0], chunk_axis0):
                chunk = dset[i:i+chunk_axis0]
                nan_count += int(np.isnan(chunk).sum())
        total_nans += nan_count
        total_floats += n_elems
        frac = nan_count / n_elems if n_elems else 0.0
        print(f"{name:<60s} {shape:<25s} {dtype:<12s} {nan_count:>15d} {frac:>10.3e}")

    print("-" * 130)
    print(f"TOTAL nans across float datasets: {total_nans:,} / {total_floats:,} elements ({(total_nans/total_floats if total_floats else 0):.3e})")
