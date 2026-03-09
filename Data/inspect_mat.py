"""
inspect_mat.py
==============
Quick inspection of a single .mat file.
Shows all keys, shapes, dtypes, and sample values.

Usage (run from CSD_STGAT/Data):
    python inspect_mat.py 884.mat
"""

import sys
import numpy as np

def inspect(fpath):
    data = {}
    loader = None

    # Try h5py first (MATLAB v7.3 / HDF5)
    try:
        import h5py
        with h5py.File(fpath, "r") as hf:
            def _collect(name, obj):
                if isinstance(obj, h5py.Dataset):
                    data[name] = obj[()]
            hf.visititems(_collect)
            for k in hf.keys():
                if k not in data:
                    data[k] = hf[k][()]
        loader = "h5py (HDF5 / MATLAB v7.3)"
    except Exception:
        pass

    # Fallback: scipy (MATLAB v5)
    if not data:
        try:
            import scipy.io as sio
            raw = sio.loadmat(fpath)
            data = {k: v for k, v in raw.items() if not k.startswith("__")}
            loader = "scipy (MATLAB v5)"
        except Exception as e:
            print(f"ERROR: Could not load {fpath}\n{e}")
            sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  File   : {fpath}")
    print(f"  Loader : {loader}")
    print(f"  Keys   : {len(data)}")
    print(f"{'='*60}\n")

    for k, v in sorted(data.items()):
        if isinstance(v, np.ndarray):
            flat = v.flatten()
            if flat.size <= 8:
                val_str = str(np.round(flat, 5).tolist())
            else:
                val_str = f"min={flat.min():.4f}  max={flat.max():.4f}  mean={flat.mean():.4f}"
            print(f"  {k:<30} shape={str(v.shape):<20} dtype={str(v.dtype):<10}  {val_str}")
        else:
            print(f"  {k:<30} type={type(v).__name__:<15}  value={v}")

    print()

if __name__ == "__main__":
    fpath = sys.argv[1] if len(sys.argv) > 1 else "884.mat"
    inspect(fpath)