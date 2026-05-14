"""Thin wrapper that loads the DGL compat shim, then executes swaroop_main.py
as if it were called directly. Preserves argparse, __file__, and __name__."""
import _dgl_compat_shim  # noqa: F401  (must be first)
import runpy
runpy.run_path("swaroop_main.py", run_name="__main__")
