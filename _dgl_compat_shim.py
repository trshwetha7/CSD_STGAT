"""
DGL compatibility shim for environments where:
  - torchdata datapipes are missing (covered by overlay install of torchdata)
  - graphbolt C++ library mismatch with installed torch version

This module must be imported BEFORE `import dgl`.
"""
import os
import sys
import types

# Belt and suspenders env vars
os.environ.setdefault('DGL_GRAPHBOLT', '0')
os.environ.setdefault('DGLBACKEND', 'pytorch')

# Pre-register a fake dgl.graphbolt so dgl's internal
# `from .. import graphbolt as gb` lines succeed without
# triggering the real package's load_graphbolt() side effect.
if 'dgl.graphbolt' not in sys.modules:
    fake_gb = types.ModuleType('dgl.graphbolt')
    fake_gb.__path__ = []  # mark as a package
    sys.modules['dgl.graphbolt'] = fake_gb
