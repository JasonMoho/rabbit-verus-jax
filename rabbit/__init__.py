"""Drop-in `rabbit` Python package backed by Verus-verified FP64 JAX kernels.

Zero TensorFlow dependency. Install with `pip install -e .` or `source setup.sh`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS", "1")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
if "xla_gpu_autotune_level" not in os.environ.get("XLA_FLAGS", ""):
    _cur_xla = os.environ.get("XLA_FLAGS", "").strip()
    os.environ["XLA_FLAGS"] = (f"{_cur_xla} --xla_gpu_autotune_level=0").strip()

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

__backend__ = "rabbit_jax"
__version__ = "1.0.0"
