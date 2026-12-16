"""Drop-in `rabbit` Python package backed by Verus-verified FP64 JAX kernels.

Zero TensorFlow dependency. Install with `pip install -e .` or `source setup.sh`.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

__backend__ = "rabbit_jax"
__version__ = "1.0.0"
