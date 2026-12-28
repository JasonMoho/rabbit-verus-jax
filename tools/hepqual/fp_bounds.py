"""Backward-compatible shim aliasing `hepqual.fp_bounds` directly to canonical `verikon.fp_bounds`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.fp_bounds")
