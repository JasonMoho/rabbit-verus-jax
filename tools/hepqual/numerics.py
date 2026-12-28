"""Backward-compatible shim aliasing `hepqual.numerics` directly to canonical `verikon.numerics`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.numerics")
