"""Backward-compatible shim aliasing `hepqual.audit.latex_math` directly to canonical `verikon.audit.latex_math`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.audit.latex_math")
