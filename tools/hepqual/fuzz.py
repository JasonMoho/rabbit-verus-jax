"""Backward-compatible shim aliasing `hepqual.fuzz` directly to canonical `verikon.fuzz`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.fuzz")
