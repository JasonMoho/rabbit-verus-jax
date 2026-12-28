"""Backward-compatible shim aliasing `hepqual.ptx_guard` directly to canonical `verikon.ptx_guard`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.ptx_guard")
