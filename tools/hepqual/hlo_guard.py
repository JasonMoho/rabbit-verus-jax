"""Backward-compatible shim aliasing `hepqual.hlo_guard` directly to canonical `verikon.hlo_guard`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.hlo_guard")
