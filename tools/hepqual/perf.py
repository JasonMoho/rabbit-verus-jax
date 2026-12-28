"""Backward-compatible shim aliasing `hepqual.perf` directly to canonical `verikon.perf`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.perf")
