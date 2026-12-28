"""Backward-compatible shim aliasing `hepqual.diff_coverage` directly to canonical `verikon.diff_coverage`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.diff_coverage")
