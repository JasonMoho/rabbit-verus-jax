"""Backward-compatible shim aliasing `hepqual.paths` directly to canonical `verikon.paths`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.paths")
