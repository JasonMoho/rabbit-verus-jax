"""Backward-compatible shim aliasing `hepqual.freshness` directly to canonical `verikon.freshness`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.freshness")
