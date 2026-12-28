"""Backward-compatible shim aliasing `hepqual.delta` directly to canonical `verikon.delta`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.delta")
