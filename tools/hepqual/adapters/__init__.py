"""Backward-compatible shim aliasing `hepqual.adapters` directly to canonical `verikon.adapters`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.adapters")
