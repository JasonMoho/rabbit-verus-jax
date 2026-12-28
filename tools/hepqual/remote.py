"""Backward-compatible shim aliasing `hepqual.remote` directly to canonical `verikon.remote`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.remote")
