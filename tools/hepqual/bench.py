"""Backward-compatible shim aliasing `hepqual.bench` directly to canonical `verikon.bench`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.bench")
