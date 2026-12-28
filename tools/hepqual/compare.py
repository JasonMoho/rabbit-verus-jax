"""Backward-compatible shim aliasing `hepqual.compare` directly to canonical `verikon.compare`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.compare")
