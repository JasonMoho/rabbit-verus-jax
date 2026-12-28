"""Backward-compatible shim aliasing `hepqual.hardware` directly to canonical `verikon.hardware`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.hardware")
