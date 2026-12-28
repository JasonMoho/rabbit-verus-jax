"""Backward-compatible shim aliasing `hepqual.contracts` directly to canonical `verikon.contracts`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.contracts")
