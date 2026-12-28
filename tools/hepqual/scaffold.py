"""Backward-compatible shim aliasing `hepqual.scaffold` directly to canonical `verikon.scaffold`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.scaffold")
