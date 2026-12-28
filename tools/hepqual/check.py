"""Backward-compatible shim aliasing `hepqual.check` directly to canonical `verikon.check`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.check")
