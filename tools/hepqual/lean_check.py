"""Backward-compatible shim aliasing `hepqual.lean_check` directly to canonical `verikon.lean_check`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.lean_check")
