"""Backward-compatible shim aliasing `hepqual.audit.diff` directly to canonical `verikon.audit.diff`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.audit.diff")
