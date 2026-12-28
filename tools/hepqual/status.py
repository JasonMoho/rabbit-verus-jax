"""Backward-compatible shim aliasing `hepqual.status` directly to canonical `verikon.status`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.status")
