"""Backward-compatible shim aliasing `hepqual.doctor` directly to canonical `verikon.doctor`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.doctor")
