"""Backward-compatible shim aliasing `hepqual.typed_cuts` directly to canonical `verikon.typed_cuts`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.typed_cuts")
