"""Backward-compatible shim aliasing `hepqual.ffi_gen` directly to canonical `verikon.ffi_gen`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.ffi_gen")
