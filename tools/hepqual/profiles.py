"""Backward-compatible shim aliasing `hepqual.profiles` directly to canonical `verikon.profiles`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.profiles")
