"""Backward-compatible shim aliasing `hepqual.config` directly to canonical `verikon.config`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.config")
