"""Backward-compatible shim aliasing `hepqual.ad_fuzz` directly to canonical `verikon.ad_fuzz`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.ad_fuzz")
