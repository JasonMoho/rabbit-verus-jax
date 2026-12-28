"""Backward-compatible shim aliasing `hepqual.review` directly to canonical `verikon.review`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.review")
