"""Backward-compatible shim aliasing `hepqual.receipts` directly to canonical `verikon.receipts`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.receipts")
