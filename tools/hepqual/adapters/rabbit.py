"""Backward-compatible shim aliasing `hepqual.adapters.rabbit` directly to canonical `verikon.adapters.rabbit`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.adapters.rabbit")
