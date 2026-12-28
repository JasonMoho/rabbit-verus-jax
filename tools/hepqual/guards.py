"""Backward-compatible shim aliasing `hepqual.guards` directly to canonical `verikon.guards`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.guards")
