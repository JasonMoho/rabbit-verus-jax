"""Backward-compatible shim aliasing `hepqual.mine` directly to canonical `verikon.mine`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.mine")
