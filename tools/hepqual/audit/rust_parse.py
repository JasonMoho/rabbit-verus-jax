"""Backward-compatible shim aliasing `hepqual.audit.rust_parse` directly to canonical `verikon.audit.rust_parse`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.audit.rust_parse")
