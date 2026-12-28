"""Backward-compatible shim aliasing `hepqual.audit.docs_gen` directly to canonical `verikon.audit.docs_gen`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.audit.docs_gen")
