"""Backward-compatible shim aliasing `hepqual.behavior_card` directly to canonical `verikon.behavior_card`."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("verikon.behavior_card")
