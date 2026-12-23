#!/usr/bin/env python3
"""Compatibility shim forwarding to `hepqual.ad_fuzz` (prefer `python -m hepqual guard --ad-fuzz`)."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if (_ROOT / "tools").is_dir() and str(_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(_ROOT / "tools"))

from hepqual.ad_fuzz import *  # noqa: F401,F403
from hepqual.ad_fuzz import main

if __name__ == "__main__":
    raise SystemExit(main())
