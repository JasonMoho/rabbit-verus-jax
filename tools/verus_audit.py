#!/usr/bin/env python3
"""Compatibility shim forwarding to `hepqual.audit` (prefer `python -m hepqual docs|explain|review`)."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if (_ROOT / "tools").is_dir() and str(_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(_ROOT / "tools"))

from hepqual.audit import *  # noqa: F401,F403
from hepqual.audit import _extract_upstream_links, main


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BrokenPipeError:
        raise SystemExit(0)
