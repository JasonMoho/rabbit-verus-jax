#!/usr/bin/env python3
"""Backwards-compatible CLI shim delegating directly to `hepqual.review` (`python -m hepqual review`)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if (ROOT / "tools").is_dir() and str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from hepqual.review import (  # noqa: E402,F401
    _git_changed_files,
    build_review_manifest,
    classify_pr,
    detect_weakened_checks,
    load_and_validate_evidence,
    main,
    render_compact_card,
)

if __name__ == "__main__":
    raise SystemExit(main())
