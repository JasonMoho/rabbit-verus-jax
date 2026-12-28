"""Backward-compatible `hepqual` CLI shim delegating to canonical `verikon.cli`."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import verikon.cli as _vcli
from verikon.cli import qualify_framework  # noqa: F401


def main(argv: Optional[Sequence[str]] = None, *, prog: str = "hepqual") -> int:
    return _vcli.main(argv, prog=prog)


def __getattr__(name: str) -> Any:
    return getattr(_vcli, name)


if __name__ == "__main__":
    raise SystemExit(main())
