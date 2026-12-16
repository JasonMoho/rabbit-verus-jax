"""Drop-in `rabbit.common` helpers."""

from __future__ import annotations

from . import __backend__  # noqa: F401
from rabbit_jax.diagnostics import match_regexp_params

__all__ = ["match_regexp_params"]
