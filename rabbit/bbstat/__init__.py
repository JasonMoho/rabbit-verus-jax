"""Drop-in `rabbit.bbstat` package."""

from __future__ import annotations

from .. import __backend__  # noqa: F401
from .bbstat import (
    VALID_BIN_BY_BIN_STAT_TYPES,
    BinByBinStat,
    gamma_full_beta,
    gamma_full_threshold_profile,
)

__all__ = [
    "BinByBinStat",
    "VALID_BIN_BY_BIN_STAT_TYPES",
    "gamma_full_beta",
    "gamma_full_threshold_profile",
]
