"""Drop-in `rabbit.bbstat.bbstat` backed by pure-JAX `JaxBinByBinStat`."""

from __future__ import annotations

from .. import __backend__  # noqa: F401
from rabbit_jax.bbstat import (
    VALID_BIN_BY_BIN_STAT_TYPES,
    JaxBinByBinStat as BinByBinStat,
    gamma_full_beta,
    gamma_full_threshold_profile,
    solve_quad_eq,
)

__all__ = [
    "BinByBinStat",
    "VALID_BIN_BY_BIN_STAT_TYPES",
    "gamma_full_beta",
    "gamma_full_threshold_profile",
    "solve_quad_eq",
]
