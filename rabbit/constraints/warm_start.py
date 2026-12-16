"""Drop-in `rabbit.constraints.warm_start` backed by pure-JAX warm-start slack recovery."""

from __future__ import annotations

from .. import __backend__  # noqa: F401
from rabbit_jax.constraints import (
    centred_barrier,
    consistent_slacks,
    release_direction,
    releasing_rows,
    scipy_supports_slack_override,
)

__all__ = [
    "scipy_supports_slack_override",
    "consistent_slacks",
    "centred_barrier",
    "release_direction",
    "releasing_rows",
]
