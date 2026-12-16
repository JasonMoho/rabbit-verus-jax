"""Drop-in `rabbit.constraints.scipy_adapter` backed by pure-JAX constraints."""

from __future__ import annotations

from .. import __backend__  # noqa: F401
from rabbit_jax.constraints import build_nonlinear_constraints

__all__ = ["build_nonlinear_constraints"]
