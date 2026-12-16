"""Drop-in `rabbit.constraints.constraints` backed by pure-JAX constraints."""

from __future__ import annotations

from .. import __backend__  # noqa: F401
from rabbit_jax.constraints import (
    BoundsConstraint as Bounds,
    CompositeConstraint,
    Constraint as Constraints,
    LinearConstraint,
    NonlinearConstraint,
)

__all__ = [
    "Constraints",
    "Bounds",
    "LinearConstraint",
    "NonlinearConstraint",
    "CompositeConstraint",
]
