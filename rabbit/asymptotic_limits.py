"""Drop-in `rabbit.asymptotic_limits` backed by pure-JAX/SciPy asymptotic CLs inversion."""

from __future__ import annotations

from . import __backend__  # noqa: F401
from rabbit_jax.diagnostics import (
    compute_expected_likelihood_limit,
    compute_gaussian_limit,
    compute_likelihood_limit,
)

__all__ = [
    "compute_gaussian_limit",
    "compute_likelihood_limit",
    "compute_expected_likelihood_limit",
]
