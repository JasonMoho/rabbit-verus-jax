"""Drop-in `rabbit.chi2` backed by pure-JAX `chi2_pseudo_inverse` & score-basis fit response."""

from __future__ import annotations

from . import __backend__  # noqa: F401
from rabbit_jax.diagnostics import (
    CHI2_RTOL,
    chi2_fit_response,
    chi2_pseudo_inverse,
    covariance_outside_scores,
)

__all__ = [
    "CHI2_RTOL",
    "chi2_pseudo_inverse",
    "covariance_outside_scores",
    "chi2_fit_response",
]
