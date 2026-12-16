"""Drop-in `rabbit.inputdata` backed by pure-JAX `JaxFitInputData`."""

from __future__ import annotations

from . import __backend__  # noqa: F401
from rabbit_jax.io_and_aux import JaxFitInputData as FitInputData

__all__ = ["FitInputData"]
