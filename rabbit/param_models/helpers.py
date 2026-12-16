"""Drop-in `rabbit.param_models.helpers` (`load_model`, `load_models`)."""

from __future__ import annotations

from .. import __backend__  # noqa: F401
from rabbit_jax.param_models import load_model, load_models

__all__ = ["load_model", "load_models"]
