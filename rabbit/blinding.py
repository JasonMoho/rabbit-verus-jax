"""Drop-in `rabbit.blinding` backed by pure-JAX `JaxBlinding`."""

from __future__ import annotations

from . import __backend__  # noqa: F401
from rabbit_jax.diagnostics import (
    BLINDING_DRAW_STD,
    JaxBlinding as Blinding,
    JaxBlindingView as BlindingView,
)

__all__ = ["Blinding", "BlindingView", "BLINDING_DRAW_STD"]
