"""Drop-in `rabbit.fitter` backed by pure-JAX `JaxFitter` (zero TensorFlow)."""

from __future__ import annotations

from . import __backend__  # noqa: F401
from rabbit_jax.fitter import JaxFitter as Fitter, make_fitter
from rabbit_jax.mcstat import weighted_chi2_sf as _weighted_chi2_sf

CONTOUR_HESS_MODES = ("exact", "hvp", "fixed")

__all__ = ["Fitter", "make_fitter", "_weighted_chi2_sf", "CONTOUR_HESS_MODES"]
