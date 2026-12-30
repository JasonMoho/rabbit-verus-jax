"""Drop-in `rabbit.regularization` package (pure FP64 JAX, zero TensorFlow)."""

from __future__ import annotations

from .helpers import baseline_regularizations, load_regularizer, load_regularizers
from .lcurve import compute_curvature, l_curve_optimize_tau, l_curve_scan_tau
from .regularizer import Regularizer
from .svd import SVD

__all__ = [
    "Regularizer",
    "SVD",
    "baseline_regularizations",
    "load_regularizer",
    "load_regularizers",
    "compute_curvature",
    "l_curve_scan_tau",
    "l_curve_optimize_tau",
]
