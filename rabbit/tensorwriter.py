"""Drop-in `rabbit.tensorwriter` backed by pure-JAX `SimpleTensorWriter`."""

from __future__ import annotations

from . import __backend__  # noqa: F401
from rabbit_jax.io_and_aux import SimpleTensorWriter as TensorWriter, SparseTensorData

__all__ = ["TensorWriter", "SparseTensorData"]
