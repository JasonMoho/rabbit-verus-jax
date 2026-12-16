"""Drop-in `rabbit.auxiliary` backed by pure-JAX auxiliary HDF5 codec."""

from __future__ import annotations

from . import __backend__  # noqa: F401
from rabbit_jax.io_and_aux import (
    AuxiliaryBundle,
    initial_params_name,
    read_auxiliary_from_h5,
    read_initial_params,
    write_auxiliary_to_h5,
)

__all__ = [
    "AuxiliaryBundle",
    "write_auxiliary_to_h5",
    "read_auxiliary_from_h5",
    "initial_params_name",
    "read_initial_params",
]
