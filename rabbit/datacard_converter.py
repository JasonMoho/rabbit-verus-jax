"""Drop-in `rabbit.datacard_converter` backed by pure-JAX `DatacardConverter`."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

from . import __backend__  # noqa: F401
from rabbit_jax.io_and_aux import (
    DatacardConverter as _BaseDatacardConverter,
    DatacardParser,
    convert_datacard_to_rabbit_hdf5,
    parse_datacard,
)


class DatacardConverter(_BaseDatacardConverter):
    """Upstream-compatible `DatacardConverter` constructor (accepts `use_root`)."""

    def __init__(
        self,
        datacard_file: Union[str, Path],
        *,
        use_root: bool = False,
        symmetrize: Optional[str] = None,
        mass: str = "125.38",
        rate_param_kappa: float = 1.01,
    ):
        self.use_root = bool(use_root)
        super().__init__(
            datacard_file,
            symmetrize=symmetrize,
            mass=mass,
            rate_param_kappa=rate_param_kappa,
        )


__all__ = [
    "DatacardConverter",
    "DatacardParser",
    "parse_datacard",
    "convert_datacard_to_rabbit_hdf5",
]
