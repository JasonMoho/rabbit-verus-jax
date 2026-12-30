"""Regularization class loader (1:1 with upstream `rabbit/regularization/helpers.py`)."""

from __future__ import annotations

from typing import Any, Sequence

import jax.numpy as jnp

from rabbit import common
from rabbit.mappings import helpers as mh

baseline_regularizations: dict[str, str] = {
    "SVD": "svd",
}


def load_regularizer(class_name: str, *args: Any, **kwargs: Any) -> Any:
    """Resolve and instantiate a baseline or dotted-path (`module.Class`) regularizer."""
    reg_cls = common.load_class_from_module(
        class_name, baseline_regularizations, base_dir="rabbit.regularization"
    )
    return reg_cls(*args, **kwargs)


def load_regularizers(
    specs: Sequence[Sequence[str]],
    indata: Any,
    *,
    dtype: Any = jnp.float64,
) -> list[Any]:
    """Parse CLI `-r/--regularization <RegClass> <MappingClass> [mapping_args...]` specs."""
    out: list[Any] = []
    for margs in specs:
        if not margs:
            continue
        reg_name = str(margs[0])
        # Validate regularizer class first so unknown regularizers report a clear error immediately
        reg_cls = common.load_class_from_module(
            reg_name, baseline_regularizations, base_dir="rabbit.regularization"
        )
        if len(margs) < 2:
            raise ValueError(
                f"Regularization '{reg_name}' requires a mapping specification: "
                f"-r {reg_name} <MappingClass> [mapping_args...]"
            )
        mapping = mh.load_mapping(str(margs[1]), indata, *margs[2:])
        out.append(reg_cls(mapping, dtype=dtype))
    return out


__all__ = [
    "baseline_regularizations",
    "load_regularizer",
    "load_regularizers",
]
