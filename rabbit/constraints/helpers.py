"""Drop-in `rabbit.constraints.helpers` (`load_constraint`, `load_constraints`)."""

from __future__ import annotations

from typing import Any, Sequence

from .. import __backend__  # noqa: F401
from .constraints import Bounds, Constraints


def load_constraint(name: str, indata: Any, *args: Any, **kwargs: Any) -> Constraints:
    if name in ("Bounds", "BoundsConstraint"):
        return Bounds(indata, *args, **kwargs)
    raise ValueError(f"Unknown built-in constraint '{name}'. Supported: 'Bounds'.")


def load_constraints(specs: Sequence[Sequence[str]], indata: Any) -> list[Constraints]:
    out: list[Constraints] = []
    for spec in specs:
        if not spec:
            continue
        out.append(load_constraint(spec[0], indata, *spec[1:]))
    return out


__all__ = ["load_constraint", "load_constraints"]
