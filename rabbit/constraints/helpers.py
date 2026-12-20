"""Drop-in `rabbit.constraints.helpers` (`load_constraint`, `load_constraints`)."""

from __future__ import annotations

import importlib
from typing import Any, Sequence

from .. import __backend__  # noqa: F401
from .constraints import Bounds, Constraints, LinearConstraint, NonlinearConstraint

BASELINE_CONSTRAINTS: dict[str, type[Constraints]] = {
    "Bounds": Bounds,
    "BoundsConstraint": Bounds,
    "LinearConstraint": LinearConstraint,
    "NonlinearConstraint": NonlinearConstraint,
}


def load_constraint(name: str, indata: Any, *args: Any, **kwargs: Any) -> Constraints:
    """Instantiate a built-in or dotted-path (`module.Class`) constraint from CLI tokens."""
    if "." in name:
        module_name, cls_name = name.rsplit(".", 1)
        if not module_name or not cls_name:
            raise ValueError(
                f"Invalid constraint class path '{name}'; expected 'module.Class'."
            )
        module = importlib.import_module(module_name)
        cls = getattr(module, cls_name, None)
        if cls is None:
            raise AttributeError(
                f"Class '{cls_name}' not found in module '{module_name}'."
            )
    else:
        if name not in BASELINE_CONSTRAINTS:
            raise ValueError(
                f"Unknown built-in constraint '{name}'. Supported: {sorted(BASELINE_CONSTRAINTS)}, "
                "or pass a dotted 'module.Class' path."
            )
        cls = BASELINE_CONSTRAINTS[name]

    parse_args = getattr(cls, "parse_args", None)
    if callable(parse_args):
        return parse_args(indata, *args, **kwargs)
    return cls(indata, *args, **kwargs)


def load_constraints(specs: Sequence[Sequence[str]], indata: Any) -> list[Constraints]:
    out: list[Constraints] = []
    for spec in specs:
        if not spec:
            continue
        out.append(load_constraint(spec[0], indata, *spec[1:]))
    return out


__all__ = ["BASELINE_CONSTRAINTS", "load_constraint", "load_constraints"]
