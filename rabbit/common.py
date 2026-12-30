"""Drop-in `rabbit.common` helpers (1:1 with upstream `WMass/rabbit/rabbit/common.py`)."""

from __future__ import annotations

import importlib
import pathlib
import re
from typing import Any, Mapping

from . import __backend__  # noqa: F401
from rabbit_jax.diagnostics import match_regexp_params

base_dir = f"{pathlib.Path(__file__).parent}/../"


def natural_sort_key(s: str) -> list[Any]:
    parts = re.split(r"(\d+)", str(s))
    return [int(part) if part.isdigit() else part.lower() for part in parts]


def natural_sort(strings: Any) -> list[str]:
    return sorted(strings, key=natural_sort_key)


def natural_sort_dict(dictionary: Mapping[str, Any]) -> dict[str, Any]:
    sorted_keys = natural_sort(dictionary.keys())
    return {key: dictionary[key] for key in sorted_keys}


def load_class_from_module(
    class_name: str,
    class_module_dict: Mapping[str, str],
    base_dir: str,
) -> type:
    """Resolve either a baseline class name or a dotted `module.Class` import path."""
    if "." in class_name:
        parts = class_name.split(".")
        module_name = ".".join(parts[:-1])
        target_name = parts[-1]
        if not module_name or not target_name:
            raise ValueError(
                f"Invalid class path '{class_name}'; expected 'module.Class'."
            )
    else:
        if class_name not in class_module_dict:
            raise ValueError(
                f"Class {class_name} not found, available classes are {list(class_module_dict.keys())}"
            )
        module_name = f"{base_dir}.{class_module_dict[class_name]}"
        target_name = class_name

    module = importlib.import_module(module_name)
    this_class = getattr(module, target_name, None)
    if this_class is None:
        raise AttributeError(
            f"Class '{target_name}' not found in module '{module_name}'."
        )
    return this_class


__all__ = [
    "base_dir",
    "natural_sort_key",
    "natural_sort",
    "natural_sort_dict",
    "match_regexp_params",
    "load_class_from_module",
]
