"""Drop-in `rabbit.mappings` package (pure FP64 JAX, zero TensorFlow)."""

from __future__ import annotations

from .angular_coefficients import AngularCoefficients, LamTung
from .helpers import Term, baseline_mappings, load_mapping, load_mappings, parse_axis_selection
from .mapping import BaseMapping, ChannelMapping, CompositeMapping, Mapping, Select
from .project import Normalize, Project
from .ratio import Asymmetry, Difference, Normratio, Ratio

__all__ = [
    "Mapping",
    "CompositeMapping",
    "BaseMapping",
    "ChannelMapping",
    "Select",
    "Project",
    "Normalize",
    "Ratio",
    "Normratio",
    "Asymmetry",
    "Difference",
    "AngularCoefficients",
    "LamTung",
    "Term",
    "baseline_mappings",
    "load_mapping",
    "load_mappings",
    "parse_axis_selection",
]
