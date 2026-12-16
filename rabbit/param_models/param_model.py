"""Drop-in `rabbit.param_models.param_model` backed by pure-JAX FP64 models."""

from __future__ import annotations

from .. import __backend__  # noqa: F401
from rabbit_jax.param_models import (
    ABCD,
    ABCDIsoMT,
    AxisBernsteinModel,
    AxisExpModel,
    AxisExpPolyModel,
    AxisNormModel,
    CompositeParamModel,
    ExtendedABCD,
    ExtendedABCDIsoMT,
    JaxParamModel as ParamModel,
    Mixture,
    Mu,
    Ones,
    SaturatedProjectModel,
    SharedMu,
    SmoothABCD,
    SmoothABCDIsoMT,
    SmoothExtendedABCD,
    SmoothExtendedABCDIsoMT,
)

__all__ = [
    "ParamModel",
    "Ones",
    "Mu",
    "SharedMu",
    "Mixture",
    "AxisNormModel",
    "AxisExpModel",
    "AxisExpPolyModel",
    "AxisBernsteinModel",
    "ABCD",
    "ExtendedABCD",
    "SmoothABCD",
    "SmoothExtendedABCD",
    "ABCDIsoMT",
    "ExtendedABCDIsoMT",
    "SmoothABCDIsoMT",
    "SmoothExtendedABCDIsoMT",
    "SaturatedProjectModel",
    "CompositeParamModel",
]
