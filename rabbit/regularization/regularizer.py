"""Drop-in `rabbit.regularization.regularizer` (`Regularizer`) base class."""

from __future__ import annotations

from typing import Any


class Regularizer:
    """Base class for smooth regularizer penalties added to the fit objective."""

    def __init__(self, indata: Any = None, **kwargs: Any):
        self.indata = indata

    def set_layout(self, parms: Any) -> None:
        self._parms = parms

    def compute_penalty(self, x: Any) -> Any:
        return 0.0

    def __call__(self, x: Any) -> Any:
        return self.compute_penalty(x)


__all__ = ["Regularizer"]
