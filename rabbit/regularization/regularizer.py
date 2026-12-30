"""Pure-JAX FP64 base `Regularizer` class (1:1 with upstream `rabbit/regularization/regularizer.py`)."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np


class Regularizer:
    """Base class for smooth regularization penalties added to the fit objective."""

    needs_observables: bool = True

    def __init__(self, mapping: Any = None, dtype: Any = jnp.float64, **kwargs: Any):
        self.mapping = mapping
        self.dtype = jnp.float64 if dtype is None else dtype
        self.indata = getattr(mapping, "indata", mapping)
        self._parms: Optional[Any] = None

    def set_layout(self, parms: Any) -> None:
        self._parms = parms

    def set_expectations(
        self,
        initial_params: Any,
        initial_observables: Any,
        parms: Optional[Any] = None,
    ) -> None:
        if parms is not None:
            self._parms = parms

    def compute_nll_penalty(self, params: Any, observables: Any = None) -> jax.Array:
        return jnp.asarray(0.0, dtype=self.dtype)

    def compute_penalty(self, x: Any, observables: Any = None) -> jax.Array:
        return self.compute_nll_penalty(x, observables)

    def __call__(self, x: Any, observables: Any = None) -> jax.Array:
        return self.compute_nll_penalty(x, observables)

    @staticmethod
    def resolve_indices(
        parms: Optional[Sequence[Any]],
        names: Sequence[str],
        who: str = "Regularizer",
    ) -> dict[str, int]:
        """Map parameter names to positions in `parms`, raising if any is absent."""
        if parms is None:
            raise ValueError(
                f"{who}: parameter names are required to resolve positions"
            )
        parms_arr = np.asarray(
            [p.decode("utf-8") if isinstance(p, bytes) else str(p) for p in parms],
            dtype=str,
        )
        index = {name: i for i, name in enumerate(parms_arr)}
        missing = [n for n in names if n not in index]
        if missing:
            raise ValueError(f"{who}: {missing} not in the fit's parameter vector")
        return {n: index[n] for n in names}


__all__ = ["Regularizer"]
