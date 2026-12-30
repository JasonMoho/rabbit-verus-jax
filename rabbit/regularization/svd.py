"""Pure-JAX FP64 SVD curvature regularizer (1:1 with upstream `rabbit/regularization/svd.py`)."""

from __future__ import annotations

from typing import Any, Optional

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

from rabbit.regularization.regularizer import Regularizer


class SVD(Regularizer):
    """Singular Value Decomposition (SVD) curvature regularization (hep-ph/9509307)."""

    needs_observables: bool = True

    def __init__(self, mapping: Any, dtype: Any = jnp.float64):
        super().__init__(mapping=mapping, dtype=jnp.float64 if dtype is None else dtype)
        if len(mapping.channel_info) > 1:
            raise NotImplementedError(
                "Regularization currently only works for 1 channel at a time; "
                "use multiple regularizers if you want to penalize multiple channels."
            )

        self.mapping = mapping
        self.input_shape = tuple(
            int(a.extent if v.get("flow", False) else a.size)
            for v in mapping.channel_info.values()
            for a in v["axes"]
        )
        self.ndims = len(self.input_shape)
        if self.ndims not in (1, 2, 3):
            raise NotImplementedError(
                f"SVD regularization only implemented in 1D–3D, got {self.ndims}D ({self.input_shape})"
            )
        self.nexp0: Optional[jax.Array] = None

    def set_expectations(
        self,
        initial_params: Any,
        initial_observables: Any,
        parms: Optional[Any] = None,
    ) -> None:
        super().set_expectations(initial_params, initial_observables, parms=parms)
        nexp0 = self.mapping.compute_flat(initial_params, initial_observables)
        self.nexp0 = jnp.reshape(jnp.asarray(nexp0, dtype=self.dtype), self.input_shape)

    def compute_nll_penalty(self, params: Any, observables: Any = None) -> jax.Array:
        if self.nexp0 is None:
            raise RuntimeError(
                "SVD.set_expectations() must be called before compute_nll_penalty()."
            )
        mask = self.nexp0 != 0.0
        nexp0_safe = jnp.where(mask, self.nexp0, jnp.asarray(1.0, dtype=self.dtype))

        nexp = self.mapping.compute_flat(params, observables)
        nexp = jnp.reshape(jnp.asarray(nexp, dtype=self.dtype), self.input_shape)

        dexp = nexp / nexp0_safe
        dexp = jnp.where(mask, dexp, jnp.ones_like(dexp))

        # Symmetric edge padding duplicates edge elements: (x, y, ...) -> (x, x, y, ...),
        # so applying [1, -2, 1] gives (-x + y) at the boundary, matching upstream tf.pad(..., "SYMMETRIC").
        p = jnp.pad(dexp, [(1, 1)] * self.ndims, mode="symmetric")

        if self.ndims == 1:
            curvature_map = p[:-2] - 2.0 * p[1:-1] + p[2:]
        elif self.ndims == 2:
            curvature_map = (
                p[:-2, 1:-1]
                + p[2:, 1:-1]
                + p[1:-1, :-2]
                + p[1:-1, 2:]
                - 4.0 * p[1:-1, 1:-1]
            )
        else:  # 3D
            curvature_map = (
                p[:-2, 1:-1, 1:-1]
                + p[2:, 1:-1, 1:-1]
                + p[1:-1, :-2, 1:-1]
                + p[1:-1, 2:, 1:-1]
                + p[1:-1, 1:-1, :-2]
                + p[1:-1, 1:-1, 2:]
                - 6.0 * p[1:-1, 1:-1, 1:-1]
            )

        return jnp.sum(jnp.square(curvature_map))


__all__ = ["SVD"]
