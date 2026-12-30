"""Pure-JAX FP64 projection mappings (`Project`, `Normalize`).

Exact 1:1 port of upstream `WMass/rabbit/rabbit/mappings/project.py`.
"""

from __future__ import annotations

from typing import Any, Optional

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from rabbit.mappings.mapping import Select


class Project(Select):
    """Project a channel onto requested axes (summing all others) in requested axis order."""

    def __init__(self, indata: Any, key: str, channel: str, *axes_names: str, **kwargs: Any):
        if channel not in indata.channel_info:
            raise KeyError(
                f"Channel '{channel}' not found in indata. Available channels: {list(indata.channel_info.keys())}"
            )
        channel_axes_names = [a.name for a in indata.channel_info[channel]["axes"]]

        missing = [n for n in axes_names if n not in channel_axes_names]
        if len(missing) > 0:
            raise RuntimeError(
                f"Axes {missing} not found. Available axes are {channel_axes_names}"
            )

        super().__init__(
            indata,
            key,
            channel,
            sum_axes=[n for n in channel_axes_names if n not in axes_names],
            **kwargs,
        )

        kept_axes_names = [n for n in channel_axes_names if n in axes_names]
        self.transpose_idxs = [kept_axes_names.index(n) for n in axes_names]

        info = self.channel_info[channel]
        info["axes"] = [info["axes"][i] for i in self.transpose_idxs]

    @classmethod
    def parse_args(cls, indata: Any, channel: str, *axes_names: str) -> "Project":
        key = " ".join([cls.__name__, channel, *axes_names])
        return cls(indata, key, channel, *axes_names)

    def output_indices(self) -> Optional[dict[str, Any]]:
        indices = super().output_indices()
        if indices is None or self.transpose_idxs == sorted(self.transpose_idxs):
            return indices

        out_shape = self.term.out_shape
        transposed = np.transpose(
            np.arange(int(np.prod(out_shape))).reshape(out_shape), self.transpose_idxs
        )
        remap = np.empty(transposed.size, dtype=np.int64)
        remap[transposed.reshape(-1)] = np.arange(transposed.size)

        idxs = indices[self.channel]
        indices[self.channel] = np.where(idxs >= 0, remap[idxs], -1)
        return indices

    def compute(self, params: Any, observables: jax.Array) -> jax.Array:
        if self.transpose_idxs == sorted(self.transpose_idxs):
            return observables

        perm = list(self.transpose_idxs)
        if observables.ndim > len(perm):
            perm += list(range(len(perm), observables.ndim))
        return jnp.transpose(observables, axes=perm)


class Normalize(Project):
    """Same as `Project`, normalized to its total integral."""

    ndf_reduction: int = 1
    normalize: bool = True


__all__ = ["Project", "Normalize"]
