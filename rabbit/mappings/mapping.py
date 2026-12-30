"""Pure-JAX FP64 mapping classes (`Mapping`, `CompositeMapping`, `BaseMapping`, `ChannelMapping`, `Select`).

Exact 1:1 port of upstream `WMass/rabbit/rabbit/mappings/mapping.py` (zero TensorFlow).
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

from rabbit.mappings import helpers


class Mapping:
    """Base class for differentiable observable mappings over flat yield vectors."""

    need_observables: bool = True
    has_data: bool = True

    skip_prefit: bool = False
    skip_incusive: bool = False  # upstream spelling preserved for drop-in compatibility
    skip_per_process: bool = False
    need_processes: bool = False

    ndf_reduction: int = 0

    def __init__(self, indata: Any, key: str):
        self.indata = indata
        self.key = str(key)
        self.channel_info: dict[str, dict[str, Any]] = {}

    @classmethod
    def parse_args(cls, indata: Any, *args: Any) -> "Mapping":
        key = " ".join([cls.__name__, *[str(a) for a in args]])
        return cls(indata, key, *args)

    def compute_flat(self, params: Any, observables: Any = None) -> jax.Array:
        return jnp.asarray(observables, dtype=jnp.float64)

    def compute_flat_per_process(self, params: Any, observables: Any = None) -> jax.Array:
        return self.compute_flat(params, observables)

    def output_indices(self) -> Optional[dict[str, Any]]:
        return None

    def get_data(
        self,
        data: Any,
        data_var: Any = None,
        data_cov_inv: Any = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return self._get_data(data, data_var=data_var, data_cov_inv=data_cov_inv)

    def _get_data(
        self,
        data: Any,
        data_var: Any = None,
        data_cov_inv: Any = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        data_j = jnp.asarray(data, dtype=jnp.float64)

        def _f(d: jax.Array) -> jax.Array:
            return jnp.reshape(jnp.asarray(self.compute_flat(None, d), dtype=jnp.float64), (-1,))

        output = _f(data_j)
        jacobian = jax.jacrev(_f)(data_j)
        if jacobian.ndim == 1:
            jacobian = jacobian[None, :]

        if data_cov_inv is not None:
            cinv_j = jnp.asarray(data_cov_inv, dtype=jnp.float64)
            cov_output = jacobian @ jnp.linalg.solve(cinv_j, jacobian.T)
        elif data_var is not None:
            var_j = jnp.asarray(data_var, dtype=jnp.float64)
            cov_output = (jacobian * var_j[None, :]) @ jacobian.T
        else:
            cov_output = (jacobian * data_j[None, :]) @ jacobian.T

        variances_output = jnp.diag(cov_output)
        return output, variances_output, cov_output


class CompositeMapping(Mapping):
    """Composition of multiple mappings (e.g. to compute cross-mapping covariance)."""

    def __init__(self, mappings: Sequence[Mapping]):
        self.key = self.__class__.__name__
        self.channel_info: dict[str, dict[str, Any]] = {}
        self.mappings: list[Mapping] = list(mappings)
        self.ndf_reduction = 0
        self.has_data = True
        self.need_processes = False
        self.skip_per_process = False
        self.need_observables = any(getattr(m, "need_observables", True) for m in self.mappings)

        for m in self.mappings:
            for k, c in m.channel_info.items():
                self.channel_info[f"{m.key} {k}"] = dict(c)

            self.ndf_reduction += int(getattr(m, "ndf_reduction", 0))
            if not getattr(m, "has_data", True):
                self.has_data = False
            if getattr(m, "need_processes", False):
                self.need_processes = True
            if getattr(m, "skip_per_process", False):
                self.skip_per_process = True

    def compute_flat(self, params: Any, observables: Any = None) -> jax.Array:
        obs_j = None if observables is None else jnp.asarray(observables, dtype=jnp.float64)
        exp_list: list[jax.Array] = []
        for m in self.mappings:
            inputs = obs_j
            if self.need_processes and not m.need_processes and inputs is not None and inputs.ndim > 1:
                inputs = jnp.sum(inputs, axis=1)
            result = jnp.reshape(jnp.asarray(m.compute_flat(params, inputs), dtype=jnp.float64), (-1,))
            exp_list.append(result)
        return jnp.concatenate(exp_list, axis=0)

    def compute_flat_per_process(self, params: Any, observables: Any = None) -> jax.Array:
        obs_j = None if observables is None else jnp.asarray(observables, dtype=jnp.float64)
        exp_list = [
            jnp.asarray(m.compute_flat_per_process(params, obs_j), dtype=jnp.float64)
            for m in self.mappings
        ]
        return jnp.concatenate(exp_list, axis=0)


class BaseMapping(Mapping):
    """Identity mapping over all channels in `indata`."""

    def __init__(self, indata: Any, key: str = "BaseMapping"):
        super().__init__(indata, key)
        self.channel_info = {
            ch: {**info, "processes": indata.procs}
            for ch, info in indata.channel_info.items()
        }


class ChannelMapping(Mapping):
    """Abstract mapping operating on a single channel via `helpers.Term`."""

    normalize: bool = False

    def __init__(
        self,
        indata: Any,
        key: str,
        channel: str,
        processes: Sequence[str] = (),
        **kwargs: Any,
    ):
        super().__init__(indata, key)
        self.channel = str(channel)
        self.processes = list(processes)
        if len(self.processes) > 0:
            self.need_processes = True
        self.term = helpers.Term(indata, self.channel, self.processes, **kwargs)

        channel_info = indata.channel_info[self.channel]
        self.channel_info = {
            self.channel: {
                "axes": self.term.channel_axes,
                "flow": bool(channel_info.get("flow", False)),
                "masked": bool(channel_info.get("masked", False)),
                "processes": self.processes if len(self.processes) > 0 else indata.procs,
            }
        }
        self.has_data = self.term.has_data

    def compute(self, params: Any, observables: jax.Array) -> jax.Array:
        return observables

    def compute_per_process(self, params: Any, observables: jax.Array) -> jax.Array:
        return self.compute(params, observables)

    def compute_flat(self, params: Any, observables: Any) -> jax.Array:
        exp = self.term.select(observables, normalize=self.normalize, inclusive=True)
        exp = self.compute(params, exp)
        return jnp.reshape(exp, (-1,))

    def compute_flat_per_process(self, params: Any, observables: Any) -> jax.Array:
        exp = self.term.select(observables, normalize=self.normalize, inclusive=False)
        exp = self.compute_per_process(params, exp)
        flat_shape = (-1, int(exp.shape[-1]))
        return jnp.reshape(exp, flat_shape)


class Select(ChannelMapping):
    """Select a channel, optional subset of processes, and optional axis slices/rebin/sum."""

    def __init__(self, indata: Any, key: str, *args: Any, **kwargs: Any):
        super().__init__(indata, key, *args, **kwargs)

    @classmethod
    def parse_args(cls, indata: Any, channel: str, *args: str) -> "Select":
        if len(args) > 0 and ":" not in args[0]:
            procs = [p for p in args[0].split(",") if p != "None"]
        else:
            procs = []

        if any(":" in a for a in args):
            sel_args = [a for a in args if ":" in a][0]
        else:
            sel_args = "None:None"

        axis_selection, axes_rebin, axes_sum = helpers.parse_axis_selection(sel_args)
        key = " ".join([cls.__name__, *args])
        return cls(
            indata,
            key,
            channel,
            procs,
            selections=axis_selection,
            rebin_axes=axes_rebin,
            sum_axes=axes_sum,
        )

    def compute(self, params: Any, observables: jax.Array) -> jax.Array:
        return observables

    def compute_per_process(self, params: Any, observables: jax.Array) -> jax.Array:
        return self.compute(params, observables)

    def output_indices(self) -> Optional[dict[str, Any]]:
        if self.normalize or len(self.processes) > 0:
            return None
        return {self.channel: self.term.output_indices()}


__all__ = [
    "Mapping",
    "CompositeMapping",
    "BaseMapping",
    "ChannelMapping",
    "Select",
]
