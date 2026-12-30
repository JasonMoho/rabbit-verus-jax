"""Pure-JAX FP64 angular coefficient mappings (`AngularCoefficients`, `LamTung`).

Exact 1:1 port of upstream `WMass/rabbit/rabbit/mappings/angular_coefficients.py`.
"""

from __future__ import annotations

from typing import Any, Mapping as TypingMapping, Optional, Sequence

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

from rabbit.mappings import helpers
from rabbit.mappings.mapping import Mapping


class AngularCoefficients(Mapping):
    """Compute angular coefficients A_i = sigma_i / sigma_UL."""

    def __init__(
        self,
        indata: Any,
        key: str,
        channel: str,
        processes: Sequence[str] = (),
        selection: TypingMapping[str, Any] | None = None,
        rebin_axes: TypingMapping[str, Sequence[float]] | None = None,
        sum_axes: Sequence[str] = (),
        helicity_axis: Optional[str] = None,
    ):
        super().__init__(indata, key)
        sel_dict = dict(selection or {})
        reb_dict = dict(rebin_axes or {})

        if helicity_axis is None:
            axes_names = [a.name for a in indata.channel_info[channel]["axes"]]
            if "helicitySig" in axes_names:
                helicity_axis = "helicitySig"
            elif "helicity" in axes_names:
                helicity_axis = "helicity"
            else:
                raise RuntimeError(
                    f"Could not find helicity axes, available axes are {axes_names}"
                )

        # sigma_i (helicity index >= 1)
        self.num = helpers.Term(
            indata,
            channel,
            processes,
            {helicity_axis: slice(1, None), **sel_dict},
            reb_dict,
            sum_axes,
        )
        # sigma_UL (helicity index == 0)
        self.den = helpers.Term(
            indata,
            channel,
            processes,
            {helicity_axis: 0, **sel_dict},
            reb_dict,
            sum_axes,
        )

        self.has_data = False
        self.need_processes = bool(len(processes))
        self.skip_per_process = True
        self.has_processes = False

        self.helicity_index = [
            i for i, a in enumerate(self.num.channel_axes) if a.name == helicity_axis
        ][0]

        channel_axes = [
            helpers.clone_axis_with_name(a, "ai") if a.name == helicity_axis else a
            for a in self.num.channel_axes
        ]

        self.channel_info = {
            channel: {
                "axes": channel_axes,
                "flow": bool(indata.channel_info[channel].get("flow", False)),
            }
        }

    @classmethod
    def parse_args(cls, indata: Any, *args: str) -> "AngularCoefficients":
        if len(args) < 1:
            raise ValueError(f"{cls.__name__} requires at least <channel>")

        if len(args) > 1 and ":" not in args[1]:
            procs = [p for p in args[1].split(",") if p != "None"]
        else:
            procs = []

        if any(":" in a for a in args):
            sel_args = [a for a in args if ":" in a]
            axis_selection, axes_rebin, axes_sum = helpers.parse_axis_selection(
                sel_args[0]
            )
        else:
            axis_selection = {}
            axes_sum = []
            axes_rebin = {}

        key = " ".join([cls.__name__, *args])
        return cls(
            indata,
            key,
            args[0],
            procs,
            axis_selection,
            axes_rebin,
            axes_sum,
        )

    def compute_ais(self, observables: Any, inclusive: bool = False) -> jax.Array:
        num = self.num.select(observables, inclusive=inclusive)
        den = self.den.select(observables, inclusive=inclusive)
        den = jnp.expand_dims(den, axis=self.helicity_index)
        return num / den

    def compute_flat(self, params: Any, observables: Any) -> jax.Array:
        exp = self.compute_ais(observables, inclusive=True)
        return jnp.reshape(exp, (-1,))

    def compute_flat_per_process(self, params: Any, observables: Any) -> jax.Array:
        exp = self.compute_ais(observables, inclusive=False)
        return jnp.reshape(exp, (-1, int(exp.shape[-1])))


class LamTung(AngularCoefficients):
    """Lam-Tung relation A_0 - A_2."""

    def __init__(self, indata: Any, key: str, channel: str, *args: Any, **kwargs: Any):
        super().__init__(indata, key, channel, *args, **kwargs)
        self.channel_info[channel] = {
            "axes": [c for c in self.channel_info[channel]["axes"] if c.name != "ai"],
            "flow": bool(self.channel_info[channel].get("flow", False)),
        }

    def compute_ais(self, observables: Any, inclusive: bool = False) -> jax.Array:
        ais = super().compute_ais(observables, inclusive=inclusive)
        a0 = jnp.take(ais, indices=0, axis=self.helicity_index)
        a2 = jnp.take(ais, indices=2, axis=self.helicity_index)
        return a0 - a2


__all__ = ["AngularCoefficients", "LamTung"]
