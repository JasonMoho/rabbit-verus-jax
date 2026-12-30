"""Pure-JAX FP64 ratio/difference/asymmetry mappings (`Ratio`, `Normratio`, `Asymmetry`, `Difference`).

Exact 1:1 port of upstream `WMass/rabbit/rabbit/mappings/ratio.py`.
"""

from __future__ import annotations

from typing import Any, Mapping as TypingMapping, Sequence

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

from rabbit.mappings import helpers
from rabbit.mappings.mapping import Mapping


class Ratio(Mapping):
    """Compute element-wise ratios of channels, processes, or bin selections."""

    def __init__(
        self,
        indata: Any,
        key: str,
        num_channel: str,
        den_channel: str,
        num_processes: Sequence[str] = (),
        den_processes: Sequence[str] = (),
        num_selection: TypingMapping[str, Any] | None = None,
        den_selection: TypingMapping[str, Any] | None = None,
        num_axes_rebin: TypingMapping[str, Sequence[float]] | None = None,
        den_axes_rebin: TypingMapping[str, Sequence[float]] | None = None,
        num_axes_sum: Sequence[str] = (),
        den_axes_sum: Sequence[str] = (),
    ):
        super().__init__(indata, key)

        self.num = helpers.Term(
            indata,
            num_channel,
            num_processes,
            num_selection or {},
            num_axes_rebin or {},
            num_axes_sum,
        )
        self.den = helpers.Term(
            indata,
            den_channel,
            den_processes,
            den_selection or {},
            den_axes_rebin or {},
            den_axes_sum,
        )

        self.has_data = self.num.has_data and self.den.has_data
        self.need_processes = bool(len(num_processes) or len(den_processes))
        self.skip_per_process = True
        self.has_processes = False

        if [a.size for a in self.num.channel_axes] != [a.size for a in self.den.channel_axes]:
            raise RuntimeError(
                "Channel axes for numerator and denominator must have the same number of bins"
            )
        elif not helpers._axes_equal(self.num.channel_axes, self.den.channel_axes):
            hist_axes = [
                helpers.make_int_category_axis(a.size, name=f"a{i}")
                for i, a in enumerate(self.num.channel_axes)
            ]
        else:
            hist_axes = self.num.channel_axes

        if num_channel == den_channel:
            channel = num_channel
            flow = bool(indata.channel_info[channel].get("flow", False))
        else:
            channel = f"{num_channel}_{den_channel}"
            flow = False

        self.channel_info = {
            channel: {
                "axes": hist_axes,
                "flow": flow,
            }
        }

    @classmethod
    def parse_args(cls, indata: Any, *args: str) -> "Ratio":
        if len(args) < 2:
            raise ValueError(
                f"{cls.__name__} requires at least <num_channel> <den_channel>, got {args!r}"
            )
        if len(args) > 2 and ":" not in args[2]:
            if len(args) < 4:
                raise ValueError(
                    f"{cls.__name__} requires both numerator and denominator process selections"
                )
            procs_num = [p for p in args[2].split(",") if p != "None"]
            procs_den = [p for p in args[3].split(",") if p != "None"]
        else:
            procs_num = []
            procs_den = []

        if any(":" in a for a in args):
            sel_args = [a for a in args if ":" in a]
            if len(sel_args) < 2:
                raise ValueError(
                    f"{cls.__name__} requires both numerator and denominator axis selections"
                )
        else:
            sel_args = ["None:None", "None:None"]

        axis_selection_num, axes_rebin_num, axes_sum_num = helpers.parse_axis_selection(
            sel_args[0]
        )
        axis_selection_den, axes_rebin_den, axes_sum_den = helpers.parse_axis_selection(
            sel_args[1]
        )

        key = " ".join([cls.__name__, *args])
        return cls(
            indata,
            key,
            args[0],
            args[1],
            procs_num,
            procs_den,
            axis_selection_num,
            axis_selection_den,
            axes_rebin_num,
            axes_rebin_den,
            axes_sum_num,
            axes_sum_den,
        )

    def compute_flat(self, params: Any, observables: Any) -> jax.Array:
        num = self.num.select(observables, inclusive=True)
        den = self.den.select(observables, inclusive=True)
        return jnp.reshape(num / den, (-1,))

    def compute_flat_per_process(self, params: Any, observables: Any) -> jax.Array:
        return self.compute_flat(params, observables)


class Normratio(Ratio):
    """Ratio of individually normalized numerator and denominator."""

    def compute_flat(self, params: Any, observables: Any) -> jax.Array:
        num = self.num.select(observables, normalize=True, inclusive=True)
        den = self.den.select(observables, normalize=True, inclusive=True)
        return jnp.reshape(num / den, (-1,))


class Asymmetry(Ratio):
    """Asymmetry A = (num - den) / (num + den)."""

    def compute_flat(self, params: Any, observables: Any) -> jax.Array:
        num = self.num.select(observables, inclusive=True)
        den = self.den.select(observables, inclusive=True)
        return jnp.reshape((num - den) / (num + den), (-1,))


class Difference(Ratio):
    """Difference of normalized numerator and normalized denominator (1:1 upstream)."""

    def compute_flat(self, params: Any, observables: Any) -> jax.Array:
        num = self.num.select(observables, normalize=True, inclusive=True)
        den = self.den.select(observables, normalize=True, inclusive=True)
        return jnp.reshape(num - den, (-1,))


__all__ = ["Ratio", "Normratio", "Asymmetry", "Difference"]
