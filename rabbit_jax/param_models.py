"""Pure-JAX parameter models for the rabbit fitter.

Mirrors ``WMass/rabbit`` ``param_models/*.py`` (``Ones``, ``Mu``, ``SharedMu``,
``Mixture``, ``SaturatedProjectModel``, ``CompositeParamModel``,
``AxisNormModel``, ``AxisExpModel``, ``AxisExpPolyModel``,
``AxisBernsteinModel``, ``ABCD``, ``ExtendedABCD``, ``SmoothABCD``,
``SmoothExtendedABCD``, ``ABCDIsoMT``, ``ExtendedABCDIsoMT``,
``SmoothABCDIsoMT``, ``SmoothExtendedABCDIsoMT``, plus ``load_model`` /
``load_models``) in pure JAX FP64 with ``jax.vmap`` batching and ZERO
TensorFlow dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import importlib
import itertools
import logging
from typing import Any, Optional, Sequence

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from .io_and_aux import initial_params_name, read_initial_params

logger = logging.getLogger(__name__)


# =============================================================================
# Helpers
# =============================================================================


def compute_batched(model: Any, params: jax.Array, full: bool = False) -> jax.Array:
    """Evaluate ``model.compute`` across the ``B`` columns of ``params [nparams, B]``.

    Returns rates with the batch axis last: ``[nbins_or_1, nproc, B]``.
    """
    batched = getattr(model, "compute_batched", None)
    if batched is not None:
        return batched(params, full=full)
    return jax.vmap(lambda p: model.compute(p, full=full), in_axes=1, out_axes=-1)(
        params
    )


def axes_in_channel_order(names: Sequence[str], channel_axes: Sequence[Any]) -> list[Any]:
    """Return the channel axes named in ``names`` in the channel's storage order."""
    wanted = set(names)
    return [a for a in channel_axes if a.name in wanted]


def _encode_name(name: Any) -> bytes:
    return name.encode("utf-8") if isinstance(name, str) else bytes(name)


def _decode_name(name: Any) -> str:
    return name.decode("utf-8") if isinstance(name, bytes) else str(name)


def _norm_dense(indata: Any) -> jax.Array:
    if getattr(indata, "sparse", False):
        return jnp.asarray(indata.norm.to_dense(), dtype=indata.dtype)
    return jnp.asarray(indata.norm, dtype=indata.dtype)


# =============================================================================
# Log-linear Jacobian table for analytical ParamModel Hessian/Fisher DGEMM
# =============================================================================


@dataclass(frozen=True)
class LogLinearJacobianTable:
    """Sparse exact per-(bin, proc) log-rate Jacobian ``d(log r[b, p]) / d(x_pm)``.

    For every parameter index ``j`` where ``covered_mask[j]`` is True, the
    model satisfies::

        log r[b, p](x) = const[b, p] + sum_r coeff[b, q, r] * x[lin_param_idxs[pidx[b, q, r]]]

    identically (with ``p = pm_procs[q]`` and zero derivative for ``p not in pm_procs``).
    """

    covered_mask: np.ndarray    # bool[nparams]
    lin_param_idxs: np.ndarray  # int32[n_lin]
    pm_procs: np.ndarray        # int32[n_pm_procs]
    pidx: np.ndarray            # int32[nbins, n_pm_procs, max_terms]
    coeff: np.ndarray           # float64[nbins, n_pm_procs, max_terms]


# =============================================================================
# Base ParamModel
# =============================================================================


class JaxParamModel:
    """Base class for pure-JAX parameter models."""

    def __init__(self, indata: Any, *args: Any, **kwargs: Any):
        self.indata = indata
        self.npoi: int = 0
        self.npou: int = 0
        self.params: np.ndarray = np.array([], dtype="S1")
        self.xparamdefault: jax.Array = jnp.zeros((0,), dtype=indata.dtype)
        self.is_linear: bool = True
        self.allowNegativeParam: bool = False

    @property
    def nparams(self) -> int:
        """Total number of parameters: ``npoi + npou``."""
        return self.npoi + self.npou

    @classmethod
    def parse_args(cls, indata: Any, *args: Any, **kwargs: Any) -> "JaxParamModel":
        return cls(indata, *args, **kwargs)

    def compute(self, param: jax.Array, full: bool = False) -> jax.Array:
        raise NotImplementedError

    def linear_log_jacobian_table(
        self, full: bool = False
    ) -> Optional[LogLinearJacobianTable]:
        """Return exact sparse log-rate Jacobian for log-linear parameters, or None."""
        del full
        return None

    def compute_batched(self, params_mat: jax.Array, full: bool = False) -> jax.Array:
        """Evaluate ``compute`` at the ``B`` columns of ``params_mat [nparams, B]``.

        Returns ``[nbins_or_1, nproc, B]`` via ``jax.vmap``.
        """
        params_mat = jnp.asarray(params_mat, dtype=self.indata.dtype)
        return jax.vmap(
            lambda param: self.compute(param, full=full), in_axes=1, out_axes=-1
        )(params_mat)

    def set_param_default(
        self, expectSignal: Optional[Sequence[tuple[str, float]]], allowNegativeParam: bool = False
    ) -> None:
        """Set default parameter values.

        Only the first ``npoi`` entries (true POIs) receive the ``sqrt``
        transform when ``allowNegativeParam=False``; model nuisances (``npou``)
        are stored directly.
        """
        paramdefault = np.ones((self.nparams,), dtype=np.float64)
        if expectSignal is not None:
            for signal, value in expectSignal:
                sig_b = _encode_name(signal)
                matches = np.where(np.isin(self.params, sig_b))[0]
                if len(matches) == 0:
                    raise ValueError(
                        f"{sig_b} not in list of params: {self.params}"
                    )
                paramdefault[int(matches[0])] = float(value)

        paramdefault_j = jnp.asarray(paramdefault, dtype=self.indata.dtype)
        poi_part = paramdefault_j[: self.npoi]
        nui_part = paramdefault_j[self.npoi :]
        xpoi_part = poi_part if allowNegativeParam else jnp.sqrt(poi_part)
        self.xparamdefault = jnp.concatenate([xpoi_part, nui_part], axis=0)


ParamModel = JaxParamModel


# =============================================================================
# CompositeParamModel
# =============================================================================


class CompositeParamModel(JaxParamModel):
    """Multiply multiple param models together in ``[all POIs | all POUs]`` layout."""

    def __init__(
        self,
        param_models: Sequence[Any],
        allowNegativeParam: Optional[bool] = None,
    ):
        self.param_models = list(param_models)
        self.indata = self.param_models[0].indata

        self.npoi = sum(int(m.npoi) for m in self.param_models)
        self.npou = sum(int(m.npou) for m in self.param_models)

        poi_names = [np.asarray(m.params[: m.npoi]) for m in self.param_models if m.npoi > 0]
        pou_names = [np.asarray(m.params[m.npoi :]) for m in self.param_models if m.npou > 0]
        all_name_parts = poi_names + pou_names
        self.params = (
            np.concatenate(all_name_parts)
            if all_name_parts
            else np.array([], dtype="S1")
        )

        x_parts = [
            jnp.asarray(m.xparamdefault[: m.npoi], dtype=self.indata.dtype)
            for m in self.param_models
        ] + [
            jnp.asarray(m.xparamdefault[m.npoi :], dtype=self.indata.dtype)
            for m in self.param_models
        ]
        self.xparamdefault = (
            jnp.concatenate(x_parts, axis=0)
            if x_parts
            else jnp.zeros((0,), dtype=self.indata.dtype)
        )

        poi_flags = {bool(m.allowNegativeParam) for m in self.param_models if m.npoi > 0}
        if len(poi_flags) > 1:
            names = {
                bool(m.allowNegativeParam): type(m).__name__
                for m in self.param_models
                if m.npoi > 0
            }
            raise ValueError(
                "CompositeParamModel: submodels with POIs disagree on "
                "allowNegativeParam; the fitter applies a single squaring "
                "transform to the composite POI block, so a mix cannot be "
                f"represented (True: {names.get(True)}, False: "
                f"{names.get(False)}). A submodel that needs positivity "
                "inside a permissive composite must declare "
                "allowNegativeParam=True and enforce it in its own compute(), "
                "as AxisNormModel does, or declare its parameters as POUs, "
                "as SaturatedProjectModel does."
            )
        derived = next(iter(poi_flags)) if poi_flags else None
        if allowNegativeParam is None:
            self.allowNegativeParam = derived if derived is not None else False
        else:
            if derived is not None and bool(allowNegativeParam) != derived:
                raise ValueError(
                    f"CompositeParamModel: explicit allowNegativeParam="
                    f"{allowNegativeParam} conflicts with the POI-carrying "
                    f"submodels (allowNegativeParam={derived})."
                )
            self.allowNegativeParam = bool(allowNegativeParam)

        n_active = sum(1 for m in self.param_models if m.nparams > 0)
        self.is_linear = self.nparams == 0 or (
            self.allowNegativeParam
            and n_active <= 1
            and all(m.is_linear for m in self.param_models if m.nparams > 0)
        )

        # Propagate Gaussian priors through the [POIs | POUs] permutation
        if any(getattr(m, "prior_sigmas", None) is not None for m in self.param_models):
            sigmas = []
            means = []
            for m in self.param_models:
                s = getattr(m, "prior_sigmas", None)
                s_arr = (
                    np.asarray(s, dtype=np.float64)
                    if s is not None
                    else np.full((m.nparams,), np.nan, dtype=np.float64)
                )
                mu = getattr(m, "prior_means", None)
                mu_arr = (
                    np.asarray(mu, dtype=np.float64)
                    if mu is not None
                    else np.asarray(m.xparamdefault, dtype=np.float64)
                )
                sigmas.append(s_arr)
                means.append(mu_arr)
            self.prior_sigmas = np.concatenate(
                [s[: m.npoi] for s, m in zip(sigmas, self.param_models)]
                + [s[m.npoi :] for s, m in zip(sigmas, self.param_models)]
            )
            self.prior_means = np.concatenate(
                [v[: m.npoi] for v, m in zip(means, self.param_models)]
                + [v[m.npoi :] for v, m in zip(means, self.param_models)]
            )

        # Propagate blind-exempt POI names
        exempt = [
            m.params[: m.npoi]
            for m in self.param_models
            if m.npoi > 0 and getattr(m, "blind_exempt", False)
        ]
        if exempt:
            self.blind_exempt_params = np.concatenate(exempt)

        # Propagate per-POI blind_additive_scale vector
        if self.npoi:
            self.blind_additive_scale = np.concatenate(
                [
                    np.broadcast_to(
                        np.asarray(
                            getattr(m, "blind_additive_scale", 1.0), dtype=np.float64
                        ),
                        (m.npoi,),
                    )
                    for m in self.param_models
                    if m.npoi > 0
                ]
            )

        # Merge impact groups
        groups: dict[str, list[Any]] = {}
        for m in self.param_models:
            for k, v in getattr(m, "param_impact_groups", {}).items():
                groups.setdefault(k, []).extend(v)
        if groups:
            self.param_impact_groups = groups

    def compute(self, param: jax.Array, full: bool = False) -> jax.Array:
        param = jnp.asarray(param, dtype=self.indata.dtype)
        poi_offset = 0
        pou_offset = self.npoi
        results = []
        for m in self.param_models:
            parts = []
            if m.npoi > 0:
                parts.append(param[poi_offset : poi_offset + m.npoi])
            if m.npou > 0:
                parts.append(param[pou_offset : pou_offset + m.npou])
            if len(parts) > 1:
                mparam = jnp.concatenate(parts, axis=0)
            elif parts:
                mparam = parts[0]
            else:
                mparam = param[0:0]
            results.append(m.compute(mparam, full=full))
            poi_offset += m.npoi
            pou_offset += m.npou
        return functools.reduce(lambda a, b: a * b, results)

    def linear_log_jacobian_table(
        self, full: bool = False
    ) -> Optional[LogLinearJacobianTable]:
        nbins = int(self.indata.nbinsfull if full else self.indata.nbins)
        if self.nparams == 0:
            return LogLinearJacobianTable(
                covered_mask=np.zeros((0,), dtype=bool),
                lin_param_idxs=np.zeros((0,), dtype=np.int32),
                pm_procs=np.zeros((0,), dtype=np.int32),
                pidx=np.zeros((nbins, 0, 0), dtype=np.int32),
                coeff=np.zeros((nbins, 0, 0), dtype=np.float64),
            )

        covered_mask = np.zeros((self.nparams,), dtype=bool)
        tables: list[tuple[LogLinearJacobianTable, np.ndarray]] = []
        poi_offset = 0
        pou_offset = self.npoi
        for m in self.param_models:
            fn = getattr(m, "linear_log_jacobian_table", None)
            tbl = fn(full=full) if fn is not None else None
            if tbl is not None and tbl.lin_param_idxs.size > 0:
                local_idxs = np.asarray(tbl.lin_param_idxs, dtype=np.int32)
                comp_idxs = np.where(
                    local_idxs < m.npoi,
                    poi_offset + local_idxs,
                    pou_offset + (local_idxs - m.npoi),
                ).astype(np.int32)
                covered_mask[comp_idxs] = True
                tables.append((tbl, comp_idxs))
            poi_offset += m.npoi
            pou_offset += m.npou

        if not tables:
            return None

        lin_param_idxs = np.where(covered_mask)[0].astype(np.int32)
        global_to_local = np.full((self.nparams,), -1, dtype=np.int32)
        global_to_local[lin_param_idxs] = np.arange(lin_param_idxs.size, dtype=np.int32)

        proc_parts = [t.pm_procs for t, _ in tables if t.pm_procs.size > 0]
        if not proc_parts:
            return LogLinearJacobianTable(
                covered_mask=covered_mask,
                lin_param_idxs=lin_param_idxs,
                pm_procs=np.zeros((0,), dtype=np.int32),
                pidx=np.zeros((nbins, 0, 0), dtype=np.int32),
                coeff=np.zeros((nbins, 0, 0), dtype=np.float64),
            )
        pm_procs = np.unique(np.concatenate(proc_parts)).astype(np.int32)
        n_pm_procs = int(pm_procs.size)

        # Compact nonzero terms per (bin, proc) across all submodels
        tot_cnt = np.zeros((nbins, n_pm_procs), dtype=np.int32)
        for tbl, _ in tables:
            if tbl.pm_procs.size == 0 or tbl.coeff.shape[-1] == 0:
                continue
            q_map = np.searchsorted(pm_procs, tbl.pm_procs)
            nz_cnt = np.sum(tbl.coeff != 0.0, axis=-1).astype(np.int32)
            for q_in, q_out in enumerate(q_map):
                tot_cnt[:, int(q_out)] += nz_cnt[:, q_in]

        max_terms = int(tot_cnt.max()) if tot_cnt.size > 0 else 0
        out_pidx = np.zeros((nbins, n_pm_procs, max_terms), dtype=np.int32)
        out_coeff = np.zeros((nbins, n_pm_procs, max_terms), dtype=np.float64)
        if max_terms == 0:
            return LogLinearJacobianTable(
                covered_mask=covered_mask,
                lin_param_idxs=lin_param_idxs,
                pm_procs=pm_procs,
                pidx=out_pidx,
                coeff=out_coeff,
            )

        cursor = np.zeros((nbins, n_pm_procs), dtype=np.int32)
        for tbl, comp_idxs in tables:
            if tbl.pm_procs.size == 0 or tbl.coeff.shape[-1] == 0:
                continue
            local_map = global_to_local[comp_idxs]
            q_map = np.searchsorted(pm_procs, tbl.pm_procs)
            for q_in, q_out_raw in enumerate(q_map):
                q_out = int(q_out_raw)
                c_sub = tbl.coeff[:, q_in, :]
                nz = c_sub != 0.0
                if not np.any(nz):
                    continue
                p_sub = local_map[tbl.pidx[:, q_in, :]]
                b_idx, k_idx = np.nonzero(nz)
                cnt_b = np.sum(nz, axis=1, dtype=np.int32)
                cum_start = np.cumsum(cnt_b, dtype=np.int32) - cnt_b
                local_rank = np.arange(b_idx.size, dtype=np.int32) - cum_start[b_idx]
                slot = cursor[b_idx, q_out] + local_rank
                out_pidx[b_idx, q_out, slot] = p_sub[b_idx, k_idx]
                out_coeff[b_idx, q_out, slot] = c_sub[b_idx, k_idx]
                cursor[:, q_out] += cnt_b

        return LogLinearJacobianTable(
            covered_mask=covered_mask,
            lin_param_idxs=lin_param_idxs,
            pm_procs=pm_procs,
            pidx=out_pidx,
            coeff=out_coeff,
        )


# =============================================================================
# Core models: Ones, Mu, SharedMu, Mixture, SaturatedProjectModel
# =============================================================================


class Ones(JaxParamModel):
    """Multiply all processes by 1."""

    def __init__(self, indata: Any, **kwargs: Any):
        del kwargs
        self.indata = indata
        self.npoi = 0
        self.npou = 0
        self.params = np.array([], dtype="S1")
        self.xparamdefault = jnp.zeros((0,), dtype=indata.dtype)
        self.allowNegativeParam = False
        self.is_linear = True

    def compute(self, param: jax.Array, full: bool = False) -> jax.Array:
        del param, full
        return jnp.ones((1, self.indata.nproc), dtype=self.indata.dtype)

    def linear_log_jacobian_table(
        self, full: bool = False
    ) -> LogLinearJacobianTable:
        nbins = int(self.indata.nbinsfull if full else self.indata.nbins)
        return LogLinearJacobianTable(
            covered_mask=np.zeros((0,), dtype=bool),
            lin_param_idxs=np.zeros((0,), dtype=np.int32),
            pm_procs=np.zeros((0,), dtype=np.int32),
            pidx=np.zeros((nbins, 0, 0), dtype=np.int32),
            coeff=np.zeros((nbins, 0, 0), dtype=np.float64),
        )


class Mu(JaxParamModel):
    """Multiply unconstrained POI(s) to signal processes, and 1 otherwise."""

    def __init__(
        self,
        indata: Any,
        expectSignal: Optional[Sequence[tuple[str, float]]] = None,
        allowNegativeParam: bool = False,
        **kwargs: Any,
    ):
        del kwargs
        self.indata = indata
        self.npoi = int(self.indata.nsignals)
        self.npou = 0
        self.params = np.array([_encode_name(s) for s in self.indata.signals])
        self.allowNegativeParam = bool(allowNegativeParam)
        self.is_linear = self.nparams == 0 or self.allowNegativeParam
        self.set_param_default(expectSignal, self.allowNegativeParam)

    def compute(self, param: jax.Array, full: bool = False) -> jax.Array:
        del full
        param = jnp.asarray(param, dtype=self.indata.dtype)
        tail = jnp.ones((self.indata.nproc - self.npoi,), dtype=self.indata.dtype)
        rnorm = jnp.concatenate([param, tail], axis=0)
        return jnp.reshape(rnorm, (1, -1))


class SharedMu(JaxParamModel):
    """Single unconstrained parameter ``r`` scaling all signals (or listed procs)."""

    @classmethod
    def parse_args(cls, indata: Any, *args: Any, **kwargs: Any) -> "SharedMu":
        if len(args) > 1:
            raise ValueError(
                f"SharedMu takes at most 1 argument (comma-separated processes), got {args}"
            )
        procs = args[0].split(",") if args else None
        return cls(indata, procs, **kwargs)

    def __init__(
        self,
        indata: Any,
        procs: Optional[Sequence[str]] = None,
        expectSignal: Optional[Sequence[tuple[str, float]]] = None,
        allowNegativeParam: bool = False,
        **kwargs: Any,
    ):
        del kwargs
        self.indata = indata
        if procs is None:
            targets = np.asarray(self.indata.signals)
        else:
            targets = np.array([_encode_name(p) for p in procs])
            missing = [p for p in targets if p not in self.indata.procs]
            if missing:
                raise ValueError(
                    f"{missing} not found in processes {self.indata.procs}"
                )
        if len(targets) == 0:
            raise ValueError("SharedMu: no processes to scale")

        self.mask = jnp.asarray(
            np.isin(self.indata.procs, targets).astype(np.float64),
            dtype=self.indata.dtype,
        )
        self.npoi = 1
        self.npou = 0
        self.params = np.array([b"r"])
        self.allowNegativeParam = bool(allowNegativeParam)
        self.is_linear = self.nparams == 0 or self.allowNegativeParam
        self.set_param_default(expectSignal, self.allowNegativeParam)

    def compute(self, param: jax.Array, full: bool = False) -> jax.Array:
        del full
        param = jnp.asarray(param, dtype=self.indata.dtype)
        rnorm = 1.0 + (param[0] - 1.0) * self.mask
        return jnp.reshape(rnorm, (1, -1))


class Mixture(JaxParamModel):
    """Scale primary processes by ``x_i`` and complementary processes by ``1 - x_i``."""

    @classmethod
    def parse_args(cls, indata: Any, *args: Any, **kwargs: Any) -> "Mixture":
        if len(args) != 2:
            raise ValueError(
                f"Expected exactly 2 arguments for Mixture model but got {len(args)}"
            )
        return cls(indata, args[0].split(","), args[1].split(","), **kwargs)

    def __init__(
        self,
        indata: Any,
        primary_processes: Any,
        complementary_processes: Any,
        expectSignal: Optional[Sequence[tuple[str, float]]] = None,
        allowNegativeParam: bool = False,
        **kwargs: Any,
    ):
        del kwargs
        self.indata = indata
        if isinstance(primary_processes, str):
            primary_processes = [primary_processes]
        if isinstance(complementary_processes, str):
            complementary_processes = [complementary_processes]

        primary_b = np.array([_encode_name(p) for p in primary_processes])
        comp_b = np.array([_encode_name(p) for p in complementary_processes])

        if len(primary_b) != len(comp_b):
            raise ValueError(
                f"Length of primary and complementary processes has to be the same, "
                f"but got {len(primary_b)} and {len(comp_b)}"
            )
        if any(n not in self.indata.procs for n in primary_b):
            not_found = [n for n in primary_b if n not in self.indata.procs]
            raise ValueError(f"{not_found} not found in processes {self.indata.procs}")
        if any(n not in self.indata.procs for n in comp_b):
            not_found = [n for n in comp_b if n not in self.indata.procs]
            raise ValueError(f"{not_found} not found in processes {self.indata.procs}")

        self.primary_idxs = np.array(
            [int(np.where(self.indata.procs == p)[0][0]) for p in primary_b],
            dtype=np.int64,
        )
        self.complementary_idxs = np.array(
            [int(np.where(self.indata.procs == p)[0][0]) for p in comp_b],
            dtype=np.int64,
        )
        self.all_idx = np.concatenate([self.primary_idxs, self.complementary_idxs])
        self._all_idx_j = jnp.asarray(self.all_idx, dtype=jnp.int64)

        self.npoi = len(primary_b)
        self.npou = 0
        self.params = np.array(
            [
                f"{_decode_name(p)}_{_decode_name(c)}_mixing".encode("utf-8")
                for p, c in zip(primary_b, comp_b)
            ]
        )
        self.allowNegativeParam = bool(allowNegativeParam)
        self.is_linear = False
        self.set_param_default(expectSignal, self.allowNegativeParam)

    def compute(self, param: jax.Array, full: bool = False) -> jax.Array:
        del full
        param = jnp.asarray(param, dtype=self.indata.dtype)
        updates = jnp.concatenate([param, 1.0 - param], axis=0)
        rnorm = jnp.ones((self.indata.nproc,), dtype=self.indata.dtype)
        rnorm = rnorm.at[self._all_idx_j].set(updates)
        return jnp.reshape(rnorm, (1, -1))


class SaturatedProjectModel(JaxParamModel):
    """Per-output-bin free scale factors (stored as POUs ``sqrt(scale)``)."""

    def __init__(
        self,
        indata: Any,
        channel_info: dict[str, dict[str, Any]],
        indices: dict[str, Any],
        expectSignal: Optional[Sequence[tuple[str, float]]] = None,
        **kwargs: Any,
    ):
        del kwargs
        self.indata = indata
        self.channel_info_mapping = channel_info
        self.indices = {k: np.asarray(v, dtype=np.int64) for k, v in indices.items()}
        self.nbins_channel = {k: int(v.max()) + 1 for k, v in self.indices.items()}

        for k, v in self.indices.items():
            n_empty = self.nbins_channel[k] - len(np.unique(v[v >= 0]))
            if n_empty:
                logger.warning(
                    f"{n_empty} bins of the mapping output in channel '{k}' have no "
                    "contribution from the input data, their saturated parameters are "
                    "unconstrained and the number of degrees of freedom is overestimated"
                )

        self.npoi = 0
        self.npou = int(sum(self.nbins_channel.values()))

        self.gather_indices = {
            k: jnp.asarray(np.where(v >= 0, v, self.nbins_channel[k]), dtype=jnp.int64)
            for k, v in self.indices.items()
        }

        names = []
        for k, nbins in self.nbins_channel.items():
            axes = channel_info[k]["axes"]
            if int(np.prod([a.size for a in axes])) == nbins:
                labels = [
                    "_".join(f"{a.name}{i}" for a, i in zip(axes, idxs))
                    for idxs in itertools.product(*[range(a.size) for a in axes])
                ]
            else:
                labels = [str(i) for i in range(nbins)]
            names.extend([f"saturated_{k}_{label}".encode("utf-8") for label in labels])

        self.params = np.array(names)
        self.allowNegativeParam = True
        self.is_linear = self.nparams == 0

        self.set_param_default(expectSignal)
        self.xparamdefault = jnp.sqrt(self.xparamdefault)

    def compute(self, param: jax.Array, full: bool = False) -> jax.Array:
        param = jnp.asarray(param, dtype=self.indata.dtype)
        start = 0
        rnorms = []
        for k, v in self.indata.channel_info.items():
            if v.get("masked", False) and not full:
                continue
            if k in self.indices:
                nbins = self.nbins_channel[k]
                iparam = jnp.concatenate(
                    [
                        jnp.square(param[start : start + nbins]),
                        jnp.ones((1,), dtype=self.indata.dtype),
                    ],
                    axis=0,
                )
                irnorm = iparam[self.gather_indices[k]]
                start += nbins
            else:
                irnorm = jnp.ones((v["stop"] - v["start"],), dtype=self.indata.dtype)
            rnorms.append(irnorm)

        rnorm = jnp.concatenate(rnorms, axis=0)
        return jnp.reshape(rnorm, (-1, 1))


# =============================================================================
# Axis* models: AxisNormModel, AxisExpModel, AxisExpPolyModel, AxisBernsteinModel
# =============================================================================


def _resolve_target_procs(indata: Any, proc_spec: str) -> list[bytes]:
    if proc_spec == "all":
        return [_encode_name(p) for p in indata.procs]
    target_encoded: list[bytes] = []
    for name in [p.strip() for p in proc_spec.split(",")]:
        encoded = _encode_name(name)
        if encoded not in indata.procs:
            raise ValueError(
                f"Process '{name}' not found in tensor. "
                f"Available: {[_decode_name(p) for p in indata.procs]}"
            )
        target_encoded.append(encoded)
    return target_encoded


class AxisNormModel(JaxParamModel):
    """Per-(process, cell) normalization parameter model (positivity via ``x^2``)."""

    @classmethod
    def parse_args(cls, indata: Any, *args: Any, **kwargs: Any) -> "AxisNormModel":
        if len(args) != 3:
            raise ValueError(
                f"AxisNormModel requires exactly 3 positional arguments "
                f"(channel, proc_spec, axes) but got {len(args)}: {args}"
            )
        return cls(indata, args[0], args[1], args[2], **kwargs)

    def __init__(
        self,
        indata: Any,
        channel: str,
        proc_spec: str,
        axes_csv: str,
        expectSignal: Optional[Sequence[tuple[str, float]]] = None,
        allowNegativeParam: bool = False,
        **kwargs: Any,
    ):
        del allowNegativeParam, kwargs
        self.indata = indata
        if channel not in indata.channel_info:
            raise ValueError(
                f"Channel '{channel}' not found in tensor. "
                f"Available: {list(indata.channel_info.keys())}"
            )
        self.channel = channel
        axes = indata.channel_info[channel]["axes"]
        axis_by_name = {a.name: a for a in axes}

        requested_names = [n.strip() for n in axes_csv.split(",")]
        for name in requested_names:
            if name not in axis_by_name:
                raise ValueError(
                    f"Axis '{name}' not found in channel '{channel}'. "
                    f"Available: {list(axis_by_name.keys())}"
                )
        self.requested_axis_names = set(requested_names)
        self.requested_axes = axes_in_channel_order(requested_names, axes)

        target_encoded = _resolve_target_procs(indata, proc_spec)
        self.proc_idxs = [int(np.where(indata.procs == p)[0][0]) for p in target_encoded]

        cell_shape = [a.size for a in self.requested_axes]
        self.n_cell = int(np.prod(cell_shape))
        self.npoi = len(self.proc_idxs) * self.n_cell
        self.npou = 0

        names = []
        for proc_encoded in target_encoded:
            proc_name = _decode_name(proc_encoded)
            for idxs in itertools.product(*[range(s) for s in cell_shape]):
                label = "_".join(
                    f"{a.name}{i}" for a, i in zip(self.requested_axes, idxs)
                )
                names.append(f"norm_{proc_name}_{label}".encode("utf-8"))
        self.params = np.array(names)

        self.allowNegativeParam = True
        self.is_linear = False

        paramdefault = np.ones((self.npoi,), dtype=np.float64)
        if expectSignal is not None:
            for signal, value in expectSignal:
                encoded = _encode_name(signal)
                matches = np.where(np.isin(self.params, encoded))[0]
                if len(matches) == 0:
                    raise ValueError(f"{encoded} not in list of params: {self.params}")
                paramdefault[int(matches[0])] = float(value)
        self.xparamdefault = jnp.asarray(np.sqrt(paramdefault), dtype=self.indata.dtype)

        self._reshape = tuple(
            a.size if a.name in self.requested_axis_names else 1 for a in axes
        )
        self._shape_input = tuple(a.size for a in axes)

    def compute(self, param: jax.Array, full: bool = False) -> jax.Array:
        param = jnp.asarray(param, dtype=self.indata.dtype)
        proc_range = jnp.arange(self.indata.nproc)
        rnorms = []
        for k, v in self.indata.channel_info.items():
            if v.get("masked", False) and not full:
                continue
            nbins_channel = int(np.prod([a.size for a in v["axes"]]))
            irnorm = jnp.ones((nbins_channel, self.indata.nproc), dtype=self.indata.dtype)
            if k == self.channel:
                for i, proc_idx in enumerate(self.proc_idxs):
                    ipoi = param[i * self.n_cell : (i + 1) * self.n_cell]
                    scaling = jnp.reshape(
                        jnp.broadcast_to(
                            jnp.reshape(jnp.square(ipoi), self._reshape),
                            self._shape_input,
                        ),
                        (-1, 1),
                    )
                    is_proc = jnp.reshape(proc_range == proc_idx, (1, -1))
                    irnorm = jnp.where(is_proc, scaling, irnorm)
            rnorms.append(irnorm)
        return jnp.concatenate(rnorms, axis=0)


class AxisExpModel(JaxParamModel):
    """Per-(process, cell) exponential background model ``exp(lnAmpl + slope * x_m)``."""

    @classmethod
    def parse_args(cls, indata: Any, *args: Any, **kwargs: Any) -> "AxisExpModel":
        if len(args) not in (4, 5):
            raise ValueError(
                f"AxisExpModel requires 4 or 5 positional arguments "
                f"(channel, proc_spec, shape_axis, cell_axes[, slope_axes]) "
                f"but got {len(args)}: {args}"
            )
        channel, proc_spec, shape_axis, cell_axes_csv = args[:4]
        slope_axes_csv = args[4] if len(args) == 5 else None
        return cls(
            indata,
            channel,
            proc_spec,
            shape_axis,
            cell_axes_csv,
            slope_axes_csv=slope_axes_csv,
            **kwargs,
        )

    def __init__(
        self,
        indata: Any,
        channel: str,
        proc_spec: str,
        shape_axis: str,
        cell_axes_csv: str,
        slope_axes_csv: Optional[str] = None,
        expectSignal: Optional[Sequence[tuple[str, float]]] = None,
        allowNegativeParam: bool = False,
        **kwargs: Any,
    ):
        del expectSignal, allowNegativeParam, kwargs
        self.indata = indata
        if channel not in indata.channel_info:
            raise ValueError(
                f"Channel '{channel}' not found in tensor. "
                f"Available: {list(indata.channel_info.keys())}"
            )
        self.channel = channel
        channel_axes = indata.channel_info[channel]["axes"]
        axis_by_name = {a.name: a for a in channel_axes}

        if shape_axis not in axis_by_name:
            raise ValueError(
                f"Shape axis '{shape_axis}' not found in channel '{channel}'. "
                f"Available: {list(axis_by_name.keys())}"
            )

        cell_names = [n.strip() for n in cell_axes_csv.split(",")]
        for name in cell_names:
            if name not in axis_by_name:
                raise ValueError(
                    f"Cell axis '{name}' not found in channel '{channel}'. "
                    f"Available: {list(axis_by_name.keys())}"
                )
            if name == shape_axis:
                raise ValueError(
                    f"Axis '{name}' appears in both shape_axis and cell_axes."
                )
        self.cell_axis_names = set(cell_names)
        self.cell_axes = axes_in_channel_order(cell_names, channel_axes)
        self.shape_axis = shape_axis

        if slope_axes_csv is None:
            slope_names = cell_names
        else:
            slope_names = [n.strip() for n in slope_axes_csv.split(",")]
            bad = [n for n in slope_names if n not in self.cell_axis_names]
            if bad:
                raise ValueError(
                    f"Slope axes {bad} are not in cell_axes '{cell_axes_csv}'. "
                    "Slope axes must be a subset of cell axes."
                )
        self.slope_axis_names = set(slope_names)
        self.slope_axes = axes_in_channel_order(slope_names, channel_axes)
        slope_shape = [a.size for a in self.slope_axes]
        self.n_slope_groups = int(np.prod(slope_shape))

        target_encoded = _resolve_target_procs(indata, proc_spec)
        self.proc_idxs = [int(np.where(indata.procs == p)[0][0]) for p in target_encoded]

        cell_shape = [a.size for a in self.cell_axes]
        self.n_cell = int(np.prod(cell_shape))
        self.npoi = len(self.proc_idxs) * (self.n_cell + self.n_slope_groups)
        self.npou = 0

        names = []
        for proc_encoded in target_encoded:
            proc_name = _decode_name(proc_encoded)
            for idxs in itertools.product(*[range(s) for s in cell_shape]):
                label = "_".join(f"{a.name}{i}" for a, i in zip(self.cell_axes, idxs))
                names.append(f"lnAmpl_{proc_name}_{label}".encode("utf-8"))
            for idxs in itertools.product(*[range(s) for s in slope_shape]):
                label = "_".join(f"{a.name}{i}" for a, i in zip(self.slope_axes, idxs))
                names.append(f"slope_{proc_name}_{label}".encode("utf-8"))
        self.params = np.array(names)

        centers = np.asarray(axis_by_name[shape_axis].centers, dtype=np.float64)
        span = max(float(centers[-1] - centers[0]), 1e-6)
        x_m = (centers - centers[0]) / span
        self.x_m = jnp.asarray(x_m, dtype=indata.dtype)

        self.full_shape = tuple(a.size for a in channel_axes)
        self.cell_reshape = tuple(
            a.size if a.name in self.cell_axis_names else 1 for a in channel_axes
        )
        self.slope_cell_reshape = tuple(
            a.size if a.name in self.slope_axis_names else 1 for a in channel_axes
        )
        self.shape_reshape = tuple(
            a.size if a.name == shape_axis else 1 for a in channel_axes
        )

        self.allowNegativeParam = True
        self.is_linear = False
        self.xparamdefault = jnp.zeros((self.npoi,), dtype=indata.dtype)

    def compute(self, param: jax.Array, full: bool = False) -> jax.Array:
        param = jnp.asarray(param, dtype=self.indata.dtype)
        x_reshaped = jnp.reshape(self.x_m, self.shape_reshape)
        proc_range = jnp.arange(self.indata.nproc)

        rnorms = []
        for k, v in self.indata.channel_info.items():
            if v.get("masked", False) and not full:
                continue
            nbins_channel = int(np.prod([a.size for a in v["axes"]]))
            irnorm = jnp.ones((nbins_channel, self.indata.nproc), dtype=self.indata.dtype)
            if k == self.channel:
                stride = self.n_cell + self.n_slope_groups
                for i, proc_idx in enumerate(self.proc_idxs):
                    a_poi = param[i * stride : i * stride + self.n_cell]
                    b_poi = param[i * stride + self.n_cell : (i + 1) * stride]
                    a = jnp.reshape(a_poi, self.cell_reshape)
                    b = jnp.reshape(b_poi, self.slope_cell_reshape)
                    scaling = jnp.reshape(
                        jnp.broadcast_to(jnp.exp(a + b * x_reshaped), self.full_shape),
                        (-1, 1),
                    )
                    is_proc = jnp.reshape(proc_range == proc_idx, (1, -1))
                    irnorm = jnp.where(is_proc, scaling, irnorm)
            rnorms.append(irnorm)
        return jnp.concatenate(rnorms, axis=0)

    def linear_log_jacobian_table(
        self, full: bool = False
    ) -> LogLinearJacobianTable:
        nbins = sum(
            int(np.prod([a.size for a in v["axes"]]))
            for v in self.indata.channel_info.values()
            if full or not v.get("masked", False)
        )
        pm_procs = np.array(sorted(set(self.proc_idxs)), dtype=np.int32)
        proc_to_q = {int(p): q for q, p in enumerate(pm_procs)}
        pidx = np.zeros((nbins, len(pm_procs), 2), dtype=np.int32)
        coeff = np.zeros((nbins, len(pm_procs), 2), dtype=np.float64)

        stride = self.n_cell + self.n_slope_groups
        cell_idx_map = np.broadcast_to(
            np.arange(self.n_cell, dtype=np.int32).reshape(self.cell_reshape),
            self.full_shape,
        ).reshape(-1)
        slope_idx_map = np.broadcast_to(
            np.arange(self.n_slope_groups, dtype=np.int32).reshape(
                self.slope_cell_reshape
            ),
            self.full_shape,
        ).reshape(-1)
        x_map = np.broadcast_to(
            np.asarray(self.x_m, dtype=np.float64).reshape(self.shape_reshape),
            self.full_shape,
        ).reshape(-1)

        b_off = 0
        for k, v in self.indata.channel_info.items():
            if v.get("masked", False) and not full:
                continue
            nbins_ch = int(np.prod([a.size for a in v["axes"]]))
            if k == self.channel:
                for i, proc_idx in enumerate(self.proc_idxs):
                    q = proc_to_q[int(proc_idx)]
                    off = i * stride
                    pidx[b_off : b_off + nbins_ch, q, 0] = off + cell_idx_map
                    coeff[b_off : b_off + nbins_ch, q, 0] = 1.0
                    pidx[b_off : b_off + nbins_ch, q, 1] = (
                        off + self.n_cell + slope_idx_map
                    )
                    coeff[b_off : b_off + nbins_ch, q, 1] = x_map
            b_off += nbins_ch

        return LogLinearJacobianTable(
            covered_mask=np.ones((self.nparams,), dtype=bool),
            lin_param_idxs=np.arange(self.nparams, dtype=np.int32),
            pm_procs=pm_procs,
            pidx=pidx,
            coeff=coeff,
        )


def _parse_axis_csv(csv: str) -> list[str]:
    raw = csv.strip()
    if not raw or raw.lower() == "none":
        return []
    return [n.strip() for n in raw.split(",") if n.strip()]


def _parse_group_token(
    token: str,
) -> tuple[str, Optional[str], Optional[np.ndarray]]:
    """Parse a grouping token for AxisExpPolyModel order_axes_csv.

    Supported forms:
      - ``<axis>``: full binning of ``<axis>`` from the reference channel
      - ``<axis>:abs:<e0>:<e1>:...``: group by ``|center|`` into edge intervals
      - ``<axis>:bins:<e0>:<e1>:...``: group by signed ``center`` into edge intervals
    """
    if ":" not in token:
        return token, None, None
    parts = [p.strip() for p in token.split(":")]
    if len(parts) < 4 or parts[1] not in ("abs", "bins"):
        raise ValueError(
            f"Invalid AxisExpPolyModel grouping token '{token}'. Expected "
            "'<axis>', '<axis>:abs:<e0>:<e1>:...', or '<axis>:bins:<e0>:<e1>:...'."
        )
    ax_name, mode = parts[0], parts[1]
    edges = np.array([float(x) for x in parts[2:]], dtype=np.float64)
    if np.any(np.diff(edges) <= 0):
        raise ValueError(
            f"Grouping edges for '{token}' must be strictly increasing, got {edges.tolist()}."
        )
    if mode == "abs" and edges[0] < 0.0:
        raise ValueError(
            f"Absolute grouping edges for '{token}' must be >= 0, got {edges.tolist()}."
        )
    return ax_name, mode, edges


def _map_axis_to_edges(
    ax_ch: Any, edges: np.ndarray, mode: str, ch_name: str
) -> np.ndarray:
    """Map bin centers (or |centers| when mode=='abs') of ``ax_ch`` into edge bins."""
    centers_ch = getattr(ax_ch, "centers", None)
    if centers_ch is None:
        raise ValueError(
            f"Axis '{ax_ch.name}' in channel '{ch_name}' has no numeric centers for "
            f"'{mode}' edge grouping."
        )
    vals = np.asarray(centers_ch, dtype=np.float64)
    if mode == "abs":
        vals = np.abs(vals)
    lo, hi = float(edges[0]), float(edges[-1])
    tol = 1e-6 * max(1.0, abs(hi - lo))
    if vals.min() < lo - tol or vals.max() > hi + tol:
        raise ValueError(
            f"Axis '{ax_ch.name}' ({mode}) in channel '{ch_name}' has values "
            f"[{vals.min()}, {vals.max()}] outside grouping edges [{lo}, {hi}]."
        )
    idx = np.searchsorted(edges, vals, side="right") - 1
    return np.clip(idx, 0, len(edges) - 2).astype(np.int32)


def _map_axis_to_ref(
    ax_ch: Any, ax_ref: Any, ch_name: str, ref_name: str
) -> Optional[np.ndarray]:
    """Return int32 gather indices mapping each bin of ``ax_ch`` to its parent
    bin in ``ax_ref``, or ``None`` if the two axes have identical binning."""
    if ax_ch == ax_ref:
        return None

    edges_ref = getattr(ax_ref, "edges", None)
    edges_ch = getattr(ax_ch, "edges", None)
    centers_ch = getattr(ax_ch, "centers", None)
    if edges_ref is not None and edges_ch is not None and centers_ch is not None:
        edges_ref = np.asarray(edges_ref, dtype=np.float64)
        edges_ch = np.asarray(edges_ch, dtype=np.float64)
        if edges_ch.shape == edges_ref.shape and np.allclose(
            edges_ch, edges_ref, rtol=1e-6, atol=1e-9
        ):
            return None
        centers_ch = np.asarray(centers_ch, dtype=np.float64)
        lo, hi = float(edges_ref[0]), float(edges_ref[-1])
        tol = 1e-6 * max(1.0, abs(hi - lo))
        if centers_ch.min() < lo - tol or centers_ch.max() > hi + tol:
            raise ValueError(
                f"Axis '{ax_ch.name}' in channel '{ch_name}' has bin centers "
                f"[{centers_ch.min()}, {centers_ch.max()}] outside reference "
                f"channel '{ref_name}' range [{lo}, {hi}]."
            )
        idx = np.searchsorted(edges_ref, centers_ch, side="right") - 1
        return np.clip(idx, 0, len(edges_ref) - 2).astype(np.int32)

    ref_vals = list(ax_ref)
    ch_vals = list(ax_ch)
    if ch_vals == ref_vals:
        return None
    try:
        idx = np.array([ref_vals.index(v) for v in ch_vals], dtype=np.int32)
    except ValueError as exc:
        raise ValueError(
            f"Axis '{ax_ch.name}' in channel '{ch_name}' has values {ch_vals} "
            f"not contained in reference channel '{ref_name}' values {ref_vals}."
        ) from exc
    return idx


class AxisExpPolyModel(JaxParamModel):
    """Per-(process, cell) exponential-polynomial background model, general order.

    1:1 with upstream TF ``AxisExpPolyModel``: supports multi-channel sharing
    (``ch_ref,ch2,...``), process tags (``Fake@failIso``), multi-axis tensor
    product orthonormal Gram-Schmidt shape bases (``pt,recoUT_quantile``),
    order specs with optional total-degree cap (``1,2:2`` or ``2``), ``none``
    global grouping, and per-axis ``abs``/``bins`` edge grouping
    (``eta:abs:0:1.2:2.4``).
    """

    @classmethod
    def parse_args(cls, indata: Any, *args: Any, **kwargs: Any) -> "AxisExpPolyModel":
        if len(args) < 5:
            raise ValueError(
                f"AxisExpPolyModel requires at least 5 positional arguments "
                f"(channel, proc_spec, shape_axis, cell_axes, order) but got "
                f"{len(args)}: {args}"
            )
        channel, proc_spec, shape_axis, cell_axes_csv, order = args[:5]
        return cls(
            indata,
            channel,
            proc_spec,
            shape_axis,
            cell_axes_csv,
            order,
            order_axes_csv=list(args[5:]) or None,
            **kwargs,
        )

    @staticmethod
    def _build_1d_basis(
        axis_obj: Any, max_order: int, axis_name: str
    ) -> tuple[np.ndarray, float, float, list[np.ndarray], list[np.ndarray]]:
        centers = np.asarray(axis_obj.centers, dtype=np.float64)
        edges = np.asarray(axis_obj.edges, dtype=np.float64)
        lo, hi = float(edges[0]), float(edges[-1])
        if not hi > lo:
            raise ValueError(
                f"Shape axis '{axis_name}' has zero width: edges {lo} to {hi}."
            )
        t = 2.0 * (centers - lo) / (hi - lo) - 1.0
        basis: list[np.ndarray] = []
        basis_coeffs: list[np.ndarray] = []
        for k in range(1, max_order + 1):
            v = t.astype(np.float64) ** k
            c = np.zeros(max_order + 1, dtype=np.float64)
            c[k] = 1.0
            mean_v = float(v.mean())
            v = v - mean_v
            c[0] -= mean_v
            for u, cu in zip(basis, basis_coeffs):
                proj = float(v @ u) / float(u @ u)
                v = v - proj * u
                c = c - proj * cu
            nrm = float(np.sqrt(np.mean(v * v)))
            if nrm < 1e-12:
                raise ValueError(
                    f"Order {k} is degenerate on shape axis '{axis_name}' "
                    f"({len(centers)} bins): the basis collapsed. Lower the order."
                )
            basis.append(v / nrm)
            basis_coeffs.append(c / nrm)
        return edges, lo, hi, basis, basis_coeffs

    def __init__(
        self,
        indata: Any,
        channel: str,
        proc_spec: str,
        shape_axis: str,
        cell_axes_csv: str,
        order: Any,
        order_axes_csv: Optional[Sequence[str]] = None,
        expectSignal: Optional[Sequence[tuple[str, float]]] = None,
        allowNegativeParam: bool = False,
        **kwargs: Any,
    ):
        del allowNegativeParam, kwargs
        self.indata = indata
        if expectSignal is not None:
            raise ValueError(
                "AxisExpPolyModel does not support expectSignal; its parameters "
                "start at zero, a flat unit background."
            )

        channels = [c.strip() for c in channel.split(",") if c.strip()]
        if not channels:
            raise ValueError("AxisExpPolyModel requires at least one channel.")
        if len(set(channels)) != len(channels):
            raise ValueError(f"Channel listed more than once in '{channel}'.")
        for ch in channels:
            if ch not in indata.channel_info:
                raise ValueError(
                    f"Channel '{ch}' not found in tensor. "
                    f"Available: {list(indata.channel_info.keys())}"
                )
        self.channels = channels
        self.channel = channels[0]

        channel_axes = indata.channel_info[self.channel]["axes"]
        axis_by_name = {a.name: a for a in channel_axes}

        shape_names = [s.strip() for s in shape_axis.split(",") if s.strip()]
        if not shape_names:
            raise ValueError("AxisExpPolyModel requires at least one shape axis.")
        if len(set(shape_names)) != len(shape_names):
            raise ValueError(f"Shape axis listed more than once in '{shape_axis}'.")
        for sname in shape_names:
            if sname not in axis_by_name:
                raise ValueError(
                    f"Shape axis '{sname}' not found in channel '{self.channel}'. "
                    f"Available: {list(axis_by_name.keys())}"
                )
        self.shape_axes = shape_names
        self.shape_axis = shape_names[0] if len(shape_names) == 1 else shape_axis

        # Parse order specification: int, "N", "N1,N2", or "N1,N2:M"
        max_total_order: Optional[int] = None
        if isinstance(order, (int, np.integer)):
            orders = [int(order)] * len(shape_names)
        else:
            order_str = str(order).strip()
            if ":" in order_str:
                ord_part, tot_part = order_str.split(":", 1)
                max_total_order = int(tot_part.strip())
                if max_total_order < 1:
                    raise ValueError(
                        f"AxisExpPolyModel max total order must be >= 1, got {max_total_order}"
                    )
            else:
                ord_part = order_str
            orders = [int(x.strip()) for x in ord_part.split(",") if x.strip()]
            if len(orders) == 1 and len(shape_names) > 1:
                orders = orders * len(shape_names)
        if len(orders) != len(shape_names):
            raise ValueError(
                f"AxisExpPolyModel got {len(orders)} orders {orders} for "
                f"{len(shape_names)} shape axes {shape_names}."
            )
        if any(o < 1 for o in orders):
            raise ValueError(
                f"AxisExpPolyModel orders must all be >= 1, got {orders}"
            )
        self.orders = tuple(orders)
        self.max_total_order = max_total_order
        self.order: Any = orders[0] if len(shape_names) == 1 else self.orders

        # Enumerate multi-index terms (k_0, ..., k_{D-1}) != (0, ..., 0),
        # ordered by (total_degree, ks) so lower degrees nest cleanly.
        terms = [
            ks
            for ks in itertools.product(*[range(o + 1) for o in orders])
            if any(k > 0 for k in ks)
            and (max_total_order is None or sum(ks) <= max_total_order)
        ]
        terms.sort(key=lambda ks: (sum(ks), ks))
        self.poly_terms = terms
        self.n_terms = len(terms)

        cell_names = _parse_axis_csv(cell_axes_csv)
        shape_name_set = set(shape_names)
        for name in cell_names:
            if name not in axis_by_name:
                raise ValueError(
                    f"Cell axis '{name}' not found in channel '{self.channel}'. "
                    f"Available: {list(axis_by_name.keys())}"
                )
            if name in shape_name_set:
                raise ValueError(
                    f"Axis '{name}' appears in both shape_axis and cell_axes."
                )
        self.cell_axis_names = set(cell_names)
        self.cell_axes = axes_in_channel_order(cell_names, channel_axes)

        order_axes_list = [cell_axes_csv] if order_axes_csv is None else list(order_axes_csv)
        groupings: list[list[str]] = []
        group_specs: list[list[tuple[Any, Optional[str], Optional[np.ndarray], str, int]]] = []
        for m in range(self.n_terms):
            csv = order_axes_list[min(m, len(order_axes_list) - 1)]
            tokens = _parse_axis_csv(csv)
            parsed = [_parse_group_token(tok) for tok in tokens]
            names = [ax_name for ax_name, _, _ in parsed]
            if len(set(names)) != len(names):
                raise ValueError(
                    f"Term-{m+1} ({terms[m]}) lists an axis more than once in '{csv}'."
                )
            bad = [n for n in names if n not in self.cell_axis_names]
            if bad:
                raise ValueError(
                    f"Term-{m+1} ({terms[m]}) axes {bad} are not in cell_axes "
                    f"'{cell_axes_csv}'. They must be a subset of cell_axes."
                )
            spec_by_name = {ax_name: (mode, edges) for ax_name, mode, edges in parsed}
            ordered_axes = axes_in_channel_order(names, channel_axes)
            term_spec: list[tuple[Any, Optional[str], Optional[np.ndarray], str, int]] = []
            for a in ordered_axes:
                mode, edges = spec_by_name[a.name]
                if mode is None:
                    term_spec.append((a, None, None, a.name, a.size))
                else:
                    assert edges is not None
                    lbl = f"abs{a.name}" if mode == "abs" else f"{a.name}bin"
                    term_spec.append((a, mode, edges, lbl, len(edges) - 1))
            groupings.append(names)
            group_specs.append(term_spec)
        self.order_axis_names = [set(g) for g in groupings]
        self.order_axes = [[entry[0] for entry in spec] for spec in group_specs]
        self.order_group_specs = group_specs
        self.n_order_groups = [
            int(np.prod([entry[4] for entry in spec])) for spec in group_specs
        ]

        if "@" in proc_spec:
            proc_spec_match, param_tag = proc_spec.split("@", 1)
            param_tag = param_tag.strip()
        else:
            proc_spec_match, param_tag = proc_spec, ""
        target_encoded = _resolve_target_procs(indata, proc_spec_match)
        if len(set(target_encoded)) != len(target_encoded):
            raise ValueError(f"Process listed more than once in '{proc_spec}'.")
        self.proc_idxs = [int(np.where(indata.procs == p)[0][0]) for p in target_encoded]

        cell_shape = [a.size for a in self.cell_axes]
        self.n_cell = int(np.prod(cell_shape))
        self.stride = self.n_cell + sum(self.n_order_groups)
        self.npoi = 0
        self.npou = len(self.proc_idxs) * self.stride

        names_out: list[bytes] = []
        for proc_encoded in target_encoded:
            proc_name = _decode_name(proc_encoded)
            param_proc = f"{proc_name}_{param_tag}" if param_tag else proc_name
            if self.cell_axes:
                for idxs in itertools.product(*[range(s) for s in cell_shape]):
                    label = "_".join(
                        f"{a.name}{i}" for a, i in zip(self.cell_axes, idxs)
                    )
                    names_out.append(f"lnAmpl_{param_proc}_{label}".encode("utf-8"))
            else:
                names_out.append(f"lnAmpl_{param_proc}_global".encode("utf-8"))
            for m, ks in enumerate(self.poly_terms):
                term_tag = (
                    f"poly{ks[0]}"
                    if len(ks) == 1
                    else "poly" + "x".join(str(k) for k in ks)
                )
                spec = self.order_group_specs[m]
                if spec:
                    shp = [entry[4] for entry in spec]
                    for idxs in itertools.product(*[range(s) for s in shp]):
                        label = "_".join(
                            f"{entry[3]}{i}" for entry, i in zip(spec, idxs)
                        )
                        names_out.append(
                            f"{term_tag}_{param_proc}_{label}".encode("utf-8")
                        )
                else:
                    names_out.append(f"{term_tag}_{param_proc}_global".encode("utf-8"))
        self.params = np.array(names_out)

        # Build per-shape-axis 1D orthonormal bases on the reference channel
        ref_bases: dict[
            str, tuple[np.ndarray, float, float, list[np.ndarray], list[np.ndarray]]
        ] = {}
        overlaps = [0.0]
        for sname, max_o in zip(shape_names, orders):
            edges, lo, hi, basis, basis_coeffs = self._build_1d_basis(
                axis_by_name[sname], max_o, sname
            )
            ref_bases[sname] = (edges, lo, hi, basis, basis_coeffs)
            overlaps.extend(abs(float(v.mean())) for v in basis)
            n_pts = len(basis[0])
            for i in range(len(basis)):
                for j in range(i + 1, len(basis)):
                    overlaps.append(abs(float(basis[i] @ basis[j]) / n_pts))
        self.basis_max_overlap = max(overlaps)
        if len(shape_names) == 1:
            _, _, _, b0, c0 = ref_bases[shape_names[0]]
            self.basis_coeffs: Any = c0
            self.p_k: list[jax.Array] = [jnp.asarray(v, dtype=indata.dtype) for v in b0]
        else:
            self.basis_coeffs = {s: ref_bases[s][4] for s in shape_names}

        self.channel_plans: dict[str, dict[str, Any]] = {}
        for ch in self.channels:
            ch_axes = indata.channel_info[ch]["axes"]
            ch_axis_by_name = {a.name: a for a in ch_axes}
            ch_1d: dict[str, list[np.ndarray]] = {}
            for sname in shape_names:
                if sname not in ch_axis_by_name:
                    raise ValueError(
                        f"Shape axis '{sname}' not found in channel '{ch}'. "
                        f"Available: {list(ch_axis_by_name.keys())}"
                    )
                ref_edges, lo, hi, ref_basis, ref_coeffs = ref_bases[sname]
                ch_shape_axis = ch_axis_by_name[sname]
                ch_edges = np.asarray(ch_shape_axis.edges, dtype=np.float64)
                n_ch_s = ch_shape_axis.size
                ones = np.ones(n_ch_s, dtype=np.float64)
                if ch == self.channel or (
                    ch_edges.shape == ref_edges.shape
                    and np.allclose(ch_edges, ref_edges, rtol=1e-6, atol=1e-9)
                ):
                    ch_1d[sname] = [ones, *ref_basis]
                else:
                    ch_centers = np.asarray(ch_shape_axis.centers, dtype=np.float64)
                    tol_shape = 1e-6 * max(1.0, abs(hi - lo))
                    if (
                        ch_centers.min() < lo - tol_shape
                        or ch_centers.max() > hi + tol_shape
                    ):
                        raise ValueError(
                            f"Shape axis '{sname}' in channel '{ch}' has bin centers "
                            f"[{ch_centers.min()}, {ch_centers.max()}] outside reference "
                            f"channel '{self.channel}' range [{lo}, {hi}]."
                        )
                    t_ch = 2.0 * (ch_centers - lo) / (hi - lo) - 1.0
                    ch_1d[sname] = [
                        ones,
                        *[np.polyval(c[::-1], t_ch) for c in ref_coeffs],
                    ]

            shape_reshape = tuple(
                a.size if a.name in shape_name_set else 1 for a in ch_axes
            )
            p_reshaped_np: list[np.ndarray] = []
            p_reshaped: list[jax.Array] = []
            for ks in self.poly_terms:
                prod_arr = np.ones(shape_reshape, dtype=np.float64)
                for sname, k_val in zip(shape_names, ks):
                    if k_val == 0:
                        continue
                    vec = ch_1d[sname][k_val]
                    v_shp = tuple(
                        a.size if a.name == sname else 1 for a in ch_axes
                    )
                    prod_arr = prod_arr * vec.reshape(v_shp)
                p_reshaped_np.append(prod_arr)
                p_reshaped.append(jnp.asarray(prod_arr, dtype=indata.dtype))

            self.channel_plans[ch] = {
                "full_shape": tuple(a.size for a in ch_axes),
                "cell": self._build_group_plan(
                    [(a, None, None, a.name, a.size) for a in self.cell_axes],
                    ch,
                    ch_axes,
                    ch_axis_by_name,
                ),
                "orders": [
                    self._build_group_plan(
                        self.order_group_specs[m], ch, ch_axes, ch_axis_by_name
                    )
                    for m in range(self.n_terms)
                ],
                "p_reshaped": p_reshaped,
                "p_reshaped_np": p_reshaped_np,
                "shape_reshape": shape_reshape,
            }

        ref_plan = self.channel_plans[self.channel]
        self.full_shape = ref_plan["full_shape"]
        self.cell_reshape = ref_plan["cell"]["broadcast_shape"]
        self.order_reshape = [p["broadcast_shape"] for p in ref_plan["orders"]]
        self.shape_reshape = ref_plan["shape_reshape"]
        if len(shape_names) > 1:
            self.p_k = ref_plan["p_reshaped"]

        self.allowNegativeParam = True
        self.is_linear = False
        self.xparamdefault = jnp.zeros((self.npou,), dtype=indata.dtype)

    def _build_group_plan(
        self,
        ref_group_specs: list[tuple[Any, Optional[str], Optional[np.ndarray], str, int]],
        ch_name: str,
        ch_axes: Sequence[Any],
        ch_axis_by_name: dict[str, Any],
    ) -> dict[str, Any]:
        if not ref_group_specs:
            return {
                "ref_shape": None,
                "gathers": [],
                "gathers_np": [],
                "perm": None,
                "broadcast_shape": tuple(1 for _ in ch_axes),
            }
        ref_shape = tuple(entry[4] for entry in ref_group_specs)
        gathers_np: list[tuple[int, np.ndarray]] = []
        gathers: list[tuple[int, jax.Array]] = []
        ch_pos: list[int] = []
        ch_name_to_idx = {a.name: i for i, a in enumerate(ch_axes)}
        for d, (ax_ref, mode, edges, _, _) in enumerate(ref_group_specs):
            if ax_ref.name not in ch_axis_by_name:
                raise ValueError(
                    f"Axis '{ax_ref.name}' from reference channel '{self.channel}' "
                    f"not found in channel '{ch_name}'. "
                    f"Available: {list(ch_axis_by_name.keys())}"
                )
            ax_ch = ch_axis_by_name[ax_ref.name]
            if mode is None:
                gidx = _map_axis_to_ref(ax_ch, ax_ref, ch_name, self.channel)
            else:
                assert edges is not None
                gidx = _map_axis_to_edges(ax_ch, edges, mode, ch_name)
            if gidx is not None:
                gathers_np.append((d, gidx))
                gathers.append((d, jnp.asarray(gidx, dtype=jnp.int32)))
            ch_pos.append(ch_name_to_idx[ax_ref.name])

        perm_list = [int(i) for i in np.argsort(ch_pos)]
        perm: Optional[tuple[int, ...]] = (
            None if perm_list == list(range(len(perm_list))) else tuple(perm_list)
        )

        group_names = {entry[0].name for entry in ref_group_specs}
        broadcast_shape = tuple(
            a.size if a.name in group_names else 1 for a in ch_axes
        )
        return {
            "ref_shape": ref_shape,
            "gathers": gathers,
            "gathers_np": gathers_np,
            "perm": perm,
            "broadcast_shape": broadcast_shape,
        }

    @staticmethod
    def _apply_group_plan(param_slice: jax.Array, plan: dict[str, Any]) -> jax.Array:
        if not plan["gathers"] and plan["perm"] is None:
            return jnp.reshape(param_slice, plan["broadcast_shape"])
        t = jnp.reshape(param_slice, plan["ref_shape"])
        for axis, gidx in plan["gathers"]:
            t = jnp.take(t, gidx, axis=axis)
        if plan["perm"] is not None:
            t = jnp.transpose(t, plan["perm"])
        return jnp.reshape(t, plan["broadcast_shape"])

    @staticmethod
    def _apply_group_plan_np(param_slice: np.ndarray, plan: dict[str, Any]) -> np.ndarray:
        if not plan["gathers_np"] and plan["perm"] is None:
            return np.reshape(param_slice, plan["broadcast_shape"])
        t = np.reshape(param_slice, plan["ref_shape"])
        for axis, gidx in plan["gathers_np"]:
            t = np.take(t, gidx, axis=axis)
        if plan["perm"] is not None:
            t = np.transpose(t, plan["perm"])
        return np.reshape(t, plan["broadcast_shape"])

    def compute(self, param: jax.Array, full: bool = False) -> jax.Array:
        param = jnp.asarray(param, dtype=self.indata.dtype)
        proc_range = jnp.arange(self.indata.nproc)

        rnorms = []
        for key, v in self.indata.channel_info.items():
            if v.get("masked", False) and not full:
                continue
            nbins_channel = int(np.prod([a.size for a in v["axes"]]))
            irnorm = jnp.ones((nbins_channel, self.indata.nproc), dtype=self.indata.dtype)
            plan = self.channel_plans.get(key)
            if plan is not None:
                p_reshaped = plan["p_reshaped"]
                for i, proc_idx in enumerate(self.proc_idxs):
                    off = i * self.stride
                    a = self._apply_group_plan(
                        param[off : off + self.n_cell], plan["cell"]
                    )
                    expo = a
                    pos = off + self.n_cell
                    for m in range(self.n_terms):
                        n = self.n_order_groups[m]
                        cm = self._apply_group_plan(
                            param[pos : pos + n], plan["orders"][m]
                        )
                        expo = expo + cm * p_reshaped[m]
                        pos += n
                    scaling = jnp.reshape(
                        jnp.broadcast_to(jnp.exp(expo), plan["full_shape"]), (-1, 1)
                    )
                    is_proc = jnp.reshape(proc_range == proc_idx, (1, -1))
                    irnorm = jnp.where(is_proc, scaling, irnorm)
            rnorms.append(irnorm)
        return jnp.concatenate(rnorms, axis=0)

    def linear_log_jacobian_table(
        self, full: bool = False
    ) -> LogLinearJacobianTable:
        nbins = sum(
            int(np.prod([a.size for a in v["axes"]]))
            for v in self.indata.channel_info.values()
            if full or not v.get("masked", False)
        )
        pm_procs = np.array(sorted(set(self.proc_idxs)), dtype=np.int32)
        proc_to_q = {int(p): q for q, p in enumerate(pm_procs)}
        max_terms = 1 + self.n_terms
        pidx = np.zeros((nbins, len(pm_procs), max_terms), dtype=np.int32)
        coeff = np.zeros((nbins, len(pm_procs), max_terms), dtype=np.float64)

        b_off = 0
        for key, v in self.indata.channel_info.items():
            if v.get("masked", False) and not full:
                continue
            nbins_ch = int(np.prod([a.size for a in v["axes"]]))
            plan = self.channel_plans.get(key)
            if plan is not None:
                full_shape = plan["full_shape"]
                cell_idx_map = np.broadcast_to(
                    self._apply_group_plan_np(
                        np.arange(self.n_cell, dtype=np.int32), plan["cell"]
                    ),
                    full_shape,
                ).reshape(-1)
                order_idx_maps = [
                    np.broadcast_to(
                        self._apply_group_plan_np(
                            np.arange(self.n_order_groups[m], dtype=np.int32),
                            plan["orders"][m],
                        ),
                        full_shape,
                    ).reshape(-1)
                    for m in range(self.n_terms)
                ]
                basis_flats = [
                    np.broadcast_to(plan["p_reshaped_np"][m], full_shape).reshape(-1)
                    for m in range(self.n_terms)
                ]
                for i, proc_idx in enumerate(self.proc_idxs):
                    q = proc_to_q[int(proc_idx)]
                    off = i * self.stride
                    pidx[b_off : b_off + nbins_ch, q, 0] = off + cell_idx_map
                    coeff[b_off : b_off + nbins_ch, q, 0] = 1.0
                    pos = off + self.n_cell
                    for m in range(self.n_terms):
                        pidx[b_off : b_off + nbins_ch, q, 1 + m] = pos + order_idx_maps[m]
                        coeff[b_off : b_off + nbins_ch, q, 1 + m] = basis_flats[m]
                        pos += self.n_order_groups[m]
            b_off += nbins_ch

        return LogLinearJacobianTable(
            covered_mask=np.ones((self.nparams,), dtype=bool),
            lin_param_idxs=np.arange(self.nparams, dtype=np.int32),
            pm_procs=pm_procs,
            pidx=pidx,
            coeff=coeff,
        )


class AxisBernsteinModel(JaxParamModel):
    """Per-(process, cell) first-order Bernstein model ``c0*(1-x) + c1*x`` via softplus."""

    @classmethod
    def parse_args(cls, indata: Any, *args: Any, **kwargs: Any) -> "AxisBernsteinModel":
        if len(args) != 4:
            raise ValueError(
                f"AxisBernsteinModel requires exactly 4 positional arguments "
                f"(channel, proc_spec, shape_axis, cell_axes) but got {len(args)}: {args}"
            )
        return cls(indata, args[0], args[1], args[2], args[3], **kwargs)

    def __init__(
        self,
        indata: Any,
        channel: str,
        proc_spec: str,
        shape_axis: str,
        cell_axes_csv: str,
        expectSignal: Optional[Sequence[tuple[str, float]]] = None,
        allowNegativeParam: bool = False,
        **kwargs: Any,
    ):
        del allowNegativeParam, kwargs
        self.indata = indata
        if expectSignal is not None:
            raise ValueError(
                "AxisBernsteinModel does not support expectSignal; "
                "set initial Bernstein coefficients via --expectSignal on another model."
            )
        if channel not in indata.channel_info:
            raise ValueError(
                f"Channel '{channel}' not found in tensor. "
                f"Available: {list(indata.channel_info.keys())}"
            )
        self.channel = channel
        channel_axes = indata.channel_info[channel]["axes"]
        axis_by_name = {a.name: a for a in channel_axes}

        if shape_axis not in axis_by_name:
            raise ValueError(
                f"Shape axis '{shape_axis}' not found in channel '{channel}'. "
                f"Available: {list(axis_by_name.keys())}"
            )

        cell_names = [n.strip() for n in cell_axes_csv.split(",")]
        for name in cell_names:
            if name not in axis_by_name:
                raise ValueError(
                    f"Cell axis '{name}' not found in channel '{channel}'. "
                    f"Available: {list(axis_by_name.keys())}"
                )
            if name == shape_axis:
                raise ValueError(
                    f"Axis '{name}' appears in both shape_axis and cell_axes."
                )
        self.cell_axis_names = set(cell_names)
        self.cell_axes = axes_in_channel_order(cell_names, channel_axes)
        self.shape_axis = shape_axis

        target_encoded = _resolve_target_procs(indata, proc_spec)
        self.proc_idxs = [int(np.where(indata.procs == p)[0][0]) for p in target_encoded]

        cell_shape = [a.size for a in self.cell_axes]
        self.n_cell = int(np.prod(cell_shape))
        self.npoi = len(self.proc_idxs) * 2 * self.n_cell
        self.npou = 0

        names = []
        for proc_encoded in target_encoded:
            proc_name = _decode_name(proc_encoded)
            for prefix in ("c0", "c1"):
                for idxs in itertools.product(*[range(s) for s in cell_shape]):
                    label = "_".join(
                        f"{a.name}{i}" for a, i in zip(self.cell_axes, idxs)
                    )
                    names.append(f"{prefix}_{proc_name}_{label}".encode("utf-8"))
        self.params = np.array(names)

        centers = np.asarray(axis_by_name[shape_axis].centers, dtype=np.float64)
        span = max(float(centers[-1] - centers[0]), 1e-6)
        x_m = (centers - centers[0]) / span
        self.x_m = jnp.asarray(x_m, dtype=indata.dtype)

        self.full_shape = tuple(a.size for a in channel_axes)
        self.cell_reshape = tuple(
            a.size if a.name in self.cell_axis_names else 1 for a in channel_axes
        )
        self.shape_reshape = tuple(
            a.size if a.name == shape_axis else 1 for a in channel_axes
        )

        self.allowNegativeParam = True
        self.is_linear = False
        _softplus_inv_1 = float(np.log(np.exp(1.0) - 1.0))
        self.xparamdefault = jnp.full((self.npoi,), _softplus_inv_1, dtype=indata.dtype)

    def compute(self, param: jax.Array, full: bool = False) -> jax.Array:
        param = jnp.asarray(param, dtype=self.indata.dtype)
        x_reshaped = jnp.reshape(self.x_m, self.shape_reshape)
        proc_range = jnp.arange(self.indata.nproc)

        rnorms = []
        for k, v in self.indata.channel_info.items():
            if v.get("masked", False) and not full:
                continue
            nbins_channel = int(np.prod([a.size for a in v["axes"]]))
            irnorm = jnp.ones((nbins_channel, self.indata.nproc), dtype=self.indata.dtype)
            if k == self.channel:
                for i, proc_idx in enumerate(self.proc_idxs):
                    c0_poi = param[i * 2 * self.n_cell : i * 2 * self.n_cell + self.n_cell]
                    c1_poi = param[
                        i * 2 * self.n_cell + self.n_cell : (i + 1) * 2 * self.n_cell
                    ]
                    c0 = jnp.reshape(jax.nn.softplus(c0_poi), self.cell_reshape)
                    c1 = jnp.reshape(jax.nn.softplus(c1_poi), self.cell_reshape)
                    scaling = jnp.reshape(
                        jnp.broadcast_to(
                            c0 * (1.0 - x_reshaped) + c1 * x_reshaped, self.full_shape
                        ),
                        (-1, 1),
                    )
                    is_proc = jnp.reshape(proc_range == proc_idx, (1, -1))
                    irnorm = jnp.where(is_proc, scaling, irnorm)
            rnorms.append(irnorm)
        return jnp.concatenate(rnorms, axis=0)


# =============================================================================
# ABCD shared layout & helpers
# =============================================================================


def _get_global_indices(indata: Any, channel_dict: dict[str, dict[str, int]]) -> np.ndarray:
    if len(channel_dict) != 1:
        raise ValueError(
            f"Each ABCD region must specify exactly one channel, got {list(channel_dict.keys())}"
        )
    ch_name, axis_sel = next(iter(channel_dict.items()))
    if ch_name not in indata.channel_info:
        raise ValueError(
            f"Channel '{ch_name}' not found. Available channels: {list(indata.channel_info.keys())}"
        )
    info = indata.channel_info[ch_name]
    axes = info["axes"]
    start = int(info["start"])
    shape = [a.size for a in axes]
    all_indices = np.arange(int(np.prod(shape)), dtype=np.int64).reshape(shape)

    slices: list[Any] = [slice(None)] * len(axes)
    for ax_name, ax_idx in axis_sel.items():
        ax_pos = next((i for i, a in enumerate(axes) if a.name == ax_name), None)
        if ax_pos is None:
            raise ValueError(
                f"Axis '{ax_name}' not found in channel '{ch_name}'. "
                f"Available axes: {[a.name for a in axes]}"
            )
        slices[ax_pos] = ax_idx
    local_indices = all_indices[tuple(slices)].reshape(-1)
    return start + local_indices


def _build_abcd_column_plan(
    indata: Any,
    proc_idx: int,
    region_channels: dict[str, dict[str, dict[str, int]]],
    active_nonfull: dict[str, bool],
    idx_map: dict[str, list[list[int]]],
    smoothing_axis: Optional[str] = None,
) -> dict[bool, Optional[list[Any]]]:
    plans: dict[bool, Optional[list[Any]]] = {}
    for full in (False, True):
        nbins = int(indata.nbinsfull if full else indata.nbins)
        active_regions = [r for r in region_channels if (full or active_nonfull[r])]
        if not active_regions:
            plans[full] = []
            continue

        by_channel: dict[str, list[tuple[str, dict[str, int]]]] = {}
        for r in active_regions:
            ch_name, axis_sel = next(iter(region_channels[r].items()))
            by_channel.setdefault(ch_name, []).append((r, axis_sel))

        ch_entries = []
        ok = True
        for ch_name, reg_list in by_channel.items():
            info = indata.channel_info[ch_name]
            axes = info["axes"]
            start, stop = int(info["start"]), int(info["stop"])
            if start < 0 or stop > nbins:
                ok = False
                break
            nd = len(axes)
            ax_names = [a.name for a in axes]
            ax_sizes = [int(a.size) for a in axes]

            sel_pos_ref = None
            cell_regions: dict[tuple[int, ...], str] = {}
            for r, axis_sel in reg_list:
                sel_pos = tuple(sorted(ax_names.index(k) for k in axis_sel))
                if sel_pos_ref is None:
                    sel_pos_ref = sel_pos
                elif sel_pos != sel_pos_ref:
                    ok = False
                    break
                key = tuple(int(axis_sel[ax_names[p]]) % ax_sizes[p] for p in sel_pos)
                if key in cell_regions:
                    ok = False
                    break
                cell_regions[key] = r
            if not ok or sel_pos_ref is None:
                break

            sel_pos = sel_pos_ref
            free_pos = [p for p in range(nd) if p not in sel_pos]
            if smoothing_axis is not None:
                smooth_pos = ax_names.index(smoothing_axis)
                if smooth_pos not in free_pos:
                    ok = False
                    break
                free_pos = [p for p in free_pos if p != smooth_pos] + [smooth_pos]

            sel_shape = tuple(ax_sizes[p] for p in sel_pos)
            free_shape = tuple(ax_sizes[p] for p in free_pos)
            src_order = list(sel_pos) + list(free_pos)
            perm = tuple(src_order.index(p) for p in range(nd))

            cell_map = (
                [
                    cell_regions.get(combo, None)
                    for combo in itertools.product(*(range(s) for s in sel_shape))
                ]
                if sel_shape
                else [cell_regions.get((), None)]
            )
            ch_entries.append((start, stop, sel_shape, free_shape, perm, cell_map))

        if not ok:
            plans[full] = None
            continue

        ch_entries.sort(key=lambda e: e[0])
        prev_stop = 0
        for e in ch_entries:
            if e[0] < prev_stop:
                ok = False
                break
            prev_stop = e[1]
        if not ok:
            plans[full] = None
            continue

        check_col = np.full(nbins, -1, dtype=np.int64)
        reg_offsets = {}
        cur = 0
        for r in active_regions:
            n_r = len(idx_map[r])
            reg_offsets[r] = (cur, n_r)
            cur += n_r
        expected_col = np.full(nbins, -1, dtype=np.int64)
        for r in active_regions:
            off, n_r = reg_offsets[r]
            for k, (b_idx, p_idx) in enumerate(idx_map[r]):
                if p_idx != proc_idx:
                    ok = False
                    break
                expected_col[b_idx] = off + k
            if not ok:
                break
        if ok:
            for start, stop, sel_shape, free_shape, perm, cell_map in ch_entries:
                cells = []
                for r in cell_map:
                    if r is None:
                        cells.append(np.full(free_shape, -1, dtype=np.int64))
                    else:
                        off, n_r = reg_offsets[r]
                        cells.append(
                            np.arange(off, off + n_r, dtype=np.int64).reshape(free_shape)
                        )
                arr = (
                    np.stack(cells, axis=0).reshape(sel_shape + free_shape)
                    if sel_shape
                    else cells[0]
                )
                if perm != tuple(range(len(perm))):
                    arr = np.transpose(arr, perm)
                check_col[start:stop] = arr.reshape(-1)
            if not np.array_equal(check_col, expected_col):
                ok = False

        plans[full] = ch_entries if ok else None
    return plans


def _assemble_abcd_rnorm(
    plan: list[Any],
    region_vals: dict[str, jax.Array],
    nbins: int,
    nproc: int,
    proc_idx: int,
    dtype: Any,
) -> jax.Array:
    """Assemble ``[nbins, nproc]`` rnorm without scatter or gather ops."""
    if not plan:
        return jnp.ones((nbins, nproc), dtype=dtype)

    segments = []
    pos = 0
    for start, stop, sel_shape, free_shape, perm, cell_map in plan:
        if start > pos:
            segments.append(jnp.ones((start - pos,), dtype=dtype))
        ones_cell = None
        cells = []
        for r in cell_map:
            if r is None:
                if ones_cell is None:
                    ones_cell = jnp.ones(free_shape, dtype=dtype)
                cells.append(ones_cell)
            else:
                cells.append(jnp.reshape(region_vals[r], free_shape))
        if sel_shape:
            block = jnp.reshape(jnp.stack(cells, axis=0), sel_shape + free_shape)
        else:
            block = cells[0]
        if perm != tuple(range(len(perm))):
            block = jnp.transpose(block, perm)
        segments.append(jnp.reshape(block, (stop - start,)))
        pos = stop
    if pos < nbins:
        segments.append(jnp.ones((nbins - pos,), dtype=dtype))

    col = segments[0] if len(segments) == 1 else jnp.concatenate(segments, axis=0)
    col = col[:, None]

    parts = []
    if proc_idx > 0:
        parts.append(jnp.ones((nbins, proc_idx), dtype=dtype))
    parts.append(col)
    if proc_idx + 1 < nproc:
        parts.append(jnp.ones((nbins, nproc - 1 - proc_idx), dtype=dtype))
    return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=1)


def _scatter_abcd_fallback(
    region_order: Sequence[str],
    region_vals: dict[str, jax.Array],
    idx_map: dict[str, list[list[int]]],
    active_nonfull: dict[str, bool],
    nbins: int,
    nproc: int,
    dtype: Any,
    full: bool,
) -> jax.Array:
    rnorm = jnp.ones((nbins, nproc), dtype=dtype)
    rows_list: list[int] = []
    cols_list: list[int] = []
    vals_list: list[jax.Array] = []
    for region in region_order:
        if full or active_nonfull[region]:
            for b, p in idx_map[region]:
                rows_list.append(b)
                cols_list.append(p)
            vals_list.append(region_vals[region])
    if rows_list:
        rows_j = jnp.asarray(rows_list, dtype=jnp.int64)
        cols_j = jnp.asarray(cols_list, dtype=jnp.int64)
        vals_j = jnp.concatenate(vals_list, axis=0)
        rnorm = rnorm.at[rows_j, cols_j].set(vals_j)
    return rnorm


def _build_param_names(
    process: str,
    ch_name: str,
    axes: Sequence[Any],
    axis_sel: dict[str, int],
) -> list[bytes]:
    all_axis_ranges = [range(a.size) for a in axes]
    names = []
    for idxs in itertools.product(*all_axis_ranges):
        skip = False
        for ax_name, ax_idx in axis_sel.items():
            ax_pos = next(i for i, a in enumerate(axes) if a.name == ax_name)
            if idxs[ax_pos] != ax_idx:
                skip = True
                break
        if skip:
            continue
        label = "_".join(f"{a.name}{i}" for a, i in zip(axes, idxs))
        names.append(f"{process}_{ch_name}_{label}".encode("utf-8"))
    return names


def resolve_params_token(token: str, indata: Any) -> tuple[np.ndarray, Optional[int]]:
    """Resolve ``params:<spec>`` into ``(initial_params, order)``.

    Supports ``params:aux:<name>``, ``params:<file.hdf5>``, and ``params:<file.npz>``.
    """
    spec = token.split(":", 1)[1]
    if spec.startswith("aux:"):
        name = spec.split(":", 1)[1]
        initial_params, order = read_initial_params(indata, name)
        if initial_params is None:
            available = sorted(getattr(indata, "auxiliary", {}))
            raise ValueError(
                f"No auxiliary bundle '{name}' in the input file. Available: {available}"
            )
        return initial_params, order

    if spec.endswith((".hdf5", ".h5")):
        import h5py

        with h5py.File(spec, mode="r") as f:
            return np.asarray(f["params"][...]), int(f["order"][()])

    d = np.load(spec)
    return np.asarray(d["params"]), int(d["order"])


def _parse_one_abcd_region(tokens: list[str], region_name: str) -> dict[str, dict[str, int]]:
    if not tokens or ":" in tokens[0]:
        raise ValueError(
            f"Expected channel name for region {region_name}, "
            f"got '{tokens[0] if tokens else '<end>'}'"
        )
    ch_name = tokens.pop(0)
    axis_sel: dict[str, int] = {}
    while tokens and ":" in tokens[0]:
        ax, val = tokens.pop(0).split(":", 1)
        axis_sel[ax] = int(val)
    return {ch_name: axis_sel}


def _chebyshev_basis(smooth_ax: Any, order: int, dtype: Any) -> jax.Array:
    x_centers = np.asarray(smooth_ax.centers, dtype=np.float64)
    edges = np.asarray(smooth_ax.edges, dtype=np.float64)
    x_min, x_max = float(edges[0]), float(edges[-1])
    x_cheby = (
        2.0 * (x_centers - x_min) / (x_max - x_min) - 1.0
        if x_max > x_min
        else np.zeros_like(x_centers)
    )
    n_smooth = smooth_ax.size
    basis = np.zeros((order + 1, n_smooth), dtype=np.float64)
    basis[0, :] = 1.0
    if order >= 1:
        basis[1, :] = x_cheby
    for k in range(2, order + 1):
        basis[k, :] = 2.0 * x_cheby * basis[k - 1, :] - basis[k - 2, :]
    return jnp.asarray(basis, dtype=dtype)


# =============================================================================
# ABCD, ExtendedABCD, SmoothABCD, SmoothExtendedABCD
# =============================================================================


class ABCD(JaxParamModel):
    """4-region ABCD background estimation model (``D = A * C / B``)."""

    def __init__(
        self,
        indata: Any,
        abcd_process: str,
        channel_A: dict[str, dict[str, int]],
        channel_B: dict[str, dict[str, int]],
        channel_C: dict[str, dict[str, int]],
        channel_D: dict[str, dict[str, int]],
        yield_correction: bool = False,
        **kwargs: Any,
    ):
        del kwargs
        self.indata = indata
        self.yield_correction = bool(yield_correction)

        proc_name = _encode_name(abcd_process)
        if proc_name not in indata.procs:
            raise ValueError(
                f"Process '{abcd_process}' not found. Available: {list(indata.procs)}"
            )
        proc_idx = int(np.where(np.asarray(indata.procs) == proc_name)[0][0])

        idx_A = _get_global_indices(indata, channel_A)
        idx_B = _get_global_indices(indata, channel_B)
        idx_C = _get_global_indices(indata, channel_C)
        idx_D = _get_global_indices(indata, channel_D)

        n = len(idx_A)
        if not (len(idx_B) == len(idx_C) == len(idx_D) == n):
            raise ValueError(
                f"All ABCD regions must have the same number of bins, got "
                f"A={len(idx_A)}, B={len(idx_B)}, C={len(idx_C)}, D={len(idx_D)}"
            )
        self.n_bins = n

        norm_proc = _norm_dense(indata)[:, proc_idx]
        mc_A = norm_proc[idx_A]
        mc_B = norm_proc[idx_B]
        mc_C = norm_proc[idx_C]
        mc_D = norm_proc[idx_D]
        mc_B_safe = jnp.where(mc_B == 0.0, 1.0, mc_B)
        mc_D_safe = jnp.where(mc_D == 0.0, 1.0, mc_D)
        self.mc_factor_D = mc_A * mc_C / (mc_B_safe * mc_D_safe)

        self._idx = {
            "A": [[int(i), proc_idx] for i in idx_A],
            "B": [[int(i), proc_idx] for i in idx_B],
            "C": [[int(i), proc_idx] for i in idx_C],
            "D": [[int(i), proc_idx] for i in idx_D],
        }
        self._active_nonfull = {
            r: bool(all(int(i) < indata.nbins for i in idxs))
            for r, idxs in zip("ABCD", [idx_A, idx_B, idx_C, idx_D])
        }
        self._proc_idx = proc_idx
        self._column_plan = _build_abcd_column_plan(
            indata,
            proc_idx,
            {"A": channel_A, "B": channel_B, "C": channel_C, "D": channel_D},
            self._active_nonfull,
            self._idx,
        )

        names = []
        for ch_dict in (channel_A, channel_B, channel_C):
            ch_name, axis_sel = next(iter(ch_dict.items()))
            ch_axes = indata.channel_info[ch_name]["axes"]
            names.extend(_build_param_names(abcd_process, ch_name, ch_axes, axis_sel))

        self.npoi = 0
        self.npou = 3 * n
        self.params = np.array(names)
        self.is_linear = False
        self.allowNegativeParam = False
        self.xparamdefault = jnp.ones((3 * n,), dtype=indata.dtype)

    @classmethod
    def parse_args(cls, indata: Any, *args: Any, **kwargs: Any) -> "ABCD":
        if len(args) < 5:
            raise ValueError(
                "ABCDModel expects: [yieldCorrection:0|1] process "
                "ch_A [ax:val ...] ch_B [ax:val ...] "
                "ch_C [ax:val ...] ch_D [ax:val ...]"
            )
        tokens = list(args)
        yield_correction = False
        if tokens and tokens[0].startswith("yieldCorrection:"):
            yield_correction = bool(int(tokens.pop(0).split(":", 1)[1]))
        process = tokens.pop(0)
        channel_A = _parse_one_abcd_region(tokens, "A")
        channel_B = _parse_one_abcd_region(tokens, "B")
        channel_C = _parse_one_abcd_region(tokens, "C")
        channel_D = _parse_one_abcd_region(tokens, "D")
        if tokens:
            raise ValueError(f"Unexpected extra arguments after channel_D: {tokens}")
        return cls(
            indata,
            process,
            channel_A,
            channel_B,
            channel_C,
            channel_D,
            yield_correction=yield_correction,
            **kwargs,
        )

    def compute(self, param: jax.Array, full: bool = False) -> jax.Array:
        param = jnp.asarray(param, dtype=self.indata.dtype)
        n = self.n_bins
        a = jnp.square(param[:n])
        b = jnp.square(param[n : 2 * n])
        c = jnp.square(param[2 * n :])

        b_safe = jnp.where(b == 0.0, 1e-10, b)
        d = a * c / b_safe
        if self.yield_correction:
            d = d * self.mc_factor_D

        nbins = int(self.indata.nbinsfull if full else self.indata.nbins)
        region_vals = {"A": a, "B": b, "C": c, "D": d}
        plan = self._column_plan[bool(full)]
        if plan is not None:
            return _assemble_abcd_rnorm(
                plan,
                region_vals,
                nbins,
                self.indata.nproc,
                self._proc_idx,
                self.indata.dtype,
            )
        return _scatter_abcd_fallback(
            ("A", "B", "C", "D"),
            region_vals,
            self._idx,
            self._active_nonfull,
            nbins,
            self.indata.nproc,
            self.indata.dtype,
            bool(full),
        )


class ExtendedABCD(JaxParamModel):
    """6-region ExtendedABCD model (``D = C * Ax * B^2 / (Bx * A^2)``)."""

    def __init__(
        self,
        indata: Any,
        abcd_process: str,
        channel_A: dict[str, dict[str, int]],
        channel_B: dict[str, dict[str, int]],
        channel_C: dict[str, dict[str, int]],
        channel_D: dict[str, dict[str, int]],
        channel_Ax: dict[str, dict[str, int]],
        channel_Bx: dict[str, dict[str, int]],
        yield_correction: bool = False,
        **kwargs: Any,
    ):
        del kwargs
        self.indata = indata
        self.yield_correction = bool(yield_correction)

        proc_name = _encode_name(abcd_process)
        if proc_name not in indata.procs:
            raise ValueError(
                f"Process '{abcd_process}' not found. Available: {list(indata.procs)}"
            )
        proc_idx = int(np.where(np.asarray(indata.procs) == proc_name)[0][0])

        idx_A = _get_global_indices(indata, channel_A)
        idx_B = _get_global_indices(indata, channel_B)
        idx_C = _get_global_indices(indata, channel_C)
        idx_D = _get_global_indices(indata, channel_D)
        idx_Ax = _get_global_indices(indata, channel_Ax)
        idx_Bx = _get_global_indices(indata, channel_Bx)

        n = len(idx_A)
        for label, idx in [
            ("B", idx_B),
            ("C", idx_C),
            ("D", idx_D),
            ("Ax", idx_Ax),
            ("Bx", idx_Bx),
        ]:
            if len(idx) != n:
                raise ValueError(
                    f"All regions must have the same number of bins; "
                    f"A={n} but {label}={len(idx)}"
                )
        self.n_bins = n

        norm_proc = _norm_dense(indata)[:, proc_idx]
        mc_A = norm_proc[idx_A]
        mc_B = norm_proc[idx_B]
        mc_C = norm_proc[idx_C]
        mc_D = norm_proc[idx_D]
        mc_Ax = norm_proc[idx_Ax]
        mc_Bx = norm_proc[idx_Bx]

        mc_A_safe = jnp.where(mc_A == 0.0, 1.0, mc_A)
        mc_Bx_safe = jnp.where(mc_Bx == 0.0, 1.0, mc_Bx)
        mc_D_safe = jnp.where(mc_D == 0.0, 1.0, mc_D)
        self.mc_factor_D = (
            mc_C * mc_Ax * jnp.square(mc_B) / (mc_Bx_safe * jnp.square(mc_A_safe) * mc_D_safe)
        )

        self._idx = {
            "A": [[int(i), proc_idx] for i in idx_A],
            "B": [[int(i), proc_idx] for i in idx_B],
            "C": [[int(i), proc_idx] for i in idx_C],
            "D": [[int(i), proc_idx] for i in idx_D],
            "Ax": [[int(i), proc_idx] for i in idx_Ax],
            "Bx": [[int(i), proc_idx] for i in idx_Bx],
        }
        self._active_nonfull = {
            r: bool(all(int(i) < indata.nbins for i in idxs))
            for r, idxs in zip(
                ["A", "B", "C", "D", "Ax", "Bx"],
                [idx_A, idx_B, idx_C, idx_D, idx_Ax, idx_Bx],
            )
        }
        self._proc_idx = proc_idx
        self._column_plan = _build_abcd_column_plan(
            indata,
            proc_idx,
            {
                "A": channel_A,
                "B": channel_B,
                "C": channel_C,
                "D": channel_D,
                "Ax": channel_Ax,
                "Bx": channel_Bx,
            },
            self._active_nonfull,
            self._idx,
        )

        names = []
        for ch_dict in (channel_A, channel_B, channel_C, channel_Ax, channel_Bx):
            ch_name, axis_sel = next(iter(ch_dict.items()))
            ch_axes = indata.channel_info[ch_name]["axes"]
            names.extend(_build_param_names(abcd_process, ch_name, ch_axes, axis_sel))

        self.npoi = 0
        self.npou = 5 * n
        self.params = np.array(names)
        self.is_linear = False
        self.allowNegativeParam = False
        self.xparamdefault = jnp.ones((5 * n,), dtype=indata.dtype)

    @classmethod
    def parse_args(cls, indata: Any, *args: Any, **kwargs: Any) -> "ExtendedABCD":
        if len(args) < 7:
            raise ValueError(
                "ExtendedABCD expects: [yieldCorrection:0|1] process "
                "ch_Ax [ax:val ...] ch_Bx [ax:val ...] "
                "ch_A [ax:val ...] ch_B [ax:val ...] "
                "ch_C [ax:val ...] ch_D [ax:val ...]"
            )
        tokens = list(args)
        yield_correction = False
        if tokens and tokens[0].startswith("yieldCorrection:"):
            yield_correction = bool(int(tokens.pop(0).split(":", 1)[1]))
        process = tokens.pop(0)
        channel_Ax = _parse_one_abcd_region(tokens, "Ax")
        channel_Bx = _parse_one_abcd_region(tokens, "Bx")
        channel_A = _parse_one_abcd_region(tokens, "A")
        channel_B = _parse_one_abcd_region(tokens, "B")
        channel_C = _parse_one_abcd_region(tokens, "C")
        channel_D = _parse_one_abcd_region(tokens, "D")
        if tokens:
            raise ValueError(f"Unexpected extra arguments after channel_D: {tokens}")
        return cls(
            indata,
            process,
            channel_A,
            channel_B,
            channel_C,
            channel_D,
            channel_Ax,
            channel_Bx,
            yield_correction=yield_correction,
            **kwargs,
        )

    def compute(self, param: jax.Array, full: bool = False) -> jax.Array:
        param = jnp.asarray(param, dtype=self.indata.dtype)
        n = self.n_bins
        a = jnp.square(param[0 * n : 1 * n])
        b = jnp.square(param[1 * n : 2 * n])
        c = jnp.square(param[2 * n : 3 * n])
        ax = jnp.square(param[3 * n : 4 * n])
        bx = jnp.square(param[4 * n :])

        a_safe = jnp.where(a == 0.0, 1e-10, a)
        bx_safe = jnp.where(bx == 0.0, 1e-10, bx)
        d = c * ax * jnp.square(b) / (bx_safe * jnp.square(a_safe))
        if self.yield_correction:
            d = d * self.mc_factor_D

        nbins = int(self.indata.nbinsfull if full else self.indata.nbins)
        region_vals = {"A": a, "B": b, "C": c, "D": d, "Ax": ax, "Bx": bx}
        plan = self._column_plan[bool(full)]
        if plan is not None:
            return _assemble_abcd_rnorm(
                plan,
                region_vals,
                nbins,
                self.indata.nproc,
                self._proc_idx,
                self.indata.dtype,
            )
        return _scatter_abcd_fallback(
            ("A", "B", "C", "D", "Ax", "Bx"),
            region_vals,
            self._idx,
            self._active_nonfull,
            nbins,
            self.indata.nproc,
            self.indata.dtype,
            bool(full),
        )


class SmoothABCD(JaxParamModel):
    """Smooth 4-region ABCD model with exponential Chebyshev polynomial along ``smoothing_axis``."""

    def __init__(
        self,
        indata: Any,
        smoothing_axis: str,
        abcd_process: str,
        channel_A: dict[str, dict[str, int]],
        channel_B: dict[str, dict[str, int]],
        channel_C: dict[str, dict[str, int]],
        channel_D: dict[str, dict[str, int]],
        order: int = 1,
        yield_correction: bool = False,
        initial_params: Optional[np.ndarray] = None,
        **kwargs: Any,
    ):
        del kwargs
        if order < 0:
            raise ValueError(
                f"SmoothABCD polynomial order must be nonnegative, got {order}"
            )
        self.indata = indata
        self.order = int(order)
        self.yield_correction = bool(yield_correction)

        proc_name = _encode_name(abcd_process)
        if proc_name not in indata.procs:
            raise ValueError(
                f"Process '{abcd_process}' not found. Available: {list(indata.procs)}"
            )
        proc_idx = int(np.where(np.asarray(indata.procs) == proc_name)[0][0])

        outer_global_indices: dict[str, list[np.ndarray]] = {}
        outer_axes_by_region: dict[str, list[Any]] = {}
        smooth_ax_A = None
        outer_axes_A = None

        for region, ch_dict in zip("ABCD", [channel_A, channel_B, channel_C, channel_D]):
            ch_name, axis_sel = next(iter(ch_dict.items()))
            axes = indata.channel_info[ch_name]["axes"]
            remaining = [a for a in axes if a.name not in axis_sel]
            smooth_ax = next((a for a in remaining if a.name == smoothing_axis), None)
            if smooth_ax is None:
                raise ValueError(
                    f"Smoothing axis '{smoothing_axis}' not found among free axes "
                    f"of channel '{ch_name}' for region {region}. "
                    f"Free axes: {[a.name for a in remaining]}"
                )
            outer_axes = [a for a in remaining if a.name != smoothing_axis]
            outer_by_name = {a.name: a for a in outer_axes}
            if len(outer_by_name) != len(outer_axes):
                raise ValueError(f"Region {region} has duplicate outer axis names")

            if region == "A":
                smooth_ax_A = smooth_ax
                outer_axes_A = outer_axes
            else:
                assert smooth_ax_A is not None and outer_axes_A is not None
                if not (
                    np.array_equal(smooth_ax.edges, smooth_ax_A.edges)
                    and np.array_equal(smooth_ax.centers, smooth_ax_A.centers)
                ):
                    raise ValueError(
                        f"Smoothing axis {smoothing_axis!r} in region {region} "
                        "has different bin edges or centers from region A"
                    )
                expected_names = [a.name for a in outer_axes_A]
                if set(outer_by_name) != set(expected_names):
                    raise ValueError(
                        f"Region {region} has outer axes {list(outer_by_name)}; "
                        f"region A has {expected_names}"
                    )
                outer_axes = [outer_by_name[name] for name in expected_names]
                for reference, axis in zip(outer_axes_A, outer_axes):
                    if axis.size != reference.size or any(
                        axis.bin(i) != reference.bin(i) for i in range(reference.size)
                    ):
                        raise ValueError(
                            f"Outer axis {axis.name!r} in region {region} "
                            "has different binning from region A"
                        )
            outer_axes_by_region[region] = outer_axes

            region_outer_indices = []
            for outer_combo in itertools.product(*[range(a.size) for a in outer_axes]):
                extended_sel = dict(axis_sel)
                for ax, idx in zip(outer_axes, outer_combo):
                    extended_sel[ax.name] = idx
                region_outer_indices.append(
                    _get_global_indices(indata, {ch_name: extended_sel})
                )
            outer_global_indices[region] = region_outer_indices

        assert smooth_ax_A is not None
        n_smooth = smooth_ax_A.size
        n_outer = len(outer_global_indices["A"])
        self.n_outer = n_outer
        self.n_smooth = n_smooth

        for region in "BCD":
            if len(outer_global_indices[region]) != n_outer:
                raise ValueError(
                    f"Region {region} has {len(outer_global_indices[region])} outer bins, "
                    f"expected {n_outer}"
                )

        self.basis = _chebyshev_basis(smooth_ax_A, self.order, indata.dtype)

        norm_proc = _norm_dense(indata)[:, proc_idx]
        mc_A = norm_proc[np.concatenate(outer_global_indices["A"])]
        mc_B = norm_proc[np.concatenate(outer_global_indices["B"])]
        mc_C = norm_proc[np.concatenate(outer_global_indices["C"])]
        mc_D = norm_proc[np.concatenate(outer_global_indices["D"])]
        mc_B_safe = jnp.where(mc_B == 0.0, 1.0, mc_B)
        mc_D_safe = jnp.where(mc_D == 0.0, 1.0, mc_D)
        self.mc_factor_D = mc_A * mc_C / (mc_B_safe * mc_D_safe)

        def _build_scatter_idx(region_outer_idx: list[np.ndarray]) -> list[list[int]]:
            return [
                [int(region_outer_idx[m][s]), proc_idx]
                for m in range(n_outer)
                for s in range(n_smooth)
            ]

        self._idx = {r: _build_scatter_idx(outer_global_indices[r]) for r in "ABCD"}
        self._active_nonfull = {
            r: bool(
                all(
                    int(outer_global_indices[r][m][s]) < indata.nbins
                    for m in range(n_outer)
                    for s in range(n_smooth)
                )
            )
            for r in "ABCD"
        }
        self._proc_idx = proc_idx
        self._column_plan = _build_abcd_column_plan(
            indata,
            proc_idx,
            {"A": channel_A, "B": channel_B, "C": channel_C, "D": channel_D},
            self._active_nonfull,
            self._idx,
            smoothing_axis=smoothing_axis,
        )

        names = []
        for region, ch_dict in zip("ABC", [channel_A, channel_B, channel_C]):
            ch_name, _ = next(iter(ch_dict.items()))
            outer_axes = outer_axes_by_region[region]
            combos = list(itertools.product(*[range(a.size) for a in outer_axes])) or [()]
            for outer_combo in combos:
                outer_label = (
                    "_".join(f"{a.name}{i}" for a, i in zip(outer_axes, outer_combo))
                    if outer_axes
                    else "outer0"
                )
                for k in range(self.order + 1):
                    names.append(
                        f"{abcd_process}_{ch_name}_{region}_{outer_label}_poly{k}".encode(
                            "utf-8"
                        )
                    )

        self.npoi = 0
        self.npou = 3 * n_outer * (self.order + 1)
        self.params = np.array(names)
        self.is_linear = False
        self.allowNegativeParam = False

        if initial_params is None:
            self.xparamdefault = jnp.zeros((self.nparams,), dtype=indata.dtype)
        else:
            init_arr = np.asarray(initial_params)
            expected_shape = (self.nparams,)
            if init_arr.shape != expected_shape:
                raise ValueError(
                    f"Initial SmoothABCD params have shape {init_arr.shape}; "
                    f"expected {expected_shape}."
                )
            self.xparamdefault = jnp.asarray(init_arr, dtype=indata.dtype)

    @classmethod
    def parse_args(cls, indata: Any, *args: Any, **kwargs: Any) -> "SmoothABCD":
        if len(args) < 6:
            raise ValueError(
                "SmoothABCD expects: axis [order:N | params:<src>] [yieldCorrection:0|1] process "
                "ch_A [ax:val ...] ch_B [ax:val ...] ch_C [ax:val ...] ch_D [ax:val ...]"
            )
        tokens = list(args)
        smoothing_axis = tokens.pop(0)

        order = 1
        initial_params = None
        if tokens and tokens[0].startswith("params:"):
            initial_params, params_order = resolve_params_token(tokens.pop(0), indata)
            if params_order is not None:
                order = params_order
        elif tokens and tokens[0].startswith("order:"):
            order = int(tokens.pop(0).split(":", 1)[1])
        if tokens and tokens[0].startswith(("order:", "params:")):
            raise ValueError(
                "SmoothABCD: specify either order:N or params:<src>, not both"
            )

        yield_correction = False
        if tokens and tokens[0].startswith("yieldCorrection:"):
            yield_correction = bool(int(tokens.pop(0).split(":", 1)[1]))

        if not tokens:
            raise ValueError("SmoothABCD: expected process name after axis/order")
        process = tokens.pop(0)

        channel_A = _parse_one_abcd_region(tokens, "A")
        channel_B = _parse_one_abcd_region(tokens, "B")
        channel_C = _parse_one_abcd_region(tokens, "C")
        channel_D = _parse_one_abcd_region(tokens, "D")
        if tokens:
            raise ValueError(f"Unexpected extra arguments after channel_D: {tokens}")

        return cls(
            indata,
            smoothing_axis,
            process,
            channel_A,
            channel_B,
            channel_C,
            channel_D,
            order=order,
            yield_correction=yield_correction,
            initial_params=initial_params,
            **kwargs,
        )

    def compute(self, param: jax.Array, full: bool = False) -> jax.Array:
        param = jnp.asarray(param, dtype=self.indata.dtype)
        params_all = jnp.reshape(param, (3 * self.n_outer, self.order + 1))
        vals_all = jnp.reshape(
            jnp.exp(jnp.matmul(params_all, self.basis)),
            (3, self.n_outer * self.n_smooth),
        )
        a_flat, b_flat, c_flat = vals_all[0], vals_all[1], vals_all[2]
        b_safe = jnp.where(b_flat == 0.0, 1e-10, b_flat)
        d_flat = a_flat * c_flat / b_safe
        if self.yield_correction:
            d_flat = d_flat * self.mc_factor_D

        nbins = int(self.indata.nbinsfull if full else self.indata.nbins)
        region_vals = {"A": a_flat, "B": b_flat, "C": c_flat, "D": d_flat}
        plan = self._column_plan[bool(full)]
        if plan is not None:
            return _assemble_abcd_rnorm(
                plan,
                region_vals,
                nbins,
                self.indata.nproc,
                self._proc_idx,
                self.indata.dtype,
            )
        return _scatter_abcd_fallback(
            ("A", "B", "C", "D"),
            region_vals,
            self._idx,
            self._active_nonfull,
            nbins,
            self.indata.nproc,
            self.indata.dtype,
            bool(full),
        )

    def linear_log_jacobian_table(
        self, full: bool = False
    ) -> LogLinearJacobianTable:
        nbins = int(self.indata.nbinsfull if full else self.indata.nbins)
        n_ord = self.order + 1
        basis_np = np.asarray(self.basis, dtype=np.float64)
        max_terms = 3 * n_ord
        pidx = np.zeros((nbins, 1, max_terms), dtype=np.int32)
        coeff = np.zeros((nbins, 1, max_terms), dtype=np.float64)

        m_idx = np.repeat(np.arange(self.n_outer, dtype=np.int32), self.n_smooth)
        s_idx = np.tile(np.arange(self.n_smooth, dtype=np.int32), self.n_outer)
        k_arr = np.arange(n_ord, dtype=np.int32)
        c_vals = basis_np[:, s_idx].T  # (n_outer * n_smooth, n_ord)

        for r_name, r_block in (("A", 0), ("B", 1), ("C", 2)):
            if full or self._active_nonfull[r_name]:
                bins_r = np.array([bp[0] for bp in self._idx[r_name]], dtype=np.int32)
                p_base = ((r_block * self.n_outer + m_idx) * n_ord)[:, None] + k_arr[None, :]
                pidx[bins_r, 0, :] = 0
                coeff[bins_r, 0, :] = 0.0
                pidx[bins_r, 0, :n_ord] = p_base
                coeff[bins_r, 0, :n_ord] = c_vals

        if full or self._active_nonfull["D"]:
            bins_d = np.array([bp[0] for bp in self._idx["D"]], dtype=np.int32)
            pidx[bins_d, 0, :] = 0
            coeff[bins_d, 0, :] = 0.0
            for slot_i, (r_block, sign) in enumerate(((0, 1.0), (1, -1.0), (2, 1.0))):
                p_base = ((r_block * self.n_outer + m_idx) * n_ord)[:, None] + k_arr[None, :]
                pidx[bins_d, 0, slot_i * n_ord : (slot_i + 1) * n_ord] = p_base
                coeff[bins_d, 0, slot_i * n_ord : (slot_i + 1) * n_ord] = sign * c_vals

        return LogLinearJacobianTable(
            covered_mask=np.ones((self.nparams,), dtype=bool),
            lin_param_idxs=np.arange(self.nparams, dtype=np.int32),
            pm_procs=np.array([self._proc_idx], dtype=np.int32),
            pidx=pidx,
            coeff=coeff,
        )


class SmoothExtendedABCD(JaxParamModel):
    """Smooth 6-region ExtendedABCD model with exponential Chebyshev basis."""

    def __init__(
        self,
        indata: Any,
        smoothing_axis: str,
        abcd_process: str,
        channel_A: dict[str, dict[str, int]],
        channel_B: dict[str, dict[str, int]],
        channel_C: dict[str, dict[str, int]],
        channel_D: dict[str, dict[str, int]],
        channel_Ax: dict[str, dict[str, int]],
        channel_Bx: dict[str, dict[str, int]],
        order: int = 1,
        initial_params: Optional[np.ndarray] = None,
        yield_correction: bool = False,
        **kwargs: Any,
    ):
        del kwargs
        self.indata = indata
        self.order = int(order)
        self.yield_correction = bool(yield_correction)

        proc_name = _encode_name(abcd_process)
        if proc_name not in indata.procs:
            raise ValueError(
                f"Process '{abcd_process}' not found. Available: {list(indata.procs)}"
            )
        proc_idx = int(np.where(np.asarray(indata.procs) == proc_name)[0][0])

        all_regions = ["A", "B", "C", "D", "Ax", "Bx"]
        all_channels = [
            channel_A,
            channel_B,
            channel_C,
            channel_D,
            channel_Ax,
            channel_Bx,
        ]
        outer_global_indices: dict[str, list[np.ndarray]] = {}
        outer_axes_by_region: dict[str, list[Any]] = {}
        smooth_size: Optional[int] = None

        for region, ch_dict in zip(all_regions, all_channels):
            ch_name, axis_sel = next(iter(ch_dict.items()))
            axes = indata.channel_info[ch_name]["axes"]
            remaining = [a for a in axes if a.name not in axis_sel]
            smooth_ax = next((a for a in remaining if a.name == smoothing_axis), None)
            if smooth_ax is None:
                raise ValueError(
                    f"Smoothing axis '{smoothing_axis}' not found among free axes "
                    f"of channel '{ch_name}' for region {region}. "
                    f"Free axes: {[a.name for a in remaining]}"
                )
            n_smooth = smooth_ax.size
            if smooth_size is None:
                smooth_size = n_smooth
            elif smooth_size != n_smooth:
                raise ValueError(
                    f"Smoothing axis '{smoothing_axis}' has inconsistent size: "
                    f"expected {smooth_size}, got {n_smooth} in region {region}"
                )

            outer_axes = [a for a in remaining if a.name != smoothing_axis]
            outer_axes_by_region[region] = outer_axes

            region_outer_indices = []
            for outer_combo in itertools.product(*[range(a.size) for a in outer_axes]):
                extended_sel = dict(axis_sel)
                for ax, idx in zip(outer_axes, outer_combo):
                    extended_sel[ax.name] = idx
                region_outer_indices.append(
                    _get_global_indices(indata, {ch_name: extended_sel})
                )
            outer_global_indices[region] = region_outer_indices

        assert smooth_size is not None
        n_smooth = smooth_size
        n_outer = len(outer_global_indices["A"])
        self.n_outer = n_outer
        self.n_smooth = n_smooth

        for region in ["B", "C", "D", "Ax", "Bx"]:
            if len(outer_global_indices[region]) != n_outer:
                raise ValueError(
                    f"Region {region} has {len(outer_global_indices[region])} outer bins, "
                    f"expected {n_outer}"
                )

        ch_name_A, _ = next(iter(channel_A.items()))
        smooth_ax_A = next(
            a for a in indata.channel_info[ch_name_A]["axes"] if a.name == smoothing_axis
        )
        self.basis = _chebyshev_basis(smooth_ax_A, self.order, indata.dtype)

        norm_proc = _norm_dense(indata)[:, proc_idx]
        mc_A = norm_proc[np.concatenate(outer_global_indices["A"])]
        mc_B = norm_proc[np.concatenate(outer_global_indices["B"])]
        mc_C = norm_proc[np.concatenate(outer_global_indices["C"])]
        mc_D = norm_proc[np.concatenate(outer_global_indices["D"])]
        mc_Ax = norm_proc[np.concatenate(outer_global_indices["Ax"])]
        mc_Bx = norm_proc[np.concatenate(outer_global_indices["Bx"])]

        mc_A_safe = jnp.where(mc_A == 0.0, 1.0, mc_A)
        mc_Bx_safe = jnp.where(mc_Bx == 0.0, 1.0, mc_Bx)
        mc_D_safe = jnp.where(mc_D == 0.0, 1.0, mc_D)
        self.mc_factor_D = (
            mc_C * mc_Ax * jnp.square(mc_B) / (mc_Bx_safe * jnp.square(mc_A_safe) * mc_D_safe)
        )

        def _build_scatter_idx(region_outer_idx: list[np.ndarray]) -> list[list[int]]:
            return [
                [int(region_outer_idx[m][s]), proc_idx]
                for m in range(n_outer)
                for s in range(n_smooth)
            ]

        self._idx = {r: _build_scatter_idx(outer_global_indices[r]) for r in all_regions}
        self._active_nonfull = {
            r: bool(
                all(
                    int(outer_global_indices[r][m][s]) < indata.nbins
                    for m in range(n_outer)
                    for s in range(n_smooth)
                )
            )
            for r in all_regions
        }
        self._proc_idx = proc_idx
        self._column_plan = _build_abcd_column_plan(
            indata,
            proc_idx,
            {
                "A": channel_A,
                "B": channel_B,
                "C": channel_C,
                "D": channel_D,
                "Ax": channel_Ax,
                "Bx": channel_Bx,
            },
            self._active_nonfull,
            self._idx,
            smoothing_axis=smoothing_axis,
        )

        free_regions = ["A", "B", "C", "Ax", "Bx"]
        free_channels = [channel_A, channel_B, channel_C, channel_Ax, channel_Bx]
        names = []
        for region, ch_dict in zip(free_regions, free_channels):
            ch_name, _ = next(iter(ch_dict.items()))
            outer_axes = outer_axes_by_region[region]
            combos = list(itertools.product(*[range(a.size) for a in outer_axes])) or [()]
            for outer_combo in combos:
                outer_label = (
                    "_".join(f"{a.name}{i}" for a, i in zip(outer_axes, outer_combo))
                    if outer_axes
                    else "outer0"
                )
                for k in range(self.order + 1):
                    names.append(
                        f"{abcd_process}_{ch_name}_{region}_{outer_label}_poly{k}".encode(
                            "utf-8"
                        )
                    )

        self.npoi = 0
        self.npou = 5 * n_outer * (self.order + 1)
        self.params = np.array(names)
        self.is_linear = False
        self.allowNegativeParam = False

        if initial_params is not None:
            init = np.asarray(initial_params, dtype=np.float64)
            if init.shape != (self.nparams,):
                raise ValueError(
                    f"initial_params shape {init.shape} != expected ({self.nparams},) "
                    f"= 5 * n_outer({n_outer}) * (order+1)({self.order+1})"
                )
            self.xparamdefault = jnp.asarray(init, dtype=indata.dtype)
        else:
            self.xparamdefault = jnp.zeros((self.nparams,), dtype=indata.dtype)

    @classmethod
    def parse_args(cls, indata: Any, *args: Any, **kwargs: Any) -> "SmoothExtendedABCD":
        if len(args) < 8:
            raise ValueError(
                "SmoothExtendedABCD expects: axis [params:file.hdf5] [order:N] "
                "[yieldCorrection:0|1] process "
                "ch_Ax [ax:val ...] ch_Bx [ax:val ...] "
                "ch_A [ax:val ...] ch_B [ax:val ...] "
                "ch_C [ax:val ...] ch_D [ax:val ...]"
            )
        tokens = list(args)
        smoothing_axis = tokens.pop(0)

        initial_params = None
        order = 1
        if tokens and tokens[0].startswith("params:"):
            initial_params, params_order = resolve_params_token(tokens.pop(0), indata)
            if params_order is not None:
                order = params_order
        elif tokens and tokens[0].startswith("order:"):
            order = int(tokens.pop(0).split(":", 1)[1])

        yield_correction = False
        if tokens and tokens[0].startswith("yieldCorrection:"):
            yield_correction = bool(int(tokens.pop(0).split(":", 1)[1]))

        if not tokens:
            raise ValueError(
                "SmoothExtendedABCD: expected process name after axis/params/order"
            )
        process = tokens.pop(0)

        channel_Ax = _parse_one_abcd_region(tokens, "Ax")
        channel_Bx = _parse_one_abcd_region(tokens, "Bx")
        channel_A = _parse_one_abcd_region(tokens, "A")
        channel_B = _parse_one_abcd_region(tokens, "B")
        channel_C = _parse_one_abcd_region(tokens, "C")
        channel_D = _parse_one_abcd_region(tokens, "D")
        if tokens:
            raise ValueError(f"Unexpected extra arguments after channel_D: {tokens}")

        return cls(
            indata,
            smoothing_axis,
            process,
            channel_A,
            channel_B,
            channel_C,
            channel_D,
            channel_Ax,
            channel_Bx,
            order=order,
            initial_params=initial_params,
            yield_correction=yield_correction,
            **kwargs,
        )

    def compute(self, param: jax.Array, full: bool = False) -> jax.Array:
        param = jnp.asarray(param, dtype=self.indata.dtype)
        params_all = jnp.reshape(param, (5 * self.n_outer, self.order + 1))
        vals_all = jnp.reshape(
            jnp.exp(jnp.matmul(params_all, self.basis)),
            (5, self.n_outer * self.n_smooth),
        )
        a_flat, b_flat, c_flat, ax_flat, bx_flat = (
            vals_all[0],
            vals_all[1],
            vals_all[2],
            vals_all[3],
            vals_all[4],
        )
        a_safe = jnp.where(a_flat == 0.0, 1e-10, a_flat)
        bx_safe = jnp.where(bx_flat == 0.0, 1e-10, bx_flat)
        d_flat = c_flat * ax_flat * jnp.square(b_flat) / (bx_safe * jnp.square(a_safe))
        if self.yield_correction:
            d_flat = d_flat * self.mc_factor_D

        nbins = int(self.indata.nbinsfull if full else self.indata.nbins)
        region_vals = {
            "A": a_flat,
            "B": b_flat,
            "C": c_flat,
            "D": d_flat,
            "Ax": ax_flat,
            "Bx": bx_flat,
        }
        plan = self._column_plan[bool(full)]
        if plan is not None:
            return _assemble_abcd_rnorm(
                plan,
                region_vals,
                nbins,
                self.indata.nproc,
                self._proc_idx,
                self.indata.dtype,
            )
        return _scatter_abcd_fallback(
            ("A", "B", "C", "D", "Ax", "Bx"),
            region_vals,
            self._idx,
            self._active_nonfull,
            nbins,
            self.indata.nproc,
            self.indata.dtype,
            bool(full),
        )

    def linear_log_jacobian_table(
        self, full: bool = False
    ) -> LogLinearJacobianTable:
        nbins = int(self.indata.nbinsfull if full else self.indata.nbins)
        n_ord = self.order + 1
        basis_np = np.asarray(self.basis, dtype=np.float64)
        max_terms = 5 * n_ord
        pidx = np.zeros((nbins, 1, max_terms), dtype=np.int32)
        coeff = np.zeros((nbins, 1, max_terms), dtype=np.float64)

        m_idx = np.repeat(np.arange(self.n_outer, dtype=np.int32), self.n_smooth)
        s_idx = np.tile(np.arange(self.n_smooth, dtype=np.int32), self.n_outer)
        k_arr = np.arange(n_ord, dtype=np.int32)
        c_vals = basis_np[:, s_idx].T  # (n_outer * n_smooth, n_ord)

        for r_name, r_block in (("A", 0), ("B", 1), ("C", 2), ("Ax", 3), ("Bx", 4)):
            if full or self._active_nonfull[r_name]:
                bins_r = np.array([bp[0] for bp in self._idx[r_name]], dtype=np.int32)
                p_base = ((r_block * self.n_outer + m_idx) * n_ord)[:, None] + k_arr[None, :]
                pidx[bins_r, 0, :] = 0
                coeff[bins_r, 0, :] = 0.0
                pidx[bins_r, 0, :n_ord] = p_base
                coeff[bins_r, 0, :n_ord] = c_vals

        if full or self._active_nonfull["D"]:
            bins_d = np.array([bp[0] for bp in self._idx["D"]], dtype=np.int32)
            pidx[bins_d, 0, :] = 0
            coeff[bins_d, 0, :] = 0.0
            for slot_i, (r_block, sign) in enumerate(
                ((0, -2.0), (1, 2.0), (2, 1.0), (3, 1.0), (4, -1.0))
            ):
                p_base = ((r_block * self.n_outer + m_idx) * n_ord)[:, None] + k_arr[None, :]
                pidx[bins_d, 0, slot_i * n_ord : (slot_i + 1) * n_ord] = p_base
                coeff[bins_d, 0, slot_i * n_ord : (slot_i + 1) * n_ord] = sign * c_vals

        return LogLinearJacobianTable(
            covered_mask=np.ones((self.nparams,), dtype=bool),
            lin_param_idxs=np.arange(self.nparams, dtype=np.int32),
            pm_procs=np.array([self._proc_idx], dtype=np.int32),
            pidx=pidx,
            coeff=coeff,
        )


# =============================================================================
# IsoMT wrappers: ABCDIsoMT, ExtendedABCDIsoMT, SmoothABCDIsoMT, SmoothExtendedABCDIsoMT
# =============================================================================


def _isomtmt_regions(indata: Any, channel_name: str) -> tuple[int, int, int]:
    axes = indata.channel_info[channel_name]["axes"]
    mt_ax = next((a for a in axes if a.name == "mt"), None)
    if mt_ax is None:
        raise ValueError(
            f"Channel '{channel_name}' has no axis named 'mt'. "
            f"Available axes: {[a.name for a in axes]}"
        )
    if next((a for a in axes if a.name == "relIso"), None) is None:
        raise ValueError(
            f"Channel '{channel_name}' has no axis named 'relIso'. "
            f"Available axes: {[a.name for a in axes]}"
        )
    return mt_ax.size - 1, mt_ax.size - 2, mt_ax.size - 3


def _pop_yield_correction(tokens: list[str]) -> bool:
    if tokens and tokens[0].startswith("yieldCorrection:"):
        return bool(int(tokens.pop(0).split(":", 1)[1]))
    return False


def _parse_isomtmt_args(tokens: list[str]) -> tuple[int, str, str, bool]:
    order = 1
    if tokens and tokens[0].startswith("order:"):
        order = int(tokens.pop(0).split(":", 1)[1])
    yield_correction = _pop_yield_correction(tokens)
    if len(tokens) < 2:
        raise ValueError("Expected <process> <channel>")
    process = tokens.pop(0)
    channel = tokens.pop(0)
    if tokens:
        raise ValueError(f"Unexpected extra arguments: {tokens}")
    return order, process, channel, yield_correction


def _parse_isomtmt_args_with_params(
    tokens: list[str], indata: Any, model_name: str
) -> tuple[int, str, str, Optional[np.ndarray], bool]:
    params_token = None
    order: Optional[int] = None
    if tokens and tokens[0].startswith("params:"):
        params_token = tokens.pop(0)
    elif tokens and tokens[0].startswith("order:"):
        order = int(tokens.pop(0).split(":", 1)[1])
    yield_correction = _pop_yield_correction(tokens)
    if len(tokens) < 2:
        raise ValueError("Expected <process> <channel>")
    process = tokens.pop(0)
    channel = tokens.pop(0)
    if tokens:
        raise ValueError(f"Unexpected extra arguments: {tokens}")

    initial_params: Optional[np.ndarray] = None
    if params_token is not None:
        initial_params, order = resolve_params_token(params_token, indata)
    elif order is None:
        aux_name = initial_params_name(model_name, process, channel)
        initial_params, order = read_initial_params(indata, aux_name)
        if initial_params is not None:
            logger.info(
                f"Using initial parameters from auxiliary bundle '{aux_name}' "
                f"of the input file (order {order})"
            )
    return (
        order if order is not None else 1,
        process,
        channel,
        initial_params,
        yield_correction,
    )


class ABCDIsoMT(ABCD):
    """ABCD in the ``(mt x relIso)`` plane for a single channel."""

    def __init__(self, indata: Any, abcd_process: str, channel_name: str, **kwargs: Any):
        mt_s, mt_sb, _ = _isomtmt_regions(indata, channel_name)
        if mt_sb < 0:
            raise ValueError(f"Channel '{channel_name}' mt axis has fewer than 2 bins")
        channel_A = {channel_name: {"relIso": 1, "mt": mt_sb}}
        channel_B = {channel_name: {"relIso": 0, "mt": mt_sb}}
        channel_C = {channel_name: {"relIso": 1, "mt": mt_s}}
        channel_D = {channel_name: {"relIso": 0, "mt": mt_s}}
        super().__init__(
            indata, abcd_process, channel_A, channel_B, channel_C, channel_D, **kwargs
        )

    @classmethod
    def parse_args(cls, indata: Any, *args: Any, **kwargs: Any) -> "ABCDIsoMT":
        tokens = list(args)
        yield_correction = _pop_yield_correction(tokens)
        if len(tokens) < 2:
            raise ValueError(
                "ABCDIsoMT expects: [yieldCorrection:0|1] <process> <channel>"
            )
        process, channel = tokens[0], tokens[1]
        if len(tokens) > 2:
            raise ValueError(f"Unexpected extra arguments: {tokens[2:]}")
        return cls(
            indata, process, channel, yield_correction=yield_correction, **kwargs
        )


class ExtendedABCDIsoMT(ExtendedABCD):
    """ExtendedABCD in the ``(mt x relIso)`` plane for a single channel."""

    def __init__(self, indata: Any, abcd_process: str, channel_name: str, **kwargs: Any):
        mt_s, mt_sb, mt_xsb = _isomtmt_regions(indata, channel_name)
        if mt_xsb < 0:
            raise ValueError(f"Channel '{channel_name}' mt axis has fewer than 3 bins")
        channel_Ax = {channel_name: {"relIso": 1, "mt": mt_xsb}}
        channel_Bx = {channel_name: {"relIso": 0, "mt": mt_xsb}}
        channel_A = {channel_name: {"relIso": 1, "mt": mt_sb}}
        channel_B = {channel_name: {"relIso": 0, "mt": mt_sb}}
        channel_C = {channel_name: {"relIso": 1, "mt": mt_s}}
        channel_D = {channel_name: {"relIso": 0, "mt": mt_s}}
        super().__init__(
            indata,
            abcd_process,
            channel_A,
            channel_B,
            channel_C,
            channel_D,
            channel_Ax,
            channel_Bx,
            **kwargs,
        )

    @classmethod
    def parse_args(cls, indata: Any, *args: Any, **kwargs: Any) -> "ExtendedABCDIsoMT":
        tokens = list(args)
        yield_correction = _pop_yield_correction(tokens)
        if len(tokens) < 2:
            raise ValueError(
                "ExtendedABCDIsoMT expects: [yieldCorrection:0|1] <process> <channel>"
            )
        process, channel = tokens[0], tokens[1]
        if len(tokens) > 2:
            raise ValueError(f"Unexpected extra arguments: {tokens[2:]}")
        return cls(
            indata, process, channel, yield_correction=yield_correction, **kwargs
        )


class SmoothABCDIsoMT(SmoothABCD):
    """SmoothABCD in ``(mt x relIso)``, smoothed along ``pt``."""

    def __init__(
        self,
        indata: Any,
        abcd_process: str,
        channel_name: str,
        order: int = 1,
        **kwargs: Any,
    ):
        mt_s, mt_sb, _ = _isomtmt_regions(indata, channel_name)
        if mt_sb < 0:
            raise ValueError(f"Channel '{channel_name}' mt axis has fewer than 2 bins")
        channel_A = {channel_name: {"relIso": 1, "mt": mt_sb}}
        channel_B = {channel_name: {"relIso": 0, "mt": mt_sb}}
        channel_C = {channel_name: {"relIso": 1, "mt": mt_s}}
        channel_D = {channel_name: {"relIso": 0, "mt": mt_s}}
        super().__init__(
            indata,
            "pt",
            abcd_process,
            channel_A,
            channel_B,
            channel_C,
            channel_D,
            order=order,
            **kwargs,
        )

    @classmethod
    def parse_args(cls, indata: Any, *args: Any, **kwargs: Any) -> "SmoothABCDIsoMT":
        tokens = list(args)
        order, process, channel, yield_correction = _parse_isomtmt_args(tokens)
        return cls(
            indata,
            process,
            channel,
            order=order,
            yield_correction=yield_correction,
            **kwargs,
        )


class SmoothExtendedABCDIsoMT(SmoothExtendedABCD):
    """SmoothExtendedABCD in ``(mt x relIso)``, smoothed along ``pt``."""

    def __init__(
        self,
        indata: Any,
        abcd_process: str,
        channel_name: str,
        order: int = 1,
        **kwargs: Any,
    ):
        mt_s, mt_sb, mt_xsb = _isomtmt_regions(indata, channel_name)
        if mt_xsb < 0:
            raise ValueError(f"Channel '{channel_name}' mt axis has fewer than 3 bins")
        channel_Ax = {channel_name: {"relIso": 1, "mt": mt_xsb}}
        channel_Bx = {channel_name: {"relIso": 0, "mt": mt_xsb}}
        channel_A = {channel_name: {"relIso": 1, "mt": mt_sb}}
        channel_B = {channel_name: {"relIso": 0, "mt": mt_sb}}
        channel_C = {channel_name: {"relIso": 1, "mt": mt_s}}
        channel_D = {channel_name: {"relIso": 0, "mt": mt_s}}
        super().__init__(
            indata,
            "pt",
            abcd_process,
            channel_A,
            channel_B,
            channel_C,
            channel_D,
            channel_Ax,
            channel_Bx,
            order=order,
            **kwargs,
        )

    @classmethod
    def parse_args(
        cls, indata: Any, *args: Any, **kwargs: Any
    ) -> "SmoothExtendedABCDIsoMT":
        tokens = list(args)
        (
            order,
            process,
            channel,
            initial_params,
            yield_correction,
        ) = _parse_isomtmt_args_with_params(tokens, indata, cls.__name__)
        return cls(
            indata,
            process,
            channel,
            order=order,
            initial_params=initial_params,
            yield_correction=yield_correction,
            **kwargs,
        )


# =============================================================================
# Model registry & loaders (1:1 with rabbit.param_models.helpers)
# =============================================================================


BASELINE_MODELS: dict[str, type[JaxParamModel]] = {
    "Ones": Ones,
    "Mu": Mu,
    "SharedMu": SharedMu,
    "Mixture": Mixture,
    "AxisNormModel": AxisNormModel,
    "AxisExpModel": AxisExpModel,
    "AxisExpPolyModel": AxisExpPolyModel,
    "AxisBernsteinModel": AxisBernsteinModel,
    "ABCD": ABCD,
    "ExtendedABCD": ExtendedABCD,
    "SmoothABCD": SmoothABCD,
    "SmoothExtendedABCD": SmoothExtendedABCD,
    "ABCDIsoMT": ABCDIsoMT,
    "ExtendedABCDIsoMT": ExtendedABCDIsoMT,
    "SmoothABCDIsoMT": SmoothABCDIsoMT,
    "SmoothExtendedABCDIsoMT": SmoothExtendedABCDIsoMT,
}


def load_model(name: str, indata: Any, *args: Any, **kwargs: Any) -> JaxParamModel:
    """Instantiate a baseline or dotted-path param model from CLI tokens."""
    if "." in name:
        parts = name.split(".")
        module = importlib.import_module(".".join(parts[:-1]))
        cls = getattr(module, parts[-1], None)
        if cls is None:
            raise AttributeError(
                f"Class '{parts[-1]}' not found in module '{'.'.join(parts[:-1])}'."
            )
    else:
        if name not in BASELINE_MODELS:
            raise ValueError(
                f"Class {name} not found, available classes are {BASELINE_MODELS.keys()}"
            )
        cls = BASELINE_MODELS[name]
    return cls.parse_args(indata, *args, **kwargs)


def load_models(
    specs: Sequence[Sequence[str]], indata: Any, **kwargs: Any
) -> JaxParamModel:
    """Load one or more param model specs, composing them if multiple."""
    models = [load_model(spec[0], indata, *spec[1:], **kwargs) for spec in specs]
    if len(models) == 1:
        return models[0]
    return CompositeParamModel(models)


__all__ = [
    "LogLinearJacobianTable",
    "JaxParamModel",
    "ParamModel",
    "CompositeParamModel",
    "Ones",
    "Mu",
    "SharedMu",
    "Mixture",
    "SaturatedProjectModel",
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
    "BASELINE_MODELS",
    "axes_in_channel_order",
    "compute_batched",
    "resolve_params_token",
    "load_model",
    "load_models",
]
