"""Verus-Verified FP64 JAX Profile-Likelihood Fitter (`JaxFitter`) — 1:1 replacement for `WMass/rabbit`.

ZERO TensorFlow dependency (`jax_enable_x64=True`).
Core statistical, morphing, Barlow-Beeston, constraint, and impact formulas are
generated directly from the Verus-verified SSA IR (`verus/` -> `_verified_kernels.py`).
"""

from __future__ import annotations

import logging
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional, Sequence

# Configure JAX/XLA memory defaults BEFORE importing jax so multi-GB tensors
# are never baked into compiled XLA executables, upfront BFC preallocation
# does not starve CUDA driver memory during CUBIN loading, and GPU GEMM
# autotuning does not allocate multi-GB redzone copies of logk/logk_folds.
os.environ.setdefault("JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS", "1")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
if "xla_gpu_autotune_level" not in os.environ.get("XLA_FLAGS", ""):
    _cur_xla = os.environ.get("XLA_FLAGS", "").strip()
    os.environ["XLA_FLAGS"] = (f"{_cur_xla} --xla_gpu_autotune_level=0").strip()

import h5py
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import scipy.optimize
from scipy.stats import norm as scipy_norm

from . import _verified_dispatch as _vd
from . import _verified_kernels as _vk
from .bbstat import JaxBinByBinStat
from .constraints import (
    Constraint,
    face_held_covariance,
    face_held_impacts,
    solve_trust_constr,
    validate_minimizer_method,
)
from .diagnostics import (
    JaxBlinding,
    check_limit_covariance,
    check_profile_unblinded,
    chi2_fit_response,
    chi2_pseudo_inverse,
    compute_fit_response_terms_jax,
    compute_gaussian_limit,
    compute_likelihood_limit,
    saturated_snapshot_path,
)
from .io_and_aux import (
    JaxFitInputData,
    SparseTensorData,
    build_jax_external_terms,
    compute_external_nll,
)
from .mcstat import (
    _bound_fold_deviation,
    build_mcstat_M,
    check_pd_convergence,
    compute_mcstat_bb_compensator,
    continuous_m_penalty,
    jackknife_weights,
    kfold_jackknife_nll,
    mcstat_bb_noise_scales,
    mcstat_split_meat,
    minimize_with_mcstat_warmstart,
    opt_out_low_kstat_fold_templates,
    sandwich_covariance,
    share_noisy_fold_templates,
    split_halves,
)
from .param_models import (
    CompositeParamModel,
    JaxParamModel,
    SaturatedProjectModel,
    load_model,
    load_models,
)

logger = logging.getLogger(__name__)

RESTART_MIN_IMPROVEMENT = 1e-9


def _default_options(**overrides: Any) -> SimpleNamespace:
    defaults = dict(
        earlyStopping=20,
        stallRelTol=0.0,
        maxRestarts=-1,
        noBinByBinStat=False,
        binByBinStatMode="lite",
        binByBinStatType="automatic",
        binByBinStatDynamic=False,
        minBBKstat=0.0,
        covarianceFit=False,
        chisqFit=False,
        chisqVariance=None,
        diagnostics=False,
        minimizerMethod="trust-exact",
        minimizerMaxiter=None,
        minimizerGtol=None,
        minimizerFtol=None,
        minimizerXtol=None,
        minimizerBarrierTol=None,
        prefitUnconstrainedNuisanceUncertainty=0.0,
        freezeParameters=[],
        setConstraintMinimum=[],
        unblind=[],
        blindingGroup=[],
        allowNegativeParam=True,
        precondition=False,
        preconditionBlocks="none",
        jitCompile=True,
        nDevices=1,
        hvpBatch=None,
        covMode="observed",
        mcStatDebias="none",
        mcStatDebiasCov="sandwich",
        mcStatFoldBound=0.0,
        mcStatFoldBoundForm="taper",
        mcStatFoldBoundMode="taper",
        mcStatFoldMinKstat=0.0,
        mcStatFoldMaxDeviation=0.0,
        snapshotFile=None,
        snapshotInterval=0.0,
        constraints=[],
        expectSignal=None,
        globalImpactsFromJVP=True,
        activeTol=1e-6,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _rabbit_half_mthetaalpha(theta: jax.Array, symmetric: bool) -> jax.Array:
    """Exact 1:1 `WMass/rabbit` C^2 `RabbitHalf` hinge (Verus-verified kernel)."""
    if symmetric:
        return theta
    return _vk.rabbit_half_mthetaalpha(theta)


def _is_oom_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return (
        "RESOURCE_EXHAUSTED" in msg
        or "OUT OF MEMORY" in msg
        or "CUDA_ERROR_OUT_OF_MEMORY" in msg
    )


def _write_snapshot_h5(
    path: str | Path,
    x: np.ndarray,
    parms: Sequence[Any],
    *,
    reason: str = "periodic",
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    names = [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in parms]
    with h5py.File(str(tmp), "w") as hf:
        hf.attrs["reason"] = str(reason)
        hf.create_dataset("x", data=np.asarray(x, dtype=np.float64))
        dt = h5py.special_dtype(vlen=str)
        ds = hf.create_dataset("parms", (len(names),), dtype=dt)
        ds[...] = names
    os.replace(str(tmp), str(p))


class _FitterCallback:
    """Upstream-compatible minimizer callback with stall detection & snapshots."""

    def __init__(
        self,
        x_init: np.ndarray,
        early_stopping: int = 20,
        stall_rel_tol: float = 0.0,
        expand: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        snapshot_file: Optional[str] = None,
        snapshot_interval_hours: float = 0.0,
        parms: Optional[Sequence[Any]] = None,
    ) -> None:
        self.iiter = 0
        self.xval = np.asarray(x_init, dtype=np.float64).copy()
        self.expand = expand
        self.early_stopping = int(early_stopping)
        self.stall_rel_tol = float(stall_rel_tol)
        self.snapshot_file = snapshot_file
        self.snapshot_interval_s = max(0.0, float(snapshot_interval_hours) * 3600.0)
        self.parms = parms
        self.loss_history: list[float] = []
        self.time_history: list[float] = []
        self.t0 = time.perf_counter()
        self._last_snap_t = self.t0
        self.stopped_early = False

    def __call__(self, intermediate_result: Any) -> None:
        if hasattr(intermediate_result, "fun"):
            loss = float(intermediate_result.fun)
            xk = np.asarray(intermediate_result.x, dtype=np.float64)
        else:
            xk = np.asarray(intermediate_result, dtype=np.float64)
            loss = float("nan")

        elapsed = time.perf_counter() - self.t0
        if np.isnan(loss):
            raise ValueError(f"Loss value is NaN at iteration {self.iiter}")

        if self.early_stopping > 0 and len(self.loss_history) > self.early_stopping:
            ref = self.loss_history[-self.early_stopping]
            budget = self.stall_rel_tol * abs(ref) if self.stall_rel_tol else 0.0
            if loss >= ref - budget:
                self.stopped_early = True
                raise ValueError(
                    f"No reduction in loss after {self.early_stopping} iterations, early stopping."
                )

        self.loss_history.append(loss)
        self.time_history.append(elapsed)
        self.xval = xk.copy() if self.expand is None else self.expand(xk)
        self.iiter += 1

        if (
            self.snapshot_file
            and self.snapshot_interval_s > 0.0
            and self.parms is not None
            and (time.perf_counter() - self._last_snap_t) >= self.snapshot_interval_s
        ):
            try:
                _write_snapshot_h5(self.snapshot_file, self.xval, self.parms, reason="periodic")
                self._last_snap_t = time.perf_counter()
            except Exception as exc:
                logger.warning(f"Failed to write periodic snapshot: {exc}")


class JaxFitter:
    """Pure-JAX FP64 1:1 equivalent of `rabbit.fitter.Fitter` (zero TensorFlow)."""

    def __init__(
        self,
        indata: JaxFitInputData,
        param_model: JaxParamModel,
        options: Optional[Any] = None,
        *,
        do_blinding: bool = False,
        constraints: Optional[Sequence[Constraint]] = None,
        regularizer: Optional[Callable[[jax.Array], jax.Array]] = None,
    ) -> None:
        self.indata = indata
        self.param_model = param_model
        self.options = _default_options() if options is None else options
        self.dtype = jnp.float64
        self.regularizer = regularizer
        self.constraints: list[Constraint] = list(constraints or [])

        # Validate likelihood flags matching upstream WMass/rabbit
        self.chisqFit = bool(getattr(self.options, "chisqFit", False))
        self.covarianceFit = bool(getattr(self.options, "covarianceFit", False))
        self.chisqVariance = getattr(self.options, "chisqVariance", None)
        if self.chisqVariance is not None and not self.chisqFit:
            raise ValueError(
                f"--chisqVariance {self.chisqVariance} only applies to --chisqFit: "
                "--covarianceFit takes the data covariance of the input, and the "
                "Poisson likelihood has no variance to choose."
            )
        if self.chisqFit and self.covarianceFit:
            raise ValueError("Cannot specify both --chisqFit and --covarianceFit.")
        if self.covarianceFit and getattr(indata, "data_cov_inv", None) is None:
            raise RuntimeError(
                "--covarianceFit needs a data covariance in the input tensor; "
                "use --chisqFit for uncorrelated data variances."
            )

        # Covariance, HVP batching, early-stopping, snapshot, and debiasing options
        self.covMode = str(getattr(self.options, "covMode", "observed") or "observed")
        if self.covMode not in ("observed", "fisher", "sandwich"):
            raise ValueError(
                f"Invalid --covMode {self.covMode!r}; expected 'observed', 'fisher', or 'sandwich'."
            )
        self._covMode_requested = self.covMode
        self.hvp_batch: Optional[int] = (
            int(getattr(self.options, "hvpBatch"))
            if getattr(self.options, "hvpBatch", None) is not None
            else None
        )
        self.earlyStopping = int(getattr(self.options, "earlyStopping", 20))
        self.stallRelTol = float(getattr(self.options, "stallRelTol", 0.0) or 0.0)
        self.max_restarts = int(getattr(self.options, "maxRestarts", -1))
        self.snapshot_file: Optional[str] = getattr(self.options, "snapshotFile", None)
        self.snapshot_interval = float(getattr(self.options, "snapshotInterval", 0.0) or 0.0)
        self.precondition = bool(getattr(self.options, "precondition", False))

        # Parameter layout: [param_model.params (npoi + npou) | indata.systs (nsyst)]
        self.npoi = int(param_model.npoi)
        self.npou = int(param_model.npou)
        self.nparams = int(param_model.nparams)
        self.nsyst = int(indata.nsyst)
        self.npar = self.nparams + self.nsyst

        pm_names = [
            p.decode("utf-8") if isinstance(p, bytes) else str(p)
            for p in getattr(param_model, "params", [])
        ]
        syst_names = [
            s.decode("utf-8") if isinstance(s, bytes) else str(s)
            for s in getattr(indata, "systs", [])
        ]
        self.parms = np.array(pm_names + syst_names, dtype=object)
        self._parm_to_idx = {nm: i for i, nm in enumerate(self.parms)}

        # Constraint weights cw over [ParamModel params | systs]
        cw_pm = np.zeros(self.nparams, dtype=np.float64)
        prior_sigmas = getattr(param_model, "prior_sigmas", None)
        if prior_sigmas is not None:
            ps = np.asarray(prior_sigmas, dtype=np.float64).ravel()
            for i in range(min(self.nparams, ps.size)):
                if np.isfinite(ps[i]) and ps[i] > 0.0:
                    cw_pm[i] = 1.0 / (ps[i] * ps[i])
        cw_syst = np.asarray(indata.constraintweights, dtype=np.float64).ravel()
        if cw_syst.size != self.nsyst:
            cw_syst = np.ones(self.nsyst, dtype=np.float64)
        self.cw_np = np.concatenate([cw_pm, cw_syst])
        self.cw = jnp.asarray(self.cw_np, dtype=self.dtype)

        # Defaults x0default, x, x0, frozen mask
        xparam_def = np.asarray(param_model.xparamdefault, dtype=np.float64).ravel()
        if xparam_def.size != self.nparams:
            xparam_def = np.ones(self.nparams, dtype=np.float64)
        self.x0default_np = np.concatenate([xparam_def, np.zeros(self.nsyst, dtype=np.float64)])
        self.x = self.x0default_np.copy()
        self.x0 = self.x0default_np.copy()
        self.frozen_params: list[str] = []
        self.frozen_mask = np.zeros(self.npar, dtype=bool)
        self.cov = np.zeros((self.npar, self.npar), dtype=np.float64)
        self.cov_curv: Optional[np.ndarray] = None
        self.bread: Optional[np.ndarray] = None
        self.mcstat_extra_var: Optional[np.ndarray] = None
        self.external_cov_loaded: bool = False
        self.external_cov_mask: Optional[np.ndarray] = None
        self.minimizer_result: Any = None
        self.status: int = 0
        self.edmval: float = 0.0

        # Allow negative POI transform (positivity squaring when False)
        self.allowNegativeParam = bool(getattr(param_model, "allowNegativeParam", True))

        # Blinding collaborator
        self.blinding = JaxBlinding(
            indata,
            param_model,
            enabled=bool(do_blinding),
            unblind=getattr(self.options, "unblind", ()),
            blinding_group=getattr(self.options, "blindingGroup", ()),
        )
        if do_blinding:
            self.blinding.arm()

        # Observations & variances
        self.nbins = int(indata.nbins)
        self.nbinsfull = int(getattr(indata, "nbinsfull", self.nbins))
        self.nobs_np = np.asarray(indata.data_obs, dtype=np.float64).ravel()[: self.nbins]
        self.varnobs_np: Optional[np.ndarray] = None
        if getattr(indata, "data_var", None) is not None:
            self.varnobs_np = np.asarray(indata.data_var, dtype=np.float64).ravel()[: self.nbins]
        self.data_cov_inv_j: Optional[jax.Array] = (
            jnp.asarray(indata.data_cov_inv, dtype=self.dtype)
            if getattr(indata, "data_cov_inv", None) is not None
            else None
        )

        # MC nominal variance per bin (for --chisqVariance mc and BB compensator)
        sumw_np = np.asarray(indata.sumw, dtype=np.float64)
        sumw2_np = np.asarray(indata.sumw2, dtype=np.float64)
        self._sumw_np = sumw_np
        self._sumw2_np = sumw2_np
        self.mc_variance_np = (
            np.sum(sumw2_np[: self.nbins], axis=-1) if sumw2_np.ndim > 1 else sumw2_np[: self.nbins]
        )

        # Bin-by-bin statistical treatment
        self.bbstat = JaxBinByBinStat(
            indata,
            self.options,
            chisq_fit=self.chisqFit,
            covariance_fit=self.covarianceFit,
            data_cov_inv=self.data_cov_inv_j,
        )

        # Prepare dense or sparse norm arrays
        self.sparse = isinstance(indata.norm, SparseTensorData)
        if self.sparse:
            self._norm_sp: SparseTensorData = indata.norm
            self._norm_vals = jnp.asarray(self._norm_sp.values, dtype=self.dtype)
            self._norm_rows = jnp.asarray(self._norm_sp.indices[:, 0], dtype=jnp.int32)
            self._norm_cols = jnp.asarray(self._norm_sp.indices[:, 1], dtype=jnp.int32)
            self._norm_dense_np = np.asarray(self._norm_sp.to_dense_numpy(), dtype=np.float64)
            self._norm_dense_j = jnp.asarray(self._norm_dense_np, dtype=self.dtype)
        else:
            self._norm_dense_np = np.asarray(indata.norm, dtype=np.float64)
            self._norm_dense_j = jnp.asarray(self._norm_dense_np, dtype=self.dtype)

        self.symmetric_tensor = bool(getattr(indata, "symmetric_tensor", False))
        self.systematic_type = str(getattr(indata, "systematic_type", "log_normal"))
        self.nproc = int(self._norm_dense_np.shape[1])

        # MC-stat debiasing options & external terms
        self.mcStatDebias = str(getattr(self.options, "mcStatDebias", "none") or "none")
        self.mcStatDebiasCov = str(getattr(self.options, "mcStatDebiasCov", "sandwich") or "sandwich")
        self.mcstat_fold_bound = float(getattr(self.options, "mcStatFoldBound", 0.0) or 0.0)
        self.mcstat_fold_bound_form = str(
            getattr(
                self.options,
                "mcStatFoldBoundForm",
                getattr(self.options, "mcStatFoldBoundMode", "taper"),
            )
            or "taper"
        )
        raw_ext = list(getattr(indata, "external_terms", []) or [])
        filtered_ext = []
        non_mcstat_ext = []
        self._mcstat_terms_raw = []
        for t in raw_ext:
            is_mc = bool(t.get("mcstat_variance") is not None) or str(t.get("name", "")).startswith("mcstat")
            if is_mc:
                self._mcstat_terms_raw.append(t)
                if self.mcStatDebias == "continuousM":
                    filtered_ext.append(t)
            else:
                filtered_ext.append(t)
                non_mcstat_ext.append(t)
        self.external_terms = build_jax_external_terms(filtered_ext, self.parms, dtype=self.dtype)
        self.external_terms_non_mcstat = build_jax_external_terms(
            non_mcstat_ext, self.parms, dtype=self.dtype
        )
        self.mcstat_M: Optional[np.ndarray] = None
        if self.mcStatDebias == "continuousM" and self._mcstat_terms_raw:
            mapped_mc = []
            for t in self._mcstat_terms_raw:
                pnames = [
                    p.decode("utf-8") if isinstance(p, bytes) else str(p) for p in t.get("params", [])
                ]
                idx = np.asarray([self._parm_to_idx[p] for p in pnames if p in self._parm_to_idx], dtype=np.int64)
                if idx.size == len(pnames) and idx.size > 0:
                    entry = dict(t)
                    entry["indices"] = idx
                    mapped_mc.append(entry)
            if mapped_mc:
                self.mcstat_M = build_mcstat_M(mapped_mc, self.npar)

        # Prepare logk on host CPU first (ZERO duplicate GPU allocation!),
        # run any k-fold host preprocessing in bounded chunks BEFORE uploading
        # a single compact 2D copy to GPU.
        self._has_logk = self.nsyst > 0 and getattr(indata, "logk", None) is not None
        lk_host_raw: Optional[np.ndarray] = None
        self._logk_is_sparse = False
        self._logk_dense_j: Optional[jax.Array] = None
        self._logk_obs_2d_j: Optional[jax.Array] = None
        self._logk_full_2d_j: Optional[jax.Array] = None
        self._logk_k_dim: int = 0

        if self._has_logk:
            if isinstance(indata.logk, SparseTensorData):
                lk_sp: SparseTensorData = indata.logk
                self._logk_is_sparse = True
                if lk_sp.values.size > 0:
                    self._lk_rows = jnp.asarray(lk_sp.indices[:, 0], dtype=jnp.int32)
                    self._lk_cols = jnp.asarray(lk_sp.indices[:, 1], dtype=jnp.int32)
                    self._lk_vals = jnp.asarray(lk_sp.values, dtype=self.dtype)
                else:
                    self._lk_rows = jnp.zeros((0,), dtype=jnp.int32)
                    self._lk_cols = jnp.zeros((0,), dtype=jnp.int32)
                    self._lk_vals = jnp.zeros((0,), dtype=self.dtype)
                self._lk_nrows = int(lk_sp.dense_shape[0])
            else:
                lk_host_raw = np.asarray(indata.logk, dtype=np.float64)
                if not lk_host_raw.flags["C_CONTIGUOUS"]:
                    lk_host_raw = np.ascontiguousarray(lk_host_raw)
                k_dim = (
                    int(lk_host_raw.shape[-2] * lk_host_raw.shape[-1])
                    if (not self.symmetric_tensor and lk_host_raw.ndim == 4)
                    else int(lk_host_raw.shape[-1])
                )
                self._logk_k_dim = k_dim

        # K-fold debiasing tensors (host-CPU chunked setup, single GPU upload!)
        self._norm_folds_j: Optional[jax.Array] = None
        self._sumw2_folds_j: Optional[jax.Array] = None
        self._logk_folds_obs_2d_j: Optional[jax.Array] = None
        self._logk_folds_j: Optional[jax.Array] = None
        self._n_folds: Optional[int] = None
        self._jackknife_weights: Optional[tuple[float, float, float]] = None

        if self.mcStatDebias == "kfold" and getattr(indata, "norm_folds", None) is not None:
            nf_np = np.array(indata.norm_folds, dtype=np.float64, copy=True)
            sw2f_np = (
                np.array(indata.sumw2_folds, dtype=np.float64, copy=True)
                if getattr(indata, "sumw2_folds", None) is not None
                else np.zeros_like(nf_np)
            )
            self._n_folds = int(nf_np.shape[0])
            self._jackknife_weights = jackknife_weights(self._n_folds)
            nbf = int(nf_np.shape[1])

            min_ks = float(getattr(self.options, "mcStatFoldMinKstat", 0.0) or 0.0)
            max_dev = float(getattr(self.options, "mcStatFoldMaxDeviation", 0.0) or 0.0)

            lk_f_np: Optional[np.ndarray] = None
            if getattr(indata, "logk_folds", None) is not None:
                lk_f_raw = indata.logk_folds
                if isinstance(lk_f_raw, np.ndarray) and lk_f_raw.dtype == np.float64 and lk_f_raw.flags.writeable:
                    lk_f_np = lk_f_raw
                else:
                    lk_f_np = np.array(lk_f_raw, dtype=np.float64, copy=True)

            # Fix #2 & Verus VRAM budget proof: pass real nominal logk and compute
            # chunk size via Verus-verified `choose_fold_chunk_size_safe` so host/GPU
            # fold preprocessing stays strictly within a 512 MiB working-set budget.
            k_dim_est = max(1, int(self._logk_k_dim) if self._logk_k_dim > 0 else 1)
            fold_bytes_per_bin = max(8, int(self._n_folds * self.nproc * k_dim_est * 8 * 2))
            fold_chunk_bins = _vd.choose_fold_chunk_size_safe(
                max(1, nbf),
                fold_bytes_per_bin,
                512 * 1024 * 1024,
                1024,
            )
            if min_ks > 0.0 and getattr(indata, "sumw2_folds", None) is not None:
                opt_out = opt_out_low_kstat_fold_templates(
                    self._norm_dense_np[:nbf],
                    sumw_np[:nbf],
                    sumw2_np[:nbf],
                    nf_np,
                    sw2f_np,
                    logk=lk_host_raw[:nbf] if (lk_host_raw is not None and lk_f_np is not None) else None,
                    logk_folds=lk_f_np,
                    min_kstat=min_ks,
                    systematic_type=self.systematic_type,
                    in_place=True,
                    chunk_bins=fold_chunk_bins,
                )
                nf_np = opt_out["norm_folds"]
                sw2f_np = opt_out["sumw2_folds"]
                lk_f_np = opt_out.get("logk_folds", lk_f_np)

            if max_dev > 0.0 and lk_f_np is not None and lk_host_raw is not None:
                shared = share_noisy_fold_templates(
                    self._norm_dense_np[:nbf],
                    nf_np,
                    lk_host_raw[:nbf],
                    lk_f_np,
                    max_dev=max_dev,
                    systematic_type=self.systematic_type,
                    in_place=True,
                    chunk_bins=fold_chunk_bins,
                )
                lk_f_np = shared["logk_folds"]

            self._norm_folds_j = jnp.asarray(nf_np[:, : self.nbins], dtype=self.dtype)
            self._sumw2_folds_j = jnp.asarray(sw2f_np[:, : self.nbins], dtype=self.dtype)
            if lk_f_np is not None:
                # Single contiguous 2D GPU upload of observed bins only: [k * nbins * nproc, k_dim]
                lk_f_obs = lk_f_np[:, : self.nbins]
                if not lk_f_obs.flags["C_CONTIGUOUS"]:
                    lk_f_obs = np.ascontiguousarray(lk_f_obs)
                k_dim_f = int(self._logk_k_dim) if self._logk_k_dim > 0 else int(
                    lk_f_obs.size // max(1, self._n_folds * self.nbins * self.nproc)
                )
                self._logk_folds_obs_2d_j = jax.device_put(
                    lk_f_obs.reshape((self._n_folds * self.nbins * self.nproc, k_dim_f))
                )
                self._logk_folds_j = self._logk_folds_obs_2d_j
                del lk_f_obs
            del lk_f_np

        # Upload dense logk ONCE as a single compact 2D GPU buffer (zero duplicate copies!)
        if self._has_logk and not self._logk_is_sparse and lk_host_raw is not None:
            k_dim = self._logk_k_dim
            if self.nbins == self.nbinsfull:
                self._logk_obs_2d_j = jax.device_put(
                    lk_host_raw.reshape((self.nbins * self.nproc, k_dim))
                )
                self._logk_full_2d_j = self._logk_obs_2d_j
            else:
                self._logk_full_2d_j = jax.device_put(
                    lk_host_raw.reshape((self.nbinsfull * self.nproc, k_dim))
                )
                self._logk_obs_2d_j = self._logk_full_2d_j[: self.nbins * self.nproc]
            self._logk_dense_j = self._logk_full_2d_j.reshape((self.nbinsfull, self.nproc, k_dim))
            del lk_host_raw

        # Debiasing active state & Asimov recentring state
        self._mcstat_debias_suspended = False
        self._mcstat_asimov_on = False
        self._mcstat_asimov_x0_j: Optional[jax.Array] = None
        self._mcstat_asimov_g0_j: Optional[jax.Array] = None
        self.mcstat_debias_active = (
            (self.mcStatDebias == "continuousM" and self.mcstat_M is not None)
            or self._fold_debias_active()
        )

        # Initialize observation state
        self._nobs_j = jnp.asarray(self.nobs_np, dtype=self.dtype)
        self._lognobs_j = jnp.log(jnp.where(self._nobs_j > 0.0, self._nobs_j, 1.0))
        self._varnobs_j: Optional[jax.Array] = None
        self._init_varnobs()

        # Prefit nominal expected yield at x0default (for BB compensator dref/vref, 1:1 with upstream)
        self._mcstat_bb_dref_j: Optional[jax.Array] = None
        self._mcstat_bb_vref_j: Optional[jax.Array] = None
        self.nexpnom_j = self._expected_yield_at(
            jnp.asarray(self.x0default_np, dtype=self.dtype), profile=False, full=False
        )
        self._mcstat_bb_comp_active = bool(
            self.mcstat_debias_active and self._bbstat_variance_moves()
        )
        if self._mcstat_bb_comp_active:
            self._update_mcstat_bb_vref()

        # Apply initial freezeParameters from options
        for fp in getattr(self.options, "freezeParameters", []) or []:
            self.freeze_params(fp)

        # Linearity flag (matches upstream: quadratic objective without nonlinearities)
        self.is_linear = bool(
            getattr(self.options, "forceLinear", False)
            or (
                getattr(param_model, "is_linear", False)
                and self.allowNegativeParam
                and (not self._has_logk or (self.symmetric_tensor and self.systematic_type == "normal"))
                and (self.chisqFit or self.covarianceFit)
                and self.bbstat.is_linear
                and not self._fold_debias_active()
            )
        )

        # Compile JAX JIT kernels (passing large model tensors as explicit args!)
        self._build_jit_kernels()

    def _fold_debias_active(self) -> bool:
        return (
            self.mcStatDebias == "kfold"
            and self._norm_folds_j is not None
            and not self._mcstat_debias_suspended
        )

    def _bbstat_variance_moves(self) -> bool:
        return bool(
            self.bbstat.enabled
            and (self.bbstat.dynamic or self.bbstat.binByBinStatType != "normal-additive")
        )

    def _update_mcstat_bb_vref(self) -> None:
        """Set reference per-bin data variance D_b and total variance V_b = D_b + sum_p sumw2_b."""
        if not self._mcstat_bb_comp_active:
            return
        if self.chisqFit:
            assert self._varnobs_j is not None
            var_data = self._varnobs_j[: self.nbins]
        elif self.covarianceFit:
            assert self.data_cov_inv_j is not None
            var_data = jnp.diag(jnp.linalg.inv(self.data_cov_inv_j))[: self.nbins]
        else:
            var_data = self.nexpnom_j[: self.nbins]
        var_mc = jnp.asarray(self.mc_variance_np[: self.nbins], dtype=self.dtype)
        self._mcstat_bb_dref_j = var_data
        self._mcstat_bb_vref_j = var_data + var_mc

    def _init_varnobs(self) -> None:
        if not self.chisqFit:
            self._varnobs_j = None
            return
        if self.chisqVariance == "mc":
            v = self.mc_variance_np
        elif self.varnobs_np is not None:
            v = self.varnobs_np
        else:
            v = self.nobs_np
        if not np.all(np.isfinite(v) & (v > 0.0)):
            raise ValueError("--chisqFit requires strictly positive finite per-bin variances.")
        self._varnobs_j = jnp.asarray(v, dtype=self.dtype)

    # --- State & Parameter Helpers -----------------------------------------

    def defaultassign(self) -> None:
        self.xdefaultassign()
        self.bbstat.beta0_default_assign()
        self.bbstat.beta_default_assign()
        self.external_cov_loaded = False
        self.external_cov_mask = None

    def xdefaultassign(self) -> None:
        self.x = self.x0default_np.copy()
        self.x0 = self.x0default_np.copy()

    def set_nobs(
        self, nobs: Any, varnobs: Optional[Any] = None
    ) -> None:
        n_arr = np.asarray(nobs, dtype=np.float64).ravel()[: self.nbins]
        self.nobs_np = n_arr
        self._nobs_j = jnp.asarray(n_arr, dtype=self.dtype)
        self._lognobs_j = jnp.log(jnp.where(self._nobs_j > 0.0, self._nobs_j, 1.0))
        if varnobs is not None:
            v_arr = np.asarray(varnobs, dtype=np.float64).ravel()[: self.nbins]
            if self.chisqFit and not np.all(np.isfinite(v_arr) & (v_arr > 0.0)):
                raise ValueError("--chisqFit requires strictly positive finite data variances.")
            self.varnobs_np = v_arr
            self._varnobs_j = jnp.asarray(v_arr, dtype=self.dtype)
        elif self.chisqFit:
            self._init_varnobs()
        if self._mcstat_bb_comp_active and self.chisqFit:
            self._update_mcstat_bb_vref()

    def set_mcstat_asimov(self, asimov: bool) -> None:
        """Recentred Asimov objective and Fisher covariance for MC-stat debiased fits (1:1 upstream)."""
        if not self.mcstat_debias_active:
            return
        self._mcstat_asimov_x0_j = None
        self._mcstat_asimov_g0_j = None
        self.covMode = self._covMode_requested
        self._mcstat_asimov_on = False
        if not asimov:
            return
        _, g = self.loss_val_grad()
        self._mcstat_asimov_x0_j = jnp.asarray(self.x.copy(), dtype=self.dtype)
        self._mcstat_asimov_g0_j = jnp.asarray(g.copy(), dtype=self.dtype)
        self.covMode = "fisher"
        self._mcstat_asimov_on = True
        logger.info(
            "Asimov dataset with MC-stat de-biasing: objective recentred at generating point "
            "and covariance uses --covMode fisher."
        )

    def load_fitresult(
        self,
        fitresult_file: str | Path,
        fitresult_key: Optional[str] = None,
        profile: bool = True,
    ) -> None:
        """Restore parameter values (and optional covariance) from an external snapshot or fitresults HDF5.

        1:1 with upstream `Fitter.load_fitresult`. Supports both snapshot files
        (`x`, `parms` datasets) and full fitresult files (`results[_<key>]`).
        """
        from rabbit import io_tools

        self.external_cov_loaded = False
        self.external_cov_mask = None
        cov_ext: Optional[np.ndarray] = None

        with h5py.File(str(fitresult_file), "r") as fext:
            if "x" in fext.keys() and "parms" in fext.keys():
                x_ext = np.asarray(fext["x"][...], dtype=np.float64).ravel()
                raw_p = fext["parms"][...]
                parms_ext = np.array(
                    [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in raw_p],
                    dtype=str,
                )
                if "cov" in fext.keys():
                    cov_ext = np.asarray(fext["cov"][...], dtype=np.float64)
            else:
                res_ext = io_tools.get_fitresult(fext, fitresult_key)
                h_parms_ext = res_ext["parms"].get()
                x_ext = np.asarray(h_parms_ext.values(), dtype=np.float64).ravel()
                parms_ext = np.array([str(p) for p in h_parms_ext.axes["parms"]], dtype=str)
                if "cov" in res_ext.keys():
                    cov_ext = np.asarray(res_ext["cov"].get().values(), dtype=np.float64)

        parms_cur = np.array([str(p) for p in self.parms], dtype=str)
        _, idxs, idxs_ext = np.intersect1d(
            parms_cur, parms_ext, assume_unique=True, return_indices=True
        )
        if idxs.size == 0:
            logger.warning(
                f"load_fitresult({fitresult_file}): no common parameters found "
                f"(current={parms_cur.size}, external={parms_ext.size})."
            )
        else:
            self.x[idxs] = x_ext[idxs_ext]
            logger.info(
                f"Loaded {int(idxs.size)}/{int(parms_cur.size)} parameter values from {fitresult_file}"
            )

        if cov_ext is not None:
            cov_new = self.cov.copy()
            cov_new[np.ix_(idxs, idxs)] = cov_ext[np.ix_(idxs_ext, idxs_ext)]
            self.cov = cov_new
            self.external_cov_loaded = True
            mask = np.zeros(parms_cur.size, dtype=bool)
            mask[idxs] = True
            self.external_cov_mask = mask

        if profile and self.bbstat.enabled:
            self._profile_beta()

    def _profile_beta(self) -> None:
        if not self.bbstat.enabled:
            return
        xv = jnp.asarray(self.x, dtype=self.dtype)
        mt = self._model_tensors()
        norm = self._expected_norm_jax(xv, mt, full=False)
        nexp = jnp.sum(norm, axis=-1)
        _, _, beta = self.bbstat.profile_and_apply(
            nexp,
            norm,
            self._nobs_j,
            self._varnobs_j,
            self._lognobs_j,
            profile=True,
            full=False,
            beta0=self.bbstat.beta0,
        )
        if beta is not None:
            self.bbstat.beta = beta

    def freeze_params(self, name_or_names: str | Sequence[str]) -> None:
        names = [name_or_names] if isinstance(name_or_names, (str, bytes)) else list(name_or_names)
        for nm in names:
            s = nm.decode("utf-8") if isinstance(nm, bytes) else str(nm)
            if s not in self._parm_to_idx:
                raise KeyError(f"Unknown parameter to freeze: {s!r}")
            idx = self._parm_to_idx[s]
            self.frozen_mask[idx] = True
            if s not in self.frozen_params:
                self.frozen_params.append(s)

    def unfreeze_params(self, name_or_names: str | Sequence[str]) -> None:
        names = [name_or_names] if isinstance(name_or_names, (str, bytes)) else list(name_or_names)
        for nm in names:
            s = nm.decode("utf-8") if isinstance(nm, bytes) else str(nm)
            if s in self._parm_to_idx:
                self.frozen_mask[self._parm_to_idx[s]] = False
            if s in self.frozen_params:
                self.frozen_params.remove(s)

    @property
    def nfreeparms(self) -> int:
        return int(np.count_nonzero((self.cw_np == 0.0) & (~self.frozen_mask)))

    @property
    def ndfsat(self) -> int:
        return int(self.nbins - self.nfreeparms)

    # --- Explicit Model Tensor Pack (Zero Closed-Over Multi-GB Constants) --

    def _model_tensors(self) -> tuple[Any, ...]:
        """Explicit pytree of large model arrays passed to `@jax.jit` kernels."""
        return (
            self._norm_dense_j,
            self._logk_obs_2d_j,
            self._norm_folds_j,
            self._logk_folds_obs_2d_j,
            self._sumw2_folds_j,
            self._mcstat_bb_dref_j,
            self._mcstat_bb_vref_j,
            self._mcstat_asimov_x0_j,
            self._mcstat_asimov_g0_j,
        )

    # --- Core Pure-JAX Physics Model & Likelihood --------------------------

    def _to_physical_x(self, x: jax.Array) -> jax.Array:
        """Apply additive blinding offsets (POIs + NOIs) and positivity squaring."""
        if self.blinding.enabled:
            x_poi = self.blinding.apply_poi(x[: self.npoi])
            x_mid = x[self.npoi : self.nparams]
            x_th = self.blinding.apply_theta(x[self.nparams :])
            x_phys = jnp.concatenate([x_poi, x_mid, x_th], axis=0)
        else:
            x_phys = x
        if (not self.allowNegativeParam) and self.npoi > 0:
            poi_sq = jnp.square(x_phys[: self.npoi])
            x_phys = jnp.concatenate([poi_sq, x_phys[self.npoi :]], axis=0)
        return x_phys

    def _rnorm_and_theta(self, x: jax.Array, full: bool = False) -> tuple[jax.Array, jax.Array, jax.Array]:
        x_phys = self._to_physical_x(x)
        x_pm = x_phys[: self.nparams]
        theta = x_phys[self.nparams :]
        nb = self.nbinsfull if full else self.nbins
        rnorm = self.param_model.compute(x_pm, full=full)
        if rnorm.shape[0] == 1 and nb > 1:
            rnorm = jnp.broadcast_to(rnorm, (nb, self.nproc))
        else:
            rnorm = rnorm[:nb]
        return x_phys, rnorm, theta

    def _expected_norm_jax(
        self,
        x: jax.Array,
        model_tensors: Optional[tuple[Any, ...]] = None,
        *,
        full: bool = False,
    ) -> jax.Array:
        """Per-(bin, process) expected yields before Barlow-Beeston profiling."""
        mt = self._model_tensors() if model_tensors is None else model_tensors
        norm_dense_j = mt[0]
        logk_obs_2d_j = mt[1]

        _, rnorm, theta = self._rnorm_and_theta(x, full=full)
        nb = self.nbinsfull if full else self.nbins

        if not self._has_logk:
            return norm_dense_j[:nb] * rnorm

        mta = _rabbit_half_mthetaalpha(theta, self.symmetric_tensor)

        if self._logk_is_sparse:
            nnz_norm = int(self._norm_vals.shape[0])
            if self.systematic_type == "normal":
                return _vk.expected_norm_sparse_normal(
                    self._norm_vals,
                    self._norm_rows,
                    self._norm_cols,
                    self._lk_vals,
                    self._lk_rows,
                    self._lk_cols,
                    mta,
                    rnorm,
                    nnz_norm,
                    self.nbinsfull,
                    self.nproc,
                    nb,
                )
            return _vk.expected_norm_sparse_log_normal(
                self._norm_vals,
                self._norm_rows,
                self._norm_cols,
                self._lk_vals,
                self._lk_rows,
                self._lk_cols,
                mta,
                rnorm,
                nnz_norm,
                self.nbinsfull,
                self.nproc,
                nb,
            )

        lk_2d = self._logk_full_2d_j if full else logk_obs_2d_j
        assert lk_2d is not None
        if self.systematic_type == "normal":
            return _vk.expected_norm_dense_normal(norm_dense_j, lk_2d, mta, rnorm, nb, self.nproc)
        return _vk.expected_norm_dense_log_normal(norm_dense_j, lk_2d, mta, rnorm, nb, self.nproc)

    def _compute_fold_yields_jax(
        self,
        x: jax.Array,
        model_tensors: tuple[Any, ...],
        *,
        halves: bool = False,
        return_norm: bool = False,
        norm_folds_override: Optional[jax.Array] = None,
    ) -> jax.Array | tuple[jax.Array, jax.Array]:
        """Pure-JAX fold or rescaled-half predictions matching upstream `_compute_fold_yields` 1:1."""
        logk_obs_2d_j = model_tensors[1]
        nf = model_tensors[2] if norm_folds_override is None else norm_folds_override
        lk_f_2d = model_tensors[3]
        assert nf is not None
        k = int(self._n_folds) if self._n_folds is not None else int(nf.shape[0])
        split = lk_f_2d is not None

        if halves and split:
            out = self._compute_fold_yields_jax(
                x,
                model_tensors,
                halves=False,
                return_norm=return_norm,
                norm_folds_override=norm_folds_override,
            )
            if return_norm:
                n_f, norm_f = out  # type: ignore[misc]
                return split_halves(n_f), split_halves(norm_f)
            return split_halves(out)  # type: ignore[arg-type]

        norm_t = split_halves(nf) if halves else nf
        add_scale = 1.0 if halves else (1.0 / k)
        _, rnorm, theta = self._rnorm_and_theta(x, full=False)
        mta = _rabbit_half_mthetaalpha(theta, self.symmetric_tensor)
        log_normal = self.systematic_type == "log_normal"

        if not self._has_logk or int(mta.shape[0]) == 0:
            logsnorm = jnp.zeros((1, self.nbins, self.nproc), dtype=self.dtype)
        elif split and not halves:
            assert lk_f_2d is not None
            logsnorm = jnp.matmul(lk_f_2d, mta).reshape((k, self.nbins, self.nproc))
            if log_normal and self.mcstat_fold_bound > 0.0 and logk_obs_2d_j is not None:
                logsnorm_full = jnp.matmul(logk_obs_2d_j, mta).reshape((1, self.nbins, self.nproc))
                logsnorm = logsnorm_full + _bound_fold_deviation(
                    logsnorm - logsnorm_full,
                    self.mcstat_fold_bound,
                    mode=self.mcstat_fold_bound_form,
                )
            add_scale = 1.0
        else:
            assert logk_obs_2d_j is not None
            logsnorm = jnp.matmul(logk_obs_2d_j, mta).reshape((1, self.nbins, self.nproc))

        if log_normal:
            normcentral = rnorm[None, :, :] * jnp.exp(jnp.clip(logsnorm, -500.0, 500.0)) * norm_t
        else:
            normcentral = norm_t * rnorm[None, :, :] + add_scale * logsnorm

        nexp = jnp.sum(normcentral, axis=-1)
        if return_norm:
            return nexp, normcentral
        return nexp

    def _expected_yield_at(
        self, xv: jax.Array, *, profile: bool = True, full: bool = False
    ) -> jax.Array:
        mt = self._model_tensors()
        norm = self._expected_norm_jax(xv, mt, full=full)
        nexp = jnp.sum(norm, axis=-1)
        if self.bbstat.enabled:
            nexp, _, _ = self.bbstat.profile_and_apply(
                nexp,
                norm,
                self._nobs_j,
                self._varnobs_j,
                self._lognobs_j,
                profile=profile,
                full=full,
            )
        return nexp

    def expected_yield(
        self, x: Optional[Any] = None, *, profile: bool = True, full: bool = False
    ) -> jax.Array:
        xv = jnp.asarray(self.x if x is None else x, dtype=self.dtype)
        return self._expected_yield_at(xv, profile=profile, full=full)

    def _data_nll_scalar(
        self,
        nexp: jax.Array,
        nobs: jax.Array,
        varnobs: Optional[jax.Array],
    ) -> jax.Array:
        if self.covarianceFit:
            assert self.data_cov_inv_j is not None
            return _vk.covariance_nll(nexp, nobs, self.data_cov_inv_j)
        if self.chisqFit:
            assert varnobs is not None
            return _vk.chisq_nll(nexp, nobs, varnobs)
        # Verus-verified Baker-Cousins saturated Poisson NLL / 2; flag non-positive
        # predictions on bins with nobs > 0 as NaN so trust-region rejects invalid trial steps.
        invalid = jnp.any((nobs > 0.0) & (nexp <= 0.0))
        val = _vk.poisson_saturated_nll(nexp, nobs)
        return jnp.where(invalid, jnp.asarray(jnp.nan, dtype=self.dtype), val)

    def _mcstat_bb_u(self, norm_full: jax.Array) -> Optional[jax.Array]:
        if not self._bbstat_variance_moves():
            return None
        return mcstat_bb_noise_scales(
            norm_full,
            self.bbstat._indata_sumw,
            self.bbstat._indata_sumw2,
            mode=self.bbstat.binByBinStatMode,
            stat_type=self.bbstat.binByBinStatType,
            dynamic=self.bbstat.dynamic,
            betamask=self.bbstat.betamask,
            proc_zero_var_mask=self.bbstat.proc_zero_var_mask,
        )

    def _bb_model_variance_jax(self, norm_full: jax.Array) -> Optional[jax.Array]:
        if not self.bbstat.enabled:
            return None
        if not self._bbstat_variance_moves():
            var = self.bbstat.varbeta[: self.nbins]
            return jnp.sum(var, axis=-1) if var.ndim > 1 else var
        u = self._mcstat_bb_u(norm_full)
        assert u is not None
        return jnp.sum(jnp.square(u), axis=-1)

    def _profile_single_term(
        self,
        nexp: jax.Array,
        norm: jax.Array,
        nobs: jax.Array,
        lognobs: jax.Array,
        varnobs: Optional[jax.Array],
        beta0: Optional[jax.Array],
        *,
        profile: bool = True,
        full_nll: bool = False,
        add_ubeta: bool = True,
    ) -> jax.Array:
        lbeta_val = jnp.asarray(0.0, dtype=self.dtype)
        nexp_p = nexp
        if self.bbstat.enabled:
            nexp_p, _, beta = self.bbstat.profile_and_apply(
                nexp,
                norm,
                nobs,
                varnobs,
                lognobs,
                profile=profile,
                full=False,
                add_ubeta=add_ubeta,
                beta0=beta0,
            )
            if beta is not None:
                lb = self.bbstat.lbeta(beta, full_nll=full_nll, beta0=beta0)
                if lb is not None:
                    lbeta_val = lb
        return self._data_nll_scalar(nexp_p, nobs, varnobs) + lbeta_val

    def _compute_nll_jax(
        self,
        x: jax.Array,
        nobs: jax.Array,
        lognobs: jax.Array,
        varnobs: Optional[jax.Array],
        x0: jax.Array,
        beta0: Optional[jax.Array],
        model_tensors: Optional[tuple[Any, ...]] = None,
        *,
        profile: bool = True,
        full_nll: bool = False,
        use_kfold: bool = True,
        meat: bool = False,
    ) -> jax.Array:
        mt = self._model_tensors() if model_tensors is None else model_tensors
        dref_j = mt[5]
        vref_j = mt[6]
        asimov_x0_j = mt[7]
        asimov_g0_j = mt[8]

        x_phys = self._to_physical_x(x)
        norm_full = self._expected_norm_jax(x, mt, full=False)
        nexp_full = jnp.sum(norm_full, axis=-1)

        kfold_active = (
            use_kfold
            and (not meat)
            and self.mcStatDebias == "kfold"
            and mt[2] is not None
        )

        full_term = self._profile_single_term(
            nexp_full,
            norm_full,
            nobs,
            lognobs,
            varnobs,
            beta0,
            profile=profile,
            full_nll=full_nll,
            add_ubeta=True,
        )

        if kfold_active:
            assert self._jackknife_weights is not None
            w_full, w_A, w_B = self._jackknife_weights
            n_halves, norm_halves = self._compute_fold_yields_jax(
                x, mt, halves=True, return_norm=True
            )
            term_A = self._profile_single_term(
                n_halves[0],
                norm_halves[0],
                nobs,
                lognobs,
                varnobs,
                beta0,
                profile=profile,
                full_nll=full_nll,
                add_ubeta=False,
            )
            term_B = self._profile_single_term(
                n_halves[1],
                norm_halves[1],
                nobs,
                lognobs,
                varnobs,
                beta0,
                profile=profile,
                full_nll=full_nll,
                add_ubeta=False,
            )
            data_and_bb = w_full * full_term - w_A * term_A - w_B * term_B
        else:
            data_and_bb = full_term

        # Exact BB-stat compensator matching upstream Fitter._compute_mcstat_bb_compensator
        if dref_j is not None and vref_j is not None and (kfold_active or meat or (use_kfold and self.mcStatDebias == "continuousM")):
            u = self._mcstat_bb_u(norm_full)
            if u is not None:
                data_and_bb = data_and_bb + compute_mcstat_bb_compensator(
                    u, dref_j, vref_j, fold_debias=kfold_active, meat=meat
                )

        # Gaussian constraint term on [ParamModel priors | systs]
        lc = _vk.gaussian_constraint_nll(x_phys, x0, self.cw)
        if full_nll:
            lc = lc + _vk.gaussian_constraint_full_offset(self.cw)

        ext_terms = (
            self.external_terms
            if (use_kfold and not meat)
            else self.external_terms_non_mcstat
        )
        ext = compute_external_nll(ext_terms, x_phys, dtype=self.dtype, full_nll=full_nll)
        total = data_and_bb + lc + (ext if ext is not None else 0.0)
        if self.regularizer is not None:
            total = total + self.regularizer(x_phys)
        if asimov_g0_j is not None and asimov_x0_j is not None and use_kfold and not meat:
            total = total - jnp.dot(asimov_g0_j, x - asimov_x0_j)
        return total

    def _fisher_surrogate_jax(
        self,
        x: jax.Array,
        nobs: jax.Array,
        lognobs: jax.Array,
        varnobs: Optional[jax.Array],
        x0: jax.Array,
        beta0: Optional[jax.Array],
        model_tensors: tuple[Any, ...],
        *,
        debiased: bool = True,
    ) -> jax.Array:
        """Scalar whose Hessian is exact Gauss-Newton Fisher curvature (1:1 upstream `_fisher_core`)."""
        del nobs, lognobs, beta0
        x_phys = self._to_physical_x(x)
        norm_full = self._expected_norm_jax(x, model_tensors, full=False)
        nexp_full = jnp.sum(norm_full, axis=-1)
        var_bb = self._bb_model_variance_jax(norm_full)
        if var_bb is not None:
            var_bb = jax.lax.stop_gradient(var_bb)

        fold_active = self.mcStatDebias == "kfold" and model_tensors[2] is not None

        if fold_active:
            per_fold = self._compute_fold_yields_jax(x, model_tensors, halves=False, return_norm=False)
            assert isinstance(per_fold, jax.Array)
            n_sumfold = jnp.sum(per_fold, axis=0)
            nref = jax.lax.stop_gradient(n_sumfold)
        else:
            per_fold = None
            n_sumfold = nexp_full
            nref = jax.lax.stop_gradient(nexp_full)

        if self.covarianceFit:
            assert self.data_cov_inv_j is not None
            Cinv = self.data_cov_inv_j
            if var_bb is not None:
                Cinv = jnp.linalg.inv(jnp.linalg.inv(Cinv) + jnp.diag(var_bb))

            def _quad(r: jax.Array) -> jax.Array:
                if r.ndim == 1:
                    return jnp.dot(r, Cinv @ r)
                return jnp.sum(r * (r @ Cinv.T))
        else:
            var = varnobs if self.chisqFit else nref
            assert var is not None
            if var_bb is not None:
                var = var + var_bb
            D = jnp.where(var > 0.0, 1.0 / jnp.where(var > 0.0, var, 1.0), 0.0)

            def _quad(r: jax.Array) -> jax.Array:
                if r.ndim == 1:
                    return jnp.sum(D * jnp.square(r))
                return jnp.sum(D[None, :] * jnp.square(r))

        r_sum = n_sumfold - jax.lax.stop_gradient(n_sumfold)
        if fold_active and debiased:
            assert per_fold is not None and self._n_folds is not None
            r_f = per_fold - jax.lax.stop_gradient(per_fold)
            coeff = self._n_folds / (self._n_folds - 1.0)
            s_gn = 0.5 * coeff * (_quad(r_sum) - _quad(r_f))
        else:
            s_gn = 0.5 * _quad(r_sum)

        # Marginal variance term for moving BB-stat variance (meat or continuous-M)
        if self._mcstat_bb_comp_active and not (debiased and fold_active):
            u = self._mcstat_bb_u(norm_full)
            if u is not None:
                W = 0.5 * jnp.sum(jnp.square(u), axis=-1)
                if self.chisqFit:
                    assert varnobs is not None
                    var_data = varnobs[: self.nbins]
                elif self.covarianceFit:
                    assert self.data_cov_inv_j is not None
                    var_data = jnp.diag(jnp.linalg.inv(self.data_cov_inv_j))[: self.nbins]
                else:
                    var_data = nexp_full[: self.nbins]
                V = jax.lax.stop_gradient(var_data + 2.0 * W)
                rW = W - jax.lax.stop_gradient(W)
                s_marg = jnp.sum(
                    jnp.where(V > 0.0, jnp.square(rW) / jnp.where(V > 0.0, jnp.square(V), 1.0), 0.0)
                )
                s_gn = s_gn - s_marg

        lc = _vk.gaussian_constraint_nll(x_phys, x0, self.cw)
        ext_terms = self.external_terms if debiased else self.external_terms_non_mcstat
        ext = compute_external_nll(ext_terms, x_phys, dtype=self.dtype, full_nll=False)
        total = s_gn + lc + (ext if ext is not None else 0.0)
        if self.regularizer is not None:
            total = total + self.regularizer(x_phys)
        return total

    def _build_jit_kernels(self) -> None:
        """Build `jax.jit`-compiled loss, grad, exact forward-over-reverse HVP, Fisher, meat, and `vmap` APIs.

        ALL large model tensors are passed as explicit arguments (`model_tensors`)
        so ZERO multi-GB constants are ever closed over into XLA executables.
        """
        use_jit = bool(getattr(self.options, "jitCompile", True))
        wrap = jax.jit if use_jit else (lambda fn: fn)

        def _obj(x, nobs, lognobs, varnobs, x0, beta0, mt):
            return self._compute_nll_jax(
                x, nobs, lognobs, varnobs, x0, beta0, mt, profile=True, full_nll=False, use_kfold=True, meat=False
            )

        def _obj_ordinary(x, nobs, lognobs, varnobs, x0, beta0, mt):
            return self._compute_nll_jax(
                x, nobs, lognobs, varnobs, x0, beta0, mt, profile=True, full_nll=False, use_kfold=False, meat=False
            )

        def _obj_meat(x, nobs, lognobs, varnobs, x0, beta0, mt):
            return self._compute_nll_jax(
                x, nobs, lognobs, varnobs, x0, beta0, mt, profile=True, full_nll=False, use_kfold=False, meat=True
            )

        def _val_grad(x, nobs, lognobs, varnobs, x0, beta0, mt):
            return jax.value_and_grad(_obj, argnums=0)(x, nobs, lognobs, varnobs, x0, beta0, mt)

        def _val_grad_ordinary(x, nobs, lognobs, varnobs, x0, beta0, mt):
            return jax.value_and_grad(_obj_ordinary, argnums=0)(x, nobs, lognobs, varnobs, x0, beta0, mt)

        def _hessp_only(x, p, nobs, lognobs, varnobs, x0, beta0, mt):
            _, hv = jax.jvp(lambda z: jax.grad(_obj, argnums=0)(z, nobs, lognobs, varnobs, x0, beta0, mt), (x,), (p,))
            return hv

        def _hessp_only_ordinary(x, p, nobs, lognobs, varnobs, x0, beta0, mt):
            _, hv = jax.jvp(
                lambda z: jax.grad(_obj_ordinary, argnums=0)(z, nobs, lognobs, varnobs, x0, beta0, mt), (x,), (p,)
            )
            return hv

        def _val_grad_hessp(x, p, nobs, lognobs, varnobs, x0, beta0, mt):
            (val, grad), (_, hv) = jax.jvp(
                lambda z: _val_grad(z, nobs, lognobs, varnobs, x0, beta0, mt), (x,), (p,)
            )
            return val, grad, hv

        def _val_grad_hess(x, nobs, lognobs, varnobs, x0, beta0, mt):
            val, grad = _val_grad(x, nobs, lognobs, varnobs, x0, beta0, mt)
            hess = jax.jacfwd(jax.grad(_obj, argnums=0), argnums=0)(x, nobs, lognobs, varnobs, x0, beta0, mt)
            return val, grad, hess

        def _hessp_meat(x, p, nobs, lognobs, varnobs, x0, beta0, mt):
            _, hv = jax.jvp(
                lambda z: jax.grad(_obj_meat, argnums=0)(z, nobs, lognobs, varnobs, x0, beta0, mt), (x,), (p,)
            )
            return hv

        def _hessp_fisher_deb(x, p, nobs, lognobs, varnobs, x0, beta0, mt):
            _, hv = jax.jvp(
                lambda z: jax.grad(self._fisher_surrogate_jax, argnums=0)(
                    z, nobs, lognobs, varnobs, x0, beta0, mt, debiased=True
                ),
                (x,),
                (p,),
            )
            return hv

        def _hessp_fisher_full(x, p, nobs, lognobs, varnobs, x0, beta0, mt):
            _, hv = jax.jvp(
                lambda z: jax.grad(self._fisher_surrogate_jax, argnums=0)(
                    z, nobs, lognobs, varnobs, x0, beta0, mt, debiased=False
                ),
                (x,),
                (p,),
            )
            return hv

        self._jit_val = wrap(_obj)
        self._jit_val_ordinary = wrap(_obj_ordinary)
        self._jit_val_grad = wrap(_val_grad)
        self._jit_val_grad_ordinary = wrap(_val_grad_ordinary)
        self._jit_hessp_only = wrap(_hessp_only)
        self._jit_hessp_only_ordinary = wrap(_hessp_only_ordinary)
        self._jit_val_grad_hessp = wrap(_val_grad_hessp)
        self._jit_hessp_chunk = wrap(
            jax.vmap(_hessp_only, in_axes=(None, 0, None, None, None, None, None, None))
        )
        self._jit_hessp_meat_chunk = wrap(
            jax.vmap(_hessp_meat, in_axes=(None, 0, None, None, None, None, None, None))
        )
        self._jit_hessp_fisher_deb_chunk = wrap(
            jax.vmap(_hessp_fisher_deb, in_axes=(None, 0, None, None, None, None, None, None))
        )
        self._jit_hessp_fisher_full_chunk = wrap(
            jax.vmap(_hessp_fisher_full, in_axes=(None, 0, None, None, None, None, None, None))
        )
        self._jit_val_grad_hess = wrap(_val_grad_hess)

        # Batched API via jax.vmap over leading batch axis
        self._jit_val_batched = wrap(jax.vmap(_obj, in_axes=(0, None, None, None, None, None, None)))
        self._jit_val_grad_batched = wrap(jax.vmap(_val_grad, in_axes=(0, None, None, None, None, None, None)))
        self._jit_val_grad_hessp_batched = wrap(
            jax.vmap(_val_grad_hessp, in_axes=(0, 0, None, None, None, None, None, None))
        )
        self._jit_val_grad_hess_batched = wrap(
            jax.vmap(_val_grad_hess, in_axes=(0, None, None, None, None, None, None))
        )

        # Lazy-compiled split-meat and global-impact beta JVP kernels
        self._jit_split_meat_chunk: Optional[Callable[..., Any]] = None
        self._jit_beta_jvp_single: Optional[Callable[..., Any]] = None
        self._jit_lbeta_d2: Optional[Callable[..., Any]] = None

    def _current_args(self) -> tuple[Any, ...]:
        beta0 = self.bbstat.beta0 if self.bbstat.enabled else None
        return (
            self._nobs_j,
            self._lognobs_j,
            self._varnobs_j,
            jnp.asarray(self.x0, dtype=self.dtype),
            beta0,
            self._model_tensors(),
        )

    def _choose_hvp_chunk_size(self, n_active: int, *, extra_factor: float = 1.0) -> int:
        """Choose adaptive memory-budgeted HVP chunk size from problem dimensions and free GPU memory."""
        if n_active <= 0:
            return 1
        on_gpu = any(d.platform == "gpu" for d in jax.devices())
        default_cap = 64 if on_gpu else 32
        cap = int(self.hvp_batch) if (self.hvp_batch is not None and self.hvp_batch > 0) else default_cap
        cap = max(1, min(cap, n_active))

        # Estimate working memory per HVP direction in float64 (forward + reverse +
        # tangent + cotangent activations + cuBLAS GEMM autotune workspace).
        fold_mult = (2.5 * self._n_folds) if self._fold_debias_active() and self._n_folds else 1.0
        bb_mult = 2.0 if (self.bbstat.enabled and self.bbstat.binByBinStatMode == "full") else 1.0
        bytes_per_dir = max(
            1024,
            int(self.nbins * self.nproc * 8 * 56 * fold_mult * bb_mult * extra_factor)
            + int(self.npar * 8 * 16),
        )

        budget_bytes = int(2.0 * (1024**3))
        if on_gpu:
            free_b: Optional[float] = None
            try:
                stats = jax.devices()[0].memory_stats()
                if stats and "bytes_limit" in stats and "bytes_in_use" in stats:
                    free_b = max(0.0, float(stats["bytes_limit"]) - float(stats["bytes_in_use"]))
            except Exception:
                free_b = None
            if free_b is None:
                try:
                    import subprocess

                    out_s = subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                        stderr=subprocess.DEVNULL,
                        timeout=2.0,
                    ).decode("utf-8", errors="ignore").strip().splitlines()
                    if out_s:
                        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
                        gidx = int(vis) if vis.isdigit() and int(vis) < len(out_s) else 0
                        free_b = float(out_s[gidx].strip()) * (1024.0**2)
                except Exception:
                    free_b = None
            if free_b is not None:
                # Keep generous headroom for XLA workspace & cuBLAS scratch on 32 GB V100
                budget_bytes = int(max(128.0 * (1024**2), min(3.0 * (1024**3), 0.22 * free_b)))
            else:
                budget_bytes = int(2.0 * (1024**3))

        chosen = _vd.choose_hessian_batch_size_safe(
            n_active,
            bytes_per_dir,
            budget_bytes,
            cap,
        )
        logger.info(
            f"[hvp] chunk={chosen} (cap={cap}, n_active={n_active}, "
            f"est={bytes_per_dir / (1024**2):.1f} MiB/dir, budget={budget_bytes / (1024**3):.2f} GiB)"
        )
        return chosen

    def _assemble_hessian_chunked(
        self,
        chunk_fn: Callable[..., jax.Array],
        xv: jax.Array,
        args: tuple[Any, ...],
        *,
        extra_factor: float = 1.0,
    ) -> np.ndarray:
        """Assemble symmetric [npar, npar] Hessian using adaptive chunked HVPs with OOM halving retry."""
        active = np.where(~self.frozen_mask)[0]
        h_np = np.zeros((self.npar, self.npar), dtype=np.float64)
        if active.size == 0:
            return h_np

        chunk = self._choose_hvp_chunk_size(int(active.size), extra_factor=extra_factor)
        while True:
            try:
                eye_buf = np.zeros((chunk, self.npar), dtype=np.float64)
                for start in range(0, active.size, chunk):
                    sl = active[start : start + chunk]
                    eye_buf.fill(0.0)
                    for row_i, col_i in enumerate(sl):
                        eye_buf[row_i, col_i] = 1.0
                    hv_block = np.asarray(
                        chunk_fn(xv, jnp.asarray(eye_buf, dtype=self.dtype), *args),
                        dtype=np.float64,
                    )
                    h_np[sl, :] = hv_block[: sl.size, :]
                break
            except Exception as exc:
                if _is_oom_error(exc) and chunk > 1:
                    new_chunk = max(1, chunk // 2)
                    logger.warning(
                        f"HVP Hessian assembly OOM at chunk={chunk}; retrying with chunk={new_chunk}."
                    )
                    chunk = new_chunk
                    continue
                raise

        h_np = 0.5 * (h_np + h_np.T)
        h_np[self.frozen_mask, :] = 0.0
        h_np[:, self.frozen_mask] = 0.0
        return h_np

    def reduced_nll(self, x: Optional[Any] = None) -> float:
        xv = jnp.asarray(self.x if x is None else x, dtype=self.dtype)
        fn = self._jit_val_ordinary if self._mcstat_debias_suspended else self._jit_val
        return float(fn(xv, *self._current_args()))

    def loss_val(self, x: Optional[Any] = None) -> float:
        return self.reduced_nll(x)

    def loss_val_grad(self, x: Optional[Any] = None) -> tuple[float, np.ndarray]:
        xv = jnp.asarray(self.x if x is None else x, dtype=self.dtype)
        fn = self._jit_val_grad_ordinary if self._mcstat_debias_suspended else self._jit_val_grad
        v, g = fn(xv, *self._current_args())
        g_np = np.asarray(g, dtype=np.float64).copy()
        g_np[self.frozen_mask] = 0.0
        return float(v), g_np

    def loss_hessp(self, p: Any, x: Optional[Any] = None) -> np.ndarray:
        """Single Hessian-vector product without redundant value/grad recomputation."""
        xv = jnp.asarray(self.x if x is None else x, dtype=self.dtype)
        p_np = np.asarray(p, dtype=np.float64).ravel().copy()
        p_np[self.frozen_mask] = 0.0
        fn = self._jit_hessp_only_ordinary if self._mcstat_debias_suspended else self._jit_hessp_only
        hv = fn(xv, jnp.asarray(p_np, dtype=self.dtype), *self._current_args())
        hv_np = np.asarray(hv, dtype=np.float64).copy()
        hv_np[self.frozen_mask] = 0.0
        return hv_np

    def loss_val_grad_hessp(self, p: Any, x: Optional[Any] = None) -> tuple[float, np.ndarray, np.ndarray]:
        xv = jnp.asarray(self.x if x is None else x, dtype=self.dtype)
        p_np = np.asarray(p, dtype=np.float64).ravel().copy()
        p_np[self.frozen_mask] = 0.0
        if self._mcstat_debias_suspended:
            v, g = self._jit_val_grad_ordinary(xv, *self._current_args())
            hv = self._jit_hessp_only_ordinary(xv, jnp.asarray(p_np, dtype=self.dtype), *self._current_args())
        else:
            v, g, hv = self._jit_val_grad_hessp(xv, jnp.asarray(p_np, dtype=self.dtype), *self._current_args())
        g_np = np.asarray(g, dtype=np.float64).copy()
        hv_np = np.asarray(hv, dtype=np.float64).copy()
        g_np[self.frozen_mask] = 0.0
        hv_np[self.frozen_mask] = 0.0
        return float(v), g_np, hv_np

    def loss_val_grad_hess(self, x: Optional[Any] = None) -> tuple[float, np.ndarray, np.ndarray]:
        xv = jnp.asarray(self.x if x is None else x, dtype=self.dtype)
        args = self._current_args()
        if self.npar <= 32 and not self._mcstat_debias_suspended:
            v, g, h = self._jit_val_grad_hess(xv, *args)
            g_np = np.asarray(g, dtype=np.float64).copy()
            h_np = np.asarray(h, dtype=np.float64).copy()
            h_np = 0.5 * (h_np + h_np.T)
            g_np[self.frozen_mask] = 0.0
            h_np[self.frozen_mask, :] = 0.0
            h_np[:, self.frozen_mask] = 0.0
            return float(v), g_np, h_np

        v, g_np = self.loss_val_grad(x)
        chunk_fn = self._jit_hessp_chunk
        if self._mcstat_debias_suspended:
            chunk_fn = jax.jit(
                jax.vmap(
                    lambda xv_, pv_, *a_: self._jit_hessp_only_ordinary(xv_, pv_, *a_),
                    in_axes=(None, 0, None, None, None, None, None, None),
                )
            )
        h_np = self._assemble_hessian_chunked(chunk_fn, xv, args)
        return float(v), g_np, h_np

    def fisher_curvature(self, x: Optional[Any] = None, *, debiased: bool = True) -> np.ndarray:
        """Exact Gauss-Newton Fisher information curvature (1:1 upstream `fisher_curvature`)."""
        xv = jnp.asarray(self.x if x is None else x, dtype=self.dtype)
        args = self._current_args()
        chunk_fn = self._jit_hessp_fisher_deb_chunk if debiased else self._jit_hessp_fisher_full_chunk
        return self._assemble_hessian_chunked(chunk_fn, xv, args, extra_factor=1.2)

    def hess_ordinary_meat(self, x: Optional[Any] = None) -> np.ndarray:
        """Observed Hessian of the ordinary full-sample likelihood (sandwich meat)."""
        xv = jnp.asarray(self.x if x is None else x, dtype=self.dtype)
        args = self._current_args()
        return self._assemble_hessian_chunked(self._jit_hessp_meat_chunk, xv, args)

    def _build_split_meat_chunk_kernel(self) -> Callable[..., jax.Array]:
        if self._jit_split_meat_chunk is not None:
            return self._jit_split_meat_chunk

        use_jit = bool(getattr(self.options, "jitCompile", True))
        wrap = jax.jit if use_jit else (lambda fn: fn)
        assert self._jackknife_weights is not None
        _, w_A, w_B = self._jackknife_weights

        def _half_loss(x, F, nobs, lognobs, varnobs, beta0, mt):
            n_halves, norm_halves = self._compute_fold_yields_jax(
                x, mt, halves=True, return_norm=True, norm_folds_override=F
            )
            term_A = self._profile_single_term(
                n_halves[0],
                norm_halves[0],
                nobs,
                lognobs,
                varnobs,
                beta0,
                profile=True,
                full_nll=False,
                add_ubeta=False,
            )
            term_B = self._profile_single_term(
                n_halves[1],
                norm_halves[1],
                nobs,
                lognobs,
                varnobs,
                beta0,
                profile=True,
                full_nll=False,
                add_ubeta=False,
            )
            return -w_A * term_A - w_B * term_B

        def _one_col(x, p, nobs, lognobs, varnobs, x0, beta0, mt):
            del x0
            F0 = mt[2]
            v = mt[4]
            assert F0 is not None and v is not None
            Fmean = jnp.broadcast_to(jnp.mean(F0, axis=0, keepdims=True), F0.shape)
            vsum = jnp.sum(v, axis=0, keepdims=True)

            def cov_apply(u):
                vu = jnp.sum(v * u, axis=0, keepdims=True)
                return v * u - v * jnp.where(vsum > 0.0, vu / jnp.where(vsum > 0.0, vsum, 1.0), 0.0)

            def x_transpose(F_, pv_):
                return jax.grad(
                    lambda F__: jax.jvp(
                        lambda z_: _half_loss(z_, F__, nobs, lognobs, varnobs, beta0, mt), (x,), (pv_,)
                    )[1]
                )(F_)

            def x_times(F_, w_):
                return jax.grad(
                    lambda z_: jax.jvp(
                        lambda F__: _half_loss(z_, F__, nobs, lognobs, varnobs, beta0, mt), (F_,), (w_,)
                    )[1]
                )(x)

            u_z = x_transpose(F0, p)
            u_0 = x_transpose(Fmean, p)
            wl = jax.lax.stop_gradient(cov_apply(u_0))
            wq = jax.lax.stop_gradient(cov_apply(u_z - u_0))
            return x_times(Fmean, wl - 0.5 * wq) + x_times(F0, 0.5 * wq)

        self._jit_split_meat_chunk = wrap(
            jax.vmap(_one_col, in_axes=(None, 0, None, None, None, None, None, None))
        )
        return self._jit_split_meat_chunk

    def mcstat_split_meat(self, x: Optional[Any] = None) -> np.ndarray:
        """Exact k-fold split-contrast meat B_split (1:1 upstream, adaptive chunked HVP)."""
        if not self._fold_debias_active():
            return np.zeros((self.npar, self.npar), dtype=np.float64)
        xv = jnp.asarray(self.x if x is None else x, dtype=self.dtype)
        chunk_fn = self._build_split_meat_chunk_kernel()

        def _eval_once() -> np.ndarray:
            return self._assemble_hessian_chunked(
                chunk_fn, xv, self._current_args(), extra_factor=3.5
            )

        if not self._mcstat_asimov_on:
            return _eval_once()

        # Asimov sigma-point averaging (1:1 upstream _at_data_sigma_points)
        saved_nobs = self.nobs_np.copy()
        saved_var = None if self.varnobs_np is None else self.varnobs_np.copy()
        if self.varnobs_np is not None:
            var = self.varnobs_np
        elif self.covarianceFit:
            assert self.data_cov_inv_j is not None
            var = np.diag(np.linalg.inv(np.asarray(self.data_cov_inv_j, dtype=np.float64)))
        else:
            var = saved_nobs
        parts = []
        try:
            for sign in (1.0, -1.0):
                y = saved_nobs + sign * np.sqrt(np.maximum(var, 0.0))
                if self.chisqFit:
                    y = np.maximum(y, 1e-3 * saved_nobs)
                elif not self.covarianceFit:
                    y = np.maximum(y, 0.0)
                self.set_nobs(y, saved_var)
                parts.append(_eval_once())
        finally:
            self.set_nobs(saved_nobs, saved_var)
        return 0.5 * (parts[0] + parts[1])

    def mcstat_meat(self, cov_mode: Optional[str] = None, x: Optional[Any] = None) -> np.ndarray:
        """Dense sandwich meat H for k-fold debiasing (ordinary curvature + split-contrast meat)."""
        mode = self.covMode if cov_mode is None else str(cov_mode)
        if mode == "fisher":
            H = self.fisher_curvature(x, debiased=False)
        else:
            H = self.hess_ordinary_meat(x)
        if self._fold_debias_active():
            H = H + self.mcstat_split_meat(x)
        return 0.5 * (H + H.T)

    # --- Batched JAX vmap API (1:1 replacement for TF batched_api / batched_nll) ---

    def loss_val_batched(self, x_batch: np.ndarray) -> np.ndarray:
        xb = jnp.asarray(x_batch, dtype=self.dtype)
        return np.asarray(self._jit_val_batched(xb, *self._current_args()), dtype=np.float64)

    def loss_val_grad_batched(self, x_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xb = jnp.asarray(x_batch, dtype=self.dtype)
        v, g = self._jit_val_grad_batched(xb, *self._current_args())
        g_np = np.asarray(g, dtype=np.float64).copy()
        g_np[:, self.frozen_mask] = 0.0
        return np.asarray(v, dtype=np.float64), g_np

    def loss_val_grad_hessp_batched(
        self, x_batch: np.ndarray, p_batch: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xb = jnp.asarray(x_batch, dtype=self.dtype)
        pb = np.asarray(p_batch, dtype=np.float64).copy()
        pb[:, self.frozen_mask] = 0.0
        v, g, hv = self._jit_val_grad_hessp_batched(xb, jnp.asarray(pb, dtype=self.dtype), *self._current_args())
        g_np = np.asarray(g, dtype=np.float64).copy()
        hv_np = np.asarray(hv, dtype=np.float64).copy()
        g_np[:, self.frozen_mask] = 0.0
        hv_np[:, self.frozen_mask] = 0.0
        return np.asarray(v, dtype=np.float64), g_np, hv_np

    def hessians_batched(self, x_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xb = jnp.asarray(x_batch, dtype=self.dtype)
        v, g, h = self._jit_val_grad_hess_batched(xb, *self._current_args())
        g_np = np.asarray(g, dtype=np.float64).copy()
        h_np = np.asarray(h, dtype=np.float64).copy()
        g_np[:, self.frozen_mask] = 0.0
        h_np[:, self.frozen_mask, :] = 0.0
        h_np[:, :, self.frozen_mask] = 0.0
        return np.asarray(v, dtype=np.float64), g_np, h_np

    # --- Postfit Covariance & EDM (Observed, Fisher, Sandwich) -------------

    def compute_postfit_covariances(self, cov_mode: Optional[str] = None) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """Compute `(edm, bread, cov_curv, cov_reported)` via Verus-verified `FitDispatchPlan`."""
        mode_str = self.covMode if cov_mode is None else str(cov_mode)
        plan = _vd.build_fit_dispatch_plan(
            _vd.FitDispatchRequest(
                cov_mode=_vd.CovMode(mode_str),
                debias_mode=_vd.DebiasMode(self.mcStatDebias),
                debias_cov_mode=_vd.DebiasCovMode(self.mcStatDebiasCov),
                has_folds=self._fold_debias_active(),
                has_mcstat_m=self.mcstat_M is not None,
                want_global_impacts=False,
                global_impacts_ok=True,
                has_external_postfit=False,
                external_has_cov=False,
                no_fit=False,
                prefit_only=False,
                no_hessian=False,
                no_edm=False,
                is_asimov=bool(self._mcstat_asimov_g0_j is not None),
            )
        )
        active = np.where(~self.frozen_mask)[0]

        if plan.effective_cov_mode == _vd.CovMode.FISHER:
            _, g = self.loss_val_grad()
            bread = self.fisher_curvature(debiased=True)
            meat_mode = "fisher"
        else:
            _, g, bread = self.loss_val_grad_hess()
            meat_mode = "observed"

        cov_curv = np.zeros((self.npar, self.npar), dtype=np.float64)
        edm = 0.0
        on_gpu = any(d.platform == "gpu" for d in jax.devices())
        if active.size > 0:
            b_act = 0.5 * (bread[np.ix_(active, active)] + bread[np.ix_(active, active)].T)
            cov_act = None
            if on_gpu and active.size >= 512:
                try:
                    c_j = jnp.linalg.inv(jnp.asarray(b_act, dtype=self.dtype))
                    c_np = np.asarray(c_j, dtype=np.float64)
                    if np.all(np.isfinite(c_np)):
                        cov_act = c_np
                except Exception:
                    cov_act = None
            if cov_act is None:
                try:
                    cov_act = np.linalg.inv(b_act)
                except np.linalg.LinAlgError:
                    cov_act = np.linalg.pinv(b_act)
            cov_act = 0.5 * (cov_act + cov_act.T)
            cov_curv[np.ix_(active, active)] = cov_act
            g_act = g[active]
            edm = float(0.5 * (g_act @ cov_act @ g_act))

        def _sandwich_mul(c_act: np.ndarray, m_act: np.ndarray) -> np.ndarray:
            if on_gpu and c_act.shape[0] >= 512:
                try:
                    cj = jnp.asarray(c_act, dtype=self.dtype)
                    mj = jnp.asarray(m_act, dtype=self.dtype)
                    s_np = np.asarray(cj @ mj @ cj, dtype=np.float64)
                    if np.all(np.isfinite(s_np)):
                        return 0.5 * (s_np + s_np.T)
                except Exception:
                    pass
            s_act = c_act @ m_act @ c_act
            return 0.5 * (s_act + s_act.T)

        # Sandwich covariance governed strictly by Verus-verified `plan.use_sandwich_cov`
        if not plan.use_sandwich_cov:
            cov_rep = cov_curv.copy()
        elif plan.debias_active and self.mcStatDebias == "continuousM" and self.mcstat_M is not None:
            meat = bread + self.mcstat_M
            cov_rep = np.zeros((self.npar, self.npar), dtype=np.float64)
            if active.size > 0:
                cov_rep[np.ix_(active, active)] = _sandwich_mul(
                    cov_curv[np.ix_(active, active)], meat[np.ix_(active, active)]
                )
        elif plan.debias_active and self.mcStatDebias == "kfold":
            meat = self.mcstat_meat(meat_mode)
            cov_rep = np.zeros((self.npar, self.npar), dtype=np.float64)
            if active.size > 0:
                cov_rep[np.ix_(active, active)] = _sandwich_mul(
                    cov_curv[np.ix_(active, active)], meat[np.ix_(active, active)]
                )
        elif plan.effective_cov_mode == _vd.CovMode.SANDWICH:
            # Explicit `--covMode sandwich` on an ordinary fit: Huber-White H_obs^-1 I_fisher H_obs^-1
            meat = self.fisher_curvature(debiased=False)
            cov_rep = np.zeros((self.npar, self.npar), dtype=np.float64)
            if active.size > 0:
                cov_rep[np.ix_(active, active)] = _sandwich_mul(
                    cov_curv[np.ix_(active, active)], meat[np.ix_(active, active)]
                )
        else:
            cov_rep = cov_curv.copy()

        self.bread = bread
        self.cov_curv = cov_curv
        self.cov = cov_rep
        self.edmval = edm
        self.mcstat_extra_var = (
            np.diag(cov_rep) - np.diag(cov_curv) if (plan.debias_active or plan.use_sandwich_cov) else None
        )
        return edm, bread, cov_curv, cov_rep

    def _compute_cov_and_edm(self) -> tuple[float, np.ndarray]:
        edm, _, _, cov_rep = self.compute_postfit_covariances()
        return edm, cov_rep

    # --- Minimization (Unconstrained & Hard-Constrained) -------------------

    @contextmanager
    def _ordinary_likelihood(self):
        prev = self._mcstat_debias_suspended
        self._mcstat_debias_suspended = True
        try:
            yield
        finally:
            self._mcstat_debias_suspended = prev

    def _minimize_unconstrained_leg(
        self,
        scipy_method: str,
        active: np.ndarray,
        *,
        gtol: Optional[float],
        maxiter: Optional[int],
    ) -> Any:
        x_base = self.x.copy()

        def _expand(z: np.ndarray) -> np.ndarray:
            full = x_base.copy()
            full[active] = z
            return full

        def _fun_and_grad(z: np.ndarray) -> tuple[float, np.ndarray]:
            val, g = self.loss_val_grad(_expand(z))
            g_act = g[active]
            if (not np.isfinite(val)) or (not np.all(np.isfinite(g_act))):
                # Guard non-finite trial steps so SciPy's trust-region sees rho=-inf
                # and cleanly shrinks the trust radius instead of stalling on NaN rho.
                return float(np.inf), np.zeros_like(z)
            return val, g_act

        def _hess(z: np.ndarray) -> np.ndarray:
            _, _, h = self.loss_val_grad_hess(_expand(z))
            ha = h[np.ix_(active, active)]
            if not np.all(np.isfinite(ha)):
                # Trial step landed outside the domain (where _fun_and_grad returned inf);
                # return finite identity so SciPy's trust-exact cleanly rejects the step
                # instead of crashing inside scipy.linalg.norm(hess, inf).
                return np.eye(active.size, dtype=np.float64)
            return 0.5 * (ha + ha.T)

        def _hessp(z: np.ndarray, p: np.ndarray) -> np.ndarray:
            p_full = np.zeros(self.npar, dtype=np.float64)
            p_full[active] = p
            hv = self.loss_hessp(p_full, _expand(z))
            hv_act = hv[active]
            if not np.all(np.isfinite(hv_act)):
                return np.zeros_like(p)
            return hv_act

        z_cur = x_base[active].copy()
        prev_loss: Optional[float] = None
        attempt = 0
        status2_retries = 0
        res: Any = None
        use_exact_krylov = False

        while True:
            sci_opts: dict[str, Any] = {}
            if maxiter is not None:
                sci_opts["maxiter"] = int(maxiter)
            if gtol is not None:
                sci_opts["gtol"] = float(gtol)
            if scipy_method == "trust-krylov" and use_exact_krylov:
                sci_opts["inexact"] = False

            cb = _FitterCallback(
                _expand(z_cur),
                early_stopping=self.earlyStopping,
                stall_rel_tol=self.stallRelTol,
                expand=_expand,
                snapshot_file=self.snapshot_file,
                snapshot_interval_hours=self.snapshot_interval,
                parms=self.parms,
            )

            try:
                if scipy_method in ("trust-exact", "dogleg"):
                    res = scipy.optimize.minimize(
                        _fun_and_grad,
                        z_cur,
                        method=scipy_method,
                        jac=True,
                        hess=_hess,
                        tol=0.0,
                        callback=cb,
                        options=sci_opts,
                    )
                elif scipy_method in ("trust-krylov", "trust-ncg"):
                    res = scipy.optimize.minimize(
                        _fun_and_grad,
                        z_cur,
                        method=scipy_method,
                        jac=True,
                        hessp=_hessp,
                        tol=0.0,
                        callback=cb,
                        options=sci_opts,
                    )
                else:
                    res = scipy.optimize.minimize(
                        _fun_and_grad,
                        z_cur,
                        method=scipy_method if scipy_method in ("BFGS", "L-BFGS-B", "CG") else "BFGS",
                        jac=True,
                        tol=0.0,
                        callback=cb,
                        options=sci_opts,
                    )
            except Exception as exc:
                z_cur = cb.xval[active].copy()
                last_loss = cb.loss_history[-1] if cb.loss_history else None
                if cb.stopped_early:
                    if (
                        prev_loss is not None
                        and last_loss is not None
                        and not (
                            np.isfinite(last_loss)
                            and (
                                not np.isfinite(prev_loss)
                                or last_loss < prev_loss - RESTART_MIN_IMPROVEMENT * max(1.0, abs(prev_loss))
                            )
                        )
                    ):
                        logger.info(
                            f"Restart did not reduce loss further ({prev_loss} -> {last_loss}); stopping."
                        )
                        res = SimpleNamespace(
                            x=z_cur.copy(),
                            fun=float(last_loss),
                            jac=_fun_and_grad(z_cur)[1],
                            success=False,
                            status=-2,
                            nit=cb.iiter,
                            message=str(exc),
                        )
                        break
                    if 0 <= self.max_restarts <= attempt:
                        res = SimpleNamespace(
                            x=z_cur.copy(),
                            fun=float(last_loss) if last_loss is not None else float("nan"),
                            jac=_fun_and_grad(z_cur)[1],
                            success=False,
                            status=-2,
                            nit=cb.iiter,
                            message=str(exc),
                        )
                        break
                    attempt += 1
                    prev_loss = last_loss
                    logger.info(
                        f"Minimizer stalled at loss {last_loss}; restarting (#{attempt}) to reset trust radius."
                    )
                    continue
                raise

            z_next = np.asarray(res.x, dtype=np.float64).copy()
            f_next = float(res.fun)
            g_next = np.asarray(res.jac, dtype=np.float64)
            g_norm = float(np.linalg.norm(g_next)) if np.all(np.isfinite(g_next)) else float("inf")

            # Recover from premature trust-krylov status=2 ("bad approximation") when gradient
            # is still large (ill-conditioned Lanczos recurrence loss of orthogonality).
            if (
                scipy_method == "trust-krylov"
                and int(getattr(res, "status", 0)) == 2
                and g_norm > 1e-4
                and status2_retries < 4
            ):
                improved = (
                    prev_loss is None
                    or (
                        np.isfinite(f_next)
                        and f_next < prev_loss - RESTART_MIN_IMPROVEMENT * max(1.0, abs(prev_loss))
                    )
                )
                if improved or not use_exact_krylov:
                    status2_retries += 1
                    prev_loss = f_next
                    z_cur = z_next
                    use_exact_krylov = True
                    logger.info(
                        f"trust-krylov exited with status=2 at ||g||={g_norm:.3e}, loss={f_next:.6f}; "
                        f"retrying (#{status2_retries}, inexact=False) with fresh trust radius."
                    )
                    continue

            z_cur = z_next
            break

        # Final Steihaug trust-ncg polish if trust-krylov still stopped with large gradient
        if (
            scipy_method == "trust-krylov"
            and res is not None
            and not bool(getattr(res, "success", False))
            and np.all(np.isfinite(res.jac))
            and float(np.linalg.norm(res.jac)) > 1e-3
        ):
            f_before = float(res.fun)
            g_before = float(np.linalg.norm(res.jac))
            logger.info(
                f"Polishing trust-krylov point (loss={f_before:.6f}, ||g||={g_before:.3e}) with trust-ncg."
            )
            ncg_opts: dict[str, Any] = {"gtol": 0.0 if gtol is None else float(gtol)}
            if maxiter is not None:
                ncg_opts["maxiter"] = int(maxiter)
            res_ncg = scipy.optimize.minimize(
                _fun_and_grad,
                z_cur,
                method="trust-ncg",
                jac=True,
                hessp=_hessp,
                tol=0.0,
                options=ncg_opts,
            )
            if np.isfinite(float(res_ncg.fun)) and float(res_ncg.fun) <= f_before:
                z_cur = np.asarray(res_ncg.x, dtype=np.float64).copy()
                res = res_ncg

        self.x = _expand(z_cur)
        if self.snapshot_file:
            try:
                _write_snapshot_h5(self.snapshot_file, self.x, self.parms, reason="converged")
            except Exception as exc:
                logger.warning(f"Failed to write converged snapshot: {exc}")
        return res

    def minimize(
        self,
        method: Optional[str] = None,
        maxiter: Optional[int] = None,
        *,
        mcstat_warm_start: bool = True,
    ) -> Any:
        m = str(method or getattr(self.options, "minimizerMethod", "trust-exact"))
        active = np.where(~self.frozen_mask)[0]

        if self.constraints:
            validate_minimizer_method(m, bool(self.constraints))
            cur_args = self._current_args()
            res = solve_trust_constr(
                loss_fn=lambda xv: self._compute_nll_jax(xv, *cur_args),
                x0=self.x.copy(),
                constraints=self.constraints,
                method=m,
                floating_mask=~self.frozen_mask,
                to_physical=self._to_physical_x,
                parms=[p.decode("utf-8") if isinstance(p, bytes) else str(p) for p in self.parms],
                gtol=float(getattr(self.options, "minimizerGtol", 1e-10) or 1e-10),
                xtol=float(getattr(self.options, "minimizerXtol", 1e-10) or 1e-10),
                barrier_tol=float(getattr(self.options, "minimizerBarrierTol", 1e-10) or 1e-10),
                maxiter=int(getattr(self.options, "minimizerMaxiter", maxiter or 500) or 500),
            )
            self.x = np.asarray(res["x"], dtype=np.float64).copy()
            pf = res.get("postfit")
            if isinstance(pf, dict) and pf.get("cov_held") is not None:
                self.cov = np.asarray(pf["cov_held"], dtype=np.float64).copy()
                self.edmval = float(pf.get("edm_tangent", 0.0) or 0.0)
            self.minimizer_result = res
            self.status = 0 if res.get("success", False) else 1
            return res

        if active.size == 0:
            self.cov = np.zeros((self.npar, self.npar), dtype=np.float64)
            self.cov_curv = self.cov.copy()
            self.edmval = 0.0
            self.status = 0
            return SimpleNamespace(x=self.x.copy(), success=True, fun=self.reduced_nll())

        scipy_method = m[3:] if m in ("tf-trust-exact", "tf-trust-ncg", "tf-trust-krylov") else m
        opt_gtol = getattr(self.options, "minimizerGtol", None)
        opt_maxiter = getattr(self.options, "minimizerMaxiter", None)
        eff_maxiter = int(opt_maxiter) if opt_maxiter is not None else (int(maxiter) if maxiter is not None else None)
        eff_gtol = float(opt_gtol) if opt_gtol is not None else None

        # Upstream 1:1 MC-stat debiasing warm start: minimize ordinary likelihood first
        if (
            mcstat_warm_start
            and self.mcstat_debias_active
            and not self._mcstat_debias_suspended
            and not self.is_linear
        ):
            logger.info(
                "MC-stat de-biasing: minimizing ordinary likelihood first for warm start."
            )
            warm_gtol = max(0.0 if eff_gtol is None else eff_gtol, 1e-3)
            with self._ordinary_likelihood():
                self._minimize_unconstrained_leg(
                    scipy_method, active, gtol=warm_gtol, maxiter=eff_maxiter
                )

        res = self._minimize_unconstrained_leg(
            scipy_method, active, gtol=eff_gtol, maxiter=eff_maxiter
        )
        self.minimizer_result = res
        if self.bbstat.enabled:
            self._profile_beta()

        edm, _ = self._compute_cov_and_edm()
        grad_norm = float(np.linalg.norm(res.jac)) if hasattr(res, "jac") and np.all(np.isfinite(res.jac)) else float("inf")
        self.status = 0 if (bool(getattr(res, "success", False)) or (np.isfinite(edm) and abs(edm) < 1e-5) or grad_norm < 1e-6) else 1
        logger.info(
            f"[minimize] done: method={scipy_method}, nit={getattr(res, 'nit', -1)}, "
            f"fun={float(getattr(res, 'fun', float('nan'))):.6f}, ||g||={grad_norm:.3e}, "
            f"edm={edm:.3e}, status={self.status}"
        )
        return res

    # --- Post-fit Diagnostics: Significance, Limits, Scans, Impacts, Chi2 --

    def profiled_nll_at_poi(self, param: str, value: float, mapping: Any = None) -> float:
        idx = self._parm_to_idx[param]
        saved_x = self.x.copy()
        saved_frozen = self.frozen_mask.copy()
        saved_fnames = list(self.frozen_params)
        saved_cov = self.cov.copy()
        saved_res = self.minimizer_result
        try:
            self.x[idx] = float(value)
            self.freeze_params(param)
            self.minimize(mcstat_warm_start=False)
            return self.reduced_nll()
        finally:
            self.x = saved_x
            self.frozen_mask = saved_frozen
            self.frozen_params = saved_fnames
            self.cov = saved_cov
            self.minimizer_result = saved_res

    def significance(self, param: str) -> dict[str, float]:
        if param not in self._parm_to_idx:
            raise ValueError(f"significance: unknown parameter {param!r}")
        idx = self._parm_to_idx[param]
        if idx >= self.npoi:
            raise ValueError(f"significance: {param} is not a POI")
        if self.frozen_mask[idx]:
            raise ValueError(f"significance: {param} is frozen in this fit")
        check_profile_unblinded(self.blinding, param_index=idx)

        mu_hat = float(self.x[idx])
        if not self.allowNegativeParam:
            mu_hat = mu_hat * mu_hat
        if mu_hat <= 0.0:
            return {"q0": 0.0, "Z": 0.0, "p0": 0.5, "poi_hat": mu_hat}

        nll_min = self.reduced_nll()
        nll_0 = self.profiled_nll_at_poi(param, 0.0)
        q0 = max(2.0 * (nll_0 - nll_min), 0.0)
        z0 = math.sqrt(q0)
        p0 = float(scipy_norm.sf(z0))
        return {"q0": q0, "Z": z0, "p0": p0, "poi_hat": mu_hat}

    def nll_scan(
        self, param: str, scan_range: float = 2.0, n_points: int = 7
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        idx = self._parm_to_idx[param]
        x_hat = float(self.x[idx])
        sigma = math.sqrt(max(float(self.cov[idx, idx]), 1e-12))
        grid = np.linspace(x_hat - scan_range * sigma, x_hat + scan_range * sigma, int(n_points))
        nlls = np.empty(grid.size, dtype=np.float64)
        edms = np.empty(grid.size, dtype=np.float64)
        saved_x = self.x.copy()
        saved_frozen = self.frozen_mask.copy()
        saved_fnames = list(self.frozen_params)
        saved_cov = self.cov.copy()
        try:
            self.freeze_params(param)
            for k, gv in enumerate(grid):
                self.x = saved_x.copy()
                self.x[idx] = float(gv)
                self.minimize(mcstat_warm_start=False)
                nlls[k] = self.reduced_nll()
                edms[k] = self.edmval
        finally:
            self.x = saved_x
            self.frozen_mask = saved_frozen
            self.frozen_params = saved_fnames
            self.cov = saved_cov
        d2nll = 2.0 * (nlls - float(np.min(nlls)))
        return grid, d2nll, edms

    def global_impact_group_labels(self, *, has_mcstat_extra: bool = False) -> list[str]:
        """Exact upstream `getGroupedImpactsAxes` column ordering for global impacts."""
        names = [
            g.decode("utf-8") if isinstance(g, bytes) else str(g)
            for g in getattr(self.indata, "systgroups", [])
        ]
        names.append("stat")
        if self.bbstat.enabled:
            names.append("binByBinStat")
            if self.bbstat.binByBinStatMode == "full":
                procs = [
                    p.decode("utf-8") if isinstance(p, bytes) else str(p)
                    for p in getattr(self.indata, "procs", [])
                ]
                names.extend([f"binByBinStat{p}" for p in procs])
        if has_mcstat_extra:
            names.extend(["mcStatDebias", "mcStat"])
        return names

    def _build_global_impacts_beta_kernels(self) -> tuple[Callable[..., jax.Array], Callable[..., jax.Array]]:
        if self._jit_beta_jvp_single is not None and self._jit_lbeta_d2 is not None:
            return self._jit_beta_jvp_single, self._jit_lbeta_d2

        use_jit = bool(getattr(self.options, "jitCompile", True))
        wrap = jax.jit if use_jit else (lambda fn: fn)

        def _profiled_beta(xv, nobs, lognobs, varnobs, beta0, mt):
            norm = self._expected_norm_jax(xv, mt, full=False)
            nexp = jnp.sum(norm, axis=-1)
            _, _, beta = self.bbstat.profile_and_apply(
                nexp,
                norm,
                nobs,
                varnobs,
                lognobs,
                profile=True,
                full=False,
                add_ubeta=False,
                beta0=beta0,
            )
            assert beta is not None
            return beta

        def _beta_jvp(xv, tangent_x, nobs, lognobs, varnobs, beta0, mt):
            _, dbeta = jax.jvp(
                lambda z: _profiled_beta(z, nobs, lognobs, varnobs, beta0, mt),
                (xv,),
                (tangent_x,),
            )
            return dbeta

        def _lbeta_d2(xv, nobs, lognobs, varnobs, beta0, mt):
            beta_hat = jax.lax.stop_gradient(_profiled_beta(xv, nobs, lognobs, varnobs, beta0, mt))
            u0 = jnp.zeros_like(beta_hat)

            def _lbeta_of_u(u):
                lb = self.bbstat.lbeta(beta_hat + u, full_nll=False, beta0=beta0)
                return jnp.asarray(0.0, dtype=self.dtype) if lb is None else lb

            # Diagonal of d^2 lbeta / d u^2 (lbeta is strictly separable across entries!)
            _, d2 = jax.jvp(jax.grad(_lbeta_of_u), (u0,), (jnp.ones_like(u0),))
            return jnp.sqrt(jnp.maximum(d2, 0.0))

        self._jit_beta_jvp_single = wrap(_beta_jvp)
        self._jit_lbeta_d2 = wrap(_lbeta_d2)
        return self._jit_beta_jvp_single, self._jit_lbeta_d2

    def global_impacts_parms(
        self,
        cov: Optional[np.ndarray] = None,
        mcstat_extra_var: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact likelihood-based global impacts (1:1 upstream JVP mode, O(n_beta) memory).

        Never materializes the `[npar, n_beta]` dense Jacobian (which OOMed at 5.4-6.97 GiB
        on 18,432-bin full-BB fits). Uses forward-mode JVP `sbeta * (dbeta/dx @ cov_col)`
        per POI/NOI target, matching `rabbit/impacts/global_impacts.py` 1:1.

        Returns `(impacts_x0, impacts_grouped)`:
          - `impacts_x0`: shape `(n_targets, npar)` over all parameters (unconstrained entries = 0).
          - `impacts_grouped`: shape `(n_targets, len(global_impact_group_labels(...)))`.
        """
        cov_use = self.cov if cov is None else np.asarray(cov, dtype=np.float64)
        noi_global = [self.nparams + int(i) for i in getattr(self.indata, "noiidxs", [])]
        targets = list(range(self.npoi)) + noi_global
        n_t = len(targets)
        has_mc_extra = mcstat_extra_var is not None
        group_labels = self.global_impact_group_labels(has_mcstat_extra=has_mc_extra)
        self._last_global_impact_group_labels = group_labels
        if n_t == 0:
            return (
                np.zeros((0, self.npar), dtype=np.float64),
                np.zeros((0, len(group_labels)), dtype=np.float64),
            )

        x_j = jnp.asarray(self.x, dtype=self.dtype)
        nobs_j, lognobs_j, varnobs_j, _, beta0_j, mt = self._current_args()

        cov_t = cov_use[targets, :]  # (n_t, npar)
        # Per-parameter x0 global impact over ALL npar parameters (Verus-verified kernel):
        # impacts_x0[t, j] = cov[t, j] * sqrt(max(cw[j], 0))
        imp_x0 = np.asarray(
            _vk.global_impacts_x0(
                jnp.asarray(cov_t, dtype=self.dtype),
                jnp.asarray(self.cw_np, dtype=self.dtype),
            ),
            dtype=np.float64,
        )
        imp_x0_sq = np.square(imp_x0)

        # Systematic groups (shifted into full-x by nparams)
        sgroup_idxs = list(getattr(self.indata, "systgroupidxs", []))
        cols: list[np.ndarray] = []
        for members in sgroup_idxs:
            mem_full = [self.nparams + int(m) for m in members]
            if mem_full:
                cols.append(np.sqrt(np.sum(imp_x0_sq[:, mem_full], axis=1)))
            else:
                cols.append(np.zeros(n_t, dtype=np.float64))

        # Bin-by-bin stat global impact via exact O(n_beta) forward-mode JVP,
        # bounded by Verus-verified `choose_global_impacts_chunk_size_safe`.
        var_bb = np.zeros(n_t, dtype=np.float64)
        imp_bb_proc: Optional[np.ndarray] = None
        if self.bbstat.enabled and beta0_j is not None:
            jvp_fn, d2_fn = self._build_global_impacts_beta_kernels()
            sbeta = d2_fn(x_j, nobs_j, lognobs_j, varnobs_j, beta0_j, mt)
            is_full = self.bbstat.binByBinStatMode == "full"
            if is_full:
                imp_bb_proc = np.zeros((n_t, self.nproc), dtype=np.float64)
            n_beta_est = int(self.nbins * (self.nproc if is_full else 1))
            bytes_per_target = max(1024, int(n_beta_est * 8 * 16 + self.npar * 8 * 4))
            gi_budget = 256 * 1024 * 1024
            gi_chunk = _vd.choose_global_impacts_chunk_size_safe(
                n_t,
                bytes_per_target,
                gi_budget,
                32,
            )
            for start in range(0, n_t, gi_chunk):
                end = min(n_t, start + gi_chunk)
                for ti in range(start, end):
                    c_j = jnp.asarray(cov_t[ti], dtype=self.dtype)
                    dbeta_j = jvp_fn(x_j, c_j, nobs_j, lognobs_j, varnobs_j, beta0_j, mt)
                    imp_b_sq = np.asarray(jnp.square(sbeta * dbeta_j), dtype=np.float64)
                    if is_full:
                        v_proc = np.sum(imp_b_sq, axis=0)  # (nproc,)
                        imp_bb_proc[ti, :] = np.sqrt(np.maximum(v_proc, 0.0))
                        var_bb[ti] = float(np.sum(v_proc))
                    else:
                        var_bb[ti] = float(np.sum(imp_b_sq))

        # Data stat remainder (clamped >= 0, Verus-verified kernel)
        var_tot = np.array([cov_use[t, t] for t in targets], dtype=np.float64)
        imp_stat = np.asarray(
            _vk.global_impacts_data_stat_rem(
                jnp.asarray(var_tot, dtype=self.dtype),
                jnp.asarray(cov_t, dtype=self.dtype),
                jnp.asarray(self.cw_np, dtype=self.dtype),
                jnp.asarray(var_bb, dtype=self.dtype),
            ),
            dtype=np.float64,
        )
        cols.append(imp_stat)

        if self.bbstat.enabled:
            cols.append(np.sqrt(np.maximum(var_bb, 0.0)))
            if imp_bb_proc is not None:
                for pi in range(self.nproc):
                    cols.append(imp_bb_proc[:, pi])

        if mcstat_extra_var is not None:
            mc_ex = np.asarray(mcstat_extra_var, dtype=np.float64).ravel()
            var_deb = np.maximum(mc_ex[targets], 0.0)
            var_mcstat = var_deb + (var_bb if self.bbstat.enabled else 0.0)
            cols.append(np.sqrt(var_deb))
            cols.append(np.sqrt(np.maximum(var_mcstat, 0.0)))

        grouped = np.stack(cols, axis=1) if cols else np.zeros((n_t, 0), dtype=np.float64)
        return imp_x0, grouped

    def chi2_mapping_response(
        self,
        mapping_fn: Optional[Callable[[jax.Array], jax.Array]] = None,
        *,
        ndf_reduction: int = 0,
        rtol: float = 1e-10,
    ) -> dict[str, Any]:
        """Compute postfit mapping chi2 via exact JAX fit-response scores & rank-reduced pseudo-inverse."""
        if mapping_fn is None:
            mapping_fn = lambda xv: self.expected_yield(xv, profile=True, full=False)

        x_j = jnp.asarray(self.x, dtype=self.dtype)
        nobs_j, lognobs_j, varnobs_j, x0_j, beta0_j, mt = self._current_args()

        def _res_fn(xv, nobs_v):
            return mapping_fn(xv) - nobs_v

        def _nll_fn(xv, nobs_v, x0_v):
            ln_v = jnp.log(jnp.where(nobs_v > 0.0, nobs_v, 1.0))
            return self._compute_nll_jax(xv, nobs_v, ln_v, varnobs_j, x0_v, beta0_j, mt, profile=True, full_nll=False)

        terms = compute_fit_response_terms_jax(_res_fn, _nll_fn, x_j, nobs_j, x0_j)
        var_n = (
            np.asarray(varnobs_j, dtype=np.float64)
            if varnobs_j is not None
            else np.maximum(self.nobs_np, 0.0)
        )
        var_x0 = np.where(self.cw_np > 0.0, 1.0 / np.where(self.cw_np > 0.0, self.cw_np, 1.0), 0.0)
        return chi2_fit_response(
            res=terms["res"],
            res_n=terms["res_n"],
            score_n=terms["score_n"],
            var_n=None if self.covarianceFit else var_n,
            data_cov_inv=np.asarray(self.data_cov_inv_j, dtype=np.float64) if self.covarianceFit else None,
            score_x0=terms["score_x0"],
            var_x0=var_x0,
            floating_mask=~self.frozen_mask,
            ndf_reduction=ndf_reduction,
            rtol=rtol,
        )

    def run_projected_saturated_fit(
        self,
        output_indices: Sequence[int] | dict[str, Sequence[int]],
        n_groups: int,
        *,
        mapping_tag: str = "projected",
        parent_snapshot_path: Optional[str] = None,
    ) -> dict[str, Any]:
        """Run blinded projected saturated composite fit warm-started at the main fit's physical minimum."""
        del n_groups
        if isinstance(output_indices, dict):
            idx_map = output_indices
        else:
            first_ch = next(iter(self.indata.channel_info.keys()), "ch0")
            idx_map = {first_ch: np.asarray(output_indices, dtype=np.int64)}
        sat_model = SaturatedProjectModel(self.indata, self.indata.channel_info, idx_map)
        comp_model = CompositeParamModel([self.param_model, sat_model])
        sat_fitter = JaxFitter(
            self.indata,
            comp_model,
            self.options,
            do_blinding=self.blinding.enabled,
            constraints=self.constraints,
            regularizer=self.regularizer,
        )
        sat_fitter.set_nobs(self.nobs_np, self.varnobs_np)
        n_orig = self.nparams
        n_sat = sat_model.nparams
        sat_fitter.x[:n_orig] = self.x[:n_orig]
        sat_fitter.x[n_orig : n_orig + n_sat] = 1.0
        sat_fitter.x[n_orig + n_sat :] = self.x[n_orig:]
        sat_fitter.x0[:n_orig] = self.x0[:n_orig]
        sat_fitter.x0[n_orig + n_sat :] = self.x0[n_orig:]

        nll_main = self.reduced_nll()
        nll_warm = sat_fitter.reduced_nll()
        sat_fitter.minimize(mcstat_warm_start=False)
        nll_sat = sat_fitter.reduced_nll()
        deviance = max(2.0 * (nll_main - nll_sat), 0.0)
        return {
            "fitter": sat_fitter,
            "nll_main": nll_main,
            "nll_warm": nll_warm,
            "nll_sat": nll_sat,
            "deviance": deviance,
            "snapshot_path": saturated_snapshot_path(parent_snapshot_path, mapping_tag),
            "ran_blinded": bool(sat_fitter.blinding.enabled),
        }

    def toyassign(
        self,
        rng: Optional[np.random.Generator] = None,
        *,
        randomize_parameters: bool = False,
        bayesian: bool = False,
    ) -> None:
        """Draw independent pseudodata + constraint centres (matching `test_toy_randomization.py`)."""
        gen = np.random.default_rng() if rng is None else rng
        nexp = np.asarray(self.expected_yield(profile=False, full=False), dtype=np.float64)
        if self.chisqFit:
            var = self.mc_variance_np if self.chisqVariance == "mc" else (
                self.varnobs_np if self.varnobs_np is not None else np.maximum(nexp, 0.0)
            )
            toy_obs = gen.normal(loc=nexp, scale=np.sqrt(np.maximum(var, 0.0)))
            self.set_nobs(toy_obs, var)
        else:
            toy_obs = gen.poisson(np.maximum(nexp, 0.0)).astype(np.float64)
            self.set_nobs(toy_obs)

        x0_new = self.x.copy()
        con = self.cw_np > 0.0
        std_x0 = np.where(con, 1.0 / np.sqrt(np.where(con, self.cw_np, 1.0)), 0.0)
        x0_new = x0_new + gen.normal(0.0, 1.0, size=self.npar) * std_x0
        self.x0 = x0_new

        if randomize_parameters:
            x_start = self.x.copy()
            x_start[con] = x_start[con] + gen.normal(0.0, 1.0, size=int(np.count_nonzero(con))) * std_x0[con]
            self.x = x_start
            self.bbstat.randomize_postfit(gen)
        elif bayesian:
            self.bbstat.randomize_bayes(gen)
        else:
            self.bbstat.randomize_frequentist(gen)


def make_fitter(
    indata: JaxFitInputData,
    param_model: JaxParamModel,
    options: Optional[Any] = None,
    *,
    do_blinding: bool = False,
    constraints: Optional[Sequence[Constraint]] = None,
    regularizer: Optional[Callable[[jax.Array], jax.Array]] = None,
) -> JaxFitter:
    return JaxFitter(
        indata,
        param_model,
        options,
        do_blinding=do_blinding,
        constraints=constraints,
        regularizer=regularizer,
    )


def run_jax_fit(
    h5_path: str,
    *,
    param_model: str | Sequence[str] = "Mu",
    asimov: bool = False,
    bbstat: str = "lite",
    bbstat_type: str = "gamma",
    bbstat_dynamic: bool = False,
    likelihood: str = "poisson",
    chisq_variance: Optional[str] = None,
    blind: bool = False,
    mcstat_debias: str = "none",
    cov_mode: str = "observed",
    minimizer: str = "trust-exact",
) -> dict[str, Any]:
    """High-level single-call entry point for fitting a rabbit HDF5 workspace."""
    indata = JaxFitInputData(h5_path)
    if isinstance(param_model, str):
        pm_tokens = param_model.strip().split()
        if len(pm_tokens) == 1:
            key = pm_tokens[0].lower()
            spec = ["Mu"] if key == "mu" else (["Ones"] if key == "ones" else pm_tokens)
        else:
            spec = pm_tokens
    else:
        spec = list(param_model)

    pm = load_models([spec], indata, allowNegativeParam=True)
    like_l = str(likelihood).lower()
    opts = _default_options(
        noBinByBinStat=(str(bbstat).lower() == "none"),
        binByBinStatMode="full" if str(bbstat).lower() == "full" else "lite",
        binByBinStatType=bbstat_type,
        binByBinStatDynamic=bool(bbstat_dynamic),
        chisqFit=(like_l == "chisq"),
        chisqVariance=chisq_variance if like_l == "chisq" else None,
        covarianceFit=(like_l in ("cov", "covariance")),
        mcStatDebias=mcstat_debias,
        covMode=cov_mode,
        minimizerMethod=minimizer,
    )
    fitter = JaxFitter(indata, pm, opts, do_blinding=bool(blind))
    if asimov:
        obs = np.asarray(fitter.expected_yield(profile=False, full=False), dtype=np.float64)
        fitter.set_nobs(obs)
        if fitter.mcstat_debias_active:
            fitter.set_mcstat_asimov(True)
    res = fitter.minimize(method=minimizer)
    return {
        "fitter": fitter,
        "result": res,
        "x": fitter.x.copy(),
        "cov": fitter.cov.copy(),
        "nll": fitter.reduced_nll(),
        "edm": fitter.edmval,
        "status": fitter.status,
    }


__all__ = ["JaxFitter", "make_fitter", "run_jax_fit"]
