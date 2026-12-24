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
from .gpu_trust_exact import minimize_trust_exact_jax
from .hybrid_logk import (
    HybridLogkSpec,
    build_hybrid_logk_from_host,
    compute_chunk_sparse_caps,
    hybrid_logk_matvec,
    hybrid_logk_rmatvec,
    materialize_hybrid_bin_chunk,
)
from .constraints import (
    CompositeConstraint,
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
        noHessian=False,
        noEDM=False,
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
        self._last_minimizer_method: str = ""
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
        # a single compact (hybrid dense+BCSR or dense 2D) copy to GPU.
        self._has_logk = self.nsyst > 0 and getattr(indata, "logk", None) is not None
        lk_host_raw: Optional[np.ndarray] = None
        self._logk_is_sparse = False
        self._logk_dense_j: Optional[jax.Array] = None
        self._logk_obs_2d_j: Optional[jax.Array] = None
        self._logk_full_2d_j: Optional[jax.Array] = None
        self._logk_obs_hybrid_j: Optional[tuple[Any, ...]] = None
        self._logk_hybrid_spec: Optional[HybridLogkSpec] = None
        self._logk_obs_indptr_h: Optional[np.ndarray] = None
        self._logk_full_hybrid_j: Optional[tuple[Any, ...]] = None
        self._logk_full_hybrid_spec: Optional[HybridLogkSpec] = None
        self._logk_k_dim: int = 0
        self._force_hybrid_logk = bool(getattr(self.options, "forceHybridLogk", False))
        self._disable_hybrid_logk = bool(getattr(self.options, "disableHybridLogk", False))
        self._force_bin_dgemm = bool(getattr(self.options, "forceBinDgemm", False))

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
        self._logk_folds_hybrid_j: Optional[tuple[Any, ...]] = None
        self._logk_folds_hybrid_spec: Optional[HybridLogkSpec] = None
        self._logk_folds_indptr_h: Optional[np.ndarray] = None
        self._logk_folds_j: Optional[Any] = None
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
                lk_f_obs = lk_f_np[:, : self.nbins]
                if not lk_f_obs.flags["C_CONTIGUOUS"]:
                    lk_f_obs = np.ascontiguousarray(lk_f_obs)
                k_dim_f = int(self._logk_k_dim) if self._logk_k_dim > 0 else int(
                    lk_f_obs.size // max(1, self._n_folds * self.nbins * self.nproc)
                )
                hyb_f = (
                    None
                    if self._disable_hybrid_logk
                    else build_hybrid_logk_from_host(
                        lk_f_obs,
                        n_folds=self._n_folds,
                        nbins=self.nbins,
                        nproc=self.nproc,
                        k_dim=k_dim_f,
                        force=self._force_hybrid_logk,
                    )
                )
                if hyb_f is not None:
                    self._logk_folds_hybrid_j, self._logk_folds_hybrid_spec, self._logk_folds_indptr_h = hyb_f
                    self._logk_folds_j = self._logk_folds_hybrid_j
                else:
                    self._logk_folds_obs_2d_j = jax.device_put(
                        lk_f_obs.reshape((self._n_folds * self.nbins * self.nproc, k_dim_f))
                    )
                    self._logk_folds_j = self._logk_folds_obs_2d_j
                del lk_f_obs
            del lk_f_np

        # Upload dense logk ONCE (Verus-verified hybrid dense+BCSR when compressible, else compact 2D)
        if self._has_logk and not self._logk_is_sparse and lk_host_raw is not None:
            k_dim = self._logk_k_dim
            lk_obs_view = lk_host_raw[: self.nbins]
            hyb_obs = (
                None
                if self._disable_hybrid_logk
                else build_hybrid_logk_from_host(
                    lk_obs_view,
                    n_folds=1,
                    nbins=self.nbins,
                    nproc=self.nproc,
                    k_dim=k_dim,
                    force=self._force_hybrid_logk,
                )
            )
            if hyb_obs is not None:
                self._logk_obs_hybrid_j, self._logk_hybrid_spec, self._logk_obs_indptr_h = hyb_obs
                if self.nbins == self.nbinsfull:
                    self._logk_full_hybrid_j = self._logk_obs_hybrid_j
                    self._logk_full_hybrid_spec = self._logk_hybrid_spec
                else:
                    hyb_full = build_hybrid_logk_from_host(
                        lk_host_raw,
                        n_folds=1,
                        nbins=self.nbinsfull,
                        nproc=self.nproc,
                        k_dim=k_dim,
                        force=True,
                    )
                    assert hyb_full is not None
                    self._logk_full_hybrid_j, self._logk_full_hybrid_spec, _ = hyb_full
            else:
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

        # Cached linearization state for exact O(1)-primal HVP reuse inside minimize & Hessian assembly
        self._state_version: int = 0
        self._lin_hvp_cache: Optional[tuple[Any, ...]] = None
        self._lin_hvp_cache_key: Optional[tuple[Any, ...]] = None
        self._lin_hvp_last_x: Optional[np.ndarray] = None
        self._cached_mt: Optional[tuple[Any, ...]] = None
        self._has_frozen: bool = False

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

    def _invalidate_lin_cache(self) -> None:
        self._state_version += 1
        self._lin_hvp_cache = None
        self._lin_hvp_cache_key = None
        self._lin_hvp_last_x = None
        self._cached_mt = None

    def defaultassign(self) -> None:
        self.xdefaultassign()
        self.bbstat.beta0_default_assign()
        self.bbstat.beta_default_assign()
        self.external_cov_loaded = False
        self.external_cov_mask = None
        self._invalidate_lin_cache()

    def xdefaultassign(self) -> None:
        self.x = self.x0default_np.copy()
        self.x0 = self.x0default_np.copy()
        self._invalidate_lin_cache()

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
        self._invalidate_lin_cache()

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
        self._invalidate_lin_cache()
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
                try:
                    from rabbit import io_tools

                    res_ext = io_tools.get_fitresult(fext, fitresult_key)
                except ImportError as exc:
                    from .io_and_aux import _load_meta_from_h5

                    res_key = f"results_{fitresult_key}" if fitresult_key else "results"
                    if res_key not in fext:
                        raise ImportError(
                            f"load_fitresult({fitresult_file}) requires 'rabbit'/'wums' to read "
                            f"full fitresult HDF5 files (group '{res_key}' not found directly; "
                            f"snapshot files with 'x'/'parms' datasets work without wums): {exc}"
                        ) from exc
                    res_ext = _load_meta_from_h5(fext[res_key])
                    if not isinstance(res_ext, dict) or "parms" not in res_ext:
                        raise ImportError(
                            f"load_fitresult({fitresult_file}) could not unpack '{res_key}' without "
                            f"'rabbit'/'wums' installed: {exc}"
                        ) from exc

                parms_entry = res_ext["parms"]
                h_parms_ext = parms_entry.get() if hasattr(parms_entry, "get") else parms_entry
                if not hasattr(h_parms_ext, "values") or not hasattr(h_parms_ext, "axes"):
                    raise ImportError(
                        f"load_fitresult({fitresult_file}) unpacked 'parms' without a histogram "
                        "interface; install 'wums'/'hist' or pass a snapshot HDF5 with 'x'/'parms'."
                    )
                x_ext = np.asarray(h_parms_ext.values(), dtype=np.float64).ravel()
                parms_ext = np.array([str(p) for p in h_parms_ext.axes["parms"]], dtype=str)
                if "cov" in res_ext.keys():
                    cov_entry = res_ext["cov"]
                    h_cov_ext = cov_entry.get() if hasattr(cov_entry, "get") else cov_entry
                    cov_cand = np.asarray(h_cov_ext.values(), dtype=np.float64)
                    cov_st = res_ext.get("covstatus", None)
                    if (
                        (cov_st is None or int(cov_st) != 0)
                        and np.all(np.isfinite(cov_cand))
                        and np.any(cov_cand != 0.0)
                    ):
                        cov_ext = cov_cand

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
        self._has_frozen = bool(np.any(self.frozen_mask))

    def unfreeze_params(self, name_or_names: str | Sequence[str]) -> None:
        names = [name_or_names] if isinstance(name_or_names, (str, bytes)) else list(name_or_names)
        for nm in names:
            s = nm.decode("utf-8") if isinstance(nm, bytes) else str(nm)
            if s in self._parm_to_idx:
                self.frozen_mask[self._parm_to_idx[s]] = False
            if s in self.frozen_params:
                self.frozen_params.remove(s)
        self._has_frozen = bool(np.any(self.frozen_mask))

    @property
    def nfreeparms(self) -> int:
        return int(np.count_nonzero((self.cw_np == 0.0) & (~self.frozen_mask)))

    @property
    def ndfsat(self) -> int:
        return int(self.nbins - self.nfreeparms)

    # --- Explicit Model Tensor Pack (Zero Closed-Over Multi-GB Constants) --

    def _model_tensors(self) -> tuple[Any, ...]:
        """Explicit pytree of large model arrays passed to `@jax.jit` kernels."""
        if self._cached_mt is not None:
            return self._cached_mt
        logk_obs = (
            self._logk_obs_hybrid_j
            if self._logk_hybrid_spec is not None
            else self._logk_obs_2d_j
        )
        logk_folds = (
            self._logk_folds_hybrid_j
            if self._logk_folds_hybrid_spec is not None
            else self._logk_folds_obs_2d_j
        )
        mt = (
            self._norm_dense_j,
            logk_obs,
            self._norm_folds_j,
            logk_folds,
            self._sumw2_folds_j,
            self._mcstat_bb_dref_j,
            self._mcstat_bb_vref_j,
            self._mcstat_asimov_x0_j,
            self._mcstat_asimov_g0_j,
        )
        self._cached_mt = mt
        return mt

    def _logk_matvec(
        self, logk_buf: Any, mta: jax.Array, *, full: bool = False
    ) -> jax.Array:
        """Exact contraction `L @ mta` returning shape `(nb, nproc)` (hybrid or dense)."""
        spec = self._logk_full_hybrid_spec if full else self._logk_hybrid_spec
        if spec is not None:
            return hybrid_logk_matvec(logk_buf, spec, mta)
        nb = self.nbinsfull if full else self.nbins
        return jnp.matmul(logk_buf, mta).reshape((nb, self.nproc))

    def _logk_rmatvec(self, logk_buf: Any, u_z: jax.Array) -> jax.Array:
        """Exact adjoint contraction `L^T @ u_z` returning shape `(k_dim,)` (obs bins)."""
        if self._logk_hybrid_spec is not None:
            return hybrid_logk_rmatvec(logk_buf, self._logk_hybrid_spec, u_z)
        return jnp.matmul(u_z.reshape((-1,)), logk_buf)

    def _logk_folds_matvec(self, lk_f_buf: Any, mta: jax.Array) -> jax.Array:
        """Exact contraction `L_folds @ mta` returning shape `(k_folds, nbins, nproc)`."""
        if self._logk_folds_hybrid_spec is not None:
            return hybrid_logk_matvec(lk_f_buf, self._logk_folds_hybrid_spec, mta)
        assert self._n_folds is not None
        return jnp.matmul(lk_f_buf, mta).reshape((self._n_folds, self.nbins, self.nproc))

    def _logk_folds_rmatvec(self, lk_f_buf: Any, u_z_f: jax.Array) -> jax.Array:
        """Exact adjoint contraction `L_folds^T @ u_z_f` returning shape `(k_dim,)`."""
        if self._logk_folds_hybrid_spec is not None:
            return hybrid_logk_rmatvec(lk_f_buf, self._logk_folds_hybrid_spec, u_z_f)
        return jnp.matmul(u_z_f.reshape((-1,)), lk_f_buf)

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

        spec = self._logk_full_hybrid_spec if full else self._logk_hybrid_spec
        if spec is not None:
            lk_buf = self._logk_full_hybrid_j if full else logk_obs_2d_j
            assert lk_buf is not None
            delta = hybrid_logk_matvec(lk_buf, spec, mta)
            if self.systematic_type == "normal":
                return (norm_dense_j[:nb] + delta) * rnorm
            return norm_dense_j[:nb] * jnp.exp(jnp.clip(delta, -500.0, 500.0)) * rnorm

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
            logsnorm = self._logk_folds_matvec(lk_f_2d, mta)
            if log_normal and self.mcstat_fold_bound > 0.0 and logk_obs_2d_j is not None:
                logsnorm_full = self._logk_matvec(logk_obs_2d_j, mta, full=False)[None, :, :]
                logsnorm = logsnorm_full + _bound_fold_deviation(
                    logsnorm - logsnorm_full,
                    self.mcstat_fold_bound,
                    mode=self.mcstat_fold_bound_form,
                )
            add_scale = 1.0
        else:
            assert logk_obs_2d_j is not None
            logsnorm = self._logk_matvec(logk_obs_2d_j, mta, full=False)[None, :, :]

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

        # Lazy-compiled split-meat, linearized HVP/Fisher/split-meat, GPU Cholesky, and global-impact kernels
        self._jit_split_meat_chunk: Optional[Callable[..., Any]] = None
        self._jit_beta_jvp_single: Optional[Callable[..., Any]] = None
        self._jit_beta_jvp_batch: Optional[Callable[..., Any]] = None
        self._jit_lbeta_d2: Optional[Callable[..., Any]] = None
        self._jit_lin_build_cache: dict[tuple[bool, bool], Callable[..., Any]] = {}
        self._jit_lin_hvp_single: dict[tuple[bool, bool], Callable[..., Any]] = {}
        self._jit_lin_hvp_chunk: dict[tuple[bool, bool], Callable[..., Any]] = {}
        self._jit_lin_fisher_build: dict[bool, Callable[..., Any]] = {}
        self._jit_lin_fisher_chunk: dict[bool, Callable[..., Any]] = {}
        self._jit_lin_split_meat_build: Optional[Callable[..., Any]] = None
        self._jit_lin_split_meat_chunk: Optional[Callable[..., Any]] = None
        self._jit_cho_inv: Optional[Callable[..., Any]] = None
        self._jit_lu_inv: Optional[Callable[..., Any]] = None
        self._lin_pm_table_cached: Optional[tuple[Any, ...]] = None
        self._lin_pm_table_built: bool = False
        self._jit_bin_dgemm_hess_kernels: dict[tuple[Any, ...], tuple[Any, ...]] = {}
        self._jit_bin_dgemm_fisher_kernels: dict[tuple[Any, ...], tuple[Any, ...]] = {}

    def _can_use_linearized_hvp(self) -> bool:
        """True when exact per-bin cached linearization applies (zero approximation)."""
        return bool(
            (not self.covarianceFit)
            and (self.allowNegativeParam or self.npoi == 0)
            and (not self._logk_is_sparse)
            and self._has_logk
        )

    def _eval_rnorm_pm(self, x_pm: jax.Array) -> jax.Array:
        rnorm = self.param_model.compute(x_pm, full=False)
        if rnorm.shape[0] == 1 and self.nbins > 1:
            return jnp.broadcast_to(rnorm, (self.nbins, self.nproc))
        return rnorm[: self.nbins]

    def _split_halves_transpose(self, u_a: jax.Array, u_b: jax.Array, k: int) -> jax.Array:
        a_n = k // 2
        b_n = k - a_n
        sa = (k / float(a_n)) * u_a[None, :, :]
        sb = (k / float(b_n)) * u_b[None, :, :]
        return jnp.concatenate(
            [
                jnp.broadcast_to(sa, (a_n, self.nbins, self.nproc)),
                jnp.broadcast_to(sb, (b_n, self.nbins, self.nproc)),
            ],
            axis=0,
        )

    def _bin_grad_and_hess_y(
        self,
        phi_fn: Callable[[jax.Array], jax.Array],
        y: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Exact per-bin gradient `(nbins, nproc)` & Hessian `(nbins, nproc, nproc)` in `nproc` JVPs."""
        grad_fn = jax.grad(phi_fn)
        g_y = grad_fn(y)
        eye_p = jnp.eye(self.nproc, dtype=self.dtype)
        E = jnp.broadcast_to(eye_p[:, None, :], (self.nproc, self.nbins, self.nproc))
        W_cols = jax.vmap(lambda e_q: jax.jvp(grad_fn, (y,), (e_q,))[1], in_axes=0)(E)
        W_y = jnp.transpose(W_cols, (1, 2, 0))
        return g_y, W_y

    def _get_linearized_hvp_kernels(
        self, *, use_kfold: bool, meat: bool
    ) -> tuple[Callable[..., Any], Callable[..., jax.Array], Callable[..., jax.Array]]:
        key = (bool(use_kfold), bool(meat))
        if key in self._jit_lin_hvp_single:
            return (
                self._jit_lin_build_cache[key],
                self._jit_lin_hvp_single[key],
                self._jit_lin_hvp_chunk[key],
            )

        use_jit = bool(getattr(self.options, "jitCompile", True))
        wrap = jax.jit if use_jit else (lambda fn: fn)
        log_normal = self.systematic_type == "log_normal"
        sym = self.symmetric_tensor
        nparams = self.nparams
        nsyst = self.nsyst
        pm_linear = bool(getattr(self.param_model, "is_linear", False))
        ext_terms = self.external_terms if (use_kfold and not meat) else self.external_terms_non_mcstat
        has_ext_or_reg = bool(ext_terms) or (self.regularizer is not None)
        kfold_on = bool(use_kfold and (not meat) and self.mcStatDebias == "kfold" and self._norm_folds_j is not None)
        k_folds = int(self._n_folds) if (kfold_on and self._n_folds is not None) else 0
        split_lk = bool(kfold_on and (self._logk_folds_j is not None))
        use_fold_bound = bool(split_lk and log_normal and self.mcstat_fold_bound > 0.0)
        if kfold_on:
            assert self._jackknife_weights is not None
            w_full, w_A, w_B = self._jackknife_weights
        else:
            w_full, w_A, w_B = 1.0, 0.0, 0.0

        def _mta_tail(th: jax.Array) -> jax.Array:
            return _vk.rabbit_half_mthetaalpha(th)[nsyst:]

        def _build_cache(x, nobs, lognobs, varnobs, x0, beta0, mt):
            del x0
            norm_dense_j = mt[0][: self.nbins]
            lk_obs = mt[1]
            nf = mt[2]
            lk_f = mt[3]
            dref_j = mt[5]
            vref_j = mt[6]

            x_phys = self._to_physical_x(x)
            x_pm = x_phys[:nparams]
            theta = x_phys[nparams:]
            rnorm = self._eval_rnorm_pm(x_pm) if nparams > 0 else jnp.ones((self.nbins, self.nproc), dtype=self.dtype)

            if sym:
                mta = theta
                d1_tail = jnp.zeros((0,), dtype=self.dtype)
                d2_tail = jnp.zeros((0,), dtype=self.dtype)
            else:
                mta = _vk.rabbit_half_mthetaalpha(theta)
                ones_th = jnp.ones_like(theta)
                d1_tail = jax.jvp(_mta_tail, (theta,), (ones_th,))[1]
                d2_tail = jax.jvp(lambda z: jax.jvp(_mta_tail, (z,), (ones_th,))[1], (theta,), (ones_th,))[1]

            z_full = self._logk_matvec(lk_obs, mta, full=False)
            if log_normal:
                clip_full = jnp.where((z_full > -500.0) & (z_full < 500.0), 1.0, 0.0)
                n0_expz = norm_dense_j * jnp.exp(jnp.clip(z_full, -500.0, 500.0))
                y_full = n0_expz * rnorm
            else:
                clip_full = jnp.ones_like(z_full)
                n0_expz = norm_dense_j + z_full
                y_full = n0_expz * rnorm

            comp_on = bool(
                dref_j is not None
                and vref_j is not None
                and (kfold_on or meat or (use_kfold and self.mcStatDebias == "continuousM"))
            )

            def _phi_full(y_in: jax.Array) -> jax.Array:
                ne = jnp.sum(y_in, axis=-1)
                val = w_full * self._profile_single_term(
                    ne, y_in, nobs, lognobs, varnobs, beta0, profile=True, full_nll=False, add_ubeta=True
                )
                if comp_on:
                    u = self._mcstat_bb_u(y_in)
                    if u is not None:
                        val = val + compute_mcstat_bb_compensator(
                            u, dref_j, vref_j, fold_debias=kfold_on, meat=meat
                        )
                return val

            g_full, W_full = self._bin_grad_and_hess_y(_phi_full, y_full)

            if kfold_on:
                assert nf is not None
                if split_lk:
                    z_f_raw = self._logk_folds_matvec(lk_f, mta)
                    if use_fold_bound:
                        u_fb = z_f_raw - z_full[None, :, :]
                        fb_val = _bound_fold_deviation(u_fb, self.mcstat_fold_bound, mode=self.mcstat_fold_bound_form)
                        z_f_eff = z_full[None, :, :] + fb_val
                        _fb_sum = lambda s: jnp.sum(
                            _bound_fold_deviation(s, self.mcstat_fold_bound, mode=self.mcstat_fold_bound_form)
                        )
                        d1_fb = jax.grad(_fb_sum)(u_fb)
                        d2_fb = jax.grad(lambda s: jnp.sum(jax.grad(_fb_sum)(s)))(u_fb)
                    else:
                        z_f_eff = z_f_raw
                        d1_fb = jnp.ones((1,), dtype=self.dtype)
                        d2_fb = jnp.zeros((1,), dtype=self.dtype)
                else:
                    z_f_eff = jnp.broadcast_to(z_full[None, :, :], (k_folds, self.nbins, self.nproc))
                    d1_fb = jnp.ones((1,), dtype=self.dtype)
                    d2_fb = jnp.zeros((1,), dtype=self.dtype)

                if log_normal:
                    clip_f = jnp.where((z_f_eff > -500.0) & (z_f_eff < 500.0), 1.0, 0.0)
                    n0f_expz = nf * jnp.exp(jnp.clip(z_f_eff, -500.0, 500.0))
                    y_f = n0f_expz * rnorm[None, :, :]
                else:
                    clip_f = jnp.ones_like(z_f_eff)
                    add_sc = 1.0 if split_lk else (1.0 / k_folds)
                    n0f_expz = nf
                    y_f = nf * rnorm[None, :, :] + add_sc * z_f_eff

                y_halves = split_halves(y_f)

                def _phi_A(y_in: jax.Array) -> jax.Array:
                    return -w_A * self._profile_single_term(
                        jnp.sum(y_in, axis=-1), y_in, nobs, lognobs, varnobs, beta0,
                        profile=True, full_nll=False, add_ubeta=False,
                    )

                def _phi_B(y_in: jax.Array) -> jax.Array:
                    return -w_B * self._profile_single_term(
                        jnp.sum(y_in, axis=-1), y_in, nobs, lognobs, varnobs, beta0,
                        profile=True, full_nll=False, add_ubeta=False,
                    )

                g_A, W_A = self._bin_grad_and_hess_y(_phi_A, y_halves[0])
                g_B, W_B = self._bin_grad_and_hess_y(_phi_B, y_halves[1])
                g_yf = self._split_halves_transpose(g_A, g_B, k_folds)
            else:
                n0f_expz = jnp.zeros((1,), dtype=self.dtype)
                y_f = jnp.zeros((1,), dtype=self.dtype)
                clip_f = jnp.zeros((1,), dtype=self.dtype)
                d1_fb = jnp.zeros((1,), dtype=self.dtype)
                d2_fb = jnp.zeros((1,), dtype=self.dtype)
                g_yf = jnp.zeros((1,), dtype=self.dtype)
                W_A = jnp.zeros((1,), dtype=self.dtype)
                W_B = jnp.zeros((1,), dtype=self.dtype)

            # Precompute g_mta_tail ONLY when asymmetric (needed for diagonal m''(theta) term)
            if not sym:
                g_zfull_primal = (g_full * y_full * clip_full) if log_normal else (g_full * rnorm)
                if kfold_on:
                    g_zeff_primal = (
                        (g_yf * y_f * clip_f)
                        if log_normal
                        else (g_yf * (1.0 if split_lk else (1.0 / k_folds)))
                    )
                    if split_lk:
                        if use_fold_bound:
                            g_mta_f = self._logk_folds_rmatvec(lk_f, g_zeff_primal * d1_fb)
                            g_zfull_primal = g_zfull_primal + jnp.sum(g_zeff_primal * (1.0 - d1_fb), axis=0)
                        else:
                            g_mta_f = self._logk_folds_rmatvec(lk_f, g_zeff_primal)
                        g_mta_tot = self._logk_rmatvec(lk_obs, g_zfull_primal) + g_mta_f
                    else:
                        g_zfull_primal = g_zfull_primal + jnp.sum(g_zeff_primal, axis=0)
                        g_mta_tot = self._logk_rmatvec(lk_obs, g_zfull_primal)
                else:
                    g_mta_tot = self._logk_rmatvec(lk_obs, g_zfull_primal)
                g_mta_tail = g_mta_tot[nsyst:]
            else:
                g_mta_tail = jnp.zeros((0,), dtype=self.dtype)

            return (
                x_phys,
                rnorm,
                n0_expz,
                y_full,
                clip_full,
                g_full,
                W_full,
                d1_tail,
                d2_tail,
                g_mta_tail,
                n0f_expz,
                y_f,
                clip_f,
                d1_fb,
                d2_fb,
                g_yf,
                W_A,
                W_B,
            )

        def _hvp_lin(p, cache, mt):
            (
                x_phys,
                rnorm,
                n0_expz,
                y_full,
                clip_full,
                g_full,
                W_full,
                d1_tail,
                d2_tail,
                g_mta_tail,
                n0f_expz,
                y_f,
                clip_f,
                d1_fb,
                d2_fb,
                g_yf,
                W_A,
                W_B,
            ) = cache
            lk_obs = mt[1]
            lk_f = mt[3]

            dp_pm = p[:nparams]
            dp_th = p[nparams:]

            if nparams > 0:
                x_pm = x_phys[:nparams]
                _, dr = jax.jvp(self._eval_rnorm_pm, (x_pm,), (dp_pm,))
            else:
                dr = jnp.zeros((self.nbins, self.nproc), dtype=self.dtype)

            dmta = dp_th if sym else jnp.concatenate([dp_th, d1_tail * dp_th], axis=0)

            dz_full = self._logk_matvec(lk_obs, dmta, full=False)
            dz_full_c = dz_full * clip_full
            if log_normal:
                dy_full = y_full * dz_full_c + n0_expz * dr
                d2y_full = jnp.einsum("bpq,bq->bp", W_full, dy_full)
                u_zfull = (y_full * d2y_full + g_full * dy_full) * clip_full
                u_r_tot = n0_expz * (d2y_full + g_full * dz_full_c)
                w_r_tot = g_full * n0_expz
            else:
                dy_full = rnorm * dz_full + n0_expz * dr
                d2y_full = jnp.einsum("bpq,bq->bp", W_full, dy_full)
                u_zfull = rnorm * d2y_full + g_full * dr
                u_r_tot = n0_expz * d2y_full + g_full * dz_full
                w_r_tot = g_full * n0_expz

            u_zf_raw = None
            if kfold_on:
                if split_lk:
                    dz_f_raw = self._logk_folds_matvec(lk_f, dmta)
                    if use_fold_bound:
                        du_fb = dz_f_raw - dz_full[None, :, :]
                        dz_f_eff = dz_full[None, :, :] + d1_fb * du_fb
                    else:
                        du_fb = None
                        dz_f_eff = dz_f_raw
                else:
                    du_fb = None
                    dz_f_eff = jnp.broadcast_to(dz_full[None, :, :], (k_folds, self.nbins, self.nproc))

                dz_f_c = dz_f_eff * clip_f
                if log_normal:
                    dy_f = y_f * dz_f_c + n0f_expz * dr[None, :, :]
                else:
                    add_sc = 1.0 if split_lk else (1.0 / k_folds)
                    dy_f = n0f_expz * dr[None, :, :] + add_sc * dz_f_eff

                dy_halves = split_halves(dy_f)
                d2_A = jnp.einsum("bpq,bq->bp", W_A, dy_halves[0])
                d2_B = jnp.einsum("bpq,bq->bp", W_B, dy_halves[1])
                d2_yf = self._split_halves_transpose(d2_A, d2_B, k_folds)

                if log_normal:
                    u_zeff = (y_f * d2_yf + g_yf * dy_f) * clip_f
                    u_r_tot = u_r_tot + jnp.sum(n0f_expz * (d2_yf + g_yf * dz_f_c), axis=0)
                    w_r_tot = w_r_tot + jnp.sum(g_yf * n0f_expz, axis=0)
                else:
                    add_sc = 1.0 if split_lk else (1.0 / k_folds)
                    u_zeff = add_sc * d2_yf
                    u_r_tot = u_r_tot + jnp.sum(n0f_expz * d2_yf, axis=0)
                    w_r_tot = w_r_tot + jnp.sum(g_yf * n0f_expz, axis=0)

                if split_lk:
                    if use_fold_bound:
                        assert du_fb is not None
                        u_d2 = (g_yf * y_f * clip_f) * d2_fb * du_fb
                        u_zf_raw = u_zeff * d1_fb + u_d2
                        u_zfull = u_zfull + jnp.sum(u_zeff * (1.0 - d1_fb) - u_d2, axis=0)
                    else:
                        u_zf_raw = u_zeff
                else:
                    u_zfull = u_zfull + jnp.sum(u_zeff, axis=0)

            hv_mta = self._logk_rmatvec(lk_obs, u_zfull)
            if u_zf_raw is not None:
                hv_mta = hv_mta + self._logk_folds_rmatvec(lk_f, u_zf_raw)

            if sym:
                hv_th = hv_mta
            else:
                hv_th = hv_mta[:nsyst] + d1_tail * hv_mta[nsyst:] + g_mta_tail * d2_tail * dp_th

            if nparams > 0:
                x_pm = x_phys[:nparams]
                _, vjp_r = jax.vjp(self._eval_rnorm_pm, x_pm)
                hv_pm = vjp_r(u_r_tot)[0]
                if not pm_linear:
                    _, inner_pm = jax.jvp(
                        lambda z: jax.grad(lambda zz: jnp.sum(w_r_tot * self._eval_rnorm_pm(zz)))(z),
                        (x_pm,),
                        (dp_pm,),
                    )
                    hv_pm = hv_pm + inner_pm
                hv = jnp.concatenate([hv_pm, hv_th], axis=0)
            else:
                hv = hv_th

            # Gaussian constraint quadratic term: cw * dp
            hv = hv + self.cw * p

            # External terms & regularizer (zero logk — tiny!)
            if has_ext_or_reg:
                def _ext_reg(z_phys: jax.Array) -> jax.Array:
                    tot = jnp.asarray(0.0, dtype=self.dtype)
                    if ext_terms:
                        ev = compute_external_nll(ext_terms, z_phys, dtype=self.dtype, full_nll=False)
                        if ev is not None:
                            tot = tot + ev
                    if self.regularizer is not None:
                        tot = tot + self.regularizer(z_phys)
                    return tot

                _, hv_er = jax.jvp(jax.grad(_ext_reg), (x_phys,), (p,))
                hv = hv + hv_er

            return hv

        build_j = wrap(_build_cache)
        single_j = wrap(_hvp_lin)
        chunk_j = wrap(jax.vmap(_hvp_lin, in_axes=(0, None, None)))
        self._jit_lin_build_cache[key] = build_j
        self._jit_lin_hvp_single[key] = single_j
        self._jit_lin_hvp_chunk[key] = chunk_j
        return build_j, single_j, chunk_j

    def _get_linearized_cache(
        self, x_np: np.ndarray, *, use_kfold: bool, meat: bool
    ) -> tuple[Any, ...]:
        """Return cached GPU linearization at `x_np`, rebuilding only when `x` or state changes."""
        mode_key = (bool(use_kfold), bool(meat), self._state_version)
        if (
            self._lin_hvp_cache is not None
            and self._lin_hvp_cache_key == mode_key
            and self._lin_hvp_last_x is not None
            and np.array_equal(x_np, self._lin_hvp_last_x)
        ):
            return self._lin_hvp_cache
        build_j, _, _ = self._get_linearized_hvp_kernels(use_kfold=use_kfold, meat=meat)
        xv = jnp.asarray(x_np, dtype=self.dtype)
        cache = build_j(xv, *self._current_args())
        self._lin_hvp_cache = cache
        self._lin_hvp_cache_key = mode_key
        self._lin_hvp_last_x = x_np.copy()
        return cache

    def _get_linearized_fisher_kernels(
        self, *, debiased: bool
    ) -> tuple[Callable[..., Any], Callable[..., jax.Array]]:
        key = bool(debiased)
        if key in self._jit_lin_fisher_chunk:
            return self._jit_lin_fisher_build[key], self._jit_lin_fisher_chunk[key]

        use_jit = bool(getattr(self.options, "jitCompile", True))
        wrap = jax.jit if use_jit else (lambda fn: fn)
        log_normal = self.systematic_type == "log_normal"
        sym = self.symmetric_tensor
        nparams = self.nparams
        nsyst = self.nsyst
        fold_active = bool(self.mcStatDebias == "kfold" and self._norm_folds_j is not None)
        k_folds = int(self._n_folds) if (fold_active and self._n_folds is not None) else 0
        split_lk = bool(fold_active and (self._logk_folds_j is not None))
        use_fold_bound = bool(split_lk and log_normal and self.mcstat_fold_bound > 0.0)
        marg_on = bool(self._mcstat_bb_comp_active and not (debiased and fold_active))
        ext_terms = self.external_terms if debiased else self.external_terms_non_mcstat
        has_ext_or_reg = bool(ext_terms) or (self.regularizer is not None)

        def _mta_tail(th: jax.Array) -> jax.Array:
            return _vk.rabbit_half_mthetaalpha(th)[nsyst:]

        def _build(x, nobs, lognobs, varnobs, x0, beta0, mt):
            del nobs, lognobs, x0, beta0
            norm_dense_j = mt[0][: self.nbins]
            lk_obs = mt[1]
            nf = mt[2]
            lk_f = mt[3]

            x_phys = self._to_physical_x(x)
            x_pm = x_phys[:nparams]
            theta = x_phys[nparams:]
            rnorm = self._eval_rnorm_pm(x_pm) if nparams > 0 else jnp.ones((self.nbins, self.nproc), dtype=self.dtype)
            if sym:
                mta = theta
                d1_tail = jnp.zeros((0,), dtype=self.dtype)
            else:
                mta = _vk.rabbit_half_mthetaalpha(theta)
                d1_tail = jax.jvp(_mta_tail, (theta,), (jnp.ones_like(theta),))[1]

            z_full = self._logk_matvec(lk_obs, mta, full=False)
            if log_normal:
                clip_full = jnp.where((z_full > -500.0) & (z_full < 500.0), 1.0, 0.0)
                n0_expz = norm_dense_j * jnp.exp(jnp.clip(z_full, -500.0, 500.0))
                y_full = n0_expz * rnorm
            else:
                clip_full = jnp.ones_like(z_full)
                n0_expz = norm_dense_j + z_full
                y_full = n0_expz * rnorm

            nexp_full = jnp.sum(y_full, axis=-1)
            var_bb = self._bb_model_variance_jax(y_full)

            if fold_active:
                assert nf is not None
                if split_lk:
                    z_f_raw = self._logk_folds_matvec(lk_f, mta)
                    if use_fold_bound:
                        u_fb = z_f_raw - z_full[None, :, :]
                        z_f_eff = z_full[None, :, :] + _bound_fold_deviation(
                            u_fb, self.mcstat_fold_bound, mode=self.mcstat_fold_bound_form
                        )
                        _fb_sum = lambda s: jnp.sum(
                            _bound_fold_deviation(s, self.mcstat_fold_bound, mode=self.mcstat_fold_bound_form)
                        )
                        d1_fb = jax.grad(_fb_sum)(u_fb)
                    else:
                        z_f_eff = z_f_raw
                        d1_fb = jnp.ones((1,), dtype=self.dtype)
                else:
                    z_f_eff = jnp.broadcast_to(z_full[None, :, :], (k_folds, self.nbins, self.nproc))
                    d1_fb = jnp.ones((1,), dtype=self.dtype)

                if log_normal:
                    clip_f = jnp.where((z_f_eff > -500.0) & (z_f_eff < 500.0), 1.0, 0.0)
                    n0f_expz = nf * jnp.exp(jnp.clip(z_f_eff, -500.0, 500.0))
                    y_f = n0f_expz * rnorm[None, :, :]
                else:
                    clip_f = jnp.ones_like(z_f_eff)
                    add_sc = 1.0 if split_lk else (1.0 / k_folds)
                    n0f_expz = nf
                    y_f = nf * rnorm[None, :, :] + add_sc * z_f_eff
                nref = jnp.sum(jnp.sum(y_f, axis=-1), axis=0)
            else:
                n0f_expz = jnp.zeros((1,), dtype=self.dtype)
                y_f = jnp.zeros((1,), dtype=self.dtype)
                clip_f = jnp.zeros((1,), dtype=self.dtype)
                d1_fb = jnp.zeros((1,), dtype=self.dtype)
                nref = nexp_full

            var = varnobs if self.chisqFit else nref
            assert var is not None
            if var_bb is not None:
                var = var + var_bb
            D = jnp.where(var > 0.0, 1.0 / jnp.where(var > 0.0, var, 1.0), 0.0)

            # Optional marginal-variance quadratic Hessian W_marg(y_full) (when marg_on)
            if marg_on:
                u0 = self._mcstat_bb_u(y_full)
                if u0 is not None:
                    W0 = 0.5 * jnp.sum(jnp.square(u0), axis=-1)
                    var_data = varnobs[: self.nbins] if self.chisqFit else nexp_full[: self.nbins]
                    assert var_data is not None
                    V_ref = var_data + 2.0 * W0

                    def _phi_marg(y_in: jax.Array) -> jax.Array:
                        u_in = self._mcstat_bb_u(y_in)
                        assert u_in is not None
                        W_in = 0.5 * jnp.sum(jnp.square(u_in), axis=-1)
                        rW = W_in - W0
                        return -jnp.sum(
                            jnp.where(V_ref > 0.0, jnp.square(rW) / jnp.where(V_ref > 0.0, jnp.square(V_ref), 1.0), 0.0)
                        )

                    _, W_marg = self._bin_grad_and_hess_y(_phi_marg, y_full)
                else:
                    W_marg = jnp.zeros((1,), dtype=self.dtype)
            else:
                W_marg = jnp.zeros((1,), dtype=self.dtype)

            return (
                x_phys,
                rnorm,
                n0_expz,
                y_full,
                clip_full,
                d1_tail,
                n0f_expz,
                y_f,
                clip_f,
                d1_fb,
                D,
                W_marg,
            )

        def _fisher_hvp(p, cache, mt):
            (
                x_phys,
                rnorm,
                n0_expz,
                y_full,
                clip_full,
                d1_tail,
                n0f_expz,
                y_f,
                clip_f,
                d1_fb,
                D,
                W_marg,
            ) = cache
            lk_obs = mt[1]
            lk_f = mt[3]

            dp_pm = p[:nparams]
            dp_th = p[nparams:]
            if nparams > 0:
                _, dr = jax.jvp(self._eval_rnorm_pm, (x_phys[:nparams],), (dp_pm,))
            else:
                dr = jnp.zeros((self.nbins, self.nproc), dtype=self.dtype)

            dmta = dp_th if sym else jnp.concatenate([dp_th, d1_tail * dp_th], axis=0)
            has_marg = marg_on and (W_marg.ndim == 3)
            need_zfull = (not fold_active) or (not split_lk) or use_fold_bound or has_marg
            dz_full = self._logk_matvec(lk_obs, dmta, full=False) if need_zfull else None

            u_zfull = jnp.zeros((self.nbins, self.nproc), dtype=self.dtype)
            u_zf_raw = None
            u_r_tot = jnp.zeros((self.nbins, self.nproc), dtype=self.dtype)

            if fold_active:
                if split_lk:
                    dz_f_raw = self._logk_folds_matvec(lk_f, dmta)
                    if use_fold_bound:
                        assert dz_full is not None
                        dz_f_eff = dz_full[None, :, :] + d1_fb * (dz_f_raw - dz_full[None, :, :])
                    else:
                        dz_f_eff = dz_f_raw
                else:
                    assert dz_full is not None
                    dz_f_eff = jnp.broadcast_to(dz_full[None, :, :], (k_folds, self.nbins, self.nproc))

                if log_normal:
                    dy_f = y_f * (dz_f_eff * clip_f) + n0f_expz * dr[None, :, :]
                else:
                    add_sc = 1.0 if split_lk else (1.0 / k_folds)
                    dy_f = n0f_expz * dr[None, :, :] + add_sc * dz_f_eff

                dn_f = jnp.sum(dy_f, axis=-1)  # (k, nbins)
                dn_sum = jnp.sum(dn_f, axis=0)  # (nbins,)
                if debiased:
                    coeff = k_folds / (k_folds - 1.0)
                    u_n_f = coeff * D[None, :] * (dn_sum[None, :] - dn_f)
                else:
                    u_n_f = jnp.broadcast_to((D * dn_sum)[None, :], (k_folds, self.nbins))

                if log_normal:
                    u_zeff = y_f * u_n_f[:, :, None] * clip_f
                    u_r_tot = u_r_tot + jnp.sum(n0f_expz * u_n_f[:, :, None], axis=0)
                else:
                    add_sc = 1.0 if split_lk else (1.0 / k_folds)
                    u_zeff = add_sc * jnp.broadcast_to(u_n_f[:, :, None], (k_folds, self.nbins, self.nproc))
                    u_r_tot = u_r_tot + jnp.sum(n0f_expz * u_n_f[:, :, None], axis=0)

                if split_lk:
                    if use_fold_bound:
                        u_zf_raw = u_zeff * d1_fb
                        u_zfull = u_zfull + jnp.sum(u_zeff * (1.0 - d1_fb), axis=0)
                    else:
                        u_zf_raw = u_zeff
                else:
                    u_zfull = u_zfull + jnp.sum(u_zeff, axis=0)
            else:
                assert dz_full is not None
                if log_normal:
                    dy_full = y_full * (dz_full * clip_full) + n0_expz * dr
                    u_n = D * jnp.sum(dy_full, axis=-1)
                    u_zfull = u_zfull + y_full * u_n[:, None] * clip_full
                    u_r_tot = u_r_tot + n0_expz * u_n[:, None]
                else:
                    dy_full = rnorm * dz_full + n0_expz * dr
                    u_n = D * jnp.sum(dy_full, axis=-1)
                    u_zfull = u_zfull + rnorm * u_n[:, None]
                    u_r_tot = u_r_tot + n0_expz * u_n[:, None]

            if has_marg:
                assert dz_full is not None
                if log_normal:
                    dy_full_m = y_full * (dz_full * clip_full) + n0_expz * dr
                    d2_m = jnp.einsum("bpq,bq->bp", W_marg, dy_full_m)
                    u_zfull = u_zfull + y_full * d2_m * clip_full
                    u_r_tot = u_r_tot + n0_expz * d2_m
                else:
                    dy_full_m = rnorm * dz_full + n0_expz * dr
                    d2_m = jnp.einsum("bpq,bq->bp", W_marg, dy_full_m)
                    u_zfull = u_zfull + rnorm * d2_m
                    u_r_tot = u_r_tot + n0_expz * d2_m

            hv_mta = jnp.zeros((self._logk_k_dim,), dtype=self.dtype)
            if need_zfull:
                hv_mta = hv_mta + self._logk_rmatvec(lk_obs, u_zfull)
            if u_zf_raw is not None:
                hv_mta = hv_mta + self._logk_folds_rmatvec(lk_f, u_zf_raw)

            hv_th = hv_mta if sym else (hv_mta[:nsyst] + d1_tail * hv_mta[nsyst:])
            if nparams > 0:
                _, vjp_r = jax.vjp(self._eval_rnorm_pm, x_phys[:nparams])
                hv_pm = vjp_r(u_r_tot)[0]
                hv = jnp.concatenate([hv_pm, hv_th], axis=0)
            else:
                hv = hv_th

            hv = hv + self.cw * p
            if has_ext_or_reg:
                def _ext_reg(z_phys: jax.Array) -> jax.Array:
                    tot = jnp.asarray(0.0, dtype=self.dtype)
                    if ext_terms:
                        ev = compute_external_nll(ext_terms, z_phys, dtype=self.dtype, full_nll=False)
                        if ev is not None:
                            tot = tot + ev
                    if self.regularizer is not None:
                        tot = tot + self.regularizer(z_phys)
                    return tot

                _, hv_er = jax.jvp(jax.grad(_ext_reg), (x_phys,), (p,))
                hv = hv + hv_er
            return hv

        build_j = wrap(_build)
        chunk_j = wrap(jax.vmap(_fisher_hvp, in_axes=(0, None, None)))
        self._jit_lin_fisher_build[key] = build_j
        self._jit_lin_fisher_chunk[key] = chunk_j
        return build_j, chunk_j

    def _get_linearized_split_meat_kernels(
        self,
    ) -> tuple[Callable[..., Any], Callable[..., jax.Array]]:
        if self._jit_lin_split_meat_build is not None and self._jit_lin_split_meat_chunk is not None:
            return self._jit_lin_split_meat_build, self._jit_lin_split_meat_chunk

        use_jit = bool(getattr(self.options, "jitCompile", True))
        wrap = jax.jit if use_jit else (lambda fn: fn)
        assert self._jackknife_weights is not None and self._n_folds is not None
        _, w_A, w_B = self._jackknife_weights
        k_folds = int(self._n_folds)
        sym = self.symmetric_tensor
        nparams = self.nparams
        nsyst = self.nsyst
        split_lk = self._logk_folds_j is not None
        use_fold_bound = bool(split_lk and self.mcstat_fold_bound > 0.0)

        def _mta_tail(th: jax.Array) -> jax.Array:
            return _vk.rabbit_half_mthetaalpha(th)[nsyst:]

        def _build(x, nobs, lognobs, varnobs, x0, beta0, mt):
            del x0
            lk_obs = mt[1]
            F0 = mt[2]
            lk_f = mt[3]
            v = mt[4]
            assert F0 is not None and v is not None

            x_phys = self._to_physical_x(x)
            x_pm = x_phys[:nparams]
            theta = x_phys[nparams:]
            rnorm = self._eval_rnorm_pm(x_pm) if nparams > 0 else jnp.ones((self.nbins, self.nproc), dtype=self.dtype)
            if sym:
                mta = theta
                d1_tail = jnp.zeros((0,), dtype=self.dtype)
            else:
                mta = _vk.rabbit_half_mthetaalpha(theta)
                d1_tail = jax.jvp(_mta_tail, (theta,), (jnp.ones_like(theta),))[1]

            if split_lk:
                z_f_raw = self._logk_folds_matvec(lk_f, mta)
                if use_fold_bound:
                    z_full = self._logk_matvec(lk_obs, mta, full=False)
                    u_fb = z_f_raw - z_full[None, :, :]
                    z_f_eff = z_full[None, :, :] + _bound_fold_deviation(
                        u_fb, self.mcstat_fold_bound, mode=self.mcstat_fold_bound_form
                    )
                    _fb_sum = lambda s: jnp.sum(
                        _bound_fold_deviation(s, self.mcstat_fold_bound, mode=self.mcstat_fold_bound_form)
                    )
                    d1_fb = jax.grad(_fb_sum)(u_fb)
                else:
                    z_f_eff = z_f_raw
                    d1_fb = jnp.ones((1,), dtype=self.dtype)
            else:
                z_full = self._logk_matvec(lk_obs, mta, full=False)
                z_f_eff = jnp.broadcast_to(z_full[None, :, :], (k_folds, self.nbins, self.nproc))
                d1_fb = jnp.ones((1,), dtype=self.dtype)

            clip_f = jnp.where((z_f_eff > -500.0) & (z_f_eff < 500.0), 1.0, 0.0)
            S_expz = jnp.exp(jnp.clip(z_f_eff, -500.0, 500.0))
            S = rnorm[None, :, :] * S_expz
            Fmean = jnp.broadcast_to(jnp.mean(F0, axis=0, keepdims=True), F0.shape)
            vsum = jnp.sum(v, axis=0, keepdims=True)
            inv_vsum = jnp.where(vsum > 0.0, 1.0 / jnp.where(vsum > 0.0, vsum, 1.0), 0.0)

            def _phi_A(y_in: jax.Array) -> jax.Array:
                return -w_A * self._profile_single_term(
                    jnp.sum(y_in, axis=-1), y_in, nobs, lognobs, varnobs, beta0,
                    profile=True, full_nll=False, add_ubeta=False,
                )

            def _phi_B(y_in: jax.Array) -> jax.Array:
                return -w_B * self._profile_single_term(
                    jnp.sum(y_in, axis=-1), y_in, nobs, lognobs, varnobs, beta0,
                    profile=True, full_nll=False, add_ubeta=False,
                )

            y0_h = split_halves(F0 * S)
            g_A0, W_A0 = self._bin_grad_and_hess_y(_phi_A, y0_h[0])
            g_B0, W_B0 = self._bin_grad_and_hess_y(_phi_B, y0_h[1])
            g_f0 = self._split_halves_transpose(g_A0, g_B0, k_folds)

            ym_h = split_halves(Fmean * S)
            g_Am, W_Am = self._bin_grad_and_hess_y(_phi_A, ym_h[0])
            g_Bm, W_Bm = self._bin_grad_and_hess_y(_phi_B, ym_h[1])
            g_fm = self._split_halves_transpose(g_Am, g_Bm, k_folds)

            return (
                x_phys,
                d1_tail,
                d1_fb,
                clip_f,
                S_expz,
                S,
                F0,
                Fmean,
                v,
                inv_vsum,
                g_f0,
                W_A0,
                W_B0,
                g_fm,
                W_Am,
                W_Bm,
            )

        def _one_col_lin(p, cache, mt):
            (
                x_phys,
                d1_tail,
                d1_fb,
                clip_f,
                S_expz,
                S,
                F0,
                Fmean,
                v,
                inv_vsum,
                g_f0,
                W_A0,
                W_B0,
                g_fm,
                W_Am,
                W_Bm,
            ) = cache
            lk_obs = mt[1]
            lk_f = mt[3]

            dp_pm = p[:nparams]
            dp_th = p[nparams:]
            if nparams > 0:
                _, dr = jax.jvp(self._eval_rnorm_pm, (x_phys[:nparams],), (dp_pm,))
            else:
                dr = jnp.zeros((self.nbins, self.nproc), dtype=self.dtype)

            dmta = dp_th if sym else jnp.concatenate([dp_th, d1_tail * dp_th], axis=0)
            if split_lk:
                dz_f_raw = self._logk_folds_matvec(lk_f, dmta)
                if use_fold_bound:
                    dz_full = self._logk_matvec(lk_obs, dmta, full=False)
                    dz_f_eff = dz_full[None, :, :] + d1_fb * (dz_f_raw - dz_full[None, :, :])
                else:
                    dz_f_eff = dz_f_raw
            else:
                dz_full = self._logk_matvec(lk_obs, dmta, full=False)
                dz_f_eff = jnp.broadcast_to(dz_full[None, :, :], (k_folds, self.nbins, self.nproc))

            dS = S * (dz_f_eff * clip_f) + S_expz * dr[None, :, :]

            def _x_T(F_, g_f, WA, WB):
                dy_h = split_halves(F_ * dS)
                d2_A = jnp.einsum("bpq,bq->bp", WA, dy_h[0])
                d2_B = jnp.einsum("bpq,bq->bp", WB, dy_h[1])
                d2_f = self._split_halves_transpose(d2_A, d2_B, k_folds)
                return g_f * dS + S * d2_f

            def _cov_apply(u):
                vu = jnp.sum(v * u, axis=0, keepdims=True)
                return v * u - v * (vu * inv_vsum)

            def _q_S(F_, g_f, WA, WB, w):
                dy_h = split_halves(S * w)
                d2_A = jnp.einsum("bpq,bq->bp", WA, dy_h[0])
                d2_B = jnp.einsum("bpq,bq->bp", WB, dy_h[1])
                d2_f = self._split_halves_transpose(d2_A, d2_B, k_folds)
                return g_f * w + F_ * d2_f

            u_z = _x_T(F0, g_f0, W_A0, W_B0)
            u_0 = _x_T(Fmean, g_fm, W_Am, W_Bm)
            wl = _cov_apply(u_0)
            wq = _cov_apply(u_z - u_0)
            w_m = wl - 0.5 * wq
            w_0 = 0.5 * wq

            q_S = _q_S(Fmean, g_fm, W_Am, W_Bm, w_m) + _q_S(F0, g_f0, W_A0, W_B0, w_0)
            u_zeff = q_S * S * clip_f

            if split_lk:
                if use_fold_bound:
                    hv_mta = self._logk_folds_rmatvec(lk_f, u_zeff * d1_fb) + self._logk_rmatvec(
                        lk_obs, jnp.sum(u_zeff * (1.0 - d1_fb), axis=0)
                    )
                else:
                    hv_mta = self._logk_folds_rmatvec(lk_f, u_zeff)
            else:
                hv_mta = self._logk_rmatvec(lk_obs, jnp.sum(u_zeff, axis=0))

            hv_th = hv_mta if sym else (hv_mta[:nsyst] + d1_tail * hv_mta[nsyst:])
            if nparams > 0:
                _, vjp_r = jax.vjp(self._eval_rnorm_pm, x_phys[:nparams])
                hv_pm = vjp_r(jnp.sum(q_S * S_expz, axis=0))[0]
                return jnp.concatenate([hv_pm, hv_th], axis=0)
            return hv_th

        self._jit_lin_split_meat_build = wrap(_build)
        self._jit_lin_split_meat_chunk = wrap(jax.vmap(_one_col_lin, in_axes=(0, None, None)))
        return self._jit_lin_split_meat_build, self._jit_lin_split_meat_chunk

    # --- Bin-Chunked cuBLAS FP64 DGEMM Hessian / Fisher / Split-Meat Engine ---

    def _can_use_bin_dgemm(self, *, use_kfold: bool = True, meat: bool = False) -> bool:
        ext_terms = self.external_terms if (use_kfold and not meat) else self.external_terms_non_mcstat
        return bool(
            self._can_use_linearized_hvp()
            and self.systematic_type == "log_normal"
            and self.symmetric_tensor
            and (not ext_terms)
            and (self.regularizer is None)
            and (self._force_bin_dgemm or self.nsyst >= 256)
        )

    def _make_bin_chunk_materializer(
        self, *, is_folds: bool, cb: int
    ) -> tuple[Callable[..., jax.Array], Optional[np.ndarray], Optional[HybridLogkSpec]]:
        """Build a single-compilation GPU bin-chunk materializer `(cb, nproc, k_dim)`."""
        if is_folds:
            spec = self._logk_folds_hybrid_spec
            indptr_h = self._logk_folds_indptr_h
        else:
            spec = self._logk_hybrid_spec
            indptr_h = self._logk_obs_indptr_h

        if spec is not None and indptr_h is not None:
            caps = compute_chunk_sparse_caps(indptr_h, spec, cb)

            def _mat_hyb(lk_buf, r0, rc, p0, cnt):
                return materialize_hybrid_bin_chunk(
                    lk_buf, spec, r0, rc, p0, cnt, cb=cb, caps_per_proc=caps
                )

            return _mat_hyb, indptr_h, spec

        # Dense 2D fallback materializer (fixed shape cb with zero tail padding)
        n_rows_tot = (int(self._n_folds) * self.nbins) if (is_folds and self._n_folds) else self.nbins
        nproc = self.nproc
        k_dim = self._logk_k_dim

        def _mat_dense(lk_2d, r0, rc, p0, cnt):
            del p0, cnt
            lk_3d = lk_2d.reshape((n_rows_tot, nproc, k_dim))
            row_mask = (jnp.arange(cb, dtype=jnp.int32) < rc)[:, None, None]
            if n_rows_tot >= cb:
                safe_r0 = jnp.minimum(r0, jnp.int32(n_rows_tot - cb))
                shift = r0 - safe_r0
                sl = jax.lax.dynamic_slice(lk_3d, (safe_r0, jnp.int32(0), jnp.int32(0)), (cb, nproc, k_dim))
                g_idx = jnp.minimum(jnp.arange(cb, dtype=jnp.int32) + shift, cb - 1)
                return jnp.where(row_mask, sl[g_idx], 0.0)
            padded = jnp.zeros((cb, nproc, k_dim), dtype=jnp.float64).at[:n_rows_tot].set(lk_3d)
            return jnp.where(row_mask, padded, 0.0)

        return _mat_dense, None, None

    def _chunk_sparse_ptrs(
        self,
        indptr_h: Optional[np.ndarray],
        spec: Optional[HybridLogkSpec],
        r0: int,
        rc: int,
    ) -> tuple[jax.Array, jax.Array]:
        if indptr_h is None or spec is None or not spec.has_sparse:
            z = jnp.zeros((self.nproc,), dtype=jnp.int32)
            return z, z
        p0 = np.empty((self.nproc,), dtype=np.int32)
        cnt = np.empty((self.nproc,), dtype=np.int32)
        nr = spec.n_rows
        for p in range(self.nproc):
            base = p * nr
            a = int(indptr_h[base + r0])
            b = int(indptr_h[base + r0 + rc])
            p0[p] = a
            cnt[p] = b - a
        return jnp.asarray(p0, dtype=jnp.int32), jnp.asarray(cnt, dtype=jnp.int32)

    def _get_log_linear_pm_table(
        self,
    ) -> Optional[
        tuple[np.ndarray, np.ndarray, jax.Array, jax.Array, jax.Array, jax.Array]
    ]:
        """Return cached GPU log-linear ParamModel Jacobian table, or None.

        Returns ``(covered_mask, lin_param_idxs_np, lin_param_idxs_j, pm_procs_j, pidx_j, coeff_j)``.
        When ``not self.allowNegativeParam`` and ``self.npoi > 0``, POIs are squared in
        ``_to_physical_x`` and are never marked log-linear.
        """
        if self._lin_pm_table_built:
            return self._lin_pm_table_cached
        self._lin_pm_table_built = True
        if self.nparams <= 0:
            self._lin_pm_table_cached = None
            return None
        fn = getattr(self.param_model, "linear_log_jacobian_table", None)
        if fn is None:
            self._lin_pm_table_cached = None
            return None
        tbl = fn(full=False)
        if tbl is None:
            self._lin_pm_table_cached = None
            return None

        covered_mask = np.asarray(tbl.covered_mask, dtype=bool).copy()
        if covered_mask.shape != (self.nparams,):
            self._lin_pm_table_cached = None
            return None

        lin_idxs_raw = np.asarray(tbl.lin_param_idxs, dtype=np.int32)
        pm_procs_np = np.asarray(tbl.pm_procs, dtype=np.int32)
        pidx_np = np.asarray(tbl.pidx, dtype=np.int32)
        coeff_np = np.asarray(tbl.coeff, dtype=np.float64)

        if (not self.allowNegativeParam) and self.npoi > 0 and np.any(covered_mask[: self.npoi]):
            covered_mask[: self.npoi] = False
            keep_local = lin_idxs_raw >= self.npoi
            if not np.any(keep_local):
                self._lin_pm_table_cached = None
                return None
            new_lin_idxs = lin_idxs_raw[keep_local].astype(np.int32)
            old_to_new = np.full((lin_idxs_raw.size,), -1, dtype=np.int32)
            old_to_new[keep_local] = np.arange(new_lin_idxs.size, dtype=np.int32)
            if pidx_np.size > 0:
                mapped = old_to_new[pidx_np]
                drop = mapped < 0
                pidx_np = np.where(drop, 0, mapped).astype(np.int32)
                coeff_np = np.where(drop, 0.0, coeff_np).astype(np.float64)
            lin_idxs_np = new_lin_idxs
        else:
            lin_idxs_np = lin_idxs_raw

        if lin_idxs_np.size == 0:
            self._lin_pm_table_cached = None
            return None

        if pidx_np.shape[0] > self.nbins:
            pidx_np = pidx_np[: self.nbins]
            coeff_np = coeff_np[: self.nbins]

        self._lin_pm_table_cached = (
            covered_mask,
            lin_idxs_np,
            jnp.asarray(lin_idxs_np, dtype=jnp.int32),
            jnp.asarray(pm_procs_np, dtype=jnp.int32),
            jnp.asarray(pidx_np, dtype=jnp.int32),
            jnp.asarray(coeff_np, dtype=self.dtype),
        )
        return self._lin_pm_table_cached

    def _assemble_pm_rows_only(
        self,
        chunk_fn: Callable[..., jax.Array],
        cache: tuple[Any, ...],
        mt: tuple[Any, ...],
        h_np: np.ndarray,
        *,
        extra_factor: float = 1.0,
        pm_indices: Optional[np.ndarray] = None,
    ) -> None:
        """Fill `[active_pm, :]` and `[:, active_pm]` blocks via linearized HVP on uncovered PM params."""
        if self.nparams <= 0:
            return
        if pm_indices is None:
            active_pm = np.where((~self.frozen_mask) & (np.arange(self.npar) < self.nparams))[0]
        else:
            active_pm = np.asarray(pm_indices, dtype=np.int64)
        if active_pm.size == 0:
            return
        chunk = self._choose_hvp_chunk_size(int(active_pm.size), extra_factor=extra_factor, linearized=True)
        while True:
            try:
                eye_buf = np.zeros((chunk, self.npar), dtype=np.float64)
                for start in range(0, active_pm.size, chunk):
                    sl = active_pm[start : start + chunk]
                    eye_buf.fill(0.0)
                    eye_buf[np.arange(sl.size), sl] = 1.0
                    hv_block = np.asarray(
                        chunk_fn(jnp.asarray(eye_buf, dtype=self.dtype), cache, mt),
                        dtype=np.float64,
                    )
                    h_np[sl, :] = hv_block[: sl.size, :]
                break
            except Exception as exc:
                if _is_oom_error(exc) and chunk > 1:
                    chunk = max(1, chunk // 2)
                    continue
                raise
        h_np[:, active_pm] = h_np[active_pm, :].T

    @staticmethod
    def _slice_pad_bins(arr: jax.Array, b0: jax.Array, rc: jax.Array, cb: int) -> jax.Array:
        n = int(arr.shape[0])
        tail = tuple(int(s) for s in arr.shape[1:])
        row_mask = (jnp.arange(cb, dtype=jnp.int32) < rc).reshape((cb,) + (1,) * len(tail))
        zero = jnp.zeros((), dtype=arr.dtype)
        if n >= cb:
            sb = jnp.minimum(b0, jnp.int32(n - cb))
            sl = jax.lax.dynamic_slice(arr, (sb,) + (jnp.int32(0),) * len(tail), (cb,) + tail)
            gi = jnp.minimum(jnp.arange(cb, dtype=jnp.int32) + (b0 - sb), cb - 1)
            return jnp.where(row_mask, sl[gi], zero)
        pad = jnp.zeros((cb,) + tail, dtype=arr.dtype).at[:n].set(arr)
        return jnp.where(row_mask, pad, zero)

    def _finalize_bin_dgemm_matrix(
        self,
        H_tt: jax.Array,
        pm_chunk_fn: Optional[Callable[..., Any]],
        cache: tuple[Any, ...],
        mt: tuple[Any, ...],
        *,
        extra_factor: float = 1.0,
        H_pt: Optional[jax.Array] = None,
        H_pp: Optional[jax.Array] = None,
        lin_param_idxs: Optional[np.ndarray] = None,
        covered_pm_mask: Optional[np.ndarray] = None,
        return_jax: bool = False,
    ) -> np.ndarray | jax.Array:
        active_pm = np.where((~self.frozen_mask) & (np.arange(self.npar) < self.nparams))[0]
        if covered_pm_mask is not None and active_pm.size > 0:
            uncovered_pm = active_pm[~covered_pm_mask[active_pm]]
        else:
            uncovered_pm = active_pm

        if return_jax and uncovered_pm.size == 0:
            if self.nparams == 0:
                H_j = H_tt
            elif (
                H_pp is not None
                and H_pt is not None
                and lin_param_idxs is not None
                and lin_param_idxs.size == self.nparams
                and np.array_equal(lin_param_idxs, np.arange(self.nparams, dtype=np.int32))
            ):
                H_j = jnp.block([[H_pp, H_pt], [H_pt.T, H_tt]])
            else:
                H_j = jnp.zeros((self.npar, self.npar), dtype=self.dtype)
                H_j = H_j.at[self.nparams :, self.nparams :].set(H_tt)
                if H_pp is not None and H_pt is not None and lin_param_idxs is not None and lin_param_idxs.size > 0:
                    lin_j = jnp.asarray(lin_param_idxs, dtype=jnp.int32)
                    H_j = H_j.at[jnp.ix_(lin_j, lin_j)].set(H_pp)
                    H_j = H_j.at[lin_j, self.nparams :].set(H_pt)
                    H_j = H_j.at[self.nparams :, lin_j].set(H_pt.T)
            H_j = 0.5 * (H_j + H_j.T)
            if self._has_frozen:
                active_mask_j = jnp.asarray(~self.frozen_mask, dtype=self.dtype)
                H_j = H_j * active_mask_j[:, None] * active_mask_j[None, :]
            return H_j

        h_np = np.zeros((self.npar, self.npar), dtype=np.float64)
        h_np[self.nparams :, self.nparams :] = np.asarray(H_tt, dtype=np.float64)
        if H_pp is not None and H_pt is not None and lin_param_idxs is not None and lin_param_idxs.size > 0:
            H_pp_np = np.asarray(H_pp, dtype=np.float64)
            H_pt_np = np.asarray(H_pt, dtype=np.float64)
            h_np[np.ix_(lin_param_idxs, lin_param_idxs)] = H_pp_np
            h_np[lin_param_idxs, self.nparams :] = H_pt_np
            h_np[self.nparams :, lin_param_idxs] = H_pt_np.T
        if uncovered_pm.size > 0 and pm_chunk_fn is not None:
            self._assemble_pm_rows_only(
                pm_chunk_fn, cache, mt, h_np, extra_factor=extra_factor, pm_indices=uncovered_pm
            )
        h_np = 0.5 * (h_np + h_np.T)
        if self._has_frozen:
            h_np[self.frozen_mask, :] = 0.0
            h_np[:, self.frozen_mask] = 0.0
        if return_jax:
            return jnp.asarray(h_np, dtype=self.dtype)
        return h_np

    def _get_bin_dgemm_hess_kernels(
        self,
        *,
        kfold_on: bool,
        split_lk: bool,
        use_fold_bound: bool,
        cb: int,
        has_lin_pm: bool,
        n_lin: int,
        n_pm_procs: int,
        max_terms: int,
        pm_procs_j: Optional[jax.Array],
    ) -> tuple[Any, ...]:
        key = (
            bool(kfold_on),
            bool(split_lk),
            bool(use_fold_bound),
            int(cb),
            bool(has_lin_pm),
            int(n_lin),
            int(n_pm_procs),
            int(max_terms),
        )
        cached = self._jit_bin_dgemm_hess_kernels.get(key)
        if cached is not None:
            return cached

        use_jit = bool(getattr(self.options, "jitCompile", True))
        wrap = jax.jit if use_jit else (lambda fn: fn)
        K = self.nsyst
        npr = self.nproc
        nbins = self.nbins
        dtype = self.dtype
        eye_p = jnp.eye(npr, dtype=dtype)
        active_pm_scatter = bool(has_lin_pm and n_pm_procs > 0 and max_terms > 0)

        mat_obs, indptr_obs, spec_obs = self._make_bin_chunk_materializer(is_folds=False, cb=cb)
        if split_lk:
            mat_f, indptr_f, spec_f = self._make_bin_chunk_materializer(is_folds=True, cb=cb)
        else:
            mat_f, indptr_f, spec_f = None, None, None

        def _build_J_c(pidx_all, coeff_all, b0, rc):
            pidx_c = self._slice_pad_bins(pidx_all, b0, rc, cb)
            coeff_c = self._slice_pad_bins(coeff_all, b0, rc, cb)
            b_grid = jnp.broadcast_to(jnp.arange(cb, dtype=jnp.int32)[:, None, None], pidx_c.shape)
            q_grid = jnp.broadcast_to(jnp.arange(n_pm_procs, dtype=jnp.int32)[None, :, None], pidx_c.shape)
            J_c = jnp.zeros((n_lin, cb, n_pm_procs), dtype=dtype)
            return J_c.at[pidx_c, b_grid, q_grid].add(coeff_c)

        def _build_weights(y_full, clip_full, g_full, W_full, y_f, clip_f, d2_fb, g_yf, W_A, W_B):
            dummy = jnp.zeros((1,), dtype=dtype)
            M_full_raw = (
                y_full[:, :, None] * W_full * y_full[:, None, :]
                + jnp.einsum("bp,pq->bpq", g_full * y_full, eye_p)
            )
            M_full_tt = (clip_full[:, :, None] * clip_full[:, None, :]) * M_full_raw
            if active_pm_scatter:
                assert pm_procs_j is not None
                M_full_raw_pm = M_full_raw[:, pm_procs_j, :]
                M_full_pt = clip_full[:, None, :] * M_full_raw_pm
                M_full_pp = M_full_raw_pm[:, :, pm_procs_j]
            else:
                M_full_pt = dummy
                M_full_pp = dummy

            if kfold_on:
                M_f0_raw = (
                    y_f[0, :, :, None] * (4.0 * W_A) * y_f[0, :, None, :]
                    + jnp.einsum("bp,pq->bpq", g_yf[0] * y_f[0], eye_p)
                )
                M_f1_raw = (
                    y_f[1, :, :, None] * (4.0 * W_B) * y_f[1, :, None, :]
                    + jnp.einsum("bp,pq->bpq", g_yf[1] * y_f[1], eye_p)
                )
                M_f0_tt = (clip_f[0, :, :, None] * clip_f[0, :, None, :]) * M_f0_raw
                M_f1_tt = (clip_f[1, :, :, None] * clip_f[1, :, None, :]) * M_f1_raw
                if active_pm_scatter:
                    assert pm_procs_j is not None
                    M_f0_raw_pm = M_f0_raw[:, pm_procs_j, :]
                    M_f1_raw_pm = M_f1_raw[:, pm_procs_j, :]
                    M_f0_pt = clip_f[0, :, None, :] * M_f0_raw_pm
                    M_f1_pt = clip_f[1, :, None, :] * M_f1_raw_pm
                    M_pp_tot = M_full_pp + M_f0_raw_pm[:, :, pm_procs_j] + M_f1_raw_pm[:, :, pm_procs_j]
                else:
                    M_f0_pt = dummy
                    M_f1_pt = dummy
                    M_pp_tot = dummy

                if not split_lk:
                    M_tt_comb = M_full_tt + M_f0_tt + M_f1_tt
                    M_pt_comb = (M_full_pt + M_f0_pt + M_f1_pt) if active_pm_scatter else dummy
                    return M_tt_comb, dummy, dummy, M_pt_comb, dummy, M_pp_tot

                M_f_tt = jnp.stack([M_f0_tt, M_f1_tt], axis=0)
                d2_c = (g_yf * y_f * clip_f * d2_fb) if use_fold_bound else dummy
                M_f_pt = jnp.stack([M_f0_pt, M_f1_pt], axis=0) if active_pm_scatter else dummy
                return M_full_tt, M_f_tt, d2_c, M_full_pt, M_f_pt, M_pp_tot

            return M_full_tt, dummy, dummy, M_full_pt, dummy, M_full_pp

        if kfold_on and split_lk:
            def _accum(
                H_tt_in, H_pt_in, H_pp_in,
                lk_obs, lk_f,
                M_full_tt_all, M_f_tt_all, M_full_pt_all, M_f_pt_all, M_pp_all,
                d1_all, d2_all, pidx_all, coeff_all,
                b0, rc, p0_o, cnt_o, p0_f0, cnt_f0, p0_f1, cnt_f1,
            ):
                L_full = mat_obs(lk_obs, b0, rc, p0_o, cnt_o)
                M_fc = self._slice_pad_bins(M_full_tt_all, b0, rc, cb)
                assert mat_f is not None

                if use_fold_bound:
                    # Exact 3x3 block algebraic reduction:
                    #   L_full^T M_f L_full + sum_k [ L_eff_k^T M_k L_eff_k + L_diff_k^T D2_k L_diff_k ]
                    # collapses from 5 to 3 (cb*npr, K) cuBLAS DGEMMs with zero extra VRAM
                    # (only L_full + one L_fold live at once) and exact round-off parity.
                    M_0 = self._slice_pad_bins(M_f_tt_all[0], b0, rc, cb)
                    M_1 = self._slice_pad_bins(M_f_tt_all[1], b0, rc, cb)
                    b_0 = self._slice_pad_bins(d1_all[0], b0, rc, cb)
                    b_1 = self._slice_pad_bins(d1_all[1], b0, rc, cb)
                    a_0 = 1.0 - b_0
                    a_1 = 1.0 - b_1
                    D2_0 = jnp.einsum("bp,pq->bpq", self._slice_pad_bins(d2_all[0], b0, rc, cb), eye_p)
                    D2_1 = jnp.einsum("bp,pq->bpq", self._slice_pad_bins(d2_all[1], b0, rc, cb), eye_p)

                    A_ff = (
                        M_fc
                        + a_0[:, :, None] * M_0 * a_0[:, None, :] + D2_0
                        + a_1[:, :, None] * M_1 * a_1[:, None, :] + D2_1
                    )
                    A_00 = b_0[:, :, None] * M_0 * b_0[:, None, :] + D2_0
                    A_11 = b_1[:, :, None] * M_1 * b_1[:, None, :] + D2_1
                    A_f0 = a_0[:, :, None] * M_0 * b_0[:, None, :] - D2_0
                    A_f1 = a_1[:, :, None] * M_1 * b_1[:, None, :] - D2_1

                    U_full = jnp.einsum("bpq,bqk->bpk", A_ff, L_full)
                    H_tt_out = H_tt_in

                    if active_pm_scatter:
                        M_fpt_c = self._slice_pad_bins(M_full_pt_all, b0, rc, cb)
                        M_0pt_c = self._slice_pad_bins(M_f_pt_all[0], b0, rc, cb)
                        M_1pt_c = self._slice_pad_bins(M_f_pt_all[1], b0, rc, cb)
                        M_pt_full_eff = (
                            M_fpt_c
                            + M_0pt_c * a_0[:, None, :]
                            + M_1pt_c * a_1[:, None, :]
                        )
                        U_pt_tot = jnp.einsum("bpq,bqk->bpk", M_pt_full_eff, L_full)
                        M_kpt_list = (M_0pt_c * b_0[:, None, :], M_1pt_c * b_1[:, None, :])
                    else:
                        U_pt_tot = None
                        M_kpt_list = (None, None)

                    for f_idx, (pf, cf, A_fk, A_kk) in enumerate((
                        (p0_f0, cnt_f0, A_f0, A_00),
                        (p0_f1, cnt_f1, A_f1, A_11),
                    )):
                        r0_f = jnp.int32(f_idx * nbins) + b0
                        L_fold = mat_f(lk_f, r0_f, rc, pf, cf)
                        U_full = U_full + jnp.einsum("bpq,bqk->bpk", A_fk, L_fold)
                        U_k = (
                            jnp.einsum("bqp,bqk->bpk", A_fk, L_full)
                            + jnp.einsum("bpq,bqk->bpk", A_kk, L_fold)
                        )
                        H_tt_out = H_tt_out + U_k.reshape((cb * npr, K)).T @ L_fold.reshape((cb * npr, K))
                        if active_pm_scatter:
                            assert U_pt_tot is not None
                            M_kpt_eff = M_kpt_list[f_idx]
                            assert M_kpt_eff is not None
                            U_pt_tot = U_pt_tot + jnp.einsum("bpq,bqk->bpk", M_kpt_eff, L_fold)

                    H_tt_out = H_tt_out + U_full.reshape((cb * npr, K)).T @ L_full.reshape((cb * npr, K))
                else:
                    U_full = jnp.einsum("bpq,bqk->bpk", M_fc, L_full)
                    H_tt_out = H_tt_in + U_full.reshape((cb * npr, K)).T @ L_full.reshape((cb * npr, K))

                    if active_pm_scatter:
                        M_fpt_c = self._slice_pad_bins(M_full_pt_all, b0, rc, cb)
                        U_pt_tot = jnp.einsum("bpq,bqk->bpk", M_fpt_c, L_full)
                    else:
                        U_pt_tot = None

                    for f_idx, (pf, cf) in enumerate(((p0_f0, cnt_f0), (p0_f1, cnt_f1))):
                        r0_f = jnp.int32(f_idx * nbins) + b0
                        L_fold = mat_f(lk_f, r0_f, rc, pf, cf)
                        M_kc = self._slice_pad_bins(M_f_tt_all[f_idx], b0, rc, cb)
                        U_k = jnp.einsum("bpq,bqk->bpk", M_kc, L_fold)
                        H_tt_out = H_tt_out + U_k.reshape((cb * npr, K)).T @ L_fold.reshape((cb * npr, K))
                        if active_pm_scatter:
                            assert U_pt_tot is not None
                            M_kpt_c = self._slice_pad_bins(M_f_pt_all[f_idx], b0, rc, cb)
                            U_pt_tot = U_pt_tot + jnp.einsum("bpq,bqk->bpk", M_kpt_c, L_fold)

                if active_pm_scatter:
                    assert U_pt_tot is not None
                    J_c = _build_J_c(pidx_all, coeff_all, b0, rc)
                    J_2d = J_c.reshape((n_lin, cb * n_pm_procs))
                    H_pt_out = H_pt_in + J_2d @ U_pt_tot.reshape((cb * n_pm_procs, K))
                    M_pp_c = self._slice_pad_bins(M_pp_all, b0, rc, cb)
                    JM = jnp.einsum("ibp,bpq->ibq", J_c, M_pp_c)
                    H_pp_out = H_pp_in + JM.reshape((n_lin, cb * n_pm_procs)) @ J_2d.T
                else:
                    H_pt_out = H_pt_in
                    H_pp_out = H_pp_in
                return H_tt_out, H_pt_out, H_pp_out
        else:
            def _accum(
                H_tt_in, H_pt_in, H_pp_in,
                lk_obs, M_tt_all, M_pt_all, M_pp_all, pidx_all, coeff_all,
                b0, rc, p0, cnt,
            ):
                L_c = mat_obs(lk_obs, b0, rc, p0, cnt)
                M_c = self._slice_pad_bins(M_tt_all, b0, rc, cb)
                U_c = jnp.einsum("bpq,bqk->bpk", M_c, L_c)
                H_tt_out = H_tt_in + U_c.reshape((cb * npr, K)).T @ L_c.reshape((cb * npr, K))
                if active_pm_scatter:
                    J_c = _build_J_c(pidx_all, coeff_all, b0, rc)
                    J_2d = J_c.reshape((n_lin, cb * n_pm_procs))
                    M_pt_c = self._slice_pad_bins(M_pt_all, b0, rc, cb)
                    U_pt = jnp.einsum("bpq,bqk->bpk", M_pt_c, L_c)
                    H_pt_out = H_pt_in + J_2d @ U_pt.reshape((cb * n_pm_procs, K))
                    M_pp_c = self._slice_pad_bins(M_pp_all, b0, rc, cb)
                    JM = jnp.einsum("ibp,bpq->ibq", J_c, M_pp_c)
                    H_pp_out = H_pp_in + JM.reshape((n_lin, cb * n_pm_procs)) @ J_2d.T
                else:
                    H_pt_out = H_pt_in
                    H_pp_out = H_pp_in
                return H_tt_out, H_pt_out, H_pp_out

        entry = (
            wrap(_build_weights),
            wrap(_accum),
            indptr_obs,
            spec_obs,
            indptr_f,
            spec_f,
        )
        self._jit_bin_dgemm_hess_kernels[key] = entry
        return entry

    def _assemble_hessian_bin_dgemm(
        self,
        cache: tuple[Any, ...],
        mt: tuple[Any, ...],
        *,
        use_kfold: bool,
        meat: bool,
        return_jax: bool = False,
    ) -> np.ndarray | jax.Array:
        """Assemble exact [npar, npar] observed/meat/k-fold Hessian via bin-chunked cuBLAS DGEMM."""
        kfold_on = bool(use_kfold and (not meat) and self._fold_debias_active())
        k_folds = int(self._n_folds) if (kfold_on and self._n_folds is not None) else 0
        if kfold_on and k_folds != 2:
            # General k != 2 uses exact linearized chunked HVP
            _, _, chunk_j = self._get_linearized_hvp_kernels(use_kfold=use_kfold, meat=meat)
            h_np = self._assemble_hessian_linearized_chunked(chunk_j, cache, mt)
            return jnp.asarray(h_np, dtype=self.dtype) if return_jax else h_np

        split_lk = bool(kfold_on and (self._logk_folds_j is not None))
        use_fold_bound = bool(split_lk and self.mcstat_fold_bound > 0.0)
        K = self.nsyst
        npr = self.nproc

        pm_tbl = self._get_log_linear_pm_table()
        if pm_tbl is not None:
            covered_mask, lin_idxs_np, lin_idxs_j, pm_procs_j, pidx_j, coeff_j = pm_tbl
            has_lin_pm = True
            n_lin = int(lin_idxs_np.size)
            n_pm_procs = int(pm_procs_j.shape[0])
            max_terms = int(pidx_j.shape[-1])
        else:
            covered_mask = None
            lin_idxs_np = None
            lin_idxs_j = None
            pm_procs_j = None
            pidx_j = jnp.zeros((1,), dtype=jnp.int32)
            coeff_j = jnp.zeros((1,), dtype=self.dtype)
            has_lin_pm = False
            n_lin = 0
            n_pm_procs = 0
            max_terms = 0

        # Verus-verified bin chunk size bounded strictly within 768 MiB working set
        pm_bytes_per_bin = (n_lin * n_pm_procs * 8 * 2) if (has_lin_pm and n_pm_procs > 0) else 0
        bytes_per_bin = max(8, int(npr * K * 8 * (4 if split_lk else 2)) + pm_bytes_per_bin)
        cb = _vd.choose_fold_chunk_size_safe(self.nbins, bytes_per_bin, 768 * 1024 * 1024, 2048)

        build_w, accum_fn, indptr_obs, spec_obs, indptr_f, spec_f = self._get_bin_dgemm_hess_kernels(
            kfold_on=kfold_on,
            split_lk=split_lk,
            use_fold_bound=use_fold_bound,
            cb=cb,
            has_lin_pm=has_lin_pm,
            n_lin=n_lin,
            n_pm_procs=n_pm_procs,
            max_terms=max_terms,
            pm_procs_j=pm_procs_j,
        )

        (
            _,
            _,
            _,
            y_full,
            clip_full,
            g_full,
            W_full,
            _,
            _,
            _,
            _,
            y_f,
            clip_f,
            d1_fb,
            d2_fb,
            g_yf,
            W_A,
            W_B,
        ) = cache

        M_full_tt_j, M_f_tt_j, d2_c_j, M_full_pt_j, M_f_pt_j, M_pp_tot_j = build_w(
            y_full, clip_full, g_full, W_full, y_f, clip_f, d2_fb, g_yf, W_A, W_B
        )

        lk_obs = mt[1]
        lk_f = mt[3]
        H_tt = jnp.zeros((K, K), dtype=self.dtype)
        H_pt = jnp.zeros((n_lin, K), dtype=self.dtype) if has_lin_pm else jnp.zeros((1,), dtype=self.dtype)
        H_pp = jnp.zeros((n_lin, n_lin), dtype=self.dtype) if has_lin_pm else jnp.zeros((1,), dtype=self.dtype)

        if kfold_on and split_lk:
            for b0 in range(0, self.nbins, cb):
                rc = min(cb, self.nbins - b0)
                p0_o, cnt_o = self._chunk_sparse_ptrs(indptr_obs, spec_obs, b0, rc)
                p0_f0, cnt_f0 = self._chunk_sparse_ptrs(indptr_f, spec_f, b0, rc)
                p0_f1, cnt_f1 = self._chunk_sparse_ptrs(indptr_f, spec_f, self.nbins + b0, rc)
                H_tt, H_pt, H_pp = accum_fn(
                    H_tt, H_pt, H_pp,
                    lk_obs, lk_f,
                    M_full_tt_j, M_f_tt_j, M_full_pt_j, M_f_pt_j, M_pp_tot_j,
                    d1_fb, d2_c_j, pidx_j, coeff_j,
                    jnp.int32(b0), jnp.int32(rc), p0_o, cnt_o, p0_f0, cnt_f0, p0_f1, cnt_f1,
                )
        else:
            for b0 in range(0, self.nbins, cb):
                rc = min(cb, self.nbins - b0)
                p0_o, cnt_o = self._chunk_sparse_ptrs(indptr_obs, spec_obs, b0, rc)
                H_tt, H_pt, H_pp = accum_fn(
                    H_tt, H_pt, H_pp,
                    lk_obs, M_full_tt_j, M_full_pt_j, M_pp_tot_j, pidx_j, coeff_j,
                    jnp.int32(b0), jnp.int32(rc), p0_o, cnt_o,
                )

        H_tt = H_tt + jnp.diag(self.cw[self.nparams :])
        if has_lin_pm:
            assert lin_idxs_j is not None
            H_pp = H_pp + jnp.diag(self.cw[lin_idxs_j])

        active_pm = np.where((~self.frozen_mask) & (np.arange(self.npar) < self.nparams))[0]
        need_pm_hvp = bool(
            active_pm.size > 0
            and (covered_mask is None or np.any(~covered_mask[active_pm]))
        )
        pm_chunk = (
            self._get_linearized_hvp_kernels(use_kfold=use_kfold, meat=meat)[2]
            if need_pm_hvp
            else None
        )
        return self._finalize_bin_dgemm_matrix(
            H_tt,
            pm_chunk,
            cache,
            mt,
            H_pt=H_pt if has_lin_pm else None,
            H_pp=H_pp if has_lin_pm else None,
            lin_param_idxs=lin_idxs_np,
            covered_pm_mask=covered_mask,
            return_jax=return_jax,
        )

    def _get_bin_dgemm_fisher_kernels(
        self,
        *,
        fold_active: bool,
        k_folds: int,
        split_lk: bool,
        use_fold_bound: bool,
        debiased: bool,
        has_marg: bool,
        cb: int,
        has_lin_pm: bool,
        n_lin: int,
        n_pm_procs: int,
        max_terms: int,
        pm_procs_j: Optional[jax.Array],
    ) -> tuple[Any, ...]:
        key = (
            bool(fold_active),
            int(k_folds),
            bool(split_lk),
            bool(use_fold_bound),
            bool(debiased),
            bool(has_marg),
            int(cb),
            bool(has_lin_pm),
            int(n_lin),
            int(n_pm_procs),
            int(max_terms),
        )
        cached = self._jit_bin_dgemm_fisher_kernels.get(key)
        if cached is not None:
            return cached

        use_jit = bool(getattr(self.options, "jitCompile", True))
        wrap = jax.jit if use_jit else (lambda fn: fn)
        K = self.nsyst
        npr = self.nproc
        nbins = self.nbins
        dtype = self.dtype
        active_pm_scatter = bool(has_lin_pm and n_pm_procs > 0 and max_terms > 0)

        mat_obs, indptr_obs, spec_obs = self._make_bin_chunk_materializer(is_folds=False, cb=cb)
        mat_f, indptr_f, spec_f = (
            self._make_bin_chunk_materializer(is_folds=True, cb=cb) if split_lk else (None, None, None)
        )

        def _build_J_c(pidx_all, coeff_all, b0, rc):
            pidx_c = self._slice_pad_bins(pidx_all, b0, rc, cb)
            coeff_c = self._slice_pad_bins(coeff_all, b0, rc, cb)
            b_grid = jnp.broadcast_to(jnp.arange(cb, dtype=jnp.int32)[:, None, None], pidx_c.shape)
            q_grid = jnp.broadcast_to(jnp.arange(n_pm_procs, dtype=jnp.int32)[None, :, None], pidx_c.shape)
            J_c = jnp.zeros((n_lin, cb, n_pm_procs), dtype=dtype)
            return J_c.at[pidx_c, b_grid, q_grid].add(coeff_c)

        def _build_weights(y_full, clip_full, y_f, clip_f, D, W_marg):
            dummy = jnp.zeros((1,), dtype=dtype)
            sqrt_D = jnp.sqrt(jnp.maximum(D, 0.0))
            w_full_th = sqrt_D[:, None] * y_full * clip_full
            w_f_th = (sqrt_D[None, :, None] * y_f * clip_f) if fold_active else dummy
            if active_pm_scatter:
                assert pm_procs_j is not None
                w_full_pm = sqrt_D[:, None] * y_full[:, pm_procs_j]
                w_f_pm = (sqrt_D[None, :, None] * y_f[:, :, pm_procs_j]) if fold_active else dummy
            else:
                w_full_pm = dummy
                w_f_pm = dummy
            if has_marg:
                M_marg_raw = y_full[:, :, None] * W_marg * y_full[:, None, :]
                M_marg_tt = (clip_full[:, :, None] * clip_full[:, None, :]) * M_marg_raw
                if active_pm_scatter:
                    assert pm_procs_j is not None
                    M_marg_raw_pm = M_marg_raw[:, pm_procs_j, :]
                    M_marg_pt = clip_full[:, None, :] * M_marg_raw_pm
                    M_marg_pp = M_marg_raw_pm[:, :, pm_procs_j]
                else:
                    M_marg_pt = dummy
                    M_marg_pp = dummy
            else:
                M_marg_tt = dummy
                M_marg_pt = dummy
                M_marg_pp = dummy
            return w_full_th, w_f_th, w_full_pm, w_f_pm, M_marg_tt, M_marg_pt, M_marg_pp

        if fold_active and split_lk:
            coeff = (k_folds / (k_folds - 1.0)) if debiased else 1.0

            def _accum(
                H_tt_in, H_pt_in, H_pp_in,
                lk_o, lk_fl,
                wf_th, wf_pm, d1_all,
                M_m_tt, M_m_pt, M_m_pp,
                pidx_all, coeff_all,
                b0, rc, p0_o, cnt_o, p0_f_arr, cnt_f_arr,
            ):
                need_o = use_fold_bound or has_marg
                L_o = mat_obs(lk_o, b0, rc, p0_o, cnt_o) if need_o else None
                assert mat_f is not None
                J_c = _build_J_c(pidx_all, coeff_all, b0, rc) if active_pm_scatter else None

                V_th_list = []
                V_pm_list = []
                for f_idx in range(k_folds):
                    r0_f = jnp.int32(f_idx * nbins) + b0
                    L_fl = mat_f(lk_fl, r0_f, rc, p0_f_arr[f_idx], cnt_f_arr[f_idx])
                    if use_fold_bound:
                        assert L_o is not None
                        d1_c = self._slice_pad_bins(d1_all[f_idx], b0, rc, cb)[:, :, None]
                        L_eff = L_o + d1_c * (L_fl - L_o)
                    else:
                        L_eff = L_fl
                    wf_c = self._slice_pad_bins(wf_th[f_idx], b0, rc, cb)
                    V_th_list.append(jnp.einsum("bp,bpk->bk", wf_c, L_eff))
                    if active_pm_scatter:
                        assert J_c is not None
                        wpm_c = self._slice_pad_bins(wf_pm[f_idx], b0, rc, cb)
                        V_pm_list.append(jnp.einsum("ibp,bp->bi", J_c, wpm_c))

                V_th_sum = sum(V_th_list[1:], V_th_list[0])
                if debiased:
                    acc_tt = V_th_sum.T @ V_th_sum
                    for V_k in V_th_list:
                        acc_tt = acc_tt - V_k.T @ V_k
                    H_tt_out = H_tt_in + coeff * acc_tt
                else:
                    H_tt_out = H_tt_in + V_th_sum.T @ V_th_sum

                if active_pm_scatter:
                    V_pm_sum = sum(V_pm_list[1:], V_pm_list[0])
                    if debiased:
                        acc_pt = V_pm_sum.T @ V_th_sum
                        acc_pp = V_pm_sum.T @ V_pm_sum
                        for Vp_k, Vt_k in zip(V_pm_list, V_th_list):
                            acc_pt = acc_pt - Vp_k.T @ Vt_k
                            acc_pp = acc_pp - Vp_k.T @ Vp_k
                        H_pt_out = H_pt_in + coeff * acc_pt
                        H_pp_out = H_pp_in + coeff * acc_pp
                    else:
                        H_pt_out = H_pt_in + V_pm_sum.T @ V_th_sum
                        H_pp_out = H_pp_in + V_pm_sum.T @ V_pm_sum
                else:
                    H_pt_out = H_pt_in
                    H_pp_out = H_pp_in

                if has_marg:
                    assert L_o is not None
                    Mm_c = self._slice_pad_bins(M_m_tt, b0, rc, cb)
                    Um = jnp.einsum("bpq,bqk->bpk", Mm_c, L_o)
                    H_tt_out = H_tt_out + Um.reshape((cb * npr, K)).T @ L_o.reshape((cb * npr, K))
                    if active_pm_scatter:
                        assert J_c is not None
                        J_2d = J_c.reshape((n_lin, cb * n_pm_procs))
                        Mm_pt_c = self._slice_pad_bins(M_m_pt, b0, rc, cb)
                        Um_pt = jnp.einsum("bpq,bqk->bpk", Mm_pt_c, L_o)
                        H_pt_out = H_pt_out + J_2d @ Um_pt.reshape((cb * n_pm_procs, K))
                        Mm_pp_c = self._slice_pad_bins(M_m_pp, b0, rc, cb)
                        Jm = jnp.einsum("ibp,bpq->ibq", J_c, Mm_pp_c)
                        H_pp_out = H_pp_out + Jm.reshape((n_lin, cb * n_pm_procs)) @ J_2d.T
                return H_tt_out, H_pt_out, H_pp_out
        else:
            def _accum(
                H_tt_in, H_pt_in, H_pp_in,
                lk_o,
                w_full_th, wf_th, w_full_pm, wf_pm,
                M_m_tt, M_m_pt, M_m_pp,
                pidx_all, coeff_all,
                b0, rc, p0_o, cnt_o,
            ):
                L_o = mat_obs(lk_o, b0, rc, p0_o, cnt_o)
                J_c = _build_J_c(pidx_all, coeff_all, b0, rc) if active_pm_scatter else None
                if fold_active:
                    coeff = (k_folds / (k_folds - 1.0)) if debiased else 1.0
                    V_th_list = [
                        jnp.einsum("bp,bpk->bk", self._slice_pad_bins(wf_th[fi], b0, rc, cb), L_o)
                        for fi in range(k_folds)
                    ]
                    V_th_sum = sum(V_th_list[1:], V_th_list[0])
                    if debiased:
                        acc_tt = V_th_sum.T @ V_th_sum
                        for V_k in V_th_list:
                            acc_tt = acc_tt - V_k.T @ V_k
                        H_tt_out = H_tt_in + coeff * acc_tt
                    else:
                        H_tt_out = H_tt_in + V_th_sum.T @ V_th_sum

                    if active_pm_scatter:
                        assert J_c is not None
                        V_pm_list = [
                            jnp.einsum("ibp,bp->bi", J_c, self._slice_pad_bins(wf_pm[fi], b0, rc, cb))
                            for fi in range(k_folds)
                        ]
                        V_pm_sum = sum(V_pm_list[1:], V_pm_list[0])
                        if debiased:
                            acc_pt = V_pm_sum.T @ V_th_sum
                            acc_pp = V_pm_sum.T @ V_pm_sum
                            for Vp_k, Vt_k in zip(V_pm_list, V_th_list):
                                acc_pt = acc_pt - Vp_k.T @ Vt_k
                                acc_pp = acc_pp - Vp_k.T @ Vp_k
                            H_pt_out = H_pt_in + coeff * acc_pt
                            H_pp_out = H_pp_in + coeff * acc_pp
                        else:
                            H_pt_out = H_pt_in + V_pm_sum.T @ V_th_sum
                            H_pp_out = H_pp_in + V_pm_sum.T @ V_pm_sum
                    else:
                        H_pt_out = H_pt_in
                        H_pp_out = H_pp_in
                else:
                    wf_c = self._slice_pad_bins(w_full_th, b0, rc, cb)
                    V_th = jnp.einsum("bp,bpk->bk", wf_c, L_o)
                    H_tt_out = H_tt_in + V_th.T @ V_th
                    if active_pm_scatter:
                        assert J_c is not None
                        wpm_c = self._slice_pad_bins(w_full_pm, b0, rc, cb)
                        V_pm = jnp.einsum("ibp,bp->bi", J_c, wpm_c)
                        H_pt_out = H_pt_in + V_pm.T @ V_th
                        H_pp_out = H_pp_in + V_pm.T @ V_pm
                    else:
                        H_pt_out = H_pt_in
                        H_pp_out = H_pp_in

                if has_marg:
                    Mm_c = self._slice_pad_bins(M_m_tt, b0, rc, cb)
                    Um = jnp.einsum("bpq,bqk->bpk", Mm_c, L_o)
                    H_tt_out = H_tt_out + Um.reshape((cb * npr, K)).T @ L_o.reshape((cb * npr, K))
                    if active_pm_scatter:
                        assert J_c is not None
                        J_2d = J_c.reshape((n_lin, cb * n_pm_procs))
                        Mm_pt_c = self._slice_pad_bins(M_m_pt, b0, rc, cb)
                        Um_pt = jnp.einsum("bpq,bqk->bpk", Mm_pt_c, L_o)
                        H_pt_out = H_pt_out + J_2d @ Um_pt.reshape((cb * n_pm_procs, K))
                        Mm_pp_c = self._slice_pad_bins(M_m_pp, b0, rc, cb)
                        Jm = jnp.einsum("ibp,bpq->ibq", J_c, Mm_pp_c)
                        H_pp_out = H_pp_out + Jm.reshape((n_lin, cb * n_pm_procs)) @ J_2d.T
                return H_tt_out, H_pt_out, H_pp_out

        entry = (
            wrap(_build_weights),
            wrap(_accum),
            indptr_obs,
            spec_obs,
            indptr_f,
            spec_f,
        )
        self._jit_bin_dgemm_fisher_kernels[key] = entry
        return entry

    def _assemble_fisher_bin_dgemm(
        self,
        cache: tuple[Any, ...],
        mt: tuple[Any, ...],
        *,
        debiased: bool,
        return_jax: bool = False,
    ) -> np.ndarray | jax.Array:
        """Assemble exact [npar, npar] Fisher curvature via rank-1 bin-chunked cuBLAS DGEMM."""
        fold_active = bool(self.mcStatDebias == "kfold" and self._norm_folds_j is not None)
        k_folds = int(self._n_folds) if (fold_active and self._n_folds is not None) else 0
        split_lk = bool(fold_active and (self._logk_folds_j is not None))
        use_fold_bound = bool(split_lk and self.mcstat_fold_bound > 0.0)
        K = self.nsyst
        npr = self.nproc

        (
            _,
            _,
            _,
            y_full,
            clip_full,
            _,
            _,
            y_f,
            clip_f,
            d1_fb,
            D,
            W_marg,
        ) = cache
        has_marg = bool(self._mcstat_bb_comp_active and not (debiased and fold_active) and (W_marg.ndim == 3))

        pm_tbl = self._get_log_linear_pm_table()
        if pm_tbl is not None:
            covered_mask, lin_idxs_np, lin_idxs_j, pm_procs_j, pidx_j, coeff_j = pm_tbl
            has_lin_pm = True
            n_lin = int(lin_idxs_np.size)
            n_pm_procs = int(pm_procs_j.shape[0])
            max_terms = int(pidx_j.shape[-1])
        else:
            covered_mask = None
            lin_idxs_np = None
            lin_idxs_j = None
            pm_procs_j = None
            pidx_j = jnp.zeros((1,), dtype=jnp.int32)
            coeff_j = jnp.zeros((1,), dtype=self.dtype)
            has_lin_pm = False
            n_lin = 0
            n_pm_procs = 0
            max_terms = 0

        pm_bytes_per_bin = (
            n_lin * n_pm_procs * 8 * 2 + n_lin * 8 * (k_folds + 2 if fold_active else 2)
        ) if (has_lin_pm and n_pm_procs > 0) else 0
        bytes_per_bin = max(8, int(npr * K * 8 * (3 if split_lk else 2)) + pm_bytes_per_bin)
        cb = _vd.choose_fold_chunk_size_safe(self.nbins, bytes_per_bin, 768 * 1024 * 1024, 3072)

        build_w, accum_fn, indptr_obs, spec_obs, indptr_f, spec_f = self._get_bin_dgemm_fisher_kernels(
            fold_active=fold_active,
            k_folds=k_folds,
            split_lk=split_lk,
            use_fold_bound=use_fold_bound,
            debiased=debiased,
            has_marg=has_marg,
            cb=cb,
            has_lin_pm=has_lin_pm,
            n_lin=n_lin,
            n_pm_procs=n_pm_procs,
            max_terms=max_terms,
            pm_procs_j=pm_procs_j,
        )

        w_full_th, w_f_th, w_full_pm, w_f_pm, M_m_tt, M_m_pt, M_m_pp = build_w(
            y_full, clip_full, y_f, clip_f, D, W_marg
        )

        lk_obs = mt[1]
        lk_f = mt[3]
        H_tt = jnp.zeros((K, K), dtype=self.dtype)
        H_pt = jnp.zeros((n_lin, K), dtype=self.dtype) if has_lin_pm else jnp.zeros((1,), dtype=self.dtype)
        H_pp = jnp.zeros((n_lin, n_lin), dtype=self.dtype) if has_lin_pm else jnp.zeros((1,), dtype=self.dtype)

        if fold_active and split_lk:
            for b0 in range(0, self.nbins, cb):
                rc = min(cb, self.nbins - b0)
                p0_o, cnt_o = self._chunk_sparse_ptrs(indptr_obs, spec_obs, b0, rc)
                p0_fl = []
                cnt_fl = []
                for f_idx in range(k_folds):
                    pf, cf = self._chunk_sparse_ptrs(indptr_f, spec_f, f_idx * self.nbins + b0, rc)
                    p0_fl.append(pf)
                    cnt_fl.append(cf)
                H_tt, H_pt, H_pp = accum_fn(
                    H_tt, H_pt, H_pp,
                    lk_obs, lk_f,
                    w_f_th, w_f_pm, d1_fb,
                    M_m_tt, M_m_pt, M_m_pp,
                    pidx_j, coeff_j,
                    jnp.int32(b0), jnp.int32(rc), p0_o, cnt_o,
                    jnp.stack(p0_fl, axis=0), jnp.stack(cnt_fl, axis=0),
                )
        else:
            for b0 in range(0, self.nbins, cb):
                rc = min(cb, self.nbins - b0)
                p0_o, cnt_o = self._chunk_sparse_ptrs(indptr_obs, spec_obs, b0, rc)
                H_tt, H_pt, H_pp = accum_fn(
                    H_tt, H_pt, H_pp,
                    lk_obs,
                    w_full_th, w_f_th, w_full_pm, w_f_pm,
                    M_m_tt, M_m_pt, M_m_pp,
                    pidx_j, coeff_j,
                    jnp.int32(b0), jnp.int32(rc), p0_o, cnt_o,
                )

        H_tt = H_tt + jnp.diag(self.cw[self.nparams :])
        if has_lin_pm:
            assert lin_idxs_j is not None
            H_pp = H_pp + jnp.diag(self.cw[lin_idxs_j])

        active_pm = np.where((~self.frozen_mask) & (np.arange(self.npar) < self.nparams))[0]
        need_pm_hvp = bool(
            active_pm.size > 0
            and (covered_mask is None or np.any(~covered_mask[active_pm]))
        )
        pm_chunk = (
            self._get_linearized_fisher_kernels(debiased=debiased)[1]
            if need_pm_hvp
            else None
        )
        return self._finalize_bin_dgemm_matrix(
            H_tt,
            pm_chunk,
            cache,
            mt,
            H_pt=H_pt if has_lin_pm else None,
            H_pp=H_pp if has_lin_pm else None,
            lin_param_idxs=lin_idxs_np,
            covered_pm_mask=covered_mask,
            return_jax=return_jax,
        )

    def _assemble_split_meat_bin_dgemm(
        self,
        cache: tuple[Any, ...],
        mt: tuple[Any, ...],
    ) -> np.ndarray:
        """Assemble exact [npar, npar] k-fold split-contrast meat via bin-chunked cuBLAS DGEMM."""
        assert self._n_folds is not None
        k_folds = int(self._n_folds)
        split_lk = self._logk_folds_j is not None
        use_fold_bound = bool(split_lk and self.mcstat_fold_bound > 0.0)
        K = self.nsyst
        npr = self.nproc
        knpr = k_folds * npr

        bytes_per_bin = max(8, int(knpr * K * 8 * 3))
        cb = _vd.choose_fold_chunk_size_safe(self.nbins, bytes_per_bin, 768 * 1024 * 1024, 1024)

        mat_obs, indptr_obs, spec_obs = self._make_bin_chunk_materializer(is_folds=False, cb=cb)
        mat_f, indptr_f, spec_f = (
            self._make_bin_chunk_materializer(is_folds=True, cb=cb) if split_lk else (None, None, None)
        )

        (
            _,
            _,
            d1_fb,
            clip_f,
            _,
            S,
            F0,
            Fmean,
            v,
            inv_vsum,
            g_f0,
            W_A0,
            W_B0,
            g_fm,
            W_Am,
            W_Bm,
        ) = cache

        @jax.jit
        def _build_M_split():
            # Compute exact per-bin [nbins, k*nproc, k*nproc] operator in k*nproc vectorized passes
            def _one_basis(e_flat):
                # e_flat: (k*nproc,) -> (k, 1, nproc)
                e_3d = e_flat.reshape((k_folds, 1, npr))
                dS = S * clip_f * e_3d

                def _x_T(F_, g_f, WA, WB):
                    dy_h = split_halves(F_ * dS)
                    d2_A = jnp.einsum("bpq,bq->bp", WA, dy_h[0])
                    d2_B = jnp.einsum("bpq,bq->bp", WB, dy_h[1])
                    d2_f = self._split_halves_transpose(d2_A, d2_B, k_folds)
                    return g_f * dS + S * d2_f

                def _cov_apply(u):
                    vu = jnp.sum(v * u, axis=0, keepdims=True)
                    return v * u - v * (vu * inv_vsum)

                def _q_S(F_, g_f, WA, WB, w):
                    dy_h = split_halves(S * w)
                    d2_A = jnp.einsum("bpq,bq->bp", WA, dy_h[0])
                    d2_B = jnp.einsum("bpq,bq->bp", WB, dy_h[1])
                    d2_f = self._split_halves_transpose(d2_A, d2_B, k_folds)
                    return g_f * w + F_ * d2_f

                u_z = _x_T(F0, g_f0, W_A0, W_B0)
                u_0 = _x_T(Fmean, g_fm, W_Am, W_Bm)
                wl = _cov_apply(u_0)
                wq = _cov_apply(u_z - u_0)
                w_m = wl - 0.5 * wq
                w_0 = 0.5 * wq
                q_S = _q_S(Fmean, g_fm, W_Am, W_Bm, w_m) + _q_S(F0, g_f0, W_A0, W_B0, w_0)
                out_3d = q_S * S * clip_f  # (k, nbins, nproc)
                return jnp.transpose(out_3d, (1, 0, 2)).reshape((self.nbins, knpr))

            cols = jax.vmap(_one_basis, in_axes=0)(jnp.eye(knpr, dtype=self.dtype))  # (knpr, nbins, knpr)
            return jnp.transpose(cols, (1, 2, 0))  # (nbins, knpr, knpr)

        M_split_all = _build_M_split()

        @jax.jit
        def _accum_split(H_in, lk_o, lk_fl, M_all, d1_all, b0, rc, p0_o, cnt_o, p0_f_arr, cnt_f_arr):
            L_o = mat_obs(lk_o, b0, rc, p0_o, cnt_o) if ((not split_lk) or use_fold_bound) else None
            L_list = []
            for f_idx in range(k_folds):
                if split_lk:
                    assert mat_f is not None
                    r0_f = jnp.int32(f_idx * self.nbins) + b0
                    L_fl = mat_f(lk_fl, r0_f, rc, p0_f_arr[f_idx], cnt_f_arr[f_idx])
                    if use_fold_bound:
                        assert L_o is not None
                        d1_c = self._slice_pad_bins(d1_all[f_idx], b0, rc, cb)[:, :, None]
                        L_list.append(L_o + d1_c * (L_fl - L_o))
                    else:
                        L_list.append(L_fl)
                else:
                    assert L_o is not None
                    L_list.append(L_o)
            L_all = jnp.concatenate(L_list, axis=1)  # (cb, k*nproc, K)
            M_c = self._slice_pad_bins(M_all, b0, rc, cb)
            U_c = jnp.einsum("bmn,bnk->bmk", M_c, L_all)
            return H_in + U_c.reshape((cb * knpr, K)).T @ L_all.reshape((cb * knpr, K))

        lk_obs = mt[1]
        lk_f = mt[3]
        H_tt = jnp.zeros((K, K), dtype=self.dtype)
        for b0 in range(0, self.nbins, cb):
            rc = min(cb, self.nbins - b0)
            p0_o, cnt_o = self._chunk_sparse_ptrs(indptr_obs, spec_obs, b0, rc)
            p0_fl = []
            cnt_fl = []
            for f_idx in range(k_folds):
                if split_lk:
                    pf, cf = self._chunk_sparse_ptrs(indptr_f, spec_f, f_idx * self.nbins + b0, rc)
                else:
                    pf = jnp.zeros((npr,), dtype=jnp.int32)
                    cf = jnp.zeros((npr,), dtype=jnp.int32)
                p0_fl.append(pf)
                cnt_fl.append(cf)
            H_tt = _accum_split(
                H_tt, lk_obs, lk_f, M_split_all, d1_fb,
                jnp.int32(b0), jnp.int32(rc), p0_o, cnt_o,
                jnp.stack(p0_fl, axis=0), jnp.stack(cnt_fl, axis=0),
            )

        pm_chunk = self._get_linearized_split_meat_kernels()[1] if self.nparams > 0 else None
        return self._finalize_bin_dgemm_matrix(H_tt, pm_chunk, cache, mt, extra_factor=1.3)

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


    @property
    def execution_config(self) -> dict[str, Any]:
        """Frozen audit snapshot of effective backend, precision, and Verus-guard settings."""
        devs = list(jax.local_devices())
        dev0 = devs[0] if devs else None
        return {
            "framework": "rabbit",
            "sparse": bool(getattr(self.indata, "sparse", False)),
            "bb_mode": str(getattr(self.options, "binByBinStatMode", "lite")),
            "bb_type": str(getattr(self.options, "binByBinStatType", "automatic")),
            "jit_compile": bool(getattr(self.options, "jitCompile", True)),
            "dtype": str(self.dtype),
            "jax_x64": bool(jax.config.jax_enable_x64),
            "matmul_precision": str(getattr(jax.config, "jax_default_matmul_precision", "default")),
            "device_platform": str(dev0.platform) if dev0 is not None else "unknown",
            "device_kind": str(dev0.device_kind) if dev0 is not None else "unknown",
            "verus_guards_active": bool(getattr(self, "_rv", None) is not None),
            "npar": int(self.npar),
            "nbins": int(getattr(self.indata, "nbins", 0)),
        }
    def _choose_hvp_chunk_size(
        self,
        n_active: int,
        *,
        extra_factor: float = 1.0,
        linearized: bool = False,
    ) -> int:
        """Choose adaptive memory-budgeted HVP chunk size from problem dimensions and free GPU memory."""
        if n_active <= 0:
            return 1
        on_gpu = any(d.platform == "gpu" for d in jax.devices())
        default_cap = 128 if (on_gpu and linearized) else (64 if on_gpu else 32)
        cap = int(self.hvp_batch) if (self.hvp_batch is not None and self.hvp_batch > 0) else default_cap
        cap = max(1, min(cap, n_active))

        if linearized:
            # Linearized HVP carries NO bbstat/exp autodiff tape: working set per direction
            # is strictly O(nbins * nproc * (1 + n_folds)) + O(npar).
            n_f = int(self._n_folds) if (self._fold_debias_active() and self._n_folds) else 0
            bytes_per_dir = max(
                1024,
                int(self.nbins * self.nproc * 8 * 14 * (1 + n_f) * extra_factor)
                + int(self.npar * 8 * 8),
            )
        else:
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
                # Scale smoothly with free VRAM (V100 32 GiB stays bounded by frac*free_b; H200 141 GiB uses up to 48/24 GiB)
                max_bud = 48.0 * (1024**3) if linearized else 24.0 * (1024**3)
                frac = 0.35 if linearized else 0.22
                budget_bytes = int(max(128.0 * (1024**2), min(max_bud, frac * free_b)))
            else:
                budget_bytes = int((4.0 if linearized else 2.0) * (1024**3))

        chosen = _vd.choose_hessian_batch_size_safe(
            n_active,
            bytes_per_dir,
            budget_bytes,
            cap,
        )
        logger.info(
            f"[hvp] chunk={chosen} (cap={cap}, n_active={n_active}, lin={linearized}, "
            f"est={bytes_per_dir / (1024**2):.1f} MiB/dir, budget={budget_bytes / (1024**3):.2f} GiB)"
        )
        return chosen

    def _assemble_hessian_linearized_chunked(
        self,
        chunk_fn: Callable[..., jax.Array],
        cache: tuple[Any, ...],
        mt: tuple[Any, ...],
        *,
        extra_factor: float = 1.0,
    ) -> np.ndarray:
        """Assemble symmetric [npar, npar] Hessian using cached linearized chunked HVPs."""
        active = np.where(~self.frozen_mask)[0]
        h_np = np.zeros((self.npar, self.npar), dtype=np.float64)
        if active.size == 0:
            return h_np

        chunk = self._choose_hvp_chunk_size(int(active.size), extra_factor=extra_factor, linearized=True)
        while True:
            try:
                eye_buf = np.zeros((chunk, self.npar), dtype=np.float64)
                for start in range(0, active.size, chunk):
                    sl = active[start : start + chunk]
                    eye_buf.fill(0.0)
                    eye_buf[np.arange(sl.size), sl] = 1.0
                    hv_block = np.asarray(
                        chunk_fn(jnp.asarray(eye_buf, dtype=self.dtype), cache, mt),
                        dtype=np.float64,
                    )
                    h_np[sl, :] = hv_block[: sl.size, :]
                break
            except Exception as exc:
                if _is_oom_error(exc) and chunk > 1:
                    new_chunk = max(1, chunk // 2)
                    logger.warning(
                        f"Linearized HVP Hessian assembly OOM at chunk={chunk}; retrying with chunk={new_chunk}."
                    )
                    chunk = new_chunk
                    continue
                raise

        h_np = 0.5 * (h_np + h_np.T)
        h_np[self.frozen_mask, :] = 0.0
        h_np[:, self.frozen_mask] = 0.0
        return h_np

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
        """Single Hessian-vector product with exact cached linearization at `x`."""
        x_np = self.x if x is None else np.asarray(x, dtype=np.float64).ravel()
        if self._has_frozen:
            p_np = np.asarray(p, dtype=np.float64).ravel().copy()
            p_np[self.frozen_mask] = 0.0
        else:
            p_np = np.asarray(p, dtype=np.float64).ravel()
        if self._can_use_linearized_hvp():
            use_kf = not self._mcstat_debias_suspended
            cache = self._get_linearized_cache(x_np, use_kfold=use_kf, meat=False)
            _, single_j, _ = self._get_linearized_hvp_kernels(use_kfold=use_kf, meat=False)
            hv = single_j(jnp.asarray(p_np, dtype=self.dtype), cache, self._model_tensors())
        else:
            xv = jnp.asarray(x_np, dtype=self.dtype)
            fn = self._jit_hessp_only_ordinary if self._mcstat_debias_suspended else self._jit_hessp_only
            hv = fn(xv, jnp.asarray(p_np, dtype=self.dtype), *self._current_args())
        if self._has_frozen:
            hv_np = np.asarray(hv, dtype=np.float64).copy()
            hv_np[self.frozen_mask] = 0.0
            return hv_np
        return np.asarray(hv, dtype=np.float64)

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

    def loss_val_grad_hess(
        self, x: Optional[Any] = None, *, return_jax: bool = False
    ) -> tuple[float, np.ndarray, np.ndarray | jax.Array]:
        x_np = np.asarray(self.x if x is None else x, dtype=np.float64).ravel()
        xv = jnp.asarray(x_np, dtype=self.dtype)
        args = self._current_args()
        if self.npar <= 32 and not self._mcstat_debias_suspended and not self._force_bin_dgemm:
            v, g, h = self._jit_val_grad_hess(xv, *args)
            g_np = np.asarray(g, dtype=np.float64).copy()
            g_np[self.frozen_mask] = 0.0
            if return_jax:
                h_j = 0.5 * (h + h.T)
                if self._has_frozen:
                    am = jnp.asarray(~self.frozen_mask, dtype=self.dtype)
                    h_j = h_j * am[:, None] * am[None, :]
                return float(v), g_np, h_j
            h_np = np.asarray(h, dtype=np.float64).copy()
            h_np = 0.5 * (h_np + h_np.T)
            h_np[self.frozen_mask, :] = 0.0
            h_np[:, self.frozen_mask] = 0.0
            return float(v), g_np, h_np

        v, g_np = self.loss_val_grad(x_np)
        if self._can_use_linearized_hvp():
            use_kf = not self._mcstat_debias_suspended
            cache = self._get_linearized_cache(x_np, use_kfold=use_kf, meat=False)
            if self._can_use_bin_dgemm(use_kfold=use_kf, meat=False):
                h_out = self._assemble_hessian_bin_dgemm(
                    cache,
                    self._model_tensors(),
                    use_kfold=use_kf,
                    meat=False,
                    return_jax=return_jax,
                )
                return float(v), g_np, h_out
            _, _, chunk_j = self._get_linearized_hvp_kernels(use_kfold=use_kf, meat=False)
            h_np = self._assemble_hessian_linearized_chunked(chunk_j, cache, self._model_tensors())
            return float(v), g_np, (jnp.asarray(h_np, dtype=self.dtype) if return_jax else h_np)

        chunk_fn = self._jit_hessp_chunk
        if self._mcstat_debias_suspended:
            chunk_fn = jax.jit(
                jax.vmap(
                    lambda xv_, pv_, *a_: self._jit_hessp_only_ordinary(xv_, pv_, *a_),
                    in_axes=(None, 0, None, None, None, None, None, None),
                )
            )
        h_np = self._assemble_hessian_chunked(chunk_fn, xv, args)
        return float(v), g_np, (jnp.asarray(h_np, dtype=self.dtype) if return_jax else h_np)

    def loss_hess(
        self, x: Optional[Any] = None, *, return_jax: bool = False
    ) -> np.ndarray | jax.Array:
        """Assemble the exact `[npar, npar]` Hessian at `x` without re-evaluating `loss_val_grad`."""
        x_np = np.asarray(self.x if x is None else x, dtype=np.float64).ravel()
        if (
            self._can_use_linearized_hvp()
            and not (self.npar <= 32 and not self._mcstat_debias_suspended and not self._force_bin_dgemm)
        ):
            use_kf = not self._mcstat_debias_suspended
            cache = self._get_linearized_cache(x_np, use_kfold=use_kf, meat=False)
            if self._can_use_bin_dgemm(use_kfold=use_kf, meat=False):
                return self._assemble_hessian_bin_dgemm(
                    cache,
                    self._model_tensors(),
                    use_kfold=use_kf,
                    meat=False,
                    return_jax=return_jax,
                )
            _, _, chunk_j = self._get_linearized_hvp_kernels(use_kfold=use_kf, meat=False)
            h_np = self._assemble_hessian_linearized_chunked(chunk_j, cache, self._model_tensors())
            return jnp.asarray(h_np, dtype=self.dtype) if return_jax else h_np
        _, _, h_out = self.loss_val_grad_hess(x_np, return_jax=return_jax)
        return h_out

    def fisher_curvature(self, x: Optional[Any] = None, *, debiased: bool = True) -> np.ndarray:
        """Exact Gauss-Newton Fisher information curvature (1:1 upstream `fisher_curvature`)."""
        x_np = np.asarray(self.x if x is None else x, dtype=np.float64).ravel()
        xv = jnp.asarray(x_np, dtype=self.dtype)
        args = self._current_args()
        if self._can_use_linearized_hvp():
            build_j, chunk_j = self._get_linearized_fisher_kernels(debiased=debiased)
            cache = build_j(xv, *args)
            if self._can_use_bin_dgemm(use_kfold=debiased, meat=False):
                return self._assemble_fisher_bin_dgemm(cache, self._model_tensors(), debiased=debiased)
            return self._assemble_hessian_linearized_chunked(chunk_j, cache, self._model_tensors(), extra_factor=1.0)
        chunk_fn = self._jit_hessp_fisher_deb_chunk if debiased else self._jit_hessp_fisher_full_chunk
        return self._assemble_hessian_chunked(chunk_fn, xv, args, extra_factor=1.2)

    def hess_ordinary_meat(self, x: Optional[Any] = None) -> np.ndarray:
        """Observed Hessian of the ordinary full-sample likelihood (sandwich meat)."""
        x_np = np.asarray(self.x if x is None else x, dtype=np.float64).ravel()
        xv = jnp.asarray(x_np, dtype=self.dtype)
        args = self._current_args()
        if self._can_use_linearized_hvp():
            cache = self._get_linearized_cache(x_np, use_kfold=False, meat=True)
            if self._can_use_bin_dgemm(use_kfold=False, meat=True):
                return self._assemble_hessian_bin_dgemm(
                    cache, self._model_tensors(), use_kfold=False, meat=True
                )
            _, _, chunk_j = self._get_linearized_hvp_kernels(use_kfold=False, meat=True)
            return self._assemble_hessian_linearized_chunked(chunk_j, cache, self._model_tensors())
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
        """Exact k-fold split-contrast meat B_split (1:1 upstream, linearized chunked HVP)."""
        if not self._fold_debias_active():
            return np.zeros((self.npar, self.npar), dtype=np.float64)
        xv = jnp.asarray(self.x if x is None else x, dtype=self.dtype)
        use_lin_sm = bool(
            self._can_use_linearized_hvp() and self.systematic_type == "log_normal"
        )

        if use_lin_sm:
            build_j, chunk_j = self._get_linearized_split_meat_kernels()
            use_dgemm_sm = self._can_use_bin_dgemm(use_kfold=False, meat=True)

            def _eval_once() -> np.ndarray:
                cache = build_j(xv, *self._current_args())
                if use_dgemm_sm:
                    return self._assemble_split_meat_bin_dgemm(cache, self._model_tensors())
                return self._assemble_hessian_linearized_chunked(
                    chunk_j, cache, self._model_tensors(), extra_factor=1.3
                )
        else:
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
        cov_act_j: Optional[jax.Array] = None
        if active.size > 0 and self.constraints and (not plan.use_sandwich_cov):
            comp = CompositeConstraint(self.constraints)
            comp.set_layout(
                [p.decode("utf-8") if isinstance(p, bytes) else str(p) for p in self.parms]
            )
            fmask = ~self.frozen_mask
            fmask_j = jnp.asarray(fmask)
            x_j = jnp.asarray(self.x, dtype=jnp.float64)

            def _c_raw(xr: jnp.ndarray) -> jnp.ndarray:
                x_eff = jnp.where(fmask_j, xr, jax.lax.stop_gradient(xr))
                return comp.values(self._to_physical_x(x_eff))

            c_val = np.asarray(_c_raw(x_j), dtype=np.float64).reshape(-1)
            c_jac = np.array(jax.jacrev(_c_raw)(x_j), dtype=np.float64, copy=True).reshape(
                len(c_val), self.npar
            )
            c_jac[:, ~fmask] = 0.0

            def _c_hess(v_np: np.ndarray) -> np.ndarray:
                if not np.any(v_np != 0.0):
                    return np.zeros((self.npar, self.npar), dtype=np.float64)
                vj = jnp.asarray(v_np, dtype=jnp.float64).reshape(-1)
                hc = np.array(
                    jax.hessian(lambda xr: jnp.dot(vj, _c_raw(xr)))(x_j),
                    dtype=np.float64,
                    copy=True,
                ).reshape(self.npar, self.npar)
                hc = 0.5 * (hc + hc.T)
                hc[~fmask, :] = 0.0
                hc[:, ~fmask] = 0.0
                return hc

            b_sym = 0.5 * (bread + bread.T)
            b_sym[~fmask, :] = 0.0
            b_sym[:, ~fmask] = 0.0
            active_tol = float(
                getattr(
                    self.options,
                    "constraintActiveTol",
                    getattr(self.options, "activeTol", 1e-5),
                )
                or 1e-5
            )
            pf = face_held_covariance(
                g,
                b_sym,
                c_val,
                c_jac,
                _c_hess,
                comp.lower,
                comp.upper,
                comp.labels,
                floating_mask=fmask,
                active_tol=active_tol,
            )
            cov_curv = np.asarray(pf["cov_held"], dtype=np.float64).copy()
            cov_rep = cov_curv.copy()
            edm = float(pf.get("edm_tangent", 0.0) or 0.0)
            self.bread = bread
            self.cov_curv = cov_curv
            self.cov = cov_rep
            self.edmval = edm
            self.mcstat_extra_var = None
            return edm, bread, cov_curv, cov_rep

        if active.size > 0:
            b_act = 0.5 * (bread[np.ix_(active, active)] + bread[np.ix_(active, active)].T)
            cov_act = None
            cholesky_ok = False
            lu_ok = False

            if on_gpu and active.size >= 256:
                if self._jit_cho_inv is None:
                    @jax.jit
                    def _cho_inv(A):
                        c, lo = jax.scipy.linalg.cho_factor(A, lower=True)
                        eye = jnp.eye(A.shape[0], dtype=A.dtype)
                        inv_m = jax.scipy.linalg.cho_solve((c, lo), eye)
                        return 0.5 * (inv_m + inv_m.T)

                    self._jit_cho_inv = _cho_inv
                if self._jit_lu_inv is None:
                    self._jit_lu_inv = jax.jit(lambda A: 0.5 * (jnp.linalg.inv(A) + jnp.linalg.inv(A).T))

                b_j = jnp.asarray(b_act, dtype=self.dtype)
                try:
                    c_j = self._jit_cho_inv(b_j)
                    c_np = np.asarray(c_j, dtype=np.float64)
                    if np.all(np.isfinite(c_np)):
                        cholesky_ok = True
                        cov_act = c_np
                        cov_act_j = c_j
                except Exception:
                    cholesky_ok = False

                if not cholesky_ok:
                    try:
                        c_j = self._jit_lu_inv(b_j)
                        c_np = np.asarray(c_j, dtype=np.float64)
                        if np.all(np.isfinite(c_np)):
                            lu_ok = True
                            cov_act = c_np
                            cov_act_j = c_j
                    except Exception:
                        lu_ok = False
            else:
                try:
                    import scipy.linalg as _sl

                    c_fac = _sl.cho_factor(b_act, lower=True, check_finite=False)
                    c_np = _sl.cho_solve(c_fac, np.eye(active.size, dtype=np.float64), check_finite=False)
                    if np.all(np.isfinite(c_np)):
                        cholesky_ok = True
                        cov_act = 0.5 * (c_np + c_np.T)
                except Exception:
                    cholesky_ok = False

                if not cholesky_ok:
                    try:
                        cov_act = np.linalg.inv(b_act)
                        if np.all(np.isfinite(cov_act)):
                            lu_ok = True
                        else:
                            cov_act = None
                    except np.linalg.LinAlgError:
                        lu_ok = False

            inv_method = _vd.select_cov_inversion(True, cholesky_ok, lu_ok)
            if inv_method == _vd.CovInversionMethod.PINV_FALLBACK or cov_act is None:
                cov_act = np.linalg.pinv(b_act)
            cov_act = 0.5 * (cov_act + cov_act.T)
            cov_curv[np.ix_(active, active)] = cov_act
            g_act = g[active]
            if cov_act_j is not None:
                g_j = jnp.asarray(g_act, dtype=self.dtype)
                edm = float(0.5 * jnp.dot(g_j, cov_act_j @ g_j))
            else:
                edm = float(0.5 * (g_act @ cov_act @ g_act))

        def _sandwich_mul(c_act: np.ndarray, m_act: np.ndarray) -> np.ndarray:
            if on_gpu and c_act.shape[0] >= 256:
                try:
                    cj = cov_act_j if (cov_act_j is not None and cov_act_j.shape == c_act.shape) else jnp.asarray(c_act, dtype=self.dtype)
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
            h = np.asarray(self.loss_hess(_expand(z), return_jax=False), dtype=np.float64)
            ha = h[np.ix_(active, active)]
            if not np.all(np.isfinite(ha)):
                # Trial step landed outside the domain (where _fun_and_grad returned inf);
                # return finite identity so SciPy's trust-exact cleanly rejects the step
                # instead of crashing inside scipy.linalg.norm(hess, inf).
                return np.eye(active.size, dtype=np.float64)
            return 0.5 * (ha + ha.T)

        on_gpu = any(d.platform == "gpu" for d in jax.devices())
        use_jax_trust_exact = bool(
            scipy_method == "jax-trust-exact"
            or (
                scipy_method == "trust-exact"
                and on_gpu
                and os.environ.get("RABBIT_SCIPY_TRUST_EXACT", "0") != "1"
            )
        )
        active_j = jnp.asarray(active, dtype=jnp.int32) if use_jax_trust_exact else None
        all_active = bool(active.size == self.npar)

        def _hess_jax(z: np.ndarray) -> jax.Array:
            h_j = self.loss_hess(_expand(z), return_jax=True)
            if not isinstance(h_j, jax.Array):
                h_j = jnp.asarray(h_j, dtype=self.dtype)
            if not all_active:
                assert active_j is not None
                h_j = h_j[active_j[:, None], active_j[None, :]]
            return h_j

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
                if use_jax_trust_exact:
                    logger.info(
                        f"[minimize] using GPU-native JAX trust-exact (n_active={active.size}, on_gpu={on_gpu})"
                    )
                    res = minimize_trust_exact_jax(
                        _fun_and_grad,
                        z_cur,
                        _hess_jax,
                        gtol=1e-8 if gtol is None else float(gtol),
                        maxiter=maxiter,
                        callback=cb,
                    )
                elif scipy_method in ("trust-exact", "dogleg"):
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
            # is still non-negligible (ill-conditioned Lanczos recurrence loss of orthogonality).
            retry_gtol = 1e-6 if (gtol is None or float(gtol) <= 1e-6) else float(gtol)
            if (
                scipy_method == "trust-krylov"
                and int(getattr(res, "status", 0)) == 2
                and g_norm > retry_gtol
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

        # Final Steihaug trust-ncg polish if trust-krylov still stopped above target gradient norm
        polish_gtol = 1e-6 if (gtol is None or float(gtol) <= 1e-6) else max(float(gtol), 1e-3)
        if (
            scipy_method == "trust-krylov"
            and res is not None
            and not bool(getattr(res, "success", False))
            and np.all(np.isfinite(res.jac))
            and float(np.linalg.norm(res.jac)) > polish_gtol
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

    def get_minimizer_record(self) -> Optional[dict[str, Any]]:
        """Return a normalized, HDF5-serializable summary of `self.minimizer_result`."""
        res = self.minimizer_result
        if res is None:
            return None

        def _get(obj: Any, key: str, default: Any = None) -> Any:
            if isinstance(obj, dict):
                return obj.get(key, default)
            return getattr(obj, key, default)

        raw_status = _get(res, "status", None)
        raw_success = _get(res, "success", None)
        raw_nit = _get(res, "nit", 0)
        raw_nfev = _get(res, "nfev", 0)
        raw_message = _get(res, "message", "")
        raw_opt = _get(res, "optimality", None)
        if raw_opt is None:
            g = _get(res, "grad", _get(res, "jac", None))
            if g is not None:
                g_arr = np.asarray(g, dtype=np.float64).reshape(-1)
                raw_opt = float(np.max(np.abs(g_arr))) if g_arr.size else 0.0
            else:
                raw_opt = float("nan")
        raw_bp = _get(res, "barrier_parameter", float("nan"))
        raw_bt = _get(res, "barrier_tolerance", float("nan"))
        raw_tr = _get(res, "tr_radius", float("nan"))
        raw_cv = _get(res, "constr_violation", 0.0)

        raw_mult = _get(res, "multipliers", None)
        if raw_mult is None:
            raw_v = _get(res, "v", None)
            if raw_v is not None:
                if isinstance(raw_v, (list, tuple)):
                    raw_mult = (
                        np.concatenate(
                            [np.asarray(vi, dtype=np.float64).reshape(-1) for vi in raw_v]
                        )
                        if len(raw_v) > 0
                        else np.zeros(0, dtype=np.float64)
                    )
                else:
                    raw_mult = np.asarray(raw_v, dtype=np.float64).reshape(-1)
            else:
                raw_mult = np.zeros(0, dtype=np.float64)
        else:
            raw_mult = np.asarray(raw_mult, dtype=np.float64).reshape(-1)

        mult_arr = np.asarray(raw_mult, dtype=np.float64).reshape(-1)
        record: dict[str, Any] = {
            "method": str(_get(res, "method", self._last_minimizer_method) or ""),
            "status": int(raw_status) if raw_status is not None else int(self.status),
            "success": bool(raw_success) if raw_success is not None else (int(self.status) == 0),
            "nit": int(raw_nit) if raw_nit is not None else 0,
            "nfev": int(raw_nfev) if raw_nfev is not None else 0,
            "message": str(raw_message) if raw_message is not None else "",
            "optimality": float(raw_opt) if raw_opt is not None else float("nan"),
            "barrier_parameter": float(raw_bp) if raw_bp is not None else float("nan"),
            "barrier_tolerance": float(raw_bt) if raw_bt is not None else float("nan"),
            "tr_radius": float(raw_tr) if raw_tr is not None else float("nan"),
            "constr_violation": float(raw_cv) if raw_cv is not None else 0.0,
            "multipliers": mult_arr,
            "v": mult_arr.copy(),
        }
        c_labels = _get(res, "constraint_labels", None)
        if c_labels is not None:
            record["constraint_labels"] = [str(l) for l in c_labels]
        c_vals = _get(res, "constraint_values", None)
        if c_vals is not None:
            record["constraint_values"] = np.asarray(c_vals, dtype=np.float64).reshape(-1)
        return record

    def minimize(
        self,
        method: Optional[str] = None,
        maxiter: Optional[int] = None,
        *,
        mcstat_warm_start: bool = True,
        no_hessian: Optional[bool] = None,
        no_edm: Optional[bool] = None,
        compute_postfit: Optional[bool] = None,
    ) -> Any:
        m = str(method or getattr(self.options, "minimizerMethod", "trust-exact"))
        active = np.where(~self.frozen_mask)[0]
        eff_no_hessian = (
            bool(getattr(self.options, "noHessian", False))
            if no_hessian is None
            else bool(no_hessian)
        )
        eff_no_edm = (
            bool(getattr(self.options, "noEDM", False))
            if no_edm is None
            else bool(no_edm)
        )

        if self.constraints:
            validate_minimizer_method(m, bool(self.constraints))
            self._last_minimizer_method = m
            cur_args = self._current_args()
            if compute_postfit is not None:
                eff_compute_postfit = bool(compute_postfit) and (not eff_no_hessian)
                eff_compute_hessian = eff_compute_postfit
            else:
                eff_compute_hessian = not eff_no_hessian
                eff_compute_postfit = not eff_no_hessian
            active_tol = float(
                getattr(
                    self.options,
                    "constraintActiveTol",
                    getattr(self.options, "activeTol", 1e-5),
                )
                or 1e-5
            )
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
                active_tol=active_tol,
                compute_postfit=eff_compute_postfit,
                compute_hessian=eff_compute_hessian,
            )
            self.x = np.asarray(res["x"], dtype=np.float64).copy()
            pf = res.get("postfit")
            if eff_compute_postfit and isinstance(pf, dict) and pf.get("cov_held") is not None:
                self.cov = np.asarray(pf["cov_held"], dtype=np.float64).copy()
                self.edmval = 0.0 if eff_no_edm else float(pf.get("edm_tangent", 0.0) or 0.0)
            else:
                self.cov = np.zeros((self.npar, self.npar), dtype=np.float64)
                self.edmval = 0.0
            self.minimizer_result = res
            self.status = 0 if res.get("success", False) else 1
            logger.info(
                f"[minimize] done: method={m}, nit={res.get('nit', -1)}, nfev={res.get('nfev', -1)}, "
                f"fun={float(res.get('fun', float('nan'))):.6f}, opt={float(res.get('optimality', float('nan'))):.3e}, "
                f"barrier={float(res.get('barrier_parameter', float('nan'))):.3e}, "
                f"viol={float(res.get('constr_violation', 0.0)):.3e}, status={self.status}"
            )
            return res

        if active.size == 0:
            self._last_minimizer_method = m
            self.cov = np.zeros((self.npar, self.npar), dtype=np.float64)
            self.cov_curv = self.cov.copy()
            self.edmval = 0.0
            self.status = 0
            res = SimpleNamespace(
                x=self.x.copy(),
                success=True,
                status=0,
                nit=0,
                nfev=0,
                fun=self.reduced_nll(),
                jac=np.zeros(0, dtype=np.float64),
                message="No floating parameters to minimize.",
            )
            self.minimizer_result = res
            return res

        scipy_method = m[3:] if m in ("tf-trust-exact", "tf-trust-ncg", "tf-trust-krylov") else m
        self._last_minimizer_method = scipy_method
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

        grad_norm = float(np.linalg.norm(res.jac)) if hasattr(res, "jac") and np.all(np.isfinite(res.jac)) else float("inf")
        if eff_no_hessian or (compute_postfit is False):
            edm = 0.0
            self.edmval = 0.0
            self.cov = np.zeros((self.npar, self.npar), dtype=np.float64)
            self.cov_curv = None
            self.bread = None
            self.status = 0 if (bool(getattr(res, "success", False)) or grad_norm < 1e-6) else 1
        else:
            edm, _ = self._compute_cov_and_edm()
            if eff_no_edm:
                self.edmval = 0.0
                self.status = 0 if (bool(getattr(res, "success", False)) or grad_norm < 1e-6) else 1
            else:
                self.status = 0 if (bool(getattr(res, "success", False)) or (np.isfinite(edm) and abs(edm) < 1e-5) or grad_norm < 1e-6) else 1
        logger.info(
            f"[minimize] done: method={scipy_method}, nit={getattr(res, 'nit', -1)}, "
            f"nfev={getattr(res, 'nfev', -1)}, nhev={getattr(res, 'nhev', -1)}, "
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
        self._jit_beta_jvp_batch = wrap(
            jax.vmap(_beta_jvp, in_axes=(None, 0, None, None, None, None, None))
        )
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
            jvp_batch_fn = self._jit_beta_jvp_batch
            assert jvp_batch_fn is not None
            sbeta = d2_fn(x_j, nobs_j, lognobs_j, varnobs_j, beta0_j, mt)
            is_full = self.bbstat.binByBinStatMode == "full"
            if is_full:
                imp_bb_proc = np.zeros((n_t, self.nproc), dtype=np.float64)
            n_beta_est = int(self.nbins * (self.nproc if is_full else 1))
            bytes_per_target = max(1024, int(n_beta_est * 8 * 16 + self.npar * 8 * 4))
            gi_budget = 1024 * 1024 * 1024
            gi_chunk = _vd.choose_global_impacts_chunk_size_safe(
                n_t,
                bytes_per_target,
                gi_budget,
                64,
            )
            for start in range(0, n_t, gi_chunk):
                end = min(n_t, start + gi_chunk)
                c_blk = jnp.asarray(cov_t[start:end], dtype=self.dtype)
                if end - start == 1:
                    dbeta_blk = jvp_fn(x_j, c_blk[0], nobs_j, lognobs_j, varnobs_j, beta0_j, mt)[None, ...]
                else:
                    dbeta_blk = jvp_batch_fn(x_j, c_blk, nobs_j, lognobs_j, varnobs_j, beta0_j, mt)
                imp_b_sq = np.asarray(jnp.square(sbeta[None, ...] * dbeta_blk), dtype=np.float64)
                if is_full:
                    v_proc = np.sum(imp_b_sq, axis=1)  # (chunk, nproc)
                    imp_bb_proc[start:end, :] = np.sqrt(np.maximum(v_proc, 0.0))
                    var_bb[start:end] = np.sum(v_proc, axis=1)
                else:
                    var_bb[start:end] = np.sum(imp_b_sq, axis=1)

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
