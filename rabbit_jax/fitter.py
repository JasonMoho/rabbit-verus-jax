"""Pure-JAX FP64 Profile-Likelihood Fitter (`JaxFitter`) — 1:1 replacement for TensorFlow `WMass/rabbit`.

ZERO TensorFlow dependency (`jax_enable_x64=True`).
Integrates:
  - `io_and_aux.py`: dense & sparse CSR/COO HDF5 workspaces, `external_terms`, `auxiliary`, Combine datacards
  - `param_models.py`: all built-in `ParamModel`s (`Mu`, `Ones`, `SharedMu`, `Mixture`, `Axis*`, `ABCD*`,
    `Smooth*`, `SaturatedProjectModel`, `CompositeParamModel`)
  - `bbstat.py`: `none`, `lite`, `full` × `gamma`, `normal-additive`, `normal-multiplicative` × `dynamic`,
    `beta_variations`, zero-centre threshold profiling, toy widths, and zero-centre residual covariance
  - `constraints.py`: hard inequality/equality constraints (`trust-constr`), warm-start slacks,
    `face_held_covariance`, and face-held impacts
  - `mcstat.py`: `continuousM` & `kfold` MC-stat debiasing, fold-bound/taper protections, sandwich
    covariance (dense & matrix-free HVP/CG), adjusted scans, Imhof `weighted_chi2_sf`, sandwich impacts
  - `diagnostics.py`: `JaxBlinding`, `chi2_pseudo_inverse`, `chi2_fit_response`, `check_limit_covariance`,
    `compute_gaussian_limit`, `compute_likelihood_limit`, `saturated_snapshot_path`
  - Optional Verus-verified structural guards via `rabbit_verus` (`validate_kfold_partition`,
    `validate_constraint_jac_dims`, `validate_rank_cutoff_dims`, `validate_betavar_dims`,
    `validate_composite_param_slices`).
"""

from __future__ import annotations

import logging
import math
from types import SimpleNamespace
from typing import Any, Callable, Optional, Sequence

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import scipy.optimize
from scipy.stats import norm as scipy_norm

from . import _fitter_helpers as _fh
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
from .direct_hessian import (
    _blinding_args as _direct_blinding_args,
    build_direct_hessian_kernels,
    can_use_direct_hessian,
    direct_hessian_ineligibility_reason,
)
from .io_and_aux import (
    JaxFitInputData,
    SparseTensorData,
    build_jax_external_terms,
    compute_external_nll,
)
from .mcstat import (
    build_mcstat_M,
    check_pd_convergence,
    compute_mcstat_bb_compensator,
    continuous_m_penalty,
    kfold_jackknife_nll,
    mcstat_split_meat,
    minimize_with_mcstat_warmstart,
    opt_out_low_kstat_fold_templates,
    sandwich_covariance,
    share_noisy_fold_templates,
)
from .param_models import (
    CompositeParamModel,
    JaxParamModel,
    SaturatedProjectModel,
    load_model,
    load_models,
)

logger = logging.getLogger(__name__)


def _try_verus_module() -> Any:
    try:
        import rabbit_verus as rv

        rv.load_library()
        return rv
    except Exception:
        return None


def _default_options(**overrides: Any) -> SimpleNamespace:
    defaults = dict(
        earlyStopping=-1,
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
        mcStatDebias="none",
        mcStatFoldBound=None,
        mcStatFoldBoundMode="taper",
        mcStatFoldMinKstat=0.0,
        mcStatFoldMaxDeviation=0.0,
        constraints=[],
        expectSignal=None,
        globalImpactsFromJVP=True,
        activeTol=1e-6,
        use_direct_hessian=True,
        reuse_saturated_hessian=True,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _rabbit_half_mthetaalpha(theta: jax.Array, symmetric: bool) -> jax.Array:
    """Exact 1:1 `WMass/rabbit` C^2 `RabbitHalf` hinge (Verus-verified kernel)."""
    if symmetric:
        return theta
    return _vk.rabbit_half_mthetaalpha(theta)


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
        use_verus_guards: bool = True,
    ) -> None:
        self.indata = indata
        self.param_model = param_model
        self.options = _default_options() if options is None else options
        self.dtype = jnp.float64
        self.regularizer = regularizer
        self.constraints: list[Constraint] = list(constraints or [])
        self._rv = _try_verus_module() if use_verus_guards else None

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
            ps = np.asarray(prior_sigmas, dtype=np.float64).ravel()[: self.nparams]
            ps_fin = np.where(np.isfinite(ps) & (ps > 0.0), ps, 0.0)
            cw_pm[: ps.size] = np.asarray(
                _vk.prior_precision_from_sigma(jnp.asarray(ps_fin, dtype=self.dtype)),
                dtype=np.float64,
            )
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
        self.minimizer_result: Any = None
        self.status: int = 0
        self.edmval: float = 0.0
        self._cached_fit_hess: Optional[dict[str, Any]] = None
        self._jit_direct_val_grad_hess: Optional[Callable[..., Any]] = None
        self._jit_direct_fisher: Optional[Callable[..., Any]] = None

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
        if self.data_cov_inv_j is not None and self._rv is not None:
            assert self._rv.validate_rank_cutoff_dims(
                self.nbins, int(self.data_cov_inv_j.size)
            ), "Verus data_cov_inv dimension contract violated"

        # MC nominal variance per bin (for --chisqVariance mc)
        sumw2_np = np.asarray(indata.sumw2, dtype=np.float64)
        self.mc_variance_np = np.sum(sumw2_np[: self.nbins], axis=-1)

        # Bin-by-bin statistical treatment
        self.bbstat = JaxBinByBinStat(
            indata,
            self.options,
            chisq_fit=self.chisqFit,
            covariance_fit=self.covarianceFit,
            data_cov_inv=self.data_cov_inv_j,
        )

        # Prepare dense or sparse norm/logk arrays in JAX
        self.sparse = isinstance(indata.norm, SparseTensorData)
        if self.sparse:
            self._norm_sp: SparseTensorData = indata.norm
            self._norm_vals = jnp.asarray(self._norm_sp.values, dtype=self.dtype)
            self._norm_rows = jnp.asarray(self._norm_sp.indices[:, 0], dtype=jnp.int32)
            self._norm_cols = jnp.asarray(self._norm_sp.indices[:, 1], dtype=jnp.int32)
            self._norm_dense_np = self._norm_sp.to_dense()
            self._norm_dense_j = jnp.asarray(self._norm_dense_np, dtype=self.dtype)
        else:
            self._norm_dense_np = np.asarray(indata.norm, dtype=np.float64)
            self._norm_dense_j = jnp.asarray(self._norm_dense_np, dtype=self.dtype)

        self.symmetric_tensor = bool(getattr(indata, "symmetric_tensor", False))
        self.systematic_type = str(getattr(indata, "systematic_type", "log_normal"))
        self.nproc = int(self._norm_dense_np.shape[1])

        # Prepare logk (dense or sparse)
        self._has_logk = self.nsyst > 0 and getattr(indata, "logk", None) is not None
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
                self._logk_is_sparse = False
                lk_np = np.asarray(indata.logk, dtype=np.float64)
                if not self.symmetric_tensor and lk_np.ndim == 4:
                    # Shape (nbinsfull, nproc, 2, nsyst) -> (nbinsfull, nproc, 2*nsyst)
                    lk_flat = np.concatenate([lk_np[:, :, 0, :], lk_np[:, :, 1, :]], axis=-1)
                    self._logk_dense_j = jnp.asarray(lk_flat, dtype=self.dtype)
                else:
                    self._logk_dense_j = jnp.asarray(lk_np, dtype=self.dtype)
                # Pre-reshaped 2D matrices for fast BLAS DGEMV/DGEMM inside JIT/JVP/vmap
                k_dim = int(self._logk_dense_j.shape[-1])
                self._logk_obs_2d_j = self._logk_dense_j[: self.nbins].reshape((self.nbins * self.nproc, k_dim))
                self._logk_full_2d_j = self._logk_dense_j.reshape((self.nbinsfull * self.nproc, k_dim))
        else:
            self._logk_is_sparse = False
            self._logk_dense_j = None
            self._logk_obs_2d_j = None
            self._logk_full_2d_j = None

        # External likelihood terms & MC-stat debiasing setup
        self.mcStatDebias = str(getattr(self.options, "mcStatDebias", "none"))
        raw_ext = list(getattr(indata, "external_terms", []) or [])
        filtered_ext = []
        self._mcstat_terms_raw = []
        for t in raw_ext:
            is_mc = bool(t.get("mcstat_variance") is not None) or str(t.get("name", "")).startswith("mcstat")
            if is_mc:
                self._mcstat_terms_raw.append(t)
                if self.mcStatDebias == "continuousM":
                    filtered_ext.append(t)
            else:
                filtered_ext.append(t)
        self.external_terms = build_jax_external_terms(filtered_ext, self.parms, dtype=self.dtype)

        # K-fold debiasing tensors (if present and active)
        self._norm_folds_j: Optional[jax.Array] = None
        self._logk_folds_j: Optional[jax.Array] = None
        self._n_folds: Optional[int] = None
        if self.mcStatDebias == "kfold" and getattr(indata, "norm_folds", None) is not None:
            nf_np = np.asarray(indata.norm_folds, dtype=np.float64)
            self._n_folds = int(nf_np.shape[0])
            if self._rv is not None:
                assert self._rv.validate_kfold_partition(
                    self._n_folds, int(nf_np.shape[1]), int(nf_np.shape[2]), int(nf_np.size)
                ), "Verus k-fold partition dimension contract violated"
            min_ks = float(getattr(self.options, "mcStatFoldMinKstat", 0.0) or 0.0)
            max_dev = float(getattr(self.options, "mcStatFoldMaxDeviation", 0.0) or 0.0)
            lk_f_np = (
                np.asarray(indata.logk_folds, dtype=np.float64)
                if getattr(indata, "logk_folds", None) is not None
                else None
            )
            if min_ks > 0.0 and getattr(indata, "sumw2_folds", None) is not None:
                opt_out = opt_out_low_kstat_fold_templates(
                    self._norm_dense_np[: self.nbins],
                    np.asarray(indata.sumw, dtype=np.float64)[: self.nbins],
                    sumw2_np[: self.nbins],
                    nf_np[:, : self.nbins],
                    np.asarray(indata.sumw2_folds, dtype=np.float64)[:, : self.nbins],
                    logk=None,
                    logk_folds=lk_f_np,
                    min_kstat=min_ks,
                    systematic_type=self.systematic_type,
                )
                nf_np = opt_out["norm_folds"]
                lk_f_np = opt_out.get("logk_folds", lk_f_np)
            if max_dev > 0.0 and lk_f_np is not None and not self._logk_is_sparse and self._logk_dense_j is not None:
                shared = share_noisy_fold_templates(
                    self._norm_dense_np[: self.nbins],
                    nf_np[:, : self.nbins],
                    np.asarray(self._logk_dense_j)[: self.nbins],
                    lk_f_np,
                    max_dev=max_dev,
                    systematic_type=self.systematic_type,
                )
                lk_f_np = shared["logk_folds"]
            self._norm_folds_j = jnp.asarray(nf_np, dtype=self.dtype)
            self._logk_folds_j = (
                jnp.asarray(lk_f_np, dtype=self.dtype) if lk_f_np is not None else None
            )

        # Initialize observation state
        self._nobs_j = jnp.asarray(self.nobs_np, dtype=self.dtype)
        self._lognobs_j = jnp.log(jnp.where(self._nobs_j > 0.0, self._nobs_j, 1.0))
        self._varnobs_j: Optional[jax.Array] = None
        self._init_varnobs()

        # Apply initial freezeParameters from options
        for fp in getattr(self.options, "freezeParameters", []) or []:
            self.freeze_params(fp)

        # Compile JAX JIT kernels
        self._build_jit_kernels()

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
        self._cached_fit_hess = None

    def xdefaultassign(self) -> None:
        self.x = self.x0default_np.copy()
        self.x0 = self.x0default_np.copy()
        self._cached_fit_hess = None

    def set_nobs(
        self, nobs: Any, varnobs: Optional[Any] = None
    ) -> None:
        self._cached_fit_hess = None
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

    def freeze_params(self, name_or_names: str | Sequence[str]) -> None:
        self._cached_fit_hess = None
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
        self._cached_fit_hess = None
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
            poi_sq = _vk.positivity_square_map(x_phys[: self.npoi])
            x_phys = jnp.concatenate([poi_sq, x_phys[self.npoi :]], axis=0)
        return x_phys

    def _expected_norm_jax(self, x: jax.Array, full: bool = False) -> jax.Array:
        """Per-(bin, process) expected yields before Barlow-Beeston profiling."""
        x_phys = self._to_physical_x(x)
        x_pm = x_phys[: self.nparams]
        theta = x_phys[self.nparams :]

        nb = self.nbinsfull if full else self.nbins
        rnorm = self.param_model.compute(x_pm, full=full)
        if rnorm.shape[0] == 1 and nb > 1:
            rnorm = jnp.broadcast_to(rnorm, (nb, self.nproc))
        else:
            rnorm = rnorm[:nb]

        if not self._has_logk:
            return self._norm_dense_j[:nb] * rnorm

        mta = _rabbit_half_mthetaalpha(theta, self.symmetric_tensor)

        if self._logk_is_sparse:
            # Sparse CSR/COO matmul over norm non-zero entries (Verus-verified kernel)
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

        assert self._logk_dense_j is not None
        lk_2d = self._logk_full_2d_j if full else self._logk_obs_2d_j
        assert lk_2d is not None
        if self.systematic_type == "normal":
            return _vk.expected_norm_dense_normal(
                self._norm_dense_j, lk_2d, mta, rnorm, nb, self.nproc
            )
        return _vk.expected_norm_dense_log_normal(
            self._norm_dense_j, lk_2d, mta, rnorm, nb, self.nproc
        )

    def expected_yield(
        self, x: Optional[Any] = None, *, profile: bool = True, full: bool = False
    ) -> jax.Array:
        xv = jnp.asarray(self.x if x is None else x, dtype=self.dtype)
        norm = self._expected_norm_jax(xv, full=full)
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

    def _compute_nll_jax(
        self,
        x: jax.Array,
        nobs: jax.Array,
        lognobs: jax.Array,
        varnobs: Optional[jax.Array],
        x0: jax.Array,
        beta0: Optional[jax.Array],
        profile: bool = True,
        full_nll: bool = False,
        use_kfold: bool = True,
    ) -> jax.Array:
        # K-fold jackknife debiasing path when active
        if use_kfold and self.mcStatDebias == "kfold" and self._norm_folds_j is not None:
            x_phys = self._to_physical_x(x)
            lk_full = (
                self._logk_dense_j[: self.nbins]
                if self._logk_dense_j is not None
                else jnp.zeros((self.nbins, self.nproc, 0), dtype=self.dtype)
            )
            lk_f = (
                self._logk_folds_j[:, : self.nbins]
                if self._logk_folds_j is not None
                else None
            )

            def _param_to_rnorm_theta(xv: jax.Array) -> tuple[jax.Array, jax.Array]:
                xp = self._to_physical_x(xv)
                rn = self.param_model.compute(xp[: self.nparams], full=False)
                if rn.shape[0] == 1 and self.nbins > 1:
                    rn = jnp.broadcast_to(rn, (self.nbins, self.nproc))
                return rn[: self.nbins], xp[self.nparams :]

            fb_val = getattr(self.options, "mcStatFoldBound", 0.0)
            fb_form = str(
                getattr(
                    self.options,
                    "mcStatFoldBoundForm",
                    getattr(self.options, "mcStatFoldBoundMode", "taper"),
                )
                or "taper"
            )
            data_nll = kfold_jackknife_nll(
                x,
                _param_to_rnorm_theta,
                nobs,
                self._norm_dense_j[: self.nbins],
                self._norm_folds_j[:, : self.nbins],
                lk_full,
                logk_folds=lk_f,
                sumw=jnp.asarray(self.indata.sumw, dtype=self.dtype)[: self.nbins],
                sumw2=jnp.asarray(self.indata.sumw2, dtype=self.dtype)[: self.nbins],
                chisq=self.chisqFit,
                varnobs=varnobs,
                bbstat=self.bbstat.enabled,
                bbstat_type=self.bbstat.binByBinStatType,
                bbstat_dynamic=bool(getattr(self.bbstat, "dynamic", False)),
                symmetric=self.symmetric_tensor,
                systematic_type=self.systematic_type,
                fold_bound=0.0 if fb_val is None else float(fb_val),
                fold_bound_form=fb_form,
                debiased=True,
            )
            lc = _vk.gaussian_constraint_nll(x_phys, x0, self.cw)
            ext = compute_external_nll(self.external_terms, x_phys, dtype=self.dtype, full_nll=full_nll)
            total = data_nll + lc + (ext if ext is not None else 0.0)
            if self.regularizer is not None:
                total = total + self.regularizer(x_phys)
            return total

        # Standard path (Poisson / Chi2 / Covariance + full/lite/dynamic BB-stat)
        x_phys = self._to_physical_x(x)
        norm = self._expected_norm_jax(x, full=False)
        nexp = jnp.sum(norm, axis=-1)

        lbeta_val = jnp.asarray(0.0, dtype=self.dtype)
        if self.bbstat.enabled:
            nexp, norm, beta = self.bbstat.profile_and_apply(
                nexp,
                norm,
                nobs,
                varnobs,
                lognobs,
                profile=profile,
                full=False,
                beta0=beta0,
            )
            if beta is not None:
                lbeta_val = self.bbstat.lbeta(beta, full_nll=full_nll, beta0=beta0)

        if self.covarianceFit:
            assert self.data_cov_inv_j is not None
            data_nll = _vk.covariance_nll(nexp, nobs, self.data_cov_inv_j)
        elif self.chisqFit:
            assert varnobs is not None
            data_nll = _vk.chisq_nll(nexp, nobs, varnobs)
        else:
            # Cancellation-free Baker-Cousins saturated Poisson NLL / 2 (Verus-verified kernel)
            data_nll = _vk.poisson_saturated_nll(nexp, nobs)

        # Gaussian constraint term on [ParamModel priors | systs] (Verus-verified kernels)
        lc = _vk.gaussian_constraint_nll(x_phys, x0, self.cw)
        if full_nll:
            lc = lc + _vk.gaussian_constraint_full_offset(self.cw)

        ext = compute_external_nll(self.external_terms, x_phys, dtype=self.dtype, full_nll=full_nll)
        total = data_nll + lbeta_val + lc + (ext if ext is not None else 0.0)
        if self.regularizer is not None:
            total = total + self.regularizer(x_phys)
        return total

    def _build_jit_kernels(self) -> None:
        """Build `jax.jit`-compiled loss, grad, exact forward-over-reverse HVP, Hessian, and `vmap` batched API."""
        use_jit = bool(getattr(self.options, "jitCompile", True))
        wrap = jax.jit if use_jit else (lambda fn: fn)

        def _obj(x, nobs, lognobs, varnobs, x0, beta0):
            return self._compute_nll_jax(x, nobs, lognobs, varnobs, x0, beta0, profile=True, full_nll=False)

        def _val_grad(x, nobs, lognobs, varnobs, x0, beta0):
            return jax.value_and_grad(_obj, argnums=0)(x, nobs, lognobs, varnobs, x0, beta0)

        def _hessp_only(x, p, nobs, lognobs, varnobs, x0, beta0):
            _, hv = jax.jvp(lambda z: jax.grad(_obj, argnums=0)(z, nobs, lognobs, varnobs, x0, beta0), (x,), (p,))
            return hv

        def _val_grad_hessp(x, p, nobs, lognobs, varnobs, x0, beta0):
            val, grad = _val_grad(x, nobs, lognobs, varnobs, x0, beta0)
            hv = _hessp_only(x, p, nobs, lognobs, varnobs, x0, beta0)
            return val, grad, hv

        def _val_grad_hess(x, nobs, lognobs, varnobs, x0, beta0):
            val, grad = _val_grad(x, nobs, lognobs, varnobs, x0, beta0)
            hess = jax.jacfwd(jax.grad(_obj, argnums=0), argnums=0)(x, nobs, lognobs, varnobs, x0, beta0)
            return val, grad, hess

        self._jit_val = wrap(_obj)
        self._jit_val_grad = wrap(_val_grad)
        self._jit_val_grad_hessp = wrap(_val_grad_hessp)
        self._jit_hessp_chunk = wrap(
            jax.vmap(_hessp_only, in_axes=(None, 0, None, None, None, None, None))
        )
        self._jit_val_grad_hess = wrap(_val_grad_hess)

        # Batched API via jax.vmap over trailing/leading batch axis (1:1 with test_batched_api / test_batched_nll)
        self._jit_val_batched = wrap(jax.vmap(_obj, in_axes=(0, None, None, None, None, None)))
        self._jit_val_grad_batched = wrap(jax.vmap(_val_grad, in_axes=(0, None, None, None, None, None)))
        self._jit_val_grad_hessp_batched = wrap(
            jax.vmap(_val_grad_hessp, in_axes=(0, 0, None, None, None, None, None))
        )
        self._jit_val_grad_hess_batched = wrap(
            jax.vmap(_val_grad_hess, in_axes=(0, None, None, None, None, None))
        )

        # Analytical dense Hessian & Gauss-Newton Fisher kernels (compiled on first call if eligible)
        if can_use_direct_hessian(self):
            self._jit_direct_val_grad_hess, self._jit_direct_fisher = build_direct_hessian_kernels(self)
        else:
            self._jit_direct_val_grad_hess = None
            self._jit_direct_fisher = None

    def _current_args(self) -> tuple[jax.Array, jax.Array, Optional[jax.Array], jax.Array, Optional[jax.Array]]:
        beta0 = self.bbstat.beta0 if self.bbstat.enabled else None
        return self._nobs_j, self._lognobs_j, self._varnobs_j, jnp.asarray(self.x0, dtype=self.dtype), beta0

    @property
    def direct_hessian_eligible(self) -> bool:
        return can_use_direct_hessian(self)

    @property
    def execution_config(self) -> dict[str, Any]:
        """Frozen audit snapshot of effective backend, precision, and Verus-guard settings."""
        devs = list(jax.local_devices())
        dev0 = devs[0] if devs else None
        dh_opt = bool(getattr(self.options, "use_direct_hessian", True))
        dh_reason = direct_hessian_ineligibility_reason(self)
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
            "verus_guards_active": bool(self._rv is not None),
            "use_direct_hessian": dh_opt,
            "direct_hessian_active": bool(dh_opt and dh_reason is None),
            "direct_hessian_reason": dh_reason,
            "reuse_saturated_hessian": bool(getattr(self.options, "reuse_saturated_hessian", True)),
            "npar": int(self.npar),
            "nbins": int(getattr(self.indata, "nbins", 0)),
        }

    def reduced_nll(self, x: Optional[Any] = None) -> float:
        xv = jnp.asarray(self.x if x is None else x, dtype=self.dtype)
        return float(self._jit_val(xv, *self._current_args()))

    def loss_val(self, x: Optional[Any] = None) -> float:
        return self.reduced_nll(x)

    def loss_val_grad(self, x: Optional[Any] = None) -> tuple[float, np.ndarray]:
        xv = jnp.asarray(self.x if x is None else x, dtype=self.dtype)
        v, g = self._jit_val_grad(xv, *self._current_args())
        g_np = np.asarray(g, dtype=np.float64).copy()
        g_np[self.frozen_mask] = 0.0
        return float(v), g_np

    def loss_val_grad_hessp(self, p: Any, x: Optional[Any] = None) -> tuple[float, np.ndarray, np.ndarray]:
        xv = jnp.asarray(self.x if x is None else x, dtype=self.dtype)
        p_np = np.asarray(p, dtype=np.float64).ravel().copy()
        p_np[self.frozen_mask] = 0.0
        v, g, hv = self._jit_val_grad_hessp(xv, jnp.asarray(p_np, dtype=self.dtype), *self._current_args())
        g_np = np.asarray(g, dtype=np.float64).copy()
        hv_np = np.asarray(hv, dtype=np.float64).copy()
        g_np[self.frozen_mask] = 0.0
        hv_np[self.frozen_mask] = 0.0
        return float(v), g_np, hv_np

    # --- Post-fit / Seeded Hessian Cache & Fail-Closed Tag Validation ------

    def _blinding_state_snapshot(
        self,
    ) -> tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
        return _fh.blinding_state_snapshot(self)

    @staticmethod
    def _opt_array_equal(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> bool:
        return _fh.opt_array_equal(a, b)

    def _make_hess_cache_tag(self, x_np: np.ndarray) -> dict[str, Any]:
        return _fh.make_hess_cache_tag(self, x_np)

    def _cache_tag_matches(
        self, cache: Optional[dict[str, Any]], x_np: np.ndarray
    ) -> bool:
        return _fh.cache_tag_matches(self, cache, x_np)

    def _store_fit_hess_cache(
        self, x_np: np.ndarray, val: float, grad: np.ndarray, hess: np.ndarray
    ) -> None:
        _fh.store_fit_hess_cache(self, x_np, val, grad, hess)

    def invalidate_hess_cache(self) -> None:
        self._cached_fit_hess = None

    def _loss_val_grad_hess_autodiff(
        self, xv: jax.Array, args: tuple[Any, ...]
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Exact JAX autodiff / chunked forward-over-reverse HVP fallback path."""
        if self.npar <= 32:
            v, g, h = self._jit_val_grad_hess(xv, *args)
            g_np = np.asarray(g, dtype=np.float64).copy()
            h_np = np.asarray(h, dtype=np.float64).copy()
        else:
            # Chunked exact forward-over-reverse HVP avoids multi-GB XLA unrolling on 300-2000+ systs
            v, g = self._jit_val_grad(xv, *args)
            g_np = np.asarray(g, dtype=np.float64).copy()
            active = np.where(~self.frozen_mask)[0]
            h_np = np.zeros((self.npar, self.npar), dtype=np.float64)
            chunk = 16
            eye_buf = np.zeros((chunk, self.npar), dtype=np.float64)
            for start in range(0, active.size, chunk):
                sl = active[start : start + chunk]
                eye_buf.fill(0.0)
                for row_i, col_i in enumerate(sl):
                    eye_buf[row_i, col_i] = 1.0
                hv_block = np.asarray(
                    self._jit_hessp_chunk(xv, jnp.asarray(eye_buf, dtype=self.dtype), *args),
                    dtype=np.float64,
                )
                h_np[sl, :] = hv_block[: sl.size, :]
            h_np = 0.5 * (h_np + h_np.T)
        g_np[self.frozen_mask] = 0.0
        h_np[self.frozen_mask, :] = 0.0
        h_np[:, self.frozen_mask] = 0.0
        return float(v), g_np, h_np

    def loss_val_grad_hess_hvp(
        self, x: Optional[Any] = None
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Force exact JAX autodiff / chunked-HVP Hessian (bypasses direct Hessian & cache)."""
        xv = jnp.asarray(self.x if x is None else x, dtype=self.dtype)
        return self._loss_val_grad_hess_autodiff(xv, self._current_args())

    def loss_val_grad_hess(self, x: Optional[Any] = None) -> tuple[float, np.ndarray, np.ndarray]:
        x_np = np.asarray(self.x if x is None else x, dtype=np.float64).ravel()
        if self._cache_tag_matches(self._cached_fit_hess, x_np):
            assert self._cached_fit_hess is not None
            return (
                float(self._cached_fit_hess["val"]),
                self._cached_fit_hess["grad"].copy(),
                self._cached_fit_hess["hess"].copy(),
            )

        xv = jnp.asarray(x_np, dtype=self.dtype)
        args = self._current_args()
        use_dh = bool(getattr(self.options, "use_direct_hessian", True))
        if use_dh and can_use_direct_hessian(self):
            if self._jit_direct_val_grad_hess is None:
                self._jit_direct_val_grad_hess, self._jit_direct_fisher = (
                    build_direct_hessian_kernels(self)
                )
            b_poi, b_th = _direct_blinding_args(self)
            v, g, h = self._jit_direct_val_grad_hess(xv, *args, b_poi, b_th)
            g_np = np.asarray(g, dtype=np.float64).copy()
            h_np = np.asarray(h, dtype=np.float64).copy()
            g_np[self.frozen_mask] = 0.0
            h_np[self.frozen_mask, :] = 0.0
            h_np[:, self.frozen_mask] = 0.0
            return float(v), g_np, h_np

        return self._loss_val_grad_hess_autodiff(xv, args)

    def direct_fisher(
        self, x: Optional[Any] = None, *, include_prior: bool = True
    ) -> np.ndarray:
        """Exact analytical Gauss-Newton Fisher matrix ``J^T W_F J (+ H_prior)``."""
        reason = direct_hessian_ineligibility_reason(self)
        if reason is not None:
            raise ValueError(f"direct_fisher is not available for this fitter: {reason}")
        if self._jit_direct_fisher is None:
            self._jit_direct_val_grad_hess, self._jit_direct_fisher = (
                build_direct_hessian_kernels(self)
            )
        xv = jnp.asarray(self.x if x is None else x, dtype=self.dtype)
        b_poi, b_th = _direct_blinding_args(self)
        F = self._jit_direct_fisher(
            xv, *self._current_args(), b_poi, b_th, include_prior=bool(include_prior)
        )
        F_np = np.asarray(F, dtype=np.float64).copy()
        F_np[self.frozen_mask, :] = 0.0
        F_np[:, self.frozen_mask] = 0.0
        return F_np

    def seed_fit_hess_from(
        self, main_fitter: "JaxFitter", *, tol: float = 1e-9
    ) -> bool:
        """Seed this fitter's initial Hessian from ``main_fitter`` (PR #251)."""
        return _fh.seed_fit_hess_from(self, main_fitter, tol=tol)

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

    # --- Minimization (Unconstrained & Hard-Constrained) -------------------

    def _compute_cov_and_edm(self) -> tuple[float, np.ndarray]:
        val, g, h = self.loss_val_grad_hess()
        self._store_fit_hess_cache(self.x, val, g, h)
        active = np.where(~self.frozen_mask)[0]
        cov = np.zeros((self.npar, self.npar), dtype=np.float64)
        edm = 0.0
        if active.size > 0:
            h_act = np.asarray(
                _vk.direct_hessian_symmetrize(
                    jnp.asarray(h[np.ix_(active, active)], dtype=self.dtype)
                ),
                dtype=np.float64,
            )
            try:
                cov_act = np.linalg.inv(h_act)
            except np.linalg.LinAlgError:
                cov_act = np.linalg.pinv(h_act)
            cov[np.ix_(active, active)] = cov_act
            g_act = g[active]
            edm = float(_vk.constraint_edm_quad(jnp.asarray(g_act, dtype=self.dtype), jnp.asarray(cov_act, dtype=self.dtype)))
        self.cov = cov
        self.edmval = edm
        return edm, cov

    def minimize(self, method: Optional[str] = None, maxiter: int = 500) -> Any:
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
                maxiter=int(getattr(self.options, "minimizerMaxiter", maxiter) or maxiter),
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
            self.edmval = 0.0
            self.status = 0
            return SimpleNamespace(x=self.x.copy(), success=True, fun=self.reduced_nll())

        x_base = self.x.copy()

        def _expand(z: np.ndarray) -> np.ndarray:
            full = x_base.copy()
            full[active] = z
            return full

        def _fun_and_grad(z: np.ndarray) -> tuple[float, np.ndarray]:
            val, g = self.loss_val_grad(_expand(z))
            return val, g[active]

        def _hess(z: np.ndarray) -> np.ndarray:
            _, _, h = self.loss_val_grad_hess(_expand(z))
            ha = h[np.ix_(active, active)]
            return 0.5 * (ha + ha.T)

        def _hessp(z: np.ndarray, p: np.ndarray) -> np.ndarray:
            p_full = np.zeros(self.npar, dtype=np.float64)
            p_full[active] = p
            _, _, hv = self.loss_val_grad_hessp(p_full, _expand(z))
            return hv[active]

        scipy_method = "trust-exact" if m in ("trust-exact", "tf-trust-exact") else m
        z0 = x_base[active].copy()
        if scipy_method in ("trust-exact", "dogleg", "trust-ncg"):
            res = scipy.optimize.minimize(
                _fun_and_grad,
                z0,
                method=scipy_method,
                jac=True,
                hess=_hess,
                options={"gtol": 1e-10, "maxiter": maxiter},
            )
        elif scipy_method == "trust-krylov":
            res = scipy.optimize.minimize(
                _fun_and_grad,
                z0,
                method="trust-krylov",
                jac=True,
                hessp=_hessp,
                options={"gtol": 1e-10, "maxiter": maxiter},
            )
        else:
            res = scipy.optimize.minimize(
                _fun_and_grad,
                z0,
                method="BFGS",
                jac=True,
                options={"gtol": 1e-10, "maxiter": maxiter},
            )

        self.x = _expand(np.asarray(res.x, dtype=np.float64))
        self.minimizer_result = res
        edm, _ = self._compute_cov_and_edm()
        grad_norm = float(np.linalg.norm(res.jac))
        self.status = 0 if (res.success or (np.isfinite(edm) and abs(edm) < 1e-5) or grad_norm < 1e-6) else 1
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
            self.minimize()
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
        q0 = float(_vk.profile_q_stat(nll_0, nll_min, 1.0))
        z0 = float(_vk.positivity_sqrt_init(jnp.asarray(q0, dtype=self.dtype)))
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
                self.minimize()
                nlls[k] = self.reduced_nll()
                edms[k] = self.edmval
        finally:
            self.x = saved_x
            self.frozen_mask = saved_frozen
            self.frozen_params = saved_fnames
            self.cov = saved_cov
        d2nll = np.asarray(
            _vk.profile_q_stat(
                jnp.asarray(nlls, dtype=self.dtype),
                jnp.asarray(float(np.min(nlls)), dtype=self.dtype),
                1.0,
            ),
            dtype=np.float64,
        )
        return grid, d2nll, edms

    def global_impacts_parms(self) -> tuple[np.ndarray, np.ndarray]:
        """Exact likelihood-based global impacts (JVP/AD wrt x0 and beta0 + data-stat remainder clamping)."""
        return _fh.global_impacts_parms(self)

    def chi2_mapping_response(
        self,
        mapping_fn: Optional[Callable[[jax.Array], jax.Array]] = None,
        *,
        ndf_reduction: int = 0,
        rtol: float = 1e-10,
    ) -> dict[str, Any]:
        """Compute postfit mapping chi2 via exact JAX fit-response scores & rank-reduced pseudo-inverse."""
        return _fh.chi2_mapping_response(
            self, mapping_fn, ndf_reduction=ndf_reduction, rtol=rtol
        )

    def run_projected_saturated_fit(
        self,
        output_indices: Sequence[int] | dict[str, Sequence[int]],
        n_groups: int,
        *,
        mapping_tag: str = "projected",
        parent_snapshot_path: Optional[str] = None,
        reuse_hessian: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Run blinded projected saturated composite fit warm-started at the main fit's physical minimum."""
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
        if self.bbstat.enabled:
            sat_fitter.bbstat.set_beta0(self.bbstat.beta0)
            sat_fitter.bbstat.ubeta = self.bbstat.ubeta
        if self.frozen_params:
            sat_fitter.freeze_params(self.frozen_params)
        if self.blinding.enabled:
            sat_fitter.blinding.offsets_poi_add = self.blinding.offsets_poi_add
            sat_fitter.blinding.offsets_theta = self.blinding.offsets_theta
            sat_fitter._build_jit_kernels()

        # Warm-start at main fit's stored coordinates (preserving blinding!) + sat scales = 1.0
        n_orig = self.nparams
        n_sat = sat_model.nparams
        sat_fitter.x[:n_orig] = self.x[:n_orig]
        sat_fitter.x[n_orig : n_orig + n_sat] = 1.0  # sqrt(1.0) = 1.0 identity!
        sat_fitter.x[n_orig + n_sat :] = self.x[n_orig:]
        sat_fitter.x0[:n_orig] = self.x0[:n_orig]
        sat_fitter.x0[n_orig + n_sat :] = self.x0[n_orig:]

        do_reuse = (
            bool(getattr(self.options, "reuse_saturated_hessian", True))
            if reuse_hessian is None
            else bool(reuse_hessian)
        )
        reused_hessian = bool(sat_fitter.seed_fit_hess_from(self)) if do_reuse else False

        nll_main = self.reduced_nll()
        nll_warm = sat_fitter.reduced_nll()
        sat_fitter.minimize()
        nll_sat = sat_fitter.reduced_nll()
        deviance = float(_vk.profile_q_stat(nll_main, nll_sat, 1.0))
        return {
            "fitter": sat_fitter,
            "nll_main": nll_main,
            "nll_warm": nll_warm,
            "nll_sat": nll_sat,
            "deviance": deviance,
            "snapshot_path": saturated_snapshot_path(parent_snapshot_path, mapping_tag),
            "ran_blinded": bool(sat_fitter.blinding.enabled),
            "reused_hessian": reused_hessian,
        }

    def toyassign(
        self,
        rng: Optional[np.random.Generator] = None,
        *,
        randomize_parameters: bool = False,
        bayesian: bool = False,
    ) -> None:
        """Draw independent pseudodata + constraint centres (matching `test_toy_randomization.py`)."""
        _fh.toyassign(
            self,
            rng,
            randomize_parameters=randomize_parameters,
            bayesian=bayesian,
        )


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
    minimizer: str = "trust-exact",
) -> dict[str, Any]:
    """High-level single-call entry point for `wremnants_rabbit_bridge.py --engine jax`."""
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
        binByBinStatMode="lite" if str(bbstat).lower() == "none" else str(bbstat).lower(),
        binByBinStatType=str(bbstat_type),
        binByBinStatDynamic=bool(bbstat_dynamic),
        chisqFit=(like_l == "chi2"),
        covarianceFit=(like_l == "covariance"),
        chisqVariance=chisq_variance if like_l == "chi2" else None,
        mcStatDebias=str(mcstat_debias),
        minimizerMethod=str(minimizer),
    )
    f = JaxFitter(indata, pm, opts, do_blinding=bool(blind))
    f.defaultassign()
    if asimov:
        obs_a = np.sum(f._norm_dense_np[: f.nbins], axis=-1)
        if opts.chisqFit and opts.chisqVariance == "mc":
            f.set_nobs(obs_a, f.mc_variance_np)
        else:
            f.set_nobs(obs_a)
    f.minimize()
    nll = f.reduced_nll()
    _, grad = f.loss_val_grad()
    errs = np.asarray(
        _vk.positivity_sqrt_init(jnp.asarray(np.diag(f.cov), dtype=f.dtype)),
        dtype=np.float64,
    )
    return {
        "fitter": f,
        "param_names": [str(p) for p in f.parms],
        "params": f.x.tolist(),
        "errors": errs.tolist(),
        "covariance": f.cov.tolist(),
        "nll": float(nll),
        "data_nll": float(nll),
        "grad_norm": float(np.linalg.norm(grad)),
        "edmval": float(f.edmval),
        "converged": bool(f.status == 0),
        "ndfsat": int(f.ndfsat),
    }
