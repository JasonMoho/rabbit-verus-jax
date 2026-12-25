"""Pure-JAX FP64 1:1 backend for `WMass/rabbit` (ZERO TensorFlow dependency).

Provides:
  - `JaxFitter` / `make_fitter` / `run_jax_fit`: `jax.jit` + `jax.vmap` + exact forward-over-reverse HVP fitter
  - `JaxFitInputData` + `AuxiliaryBundle` + Combine `DatacardConverter` (`io_and_aux`)
  - All built-in `ParamModel`s (`Mu`, `Ones`, `SharedMu`, `Mixture`, `Axis*`, `ABCD*`, `Smooth*`,
    `SaturatedProjectModel`, `CompositeParamModel`) (`param_models`)
  - Full Barlow-Beeston (`lite`/`full`, `gamma`/`normal-additive`/`normal-multiplicative`, `dynamic`,
    `beta_variations`, zero-centre threshold profiling, toy widths/masked) (`bbstat`)
  - Hard constraints (`trust-constr` + warm-start + `face_held_covariance` + `face_held_impacts`) (`constraints`)
  - Limited-MC-stat debiasing (`continuousM` + `kfold` + fold protections + sandwich scans/GoF/impacts) (`mcstat`)
  - Mapping postfit `chi2`, `JaxBlinding`, `check_limit_covariance`, asymptotic limits & auxiliaries (`diagnostics`)
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS", "1")
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
if "xla_gpu_autotune_level" not in os.environ.get("XLA_FLAGS", ""):
    _cur_xla = os.environ.get("XLA_FLAGS", "").strip()
    os.environ["XLA_FLAGS"] = (f"{_cur_xla} --xla_gpu_autotune_level=0").strip()

import jax

jax.config.update("jax_enable_x64", True)
# Disable implicit TF32 matmul downcasting on Hopper/Ada/Ampere GPUs (H100/H200/L40S).
jax.config.update("jax_default_matmul_precision", "highest")
if not os.environ.get("VERIFIED_HEP_DISABLE_XLA_CACHE"):
    _xla_cache = os.environ.get("JAX_COMPILATION_CACHE_DIR") or str(Path.home() / ".cache" / "verified_hep_xla")
    try:
        Path(_xla_cache).mkdir(parents=True, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", _xla_cache)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    except Exception:
        pass

from ._verified_dispatch import (
    CovMode,
    DebiasCovMode,
    DebiasMode,
    FitDispatchPlan,
    FitDispatchRequest,
    GlobalImpactsOutcome,
    SnapshotRestoreMode,
    build_fit_dispatch_plan,
    choose_fold_chunk_size,
    choose_fold_chunk_size_safe,
    choose_global_impacts_chunk_size,
    choose_global_impacts_chunk_size_safe,
    choose_hessian_batch_size,
    choose_hessian_batch_size_safe,
)
from .bbstat import (
    VALID_BIN_BY_BIN_STAT_TYPES,
    JaxBinByBinStat,
    gamma_full_beta,
    gamma_full_threshold_profile,
    solve_quad_eq,
)
from .constraints import (
    BoundsConstraint,
    CompositeConstraint,
    Constraint,
    LinearConstraint,
    NonlinearConstraint,
    centred_barrier,
    consistent_slacks,
    face_held_covariance,
    face_held_impacts,
    face_tangent_basis,
    release_direction,
    releasing_rows,
    scipy_supports_slack_override,
    solve_trust_constr,
    validate_minimizer_method,
)
from .diagnostics import (
    JaxBlinding,
    JaxBlindingView,
    center_asimov_external_terms,
    check_limit_covariance,
    check_profile_unblinded,
    chi2_fit_response,
    chi2_pseudo_inverse,
    compute_expected_likelihood_limit,
    compute_fit_response_terms_jax,
    compute_gaussian_limit,
    compute_likelihood_limit,
    condition_external_gaussian,
    external_gaussian_nll,
    saturated_snapshot_path,
)
from .direct_hessian import (
    build_direct_hessian_kernels,
    can_use_direct_hessian,
    direct_fisher,
    direct_hessian,
    direct_hessian_ineligibility_reason,
)
from .fitter import JaxFitter, make_fitter, run_jax_fit
from .io_and_aux import (
    AuxiliaryBundle,
    DatacardConverter,
    DatacardParser,
    JaxFitInputData,
    SimpleTensorWriter,
    SparseTensorData,
    build_jax_external_terms,
    compute_external_nll,
    convert_datacard_to_rabbit_hdf5,
    gaussian_scalars,
    parse_datacard,
    read_auxiliary_from_h5,
    write_auxiliary_to_h5,
)
from .mcstat import (
    _bound_fold_deviation,
    add_mc_stat_moment,
    adjusted_profile_scan,
    build_mcstat_M,
    check_pd_convergence,
    compute_mcstat_bb_compensator,
    continuous_m_penalty,
    kfold_jackknife_nll,
    kfold_u_statistic_fisher,
    mcstat_gof,
    mcstat_sandwich_impacts,
    mcstat_split_meat,
    minimize_with_mcstat_warmstart,
    opt_out_low_kstat_fold_templates,
    sandwich_covariance,
    sandwich_covariance_hessfree,
    share_noisy_fold_templates,
    weighted_chi2_sf,
)
from .param_models import (
    ABCD,
    ABCDIsoMT,
    AxisBernsteinModel,
    AxisExpModel,
    AxisExpPolyModel,
    AxisNormModel,
    CompositeParamModel,
    ExtendedABCD,
    ExtendedABCDIsoMT,
    JaxParamModel,
    Mixture,
    Mu,
    Ones,
    SaturatedProjectModel,
    SharedMu,
    SmoothABCD,
    SmoothABCDIsoMT,
    SmoothExtendedABCD,
    SmoothExtendedABCDIsoMT,
    load_model,
    load_models,
)

__all__ = [
    "JaxFitter",
    "make_fitter",
    "run_jax_fit",
    "can_use_direct_hessian",
    "direct_hessian_ineligibility_reason",
    "build_direct_hessian_kernels",
    "direct_hessian",
    "direct_fisher",
    "JaxFitInputData",
    "AuxiliaryBundle",
    "DatacardConverter",
    "DatacardParser",
    "SimpleTensorWriter",
    "SparseTensorData",
    "build_jax_external_terms",
    "compute_external_nll",
    "convert_datacard_to_rabbit_hdf5",
    "gaussian_scalars",
    "parse_datacard",
    "read_auxiliary_from_h5",
    "write_auxiliary_to_h5",
    "JaxParamModel",
    "Ones",
    "Mu",
    "SharedMu",
    "Mixture",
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
    "SaturatedProjectModel",
    "CompositeParamModel",
    "load_model",
    "load_models",
    "CovMode",
    "DebiasMode",
    "DebiasCovMode",
    "GlobalImpactsOutcome",
    "SnapshotRestoreMode",
    "FitDispatchRequest",
    "FitDispatchPlan",
    "build_fit_dispatch_plan",
    "choose_fold_chunk_size",
    "choose_fold_chunk_size_safe",
    "choose_hessian_batch_size",
    "choose_hessian_batch_size_safe",
    "choose_global_impacts_chunk_size",
    "choose_global_impacts_chunk_size_safe",
    "JaxBinByBinStat",
    "VALID_BIN_BY_BIN_STAT_TYPES",
    "solve_quad_eq",
    "gamma_full_beta",
    "gamma_full_threshold_profile",
    "Constraint",
    "BoundsConstraint",
    "LinearConstraint",
    "NonlinearConstraint",
    "CompositeConstraint",
    "solve_trust_constr",
    "validate_minimizer_method",
    "face_tangent_basis",
    "face_held_covariance",
    "face_held_impacts",
    "consistent_slacks",
    "centred_barrier",
    "release_direction",
    "releasing_rows",
    "scipy_supports_slack_override",
    "add_mc_stat_moment",
    "build_mcstat_M",
    "continuous_m_penalty",
    "compute_mcstat_bb_compensator",
    "check_pd_convergence",
    "kfold_jackknife_nll",
    "kfold_u_statistic_fisher",
    "mcstat_split_meat",
    "minimize_with_mcstat_warmstart",
    "opt_out_low_kstat_fold_templates",
    "share_noisy_fold_templates",
    "sandwich_covariance",
    "sandwich_covariance_hessfree",
    "adjusted_profile_scan",
    "mcstat_gof",
    "mcstat_sandwich_impacts",
    "weighted_chi2_sf",
    "JaxBlinding",
    "JaxBlindingView",
    "chi2_pseudo_inverse",
    "chi2_fit_response",
    "compute_fit_response_terms_jax",
    "check_limit_covariance",
    "compute_gaussian_limit",
    "compute_likelihood_limit",
    "compute_expected_likelihood_limit",
    "condition_external_gaussian",
    "external_gaussian_nll",
    "center_asimov_external_terms",
    "check_profile_unblinded",
    "saturated_snapshot_path",
]