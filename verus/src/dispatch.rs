//! Verus-verified Typed CLI / Fit-Plan Dispatch State Machine (Zero Silent Fallbacks).
//!
//! Formally verifies all fit execution & postfit dispatch invariants:
//!   - `--covMode` (`observed` / `fisher` / `sandwich`), including Asimov Fisher override on debiased fits
//!   - `--mcStatDebias` (`none` / `continuousM` / `kfold`) & `--mcStatDebiasCov` (`curvature` / `sandwich`)
//!   - `--globalImpacts` zero-silent-fallback invariant (hard error if computation fails)
//!   - `--externalPostfit` snapshot restore & `--noFit` covariance recompute vs reuse invariants
//!
//! 0 `admit`, 0 `assume`, 0 `external_body`.

use vstd::prelude::*;

verus! {

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum CovMode {
    Observed,
    Fisher,
    Sandwich,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum DebiasMode {
    None,
    ContinuousM,
    KFold,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum DebiasCovMode {
    Curvature,
    Sandwich,
    DataPropagated,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum GlobalImpactsOutcome {
    Disabled,
    Computed,
    HardError,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum SnapshotRestoreMode {
    None,
    ParamsOnlyRecomputeCov,
    ParamsAndCovReuse,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct FitDispatchRequest {
    pub cov_mode: CovMode,
    pub debias_mode: DebiasMode,
    pub debias_cov_mode: DebiasCovMode,
    pub has_folds: bool,
    pub has_mcstat_m: bool,
    pub want_global_impacts: bool,
    pub global_impacts_ok: bool,
    pub has_external_postfit: bool,
    pub external_has_cov: bool,
    pub no_fit: bool,
    pub prefit_only: bool,
    pub no_hessian: bool,
    pub no_edm: bool,
    pub is_asimov: bool,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct FitDispatchPlan {
    pub effective_cov_mode: CovMode,
    pub use_kfold_objective: bool,
    pub debias_active: bool,
    pub use_sandwich_cov: bool,
    pub run_minimize: bool,
    pub restore_snapshot: SnapshotRestoreMode,
    pub recompute_cov: bool,
    pub global_impacts_outcome: GlobalImpactsOutcome,
    pub abort_on_global_impacts_failure: bool,
}

pub open spec fn spec_kfold_active(req: FitDispatchRequest) -> bool {
    req.debias_mode == DebiasMode::KFold && req.has_folds
}

pub open spec fn spec_debias_active(req: FitDispatchRequest) -> bool {
    spec_kfold_active(req)
        || (req.debias_mode == DebiasMode::ContinuousM && req.has_mcstat_m)
}

pub open spec fn spec_effective_cov_mode(req: FitDispatchRequest) -> CovMode {
    if req.cov_mode == CovMode::Sandwich {
        CovMode::Sandwich
    } else if req.is_asimov && spec_debias_active(req) {
        CovMode::Fisher
    } else {
        req.cov_mode
    }
}

pub open spec fn spec_use_sandwich_cov(req: FitDispatchRequest) -> bool {
    req.cov_mode == CovMode::Sandwich
        || (spec_debias_active(req) && req.debias_cov_mode == DebiasCovMode::Sandwich)
}

pub open spec fn spec_restore_mode(req: FitDispatchRequest) -> SnapshotRestoreMode {
    if !req.has_external_postfit {
        SnapshotRestoreMode::None
    } else if req.external_has_cov {
        SnapshotRestoreMode::ParamsAndCovReuse
    } else {
        SnapshotRestoreMode::ParamsOnlyRecomputeCov
    }
}

pub open spec fn spec_recompute_cov(req: FitDispatchRequest) -> bool {
    if req.prefit_only || req.no_hessian || req.no_edm {
        false
    } else if !req.no_fit {
        true
    } else {
        !req.has_external_postfit || !req.external_has_cov
    }
}

pub open spec fn spec_global_impacts_outcome(req: FitDispatchRequest) -> GlobalImpactsOutcome {
    if !req.want_global_impacts {
        GlobalImpactsOutcome::Disabled
    } else if req.global_impacts_ok {
        GlobalImpactsOutcome::Computed
    } else {
        GlobalImpactsOutcome::HardError
    }
}

/// Verified fit dispatch planner enforcing zero silent fallbacks across all CLI combinations.
pub fn build_fit_dispatch_plan(req: FitDispatchRequest) -> (plan: FitDispatchPlan)
    ensures
        plan.use_kfold_objective == spec_kfold_active(req),
        plan.debias_active == spec_debias_active(req),
        plan.effective_cov_mode == spec_effective_cov_mode(req),
        plan.use_sandwich_cov == spec_use_sandwich_cov(req),
        plan.run_minimize == (!req.prefit_only && !req.no_fit),
        plan.restore_snapshot == spec_restore_mode(req),
        plan.recompute_cov == spec_recompute_cov(req),
        plan.global_impacts_outcome == spec_global_impacts_outcome(req),
        // Zero-silent-fallback guarantee: failed global impacts ALWAYS hard-error.
        (req.want_global_impacts && !req.global_impacts_ok)
            ==> (plan.global_impacts_outcome == GlobalImpactsOutcome::HardError
                 && plan.abort_on_global_impacts_failure),
        (req.want_global_impacts && req.global_impacts_ok)
            ==> (plan.global_impacts_outcome == GlobalImpactsOutcome::Computed
                 && !plan.abort_on_global_impacts_failure),
        (!req.want_global_impacts)
            ==> (plan.global_impacts_outcome == GlobalImpactsOutcome::Disabled
                 && !plan.abort_on_global_impacts_failure),
        // Snapshot + --noFit invariants:
        req.no_fit ==> !plan.run_minimize,
        req.has_external_postfit ==> plan.restore_snapshot != SnapshotRestoreMode::None,
        (req.no_fit && !req.prefit_only && !req.no_hessian && !req.no_edm
            && req.has_external_postfit && !req.external_has_cov)
            ==> plan.recompute_cov,
        (req.no_fit && req.has_external_postfit && req.external_has_cov)
            ==> (!plan.recompute_cov
                 && plan.restore_snapshot == SnapshotRestoreMode::ParamsAndCovReuse),
{
    let use_kfold_objective = match req.debias_mode {
        DebiasMode::KFold => req.has_folds,
        _ => false,
    };
    let use_cont_m = match req.debias_mode {
        DebiasMode::ContinuousM => req.has_mcstat_m,
        _ => false,
    };
    let debias_active = use_kfold_objective || use_cont_m;

    let is_sandwich_cov_mode = match req.cov_mode {
        CovMode::Sandwich => true,
        _ => false,
    };

    let effective_cov_mode = if is_sandwich_cov_mode {
        CovMode::Sandwich
    } else if req.is_asimov && debias_active {
        CovMode::Fisher
    } else {
        req.cov_mode
    };

    let use_sandwich_cov = is_sandwich_cov_mode || (debias_active && match req.debias_cov_mode {
        DebiasCovMode::Sandwich => true,
        _ => false,
    });

    let run_minimize = !req.prefit_only && !req.no_fit;

    let restore_snapshot = if !req.has_external_postfit {
        SnapshotRestoreMode::None
    } else if req.external_has_cov {
        SnapshotRestoreMode::ParamsAndCovReuse
    } else {
        SnapshotRestoreMode::ParamsOnlyRecomputeCov
    };

    let recompute_cov = if req.prefit_only || req.no_hessian || req.no_edm {
        false
    } else if !req.no_fit {
        true
    } else {
        !req.has_external_postfit || !req.external_has_cov
    };

    let (global_impacts_outcome, abort_on_global_impacts_failure) = if !req.want_global_impacts {
        (GlobalImpactsOutcome::Disabled, false)
    } else if req.global_impacts_ok {
        (GlobalImpactsOutcome::Computed, false)
    } else {
        (GlobalImpactsOutcome::HardError, true)
    };

    FitDispatchPlan {
        effective_cov_mode,
        use_kfold_objective,
        debias_active,
        use_sandwich_cov,
        run_minimize,
        restore_snapshot,
        recompute_cov,
        global_impacts_outcome,
        abort_on_global_impacts_failure,
    }
}

/// Proof: `--covMode fisher` is never downgraded to `Observed`.
pub proof fn lemma_fisher_never_downgraded(req: FitDispatchRequest)
    requires
        req.cov_mode == CovMode::Fisher,
    ensures
        spec_effective_cov_mode(req) == CovMode::Fisher,
{
}

/// Proof: A snapshot (`external_has_cov == false`) passed with `--noFit` ALWAYS
/// triggers covariance recomputation unless `--prefitOnly`, `--noHessian`, or `--noEDM`.
pub proof fn lemma_snapshot_nofit_recomputes_cov(req: FitDispatchRequest)
    requires
        req.has_external_postfit,
        !req.external_has_cov,
        req.no_fit,
        !req.prefit_only,
        !req.no_hessian,
        !req.no_edm,
    ensures
        spec_restore_mode(req) == SnapshotRestoreMode::ParamsOnlyRecomputeCov,
        spec_recompute_cov(req),
{
}

/// Proof: `--covMode sandwich` ALWAYS activates sandwich covariance and never degrades.
pub proof fn lemma_sandwich_cov_mode_forces_sandwich(req: FitDispatchRequest)
    requires
        req.cov_mode == CovMode::Sandwich,
    ensures
        spec_effective_cov_mode(req) == CovMode::Sandwich,
        spec_use_sandwich_cov(req),
{
}

/// Proof: Global impacts failure NEVER silently succeeds or disables itself.
pub proof fn lemma_global_impacts_no_silent_fallback(req: FitDispatchRequest)
    requires
        req.want_global_impacts,
        !req.global_impacts_ok,
    ensures
        spec_global_impacts_outcome(req) == GlobalImpactsOutcome::HardError,
        spec_global_impacts_outcome(req) != GlobalImpactsOutcome::Computed,
        spec_global_impacts_outcome(req) != GlobalImpactsOutcome::Disabled,
{
}

/// Verified symmetric-PD covariance inversion dispatch (Cholesky first, safe LU/pinv fallback).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum CovInversionMethod {
    Cholesky,
    LuFallback,
    PinvFallback,
}

pub open spec fn spec_select_cov_inversion(
    is_symmetric_pd_candidate: bool,
    cholesky_ok: bool,
    lu_ok: bool,
) -> CovInversionMethod {
    if is_symmetric_pd_candidate && cholesky_ok {
        CovInversionMethod::Cholesky
    } else if lu_ok {
        CovInversionMethod::LuFallback
    } else {
        CovInversionMethod::PinvFallback
    }
}

pub fn select_cov_inversion(
    is_symmetric_pd_candidate: bool,
    cholesky_ok: bool,
    lu_ok: bool,
) -> (method: CovInversionMethod)
    ensures
        method == spec_select_cov_inversion(is_symmetric_pd_candidate, cholesky_ok, lu_ok),
        (is_symmetric_pd_candidate && cholesky_ok) ==> (method == CovInversionMethod::Cholesky),
        (!cholesky_ok && lu_ok) ==> (method == CovInversionMethod::LuFallback),
        (!cholesky_ok && !lu_ok) ==> (method == CovInversionMethod::PinvFallback),
{
    if is_symmetric_pd_candidate && cholesky_ok {
        CovInversionMethod::Cholesky
    } else if lu_ok {
        CovInversionMethod::LuFallback
    } else {
        CovInversionMethod::PinvFallback
    }
}

} // verus!
