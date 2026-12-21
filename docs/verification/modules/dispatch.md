[← Back to Verification Summary](../README.md) · [Maintainer Internals](../internals.md)

# Dispatch

*Source:* `verus/src/dispatch.rs`

> Verus-verified Typed CLI / Fit-Plan Dispatch State Machine (Zero Silent Fallbacks).

**Status:** `270 / 271` Rust lines verified (99.6%) · `2` public function(s) · `0` skipped proofs.

| Function | What It Does | Guarantee |
| :--- | :--- | :--- |
| [`build_fit_dispatch_plan`](#build_fit_dispatch_plan) | Fit dispatch planner enforcing zero silent fallbacks across all CLI combinations. | Proved spec |
| [`select_cov_inversion`](#select_cov_inversion) | *(no summary comment yet)* | Proved spec |

### `build_fit_dispatch_plan`
Verified fit dispatch planner enforcing zero silent fallbacks across all CLI combinations.

- **Guarantee:** Proved spec · **Source:** `verus/src/dispatch.rs:L136` · **Called from:** `bin/rabbit_fit.py`, `rabbit_jax/__init__.py`, `rabbit_jax/_verified_dispatch.py`
- **Tested by:** `tests/fuzz_rabbit_adversarial.py::test_exhaustive_verus_dispatch_state_machine`, tests/test_gpu_sparse_opt.py::test_verus_sparse_partition_and_cholesky_dispatch *(via `should_use_hybrid_logk`)*

<details><summary>View Rust/Verus specification</summary>

```rust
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
```
**Helper specifications used above:**
```rust
// verus/src/dispatch.rs:L85
pub open spec fn spec_debias_active(req: FitDispatchRequest) -> bool
{
    spec_kfold_active(req)
    || (req.debias_mode == DebiasMode::ContinuousM && req.has_mcstat_m)
}
// verus/src/dispatch.rs:L90
pub open spec fn spec_effective_cov_mode(req: FitDispatchRequest) -> CovMode
{
    if req.cov_mode == CovMode::Sandwich {
        CovMode::Sandwich
    } else if req.is_asimov && spec_debias_active(req) {
        CovMode::Fisher
    } else {
        req.cov_mode
    }
}
// verus/src/dispatch.rs:L125
pub open spec fn spec_global_impacts_outcome(req: FitDispatchRequest) -> GlobalImpactsOutcome
{
    if !req.want_global_impacts {
        GlobalImpactsOutcome::Disabled
    } else if req.global_impacts_ok {
        GlobalImpactsOutcome::Computed
    } else {
        GlobalImpactsOutcome::HardError
    }
}
// verus/src/dispatch.rs:L81
pub open spec fn spec_kfold_active(req: FitDispatchRequest) -> bool
{
    req.debias_mode == DebiasMode::KFold && req.has_folds
}
// verus/src/dispatch.rs:L115
pub open spec fn spec_recompute_cov(req: FitDispatchRequest) -> bool
{
    if req.prefit_only || req.no_hessian || req.no_edm {
        false
    } else if !req.no_fit {
        true
    } else {
        !req.has_external_postfit || !req.external_has_cov
    }
}
// verus/src/dispatch.rs:L105
pub open spec fn spec_restore_mode(req: FitDispatchRequest) -> SnapshotRestoreMode
{
    if !req.has_external_postfit {
        SnapshotRestoreMode::None
    } else if req.external_has_cov {
        SnapshotRestoreMode::ParamsAndCovReuse
    } else {
        SnapshotRestoreMode::ParamsOnlyRecomputeCov
    }
}
// ... +1 more helper specs
```
</details>

### `select_cov_inversion`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/dispatch.rs:L302` · **Called from:** `rabbit_jax/_verified_dispatch.py`, `rabbit_jax/fitter.py`
- **Tested by:** `tests/test_gpu_sparse_opt.py::test_verus_sparse_partition_and_cholesky_dispatch`, tests/test_gpu_sparse_opt.py::test_verus_sparse_partition_and_cholesky_dispatch *(via `should_use_hybrid_logk`)*

<details><summary>View Rust/Verus specification</summary>

```rust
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
```
**Helper specifications used above:**
```rust
// verus/src/dispatch.rs:L288
pub open spec fn spec_select_cov_inversion(
    is_symmetric_pd_candidate: bool,
    cholesky_ok: bool,
    lu_ok: bool,
) -> CovInversionMethod
{
    if is_symmetric_pd_candidate && cholesky_ok {
        CovInversionMethod::Cholesky
    } else if lu_ok {
        CovInversionMethod::LuFallback
    } else {
        CovInversionMethod::PinvFallback
    }
}
```
</details>
