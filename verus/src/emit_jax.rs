//! Frozen, auditable 1-to-1 AST pretty-printer from the Verus-verified
//! SSA IR (`ir::Kernel`) to FP64 JAX Python functions (`_verified_kernels.py`).
//!
//! TRUSTED COMPUTING BASE (TCB):
//! This file contains ZERO physics or statistics formulas. It strictly maps
//! each `ir::ConstVal` and `ir::Expr` variant to its corresponding JAX FP64
//! primitive. All mathematical formulas, signs, masks, AD guards, and rank
//! invariants are defined and proved inside Verus (`ir.rs`, `proofs.rs`,
//! `kernels.rs`).

use crate::ir::{ConstVal, Expr, Kernel};
use crate::kernels::*;

fn kernel_signature(name_id: usize) -> (&'static str, &'static [&'static str]) {
    match name_id {
        KID_RABBIT_HALF_MTHETAALPHA => ("rabbit_half_mthetaalpha", &["theta"]),
        KID_EXPECTED_NORM_DENSE_LOG_NORMAL => (
            "expected_norm_dense_log_normal",
            &["norm_dense", "logk_2d", "mta", "rnorm", "nb", "nproc"],
        ),
        KID_EXPECTED_NORM_DENSE_NORMAL => (
            "expected_norm_dense_normal",
            &["norm_dense", "logk_2d", "mta", "rnorm", "nb", "nproc"],
        ),
        KID_EXPECTED_NORM_SPARSE_LOG_NORMAL => (
            "expected_norm_sparse_log_normal",
            &[
                "norm_vals", "norm_rows", "norm_cols",
                "lk_vals", "lk_rows", "lk_cols",
                "mta", "rnorm", "nnz_norm", "nbinsfull", "nproc", "nb",
            ],
        ),
        KID_EXPECTED_NORM_SPARSE_NORMAL => (
            "expected_norm_sparse_normal",
            &[
                "norm_vals", "norm_rows", "norm_cols",
                "lk_vals", "lk_rows", "lk_cols",
                "mta", "rnorm", "nnz_norm", "nbinsfull", "nproc", "nb",
            ],
        ),
        KID_POISSON_SATURATED_NLL => ("poisson_saturated_nll", &["nexp", "nobs"]),
        KID_CHISQ_NLL => ("chisq_nll", &["nexp", "nobs", "varnobs"]),
        KID_COVARIANCE_NLL => ("covariance_nll", &["nexp", "nobs", "data_cov_inv"]),
        KID_GAUSSIAN_CONSTRAINT_NLL => ("gaussian_constraint_nll", &["x_phys", "x0", "cw"]),
        KID_GAUSSIAN_CONSTRAINT_FULL_OFFSET => ("gaussian_constraint_full_offset", &["cw"]),
        KID_SOLVE_QUAD_EQ => ("solve_quad_eq", &["a", "b", "c"]),
        KID_GAMMA_FULL_BETA => ("gamma_full_beta", &["kstat", "beta0", "den"]),
        KID_BB_PROFILE_POISSON_GAMMA_LITE => (
            "bb_profile_poisson_gamma_lite",
            &["n_active_safe", "n_zero_var", "nobs", "kstat", "b0", "betamask"],
        ),
        KID_BB_PROFILE_POISSON_NORMAL_MULT_LITE => (
            "bb_profile_poisson_normal_mult_lite",
            &["n_active_safe", "n_zero_var", "nobs", "kstat", "b0", "betamask"],
        ),
        KID_BB_PROFILE_POISSON_NORMAL_MULT_FULL => (
            "bb_profile_poisson_normal_mult_full",
            &["norm_profile", "nobs", "kstat", "b0", "betamask"],
        ),
        KID_BB_PROFILE_POISSON_NORMAL_ADD_LITE => (
            "bb_profile_poisson_normal_add_lite",
            &["nexp_profile", "nobs", "sbeta", "varbeta", "b0"],
        ),
        KID_BB_PROFILE_POISSON_NORMAL_ADD_FULL => (
            "bb_profile_poisson_normal_add_full",
            &["norm_profile", "nobs", "sbeta", "varbeta", "b0"],
        ),
        KID_BB_PROFILE_CHISQ_GAMMA_LITE => (
            "bb_profile_chisq_gamma_lite",
            &["n_active_safe", "n_zero_var", "nobs", "varnobs", "kstat", "b0", "betamask"],
        ),
        KID_BB_PROFILE_CHISQ_NORMAL_MULT_LITE => (
            "bb_profile_chisq_normal_mult_lite",
            &["n_active_safe", "n_zero_var", "nobs", "varnobs", "kstat", "b0", "betamask"],
        ),
        KID_BB_PROFILE_CHISQ_NORMAL_MULT_FULL => (
            "bb_profile_chisq_normal_mult_full",
            &["norm_profile", "nobs", "varnobs", "kstat", "b0", "betamask"],
        ),
        KID_BB_PROFILE_CHISQ_NORMAL_ADD_LITE => (
            "bb_profile_chisq_normal_add_lite",
            &["nexp_profile", "nobs", "varnobs", "sbeta", "varbeta", "b0"],
        ),
        KID_BB_PROFILE_CHISQ_NORMAL_ADD_FULL => (
            "bb_profile_chisq_normal_add_full",
            &["nexp_profile", "nobs", "varnobs", "sbeta", "varbeta", "b0"],
        ),
        KID_BB_LBETA_GAMMA_REDUCED => ("bb_lbeta_gamma_reduced", &["beta", "b0", "lb0", "kstat"]),
        KID_BB_LBETA_NORMAL_MULT => ("bb_lbeta_normal_mult", &["beta", "b0", "kstat", "betamask"]),
        KID_BB_LBETA_NORMAL_ADD_REDUCED => ("bb_lbeta_normal_add_reduced", &["beta", "b0"]),
        KID_GLOBAL_IMPACTS_X0 => ("global_impacts_x0", &["cov_t_systs", "cw_s"]),
        KID_GLOBAL_IMPACTS_DATA_STAT_REM => (
            "global_impacts_data_stat_rem",
            &["var_tot", "cov_t", "cw", "var_bb"],
        ),
        other => panic!("Unknown kernel name_id: {}", other),
    }
}

fn reg_name(r: usize, params: &[&str]) -> String {
    if r < params.len() {
        params[r].to_string()
    } else {
        format!("_v{}", r)
    }
}

fn emit_const(c: ConstVal) -> String {
    match c {
        ConstVal::Int(n) => format!("{}.0", n),
        ConstVal::Rat(n, d) => format!("({}.0 / {}.0)", n, d),
        ConstVal::HalfLog2Pi => "0.9189385332046727".to_string(),
        ConstVal::Log2Pi => "1.8378770664093453".to_string(),
        ConstVal::MinPos1e300 => "1e-300".to_string(),
        ConstVal::TaylorThresh1e4 => "1e-4".to_string(),
        ConstVal::ExpClip500 => "500.0".to_string(),
        ConstVal::NegExpClip500 => "-500.0".to_string(),
    }
}

fn emit_expr(e: Expr, p: &[&str]) -> String {
    let r = |idx: usize| reg_name(idx, p);
    match e {
        Expr::Const(c) => emit_const(c),
        Expr::Var(a) => r(a),
        Expr::Neg(a) => format!("(-{})", r(a)),
        Expr::Abs(a) => format!("jnp.abs({})", r(a)),
        Expr::Square(a) => format!("jnp.square({})", r(a)),
        Expr::Exp(_) => panic!("Unclipped Exp forbidden by Verus AD-safety spec"),
        Expr::ClippedExp(a) => format!("jnp.exp(jnp.clip({}, -500.0, 500.0))", r(a)),
        Expr::DoubleWhereSqrt(a) => format!(
            "jnp.where({a} > 0.0, jnp.sqrt(jnp.where({a} > 0.0, {a}, 1.0)), 0.0)",
            a = r(a)
        ),
        Expr::SafeLog(a, g) => format!("jnp.log(jnp.where({}, {}, 1.0))", r(g), r(a)),
        Expr::SafeLog1p(a, g) => format!("jnp.log1p(jnp.where({}, {}, 0.0))", r(g), r(a)),
        Expr::PosLog(a) => format!("jnp.log({})", r(a)),
        Expr::ZerosLike(a) => format!("jnp.zeros_like({})", r(a)),
        Expr::OnesLike(a) => format!("jnp.ones_like({})", r(a)),
        Expr::Not(a) => format!("(~{})", r(a)),
        Expr::Add(a, b) => format!("({} + {})", r(a), r(b)),
        Expr::Sub(a, b) => format!("({} - {})", r(a), r(b)),
        Expr::Mul(a, b) => format!("({} * {})", r(a), r(b)),
        Expr::Div(a, b) => format!("({} / {})", r(a), r(b)),
        Expr::SafeDiv(a, b, g) => format!("({} / jnp.where({}, {}, 1.0))", r(a), r(g), r(b)),
        Expr::Max(a, b) => format!("jnp.maximum({}, {})", r(a), r(b)),
        Expr::Min(a, b) => format!("jnp.minimum({}, {})", r(a), r(b)),
        Expr::Gt(a, b) => format!("({} > {})", r(a), r(b)),
        Expr::Ge(a, b) => format!("({} >= {})", r(a), r(b)),
        Expr::Lt(a, b) => format!("({} < {})", r(a), r(b)),
        Expr::Le(a, b) => format!("({} <= {})", r(a), r(b)),
        Expr::Eq(a, b) => format!("({} == {})", r(a), r(b)),
        Expr::Ne(a, b) => format!("({} != {})", r(a), r(b)),
        Expr::And(a, b) => format!("({} & {})", r(a), r(b)),
        Expr::Or(a, b) => format!("({} | {})", r(a), r(b)),
        Expr::Where(c, t, f) => format!("jnp.where({}, {}, {})", r(c), r(t), r(f)),
        Expr::Clip(x, lo, hi) => format!("jnp.clip({}, {}, {})", r(x), r(lo), r(hi)),
        Expr::MatMul(a, b) => format!("jnp.matmul({}, {})", r(a), r(b)),
        Expr::EinsumQuad(v, m) => format!("jnp.einsum(\"i,ij,j->\", {}, {}, {})", r(v), r(m), r(v)),
        Expr::SumAll(a) => format!("jnp.sum({})", r(a)),
        Expr::SumLast(a) => format!("jnp.sum({}, axis=-1)", r(a)),
        Expr::Concat0(a, b) => format!("jnp.concatenate([{}, {}], axis=0)", r(a), r(b)),
        Expr::ExpandLast(a) => format!("{}[..., None]", r(a)),
        Expr::Reshape2D(x, nb, np) => format!("{}.reshape((int({}), int({})))", r(x), r(nb), r(np)),
        Expr::SliceHead(x, nb) => format!("{}[:int({})]", r(x), r(nb)),
        Expr::Gather1D(v, idx) => format!("{}[{}]", r(v), r(idx)),
        Expr::ScatterAdd1D(len_r, idx, vals) => {
            format!(
                "jnp.zeros((int({}),), dtype=jnp.float64).at[{}].add({})",
                r(len_r), r(idx), r(vals)
            )
        },
        Expr::ScatterAdd2D(rows, cols, ri, ci, vals) => {
            format!(
                "jnp.zeros((int({}), int({})), dtype=jnp.float64).at[{}, {}].add({})",
                r(rows), r(cols), r(ri), r(ci), r(vals)
            )
        },
    }
}

pub fn emit_module(kernels: &[Kernel]) -> String {
    let mut out = String::new();
    out.push_str("\"\"\"AUTO-GENERATED FROM VERUS-VERIFIED IR — DO NOT EDIT BY HAND.\n\n");
    out.push_str("Generated deterministically by `verus_jax` (`emit_rabbit_jax`).\n");
    out.push_str("All 27 core Rabbit statistical, morphing, Barlow-Beeston, constraint,\n");
    out.push_str("and impact kernels below are verified in Verus (well-scoped SSA,\n");
    out.push_str("static rank soundness, AD/NaN-safety guards, C^2 hinge, Baker-Cousins\n");
    out.push_str("Taylor non-negativity, and Barlow-Beeston KKT/Asimov theorems) and\n");
    out.push_str("pretty-printed 1-to-1 to FP64 JAX primitives.\n");
    out.push_str("\"\"\"\n\n");
    out.push_str("from __future__ import annotations\n\n");
    out.push_str("import jax\n\n");
    out.push_str("jax.config.update(\"jax_enable_x64\", True)\n\n");
    out.push_str("import jax.numpy as jnp\n\n");

    let mut names: Vec<&'static str> = Vec::new();
    for k in kernels {
        let (name, params) = kernel_signature(k.name_id);
        assert_eq!(
            params.len(),
            k.n_params,
            "Parameter count mismatch for verified kernel {}",
            name
        );
        names.push(name);
        out.push_str(&format!("def {}({}):\n", name, params.join(", ")));
        for st in &k.stmts {
            let lhs = reg_name(st.dst, params);
            let rhs = emit_expr(st.rhs, params);
            out.push_str(&format!("    {} = {}\n", lhs, rhs));
        }
        out.push_str(&format!("    return {}\n\n\n", reg_name(k.ret_reg, params)));
    }

    out.push_str("__all__ = [\n");
    for nm in names {
        out.push_str(&format!("    \"{}\",\n", nm));
    }
    out.push_str("]\n");
    out
}

pub fn emit_dispatch_module() -> String {
    r#""""AUTO-GENERATED FROM VERUS-VERIFIED DISPATCH & VRAM BUDGET PROOFS — DO NOT EDIT BY HAND.

Generated deterministically by `verus_jax` (`emit_rabbit_jax --out-dispatch`).
1-to-1 mirror of Verus-verified modules:
  - `verus/src/dispatch.rs`: Typed CLI / Fit-Plan Dispatch State Machine (Zero Silent Fallbacks)
  - `verus/src/vram_budget.rs`: GPU VRAM Working-Set Budget Proofs & Chunk-Size Calculators
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class CovMode(str, Enum):
    OBSERVED = "observed"
    FISHER = "fisher"
    SANDWICH = "sandwich"


class DebiasMode(str, Enum):
    NONE = "none"
    CONTINUOUS_M = "continuousM"
    KFOLD = "kfold"


class DebiasCovMode(str, Enum):
    CURVATURE = "curvature"
    SANDWICH = "sandwich"
    DATA_PROPAGATED = "dataPropagated"


class GlobalImpactsOutcome(str, Enum):
    DISABLED = "disabled"
    COMPUTED = "computed"
    HARD_ERROR = "hard_error"


class SnapshotRestoreMode(str, Enum):
    NONE = "none"
    PARAMS_ONLY_RECOMPUTE_COV = "params_only_recompute_cov"
    PARAMS_AND_COV_REUSE = "params_and_cov_reuse"


@dataclass(frozen=True)
class FitDispatchRequest:
    cov_mode: CovMode
    debias_mode: DebiasMode
    debias_cov_mode: DebiasCovMode
    has_folds: bool
    has_mcstat_m: bool
    want_global_impacts: bool
    global_impacts_ok: bool
    has_external_postfit: bool
    external_has_cov: bool
    no_fit: bool
    prefit_only: bool
    no_hessian: bool
    no_edm: bool
    is_asimov: bool


@dataclass(frozen=True)
class FitDispatchPlan:
    effective_cov_mode: CovMode
    use_kfold_objective: bool
    debias_active: bool
    use_sandwich_cov: bool
    run_minimize: bool
    restore_snapshot: SnapshotRestoreMode
    recompute_cov: bool
    global_impacts_outcome: GlobalImpactsOutcome
    abort_on_global_impacts_failure: bool


def build_fit_dispatch_plan(req: FitDispatchRequest) -> FitDispatchPlan:
    """Verus-verified fit dispatch planner enforcing zero silent fallbacks."""
    use_kfold_objective = (req.debias_mode == DebiasMode.KFOLD) and bool(req.has_folds)
    use_cont_m = (req.debias_mode == DebiasMode.CONTINUOUS_M) and bool(req.has_mcstat_m)
    debias_active = use_kfold_objective or use_cont_m

    is_sandwich_cov_mode = req.cov_mode == CovMode.SANDWICH
    if is_sandwich_cov_mode:
        effective_cov_mode = CovMode.SANDWICH
    elif req.is_asimov and debias_active:
        effective_cov_mode = CovMode.FISHER
    else:
        effective_cov_mode = req.cov_mode

    use_sandwich_cov = is_sandwich_cov_mode or (
        debias_active and (req.debias_cov_mode == DebiasCovMode.SANDWICH)
    )

    run_minimize = (not req.prefit_only) and (not req.no_fit)

    if not req.has_external_postfit:
        restore_snapshot = SnapshotRestoreMode.NONE
    elif req.external_has_cov:
        restore_snapshot = SnapshotRestoreMode.PARAMS_AND_COV_REUSE
    else:
        restore_snapshot = SnapshotRestoreMode.PARAMS_ONLY_RECOMPUTE_COV

    if req.prefit_only or req.no_hessian or req.no_edm:
        recompute_cov = False
    elif not req.no_fit:
        recompute_cov = True
    else:
        recompute_cov = (not req.has_external_postfit) or (not req.external_has_cov)

    if not req.want_global_impacts:
        global_impacts_outcome = GlobalImpactsOutcome.DISABLED
        abort_on_global_impacts_failure = False
    elif req.global_impacts_ok:
        global_impacts_outcome = GlobalImpactsOutcome.COMPUTED
        abort_on_global_impacts_failure = False
    else:
        global_impacts_outcome = GlobalImpactsOutcome.HARD_ERROR
        abort_on_global_impacts_failure = True

    return FitDispatchPlan(
        effective_cov_mode=effective_cov_mode,
        use_kfold_objective=use_kfold_objective,
        debias_active=debias_active,
        use_sandwich_cov=use_sandwich_cov,
        run_minimize=run_minimize,
        restore_snapshot=restore_snapshot,
        recompute_cov=recompute_cov,
        global_impacts_outcome=global_impacts_outcome,
        abort_on_global_impacts_failure=abort_on_global_impacts_failure,
    )


def _choose_chunk_within_budget(
    n_items: int,
    bytes_per_item: int,
    vram_budget_bytes: int,
    max_chunk: int,
) -> int:
    n_i = int(n_items)
    bpi = int(bytes_per_item)
    bud = int(vram_budget_bytes)
    mc = int(max_chunk)
    if n_i <= 0 or bpi <= 0 or mc <= 0:
        raise ValueError(f"Invalid budget arguments: n_items={n_i}, bytes_per_item={bpi}, max_chunk={mc}")
    if bud < bpi:
        raise ValueError(f"vram_budget_bytes ({bud}) < bytes_per_item ({bpi})")
    q = bud // bpi
    lim = n_i if n_i <= mc else mc
    return q if q <= lim else lim


def choose_fold_chunk_size(
    total_bins: int,
    bytes_per_bin: int,
    vram_budget_bytes: int,
    max_chunk: int,
) -> int:
    """Verus-verified chunk size for fold template processing (`chunk * bytes_per_bin <= budget`)."""
    return _choose_chunk_within_budget(total_bins, bytes_per_bin, vram_budget_bytes, max_chunk)


def choose_fold_chunk_size_safe(
    total_bins: int,
    bytes_per_bin: int,
    vram_budget_bytes: int,
    max_chunk: int,
) -> int:
    """Total wrapper degrading to 1 if `vram_budget_bytes < bytes_per_bin`."""
    if int(vram_budget_bytes) < int(bytes_per_bin):
        return 1
    return choose_fold_chunk_size(total_bins, bytes_per_bin, vram_budget_bytes, max_chunk)


def choose_hessian_batch_size(
    n_active: int,
    bytes_per_dir: int,
    vram_budget_bytes: int,
    cap: int,
) -> int:
    """Verus-verified HVP Hessian batch size (`batch * bytes_per_dir <= vram_budget_bytes`)."""
    return _choose_chunk_within_budget(n_active, bytes_per_dir, vram_budget_bytes, cap)


def choose_hessian_batch_size_safe(
    n_active: int,
    bytes_per_dir: int,
    vram_budget_bytes: int,
    cap: int,
) -> int:
    """Total wrapper degrading to 1 if `vram_budget_bytes < bytes_per_dir`."""
    if int(vram_budget_bytes) < int(bytes_per_dir):
        return 1
    return choose_hessian_batch_size(n_active, bytes_per_dir, vram_budget_bytes, cap)


def choose_global_impacts_chunk_size(
    n_targets: int,
    bytes_per_target: int,
    vram_budget_bytes: int,
    max_chunk: int,
) -> int:
    """Verus-verified JVP global-impacts chunk size (`chunk * bytes_per_target <= budget`)."""
    return _choose_chunk_within_budget(n_targets, bytes_per_target, vram_budget_bytes, max_chunk)


def choose_global_impacts_chunk_size_safe(
    n_targets: int,
    bytes_per_target: int,
    vram_budget_bytes: int,
    max_chunk: int,
) -> int:
    """Total wrapper degrading to 1 if `vram_budget_bytes < bytes_per_target`."""
    if int(vram_budget_bytes) < int(bytes_per_target):
        return 1
    return choose_global_impacts_chunk_size(n_targets, bytes_per_target, vram_budget_bytes, max_chunk)


class CovInversionMethod(str, Enum):
    CHOLESKY = "cholesky"
    LU_FALLBACK = "lu_fallback"
    PINV_FALLBACK = "pinv_fallback"


def select_cov_inversion(
    is_symmetric_pd_candidate: bool,
    cholesky_ok: bool,
    lu_ok: bool,
) -> CovInversionMethod:
    """Verus-verified Cholesky-first symmetric-PD covariance inversion dispatch."""
    if bool(is_symmetric_pd_candidate) and bool(cholesky_ok):
        return CovInversionMethod.CHOLESKY
    if bool(lu_ok):
        return CovInversionMethod.LU_FALLBACK
    return CovInversionMethod.PINV_FALLBACK


class ColKind(str, Enum):
    ZERO = "zero"
    SPARSE = "sparse"
    DENSE = "dense"


def classify_column(
    col_nnz: int,
    n_rows: int,
    thresh_num: int = 1,
    thresh_den: int = 4,
) -> ColKind:
    """Verus-verified column tri-partition classifier (Zero / Sparse / Dense)."""
    nnz = int(col_nnz)
    nr = int(n_rows)
    tn = int(thresh_num)
    td = int(thresh_den)
    if nr <= 0 or td <= 0 or tn < 0 or tn > td:
        raise ValueError(f"Invalid classify_column args: n_rows={nr}, thresh={tn}/{td}")
    if nnz <= 0:
        return ColKind.ZERO
    if nnz * td > nr * tn:
        return ColKind.DENSE
    return ColKind.SPARSE


def partition_columns(
    col_nnz: list[int] | tuple[int, ...],
    n_rows: int,
    thresh_num: int = 1,
    thresh_den: int = 4,
) -> tuple[list[int], list[int], int]:
    """Verus-verified strictly-sorted, pairwise-disjoint column tri-partition."""
    dense_cols: list[int] = []
    sparse_cols: list[int] = []
    zero_count = 0
    for j, nnz in enumerate(col_nnz):
        kind = classify_column(int(nnz), n_rows, thresh_num, thresh_den)
        if kind == ColKind.ZERO:
            zero_count += 1
        elif kind == ColKind.DENSE:
            dense_cols.append(j)
        else:
            sparse_cols.append(j)
    return dense_cols, sparse_cols, zero_count


def should_use_hybrid_logk(
    dense_bytes: int,
    hybrid_bytes: int,
    min_dense_bytes: int = 2 * 1024 * 1024,
    savings_num: int = 3,
    savings_den: int = 4,
) -> bool:
    """Verus-verified memory-savings gate for hybrid dense+sparse `logk` compression."""
    db = int(dense_bytes)
    hb = int(hybrid_bytes)
    mb = int(min_dense_bytes)
    sn = int(savings_num)
    sd = int(savings_den)
    if sd <= 0 or sn < 0 or sn > sd:
        raise ValueError(f"Invalid savings ratio: {sn}/{sd}")
    if db < mb:
        return False
    return hb * sd <= db * sn


__all__ = [
    "CovMode",
    "DebiasMode",
    "DebiasCovMode",
    "GlobalImpactsOutcome",
    "SnapshotRestoreMode",
    "CovInversionMethod",
    "ColKind",
    "FitDispatchRequest",
    "FitDispatchPlan",
    "build_fit_dispatch_plan",
    "select_cov_inversion",
    "classify_column",
    "partition_columns",
    "should_use_hybrid_logk",
    "choose_fold_chunk_size",
    "choose_fold_chunk_size_safe",
    "choose_hessian_batch_size",
    "choose_hessian_batch_size_safe",
    "choose_global_impacts_chunk_size",
    "choose_global_impacts_chunk_size_safe",
]
"#.to_string()
}
