//! Verus-verified 1-to-1 AST pretty-printer from the Verus-verified
//! SSA IR (`ir::Kernel`) to FP64 JAX Python functions (`_verified_kernels.py`),
//! plus the Verus-verified dispatch & VRAM budget module emitter.
//!
//! 100% inside `verus!{}`: 0 `admit`, 0 `assume`, 0 `external_body`, 0 `assume_specification`.
//! Verus statically proves:
//!   - Every kernel ID `0..28` maps to a total signature matching `spec_kernel_n_params`.
//!   - `Expr::Exp(_)` is statically unreachable on AD-safe kernels (`spec_ad_safe_expr`).
//!   - `emit_module` is total and panic-free on all well-scoped, AD-safe kernels.

use vstd::prelude::*;
use crate::ir::{ConstVal, Expr, Kernel, spec_ad_safe_expr, spec_ad_safe_kernel, spec_well_scoped_kernel};
use crate::kernels::*;

verus! {

fn push_str(out: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    let n = bytes.len();
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == bytes@.len(),
        decreases n - i,
    {
        out.push(bytes[i]);
        i = i + 1;
    }
}

fn push_u64(out: &mut Vec<u8>, val: u64) {
    if val == 0 {
        out.push(b'0');
        return;
    }
    let mut digits: Vec<u8> = Vec::new();
    let mut v: u64 = val;
    while v > 0
        decreases v,
    {
        let rem: u8 = (v % 10) as u8;
        digits.push(b'0' + rem);
        v = v / 10;
    }
    let mut idx: usize = digits.len();
    while idx > 0
        invariant
            0 <= idx <= digits@.len(),
        decreases idx,
    {
        idx = idx - 1;
        out.push(digits[idx]);
    }
}

fn push_usize(out: &mut Vec<u8>, val: usize) {
    push_u64(out, val as u64);
}

fn push_i64(out: &mut Vec<u8>, val: i64) {
    if val == i64::MIN {
        push_str(out, "-9223372036854775808");
    } else if val < 0 {
        out.push(b'-');
        let mag: u64 = (-val) as u64;
        push_u64(out, mag);
    } else {
        push_u64(out, val as u64);
    }
}

fn kernel_signature(name_id: usize) -> (sig: (&'static str, Vec<&'static str>))
    requires
        name_id < 28,
    ensures
        sig.1@.len() == spec_kernel_n_params(name_id),
{
    if name_id == KID_RABBIT_HALF_MTHETAALPHA {
        ("rabbit_half_mthetaalpha", vec!["theta"])
    } else if name_id == KID_EXPECTED_NORM_DENSE_LOG_NORMAL {
        (
            "expected_norm_dense_log_normal",
            vec!["norm_dense", "logk_2d", "mta", "rnorm", "nb", "nproc"],
        )
    } else if name_id == KID_EXPECTED_NORM_DENSE_NORMAL {
        (
            "expected_norm_dense_normal",
            vec!["norm_dense", "logk_2d", "mta", "rnorm", "nb", "nproc"],
        )
    } else if name_id == KID_EXPECTED_NORM_SPARSE_LOG_NORMAL {
        (
            "expected_norm_sparse_log_normal",
            vec![
                "norm_vals", "norm_rows", "norm_cols",
                "lk_vals", "lk_rows", "lk_cols",
                "mta", "rnorm", "nnz_norm", "nbinsfull", "nproc", "nb",
            ],
        )
    } else if name_id == KID_EXPECTED_NORM_SPARSE_NORMAL {
        (
            "expected_norm_sparse_normal",
            vec![
                "norm_vals", "norm_rows", "norm_cols",
                "lk_vals", "lk_rows", "lk_cols",
                "mta", "rnorm", "nnz_norm", "nbinsfull", "nproc", "nb",
            ],
        )
    } else if name_id == KID_POISSON_SATURATED_NLL {
        ("poisson_saturated_nll", vec!["nexp", "nobs"])
    } else if name_id == KID_CHISQ_NLL {
        ("chisq_nll", vec!["nexp", "nobs", "varnobs"])
    } else if name_id == KID_COVARIANCE_NLL {
        ("covariance_nll", vec!["nexp", "nobs", "data_cov_inv"])
    } else if name_id == KID_GAUSSIAN_CONSTRAINT_NLL {
        ("gaussian_constraint_nll", vec!["x_phys", "x0", "cw"])
    } else if name_id == KID_GAUSSIAN_CONSTRAINT_FULL_OFFSET {
        ("gaussian_constraint_full_offset", vec!["cw"])
    } else if name_id == KID_SOLVE_QUAD_EQ {
        ("solve_quad_eq", vec!["a", "b", "c"])
    } else if name_id == KID_GAMMA_FULL_BETA {
        ("gamma_full_beta", vec!["kstat", "beta0", "den"])
    } else if name_id == KID_BB_PROFILE_POISSON_GAMMA_LITE {
        (
            "bb_profile_poisson_gamma_lite",
            vec!["n_active_safe", "n_zero_var", "nobs", "kstat", "b0", "betamask"],
        )
    } else if name_id == KID_BB_PROFILE_POISSON_NORMAL_MULT_LITE {
        (
            "bb_profile_poisson_normal_mult_lite",
            vec!["n_active_safe", "n_zero_var", "nobs", "kstat", "b0", "betamask"],
        )
    } else if name_id == KID_BB_PROFILE_POISSON_NORMAL_MULT_FULL {
        (
            "bb_profile_poisson_normal_mult_full",
            vec!["norm_profile", "nobs", "kstat", "b0", "betamask"],
        )
    } else if name_id == KID_BB_PROFILE_POISSON_NORMAL_ADD_LITE {
        (
            "bb_profile_poisson_normal_add_lite",
            vec!["nexp_profile", "nobs", "sbeta", "varbeta", "b0"],
        )
    } else if name_id == KID_BB_PROFILE_POISSON_NORMAL_ADD_FULL {
        (
            "bb_profile_poisson_normal_add_full",
            vec!["norm_profile", "nobs", "sbeta", "varbeta", "b0"],
        )
    } else if name_id == KID_BB_PROFILE_CHISQ_GAMMA_LITE {
        (
            "bb_profile_chisq_gamma_lite",
            vec!["n_active_safe", "n_zero_var", "nobs", "varnobs", "kstat", "b0", "betamask"],
        )
    } else if name_id == KID_BB_PROFILE_CHISQ_NORMAL_MULT_LITE {
        (
            "bb_profile_chisq_normal_mult_lite",
            vec!["n_active_safe", "n_zero_var", "nobs", "varnobs", "kstat", "b0", "betamask"],
        )
    } else if name_id == KID_BB_PROFILE_CHISQ_NORMAL_MULT_FULL {
        (
            "bb_profile_chisq_normal_mult_full",
            vec!["norm_profile", "nobs", "varnobs", "kstat", "b0", "betamask"],
        )
    } else if name_id == KID_BB_PROFILE_CHISQ_NORMAL_ADD_LITE {
        (
            "bb_profile_chisq_normal_add_lite",
            vec!["nexp_profile", "nobs", "varnobs", "sbeta", "varbeta", "b0"],
        )
    } else if name_id == KID_BB_PROFILE_CHISQ_NORMAL_ADD_FULL {
        (
            "bb_profile_chisq_normal_add_full",
            vec!["nexp_profile", "nobs", "varnobs", "sbeta", "varbeta", "b0"],
        )
    } else if name_id == KID_BB_LBETA_GAMMA_REDUCED {
        ("bb_lbeta_gamma_reduced", vec!["beta", "b0", "lb0", "kstat"])
    } else if name_id == KID_BB_LBETA_NORMAL_MULT {
        ("bb_lbeta_normal_mult", vec!["beta", "b0", "kstat", "betamask"])
    } else if name_id == KID_BB_LBETA_NORMAL_ADD_REDUCED {
        ("bb_lbeta_normal_add_reduced", vec!["beta", "b0"])
    } else if name_id == KID_GLOBAL_IMPACTS_X0 {
        ("global_impacts_x0", vec!["cov_t_systs", "cw_s"])
    } else if name_id == KID_GLOBAL_IMPACTS_DATA_STAT_REM {
        (
            "global_impacts_data_stat_rem",
            vec!["var_tot", "cov_t", "cw", "var_bb"],
        )
    } else {
        proof {
            assert(name_id == KID_STUDENT_T_CONSTRAINT_NLL);
        }
        (
            "student_t_constraint_nll",
            vec!["x_phys", "x0", "cw", "nu"],
        )
    }
}

fn push_reg(out: &mut Vec<u8>, r: usize, params: &Vec<&'static str>) {
    if r < params.len() {
        push_str(out, params[r]);
    } else {
        push_str(out, "_v");
        push_usize(out, r);
    }
}

fn emit_const(out: &mut Vec<u8>, c: ConstVal) {
    match c {
        ConstVal::Int(n) => {
            push_i64(out, n);
            push_str(out, ".0");
        },
        ConstVal::Rat(n, d) => {
            push_str(out, "(");
            push_i64(out, n);
            push_str(out, ".0 / ");
            push_i64(out, d);
            push_str(out, ".0)");
        },
        ConstVal::HalfLog2Pi => push_str(out, "0.9189385332046727"),
        ConstVal::Log2Pi => push_str(out, "1.8378770664093453"),
        ConstVal::MinPos1e300 => push_str(out, "1e-300"),
        ConstVal::TaylorThresh1e4 => push_str(out, "1e-4"),
        ConstVal::ExpClip500 => push_str(out, "500.0"),
        ConstVal::NegExpClip500 => push_str(out, "-500.0"),
    }
}

fn emit_binop(out: &mut Vec<u8>, a: usize, op: &str, b: usize, p: &Vec<&'static str>) {
    push_str(out, "(");
    push_reg(out, a, p);
    push_str(out, op);
    push_reg(out, b, p);
    push_str(out, ")");
}

fn emit_call1(out: &mut Vec<u8>, head: &str, a: usize, tail: &str, p: &Vec<&'static str>) {
    push_str(out, head);
    push_reg(out, a, p);
    push_str(out, tail);
}

fn emit_call2(out: &mut Vec<u8>, head: &str, a: usize, mid: &str, b: usize, tail: &str, p: &Vec<&'static str>) {
    push_str(out, head);
    push_reg(out, a, p);
    push_str(out, mid);
    push_reg(out, b, p);
    push_str(out, tail);
}

fn emit_call3(
    out: &mut Vec<u8>,
    head: &str,
    a: usize,
    m1: &str,
    b: usize,
    m2: &str,
    c: usize,
    tail: &str,
    p: &Vec<&'static str>,
) {
    push_str(out, head);
    push_reg(out, a, p);
    push_str(out, m1);
    push_reg(out, b, p);
    push_str(out, m2);
    push_reg(out, c, p);
    push_str(out, tail);
}

fn emit_expr(out: &mut Vec<u8>, e: Expr, p: &Vec<&'static str>)
    requires
        spec_ad_safe_expr(e),
{
    match e {
        Expr::Const(c) => emit_const(out, c),
        Expr::Var(a) => push_reg(out, a, p),
        Expr::Neg(a) => emit_call1(out, "(-", a, ")", p),
        Expr::Abs(a) => emit_call1(out, "jnp.abs(", a, ")", p),
        Expr::Square(a) => emit_call1(out, "jnp.square(", a, ")", p),
        Expr::Exp(_) => {
            proof { assert(false); }
        },
        Expr::ClippedExp(a) => emit_call1(out, "jnp.exp(jnp.clip(", a, ", -500.0, 500.0))", p),
        Expr::DoubleWhereSqrt(a) => {
            push_str(out, "jnp.where(");
            push_reg(out, a, p);
            push_str(out, " > 0.0, jnp.sqrt(jnp.where(");
            push_reg(out, a, p);
            push_str(out, " > 0.0, ");
            push_reg(out, a, p);
            push_str(out, ", 1.0)), 0.0)");
        },
        Expr::SafeLog(a, g) => emit_call2(out, "jnp.log(jnp.where(", g, ", ", a, ", 1.0))", p),
        Expr::SafeLog1p(a, g) => emit_call2(out, "jnp.log1p(jnp.where(", g, ", ", a, ", 0.0))", p),
        Expr::PosLog(a) => emit_call1(out, "jnp.log(", a, ")", p),
        Expr::ZerosLike(a) => emit_call1(out, "jnp.zeros_like(", a, ")", p),
        Expr::OnesLike(a) => emit_call1(out, "jnp.ones_like(", a, ")", p),
        Expr::Not(a) => emit_call1(out, "(~", a, ")", p),
        Expr::Add(a, b) => emit_binop(out, a, " + ", b, p),
        Expr::Sub(a, b) => emit_binop(out, a, " - ", b, p),
        Expr::Mul(a, b) => emit_binop(out, a, " * ", b, p),
        Expr::Div(a, b) => emit_binop(out, a, " / ", b, p),
        Expr::SafeDiv(a, b, g) => emit_call3(out, "(", a, " / jnp.where(", g, ", ", b, ", 1.0))", p),
        Expr::Max(a, b) => emit_call2(out, "jnp.maximum(", a, ", ", b, ")", p),
        Expr::Min(a, b) => emit_call2(out, "jnp.minimum(", a, ", ", b, ")", p),
        Expr::Gt(a, b) => emit_binop(out, a, " > ", b, p),
        Expr::Ge(a, b) => emit_binop(out, a, " >= ", b, p),
        Expr::Lt(a, b) => emit_binop(out, a, " < ", b, p),
        Expr::Le(a, b) => emit_binop(out, a, " <= ", b, p),
        Expr::Eq(a, b) => emit_binop(out, a, " == ", b, p),
        Expr::Ne(a, b) => emit_binop(out, a, " != ", b, p),
        Expr::And(a, b) => emit_binop(out, a, " & ", b, p),
        Expr::Or(a, b) => emit_binop(out, a, " | ", b, p),
        Expr::Where(c, t, f) => emit_call3(out, "jnp.where(", c, ", ", t, ", ", f, ")", p),
        Expr::Clip(x, lo, hi) => emit_call3(out, "jnp.clip(", x, ", ", lo, ", ", hi, ")", p),
        Expr::MatMul(a, b) => emit_call2(out, "jnp.matmul(", a, ", ", b, ")", p),
        Expr::EinsumQuad(v, m) => {
            push_str(out, "jnp.einsum(\"i,ij,j->\", ");
            push_reg(out, v, p);
            push_str(out, ", ");
            push_reg(out, m, p);
            push_str(out, ", ");
            push_reg(out, v, p);
            push_str(out, ")");
        },
        Expr::SumAll(a) => emit_call1(out, "jnp.sum(", a, ")", p),
        Expr::SumLast(a) => emit_call1(out, "jnp.sum(", a, ", axis=-1)", p),
        Expr::Concat0(a, b) => emit_call2(out, "jnp.concatenate([", a, ", ", b, "], axis=0)", p),
        Expr::ExpandLast(a) => emit_call1(out, "", a, "[..., None]", p),
        Expr::Reshape2D(x, nb, np) => emit_call3(out, "", x, ".reshape((int(", nb, "), int(", np, ")))", p),
        Expr::SliceHead(x, nb) => emit_call2(out, "", x, "[:int(", nb, ")]", p),
        Expr::Gather1D(v, idx) => emit_call2(out, "", v, "[", idx, "]", p),
        Expr::ScatterAdd1D(len_r, idx, vals) => {
            emit_call3(out, "jnp.zeros((int(", len_r, "),), dtype=jnp.float64).at[", idx, "].add(", vals, ")", p)
        },
        Expr::ScatterAdd2D(rows, cols, ri, ci, vals) => {
            push_str(out, "jnp.zeros((int(");
            push_reg(out, rows, p);
            push_str(out, "), int(");
            push_reg(out, cols, p);
            push_str(out, ")), dtype=jnp.float64).at[");
            push_reg(out, ri, p);
            push_str(out, ", ");
            push_reg(out, ci, p);
            push_str(out, "].add(");
            push_reg(out, vals, p);
            push_str(out, ")");
        },
    }
}

/// Verified panic-free JAX module emitter for all 28 Verus-verified Rabbit kernels.
pub fn emit_module(kernels: &Vec<Kernel>) -> (out: Vec<u8>)
    requires
        forall|i: int| 0 <= i < kernels@.len() ==> {
            let k = #[trigger] kernels@[i];
            spec_well_scoped_kernel(k)
                && spec_ad_safe_kernel(k)
                && k.name_id < 28
                && k.n_params == spec_kernel_n_params(k.name_id)
        },
{
    let mut out: Vec<u8> = Vec::new();
    push_str(&mut out, "\"\"\"AUTO-GENERATED FROM VERUS-VERIFIED IR — DO NOT EDIT BY HAND.\n\n");
    push_str(&mut out, "Generated deterministically by `verus_jax` (`emit_rabbit_jax`).\n");
    push_str(&mut out, "All 28 core Rabbit statistical, morphing, Barlow-Beeston, constraint,\n");
    push_str(&mut out, "and impact kernels below are verified in Verus (well-scoped SSA,\n");
    push_str(&mut out, "static rank soundness, AD/NaN-safety guards, C^2 hinge, Baker-Cousins\n");
    push_str(&mut out, "Taylor non-negativity, and Barlow-Beeston KKT/Asimov theorems) and\n");
    push_str(&mut out, "pretty-printed 1-to-1 to FP64 JAX primitives.\n");
    push_str(&mut out, "\"\"\"\n\n");
    push_str(&mut out, "from __future__ import annotations\n\n");
    push_str(&mut out, "import jax\n\n");
    push_str(&mut out, "jax.config.update(\"jax_enable_x64\", True)\n\n");
    push_str(&mut out, "import jax.numpy as jnp\n\n");

    let mut names: Vec<&'static str> = Vec::new();
    let nk = kernels.len();
    let mut ki: usize = 0;
    while ki < nk
        invariant
            0 <= ki <= nk,
            nk == kernels@.len(),
            forall|i: int| 0 <= i < kernels@.len() ==> {
                let k = #[trigger] kernels@[i];
                spec_well_scoped_kernel(k)
                    && spec_ad_safe_kernel(k)
                    && k.name_id < 28
                    && k.n_params == spec_kernel_n_params(k.name_id)
            },
        decreases nk - ki,
    {
        let k = &kernels[ki];
        let (name, params) = kernel_signature(k.name_id);
        names.push(name);
        push_str(&mut out, "def ");
        push_str(&mut out, name);
        push_str(&mut out, "(");
        let np = params.len();
        let mut pi: usize = 0;
        while pi < np
            invariant
                0 <= pi <= np,
                np == params@.len(),
            decreases np - pi,
        {
            if pi > 0 {
                push_str(&mut out, ", ");
            }
            push_str(&mut out, params[pi]);
            pi = pi + 1;
        }
        push_str(&mut out, "):\n");

        let ns = k.stmts.len();
        let mut si: usize = 0;
        while si < ns
            invariant
                0 <= si <= ns,
                ns == k.stmts@.len(),
                spec_ad_safe_kernel(*k),
            decreases ns - si,
        {
            let st = k.stmts[si];
            push_str(&mut out, "    ");
            push_reg(&mut out, st.dst, &params);
            push_str(&mut out, " = ");
            emit_expr(&mut out, st.rhs, &params);
            push_str(&mut out, "\n");
            si = si + 1;
        }
        push_str(&mut out, "    return ");
        push_reg(&mut out, k.ret_reg, &params);
        push_str(&mut out, "\n\n\n");
        ki = ki + 1;
    }

    push_str(&mut out, "__all__ = [\n");
    let nn = names.len();
    let mut ni: usize = 0;
    while ni < nn
        invariant
            0 <= ni <= nn,
            nn == names@.len(),
        decreases nn - ni,
    {
        push_str(&mut out, "    \"");
        push_str(&mut out, names[ni]);
        push_str(&mut out, "\",\n");
        ni = ni + 1;
    }
    push_str(&mut out, "]\n");
    out
}

/// Verified deterministic emitter for `_verified_dispatch.py`.
pub fn emit_dispatch_module() -> (out: Vec<u8>) {
    let mut out: Vec<u8> = Vec::new();
    push_str(&mut out, r#""""AUTO-GENERATED FROM VERUS-VERIFIED DISPATCH & VRAM BUDGET PROOFS — DO NOT EDIT BY HAND.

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
"#);
    out
}

} // verus!
