//! Verified builders for all 163 Rabbit statistical, parametric-model, direct-Hessian,
//! MC-stat debiasing, systematic-morphing, constraint, diagnostic, trust-region, and impact kernels.

use vstd::prelude::*;
use crate::ir::*;
use crate::proofs::*;

verus! {

pub const KID_RABBIT_HALF_MTHETAALPHA: usize = 0;
pub const KID_EXPECTED_NORM_DENSE_LOG_NORMAL: usize = 1;
pub const KID_EXPECTED_NORM_DENSE_NORMAL: usize = 2;
pub const KID_EXPECTED_NORM_SPARSE_LOG_NORMAL: usize = 3;
pub const KID_EXPECTED_NORM_SPARSE_NORMAL: usize = 4;
pub const KID_POISSON_SATURATED_NLL: usize = 5;
pub const KID_CHISQ_NLL: usize = 6;
pub const KID_COVARIANCE_NLL: usize = 7;
pub const KID_GAUSSIAN_CONSTRAINT_NLL: usize = 8;
pub const KID_GAUSSIAN_CONSTRAINT_FULL_OFFSET: usize = 9;
pub const KID_SOLVE_QUAD_EQ: usize = 10;
pub const KID_GAMMA_FULL_BETA: usize = 11;
pub const KID_BB_PROFILE_POISSON_GAMMA_LITE: usize = 12;
pub const KID_BB_PROFILE_POISSON_NORMAL_MULT_LITE: usize = 13;
pub const KID_BB_PROFILE_POISSON_NORMAL_MULT_FULL: usize = 14;
pub const KID_BB_PROFILE_POISSON_NORMAL_ADD_LITE: usize = 15;
pub const KID_BB_PROFILE_POISSON_NORMAL_ADD_FULL: usize = 16;
pub const KID_BB_PROFILE_CHISQ_GAMMA_LITE: usize = 17;
pub const KID_BB_PROFILE_CHISQ_NORMAL_MULT_LITE: usize = 18;
pub const KID_BB_PROFILE_CHISQ_NORMAL_MULT_FULL: usize = 19;
pub const KID_BB_PROFILE_CHISQ_NORMAL_ADD_LITE: usize = 20;
pub const KID_BB_PROFILE_CHISQ_NORMAL_ADD_FULL: usize = 21;
pub const KID_BB_LBETA_GAMMA_REDUCED: usize = 22;
pub const KID_BB_LBETA_NORMAL_MULT: usize = 23;
pub const KID_BB_LBETA_NORMAL_ADD_REDUCED: usize = 24;
pub const KID_GLOBAL_IMPACTS_X0: usize = 25;
pub const KID_GLOBAL_IMPACTS_DATA_STAT_REM: usize = 26;
pub const KID_SHARED_MU_SCALE: usize = 27;
pub const KID_MIXTURE_WEIGHTS: usize = 28;
pub const KID_AXIS_COORD_UNIT: usize = 29;
pub const KID_AXIS_COORD_SYM: usize = 30;
pub const KID_AXIS_EXP_EVAL: usize = 31;
pub const KID_AXIS_EXP_POLY_ACCUM: usize = 32;
pub const KID_AXIS_EXP_POLY_RATE: usize = 33;
pub const KID_AXIS_BERNSTEIN_EVAL: usize = 34;
pub const KID_CHEBYSHEV_RECURRENCE_STEP: usize = 35;
pub const KID_GRAM_SCHMIDT_PROJECT_STEP: usize = 36;
pub const KID_ABCD_PREDICT_D: usize = 37;
pub const KID_ABCD_MC_FACTOR_D: usize = 38;
pub const KID_EXTENDED_ABCD_PREDICT_D: usize = 39;
pub const KID_EXTENDED_ABCD_MC_FACTOR_D: usize = 40;
pub const KID_SMOOTH_ABCD_EXP_EVAL: usize = 41;
pub const KID_RABBIT_HALF_HINGE_D1: usize = 42;
pub const KID_RABBIT_HALF_HINGE_D2: usize = 43;
pub const KID_DIRECT_HESSIAN_LOG_NORMAL_Q: usize = 44;
pub const KID_DIRECT_HESSIAN_LOG_NORMAL_DQ: usize = 45;
pub const KID_DIRECT_HESSIAN_PRIOR_GRAD: usize = 46;
pub const KID_DIRECT_HESSIAN_CHAIN_GRAD: usize = 47;
pub const KID_DIRECT_HESSIAN_CHAIN_HESS: usize = 48;
pub const KID_DIRECT_HESSIAN_SYMMETRIZE: usize = 49;
pub const KID_POISSON_NLL_D1: usize = 50;
pub const KID_POISSON_NLL_D2: usize = 51;
pub const KID_CHISQ_NLL_D1: usize = 52;
pub const KID_CHISQ_NLL_D2: usize = 53;
pub const KID_CONTINUOUS_M_PENALTY: usize = 54;
pub const KID_MCSTAT_BB_NOISE_SCALE: usize = 55;
pub const KID_MCSTAT_BB_COMPENSATOR_LOG: usize = 56;
pub const KID_MCSTAT_BB_COMPENSATOR_FOLD: usize = 57;
pub const KID_FOLD_BOUND_TAPER: usize = 58;
pub const KID_FOLD_BOUND_TANH: usize = 59;
pub const KID_MCSTAT_JACKKNIFE_COMBINE: usize = 60;
pub const KID_KFOLD_U_STAT_DIAG_WEIGHTS: usize = 61;
pub const KID_MCSTAT_SCAN_ADJ_RATIO: usize = 62;
pub const KID_MCSTAT_DEBIAS_SIGMA: usize = 63;
pub const KID_BB_KSTAT_FROM_MOMENTS: usize = 64;
pub const KID_BB_DYNAMIC_VARIANCE: usize = 65;
pub const KID_BB_DYNAMIC_SCALE_FACTOR: usize = 66;
pub const KID_BB_DYNAMIC_REPARAM_BETA: usize = 67;
pub const KID_BB_GAMMA_FULL_POISSON_DEN: usize = 68;
pub const KID_BB_GAMMA_FULL_CHISQ_DEN: usize = 69;
pub const KID_BB_GAMMA_FULL_NEWTON_STEP: usize = 70;
pub const KID_BB_GAMMA_FULL_NEWTON_EDM: usize = 71;
pub const KID_BB_RESIDUALS_BETA0_VAR_GAMMA: usize = 72;
pub const KID_BB_RESIDUALS_BETA0_VAR_NORMAL_MULT: usize = 73;
pub const KID_BB_CONSTRAINT_WIDTH_GAMMA: usize = 74;
pub const KID_BB_CONSTRAINT_WIDTH_NORMAL_MULT: usize = 75;
pub const KID_LINEAR_CONSTRAINT_EVAL: usize = 76;
pub const KID_CONSTRAINT_VIOLATION_VEC: usize = 77;
pub const KID_CONSTRAINT_CENTRED_BARRIER_TERMS: usize = 78;
pub const KID_CONSTRAINT_EDM_QUAD: usize = 79;
pub const KID_CONSTRAINT_TRADITIONAL_IMPACTS: usize = 80;
pub const KID_EXTERNAL_QUAD_NLL: usize = 81;
pub const KID_ASYMPTOTIC_CLS_Z: usize = 82;
pub const KID_PROFILE_Q_STAT: usize = 83;
pub const KID_GAUSSIAN_PROFILE_QMU: usize = 84;
pub const KID_CHI2_FIT_RESPONSE_BB_SHARE: usize = 85;
pub const KID_GRAM_SCHMIDT_CENTER: usize = 86;
pub const KID_GRAM_SCHMIDT_RMS_NORM: usize = 87;
pub const KID_GRAM_SCHMIDT_NORMALIZE_BY_RMS: usize = 88;
pub const KID_SOFTPLUS_INV_POS: usize = 89;
pub const KID_POSITIVITY_SQUARE_MAP: usize = 90;
pub const KID_POSITIVITY_SQUARE_D1: usize = 91;
pub const KID_POSITIVITY_SQRT_INIT: usize = 92;
pub const KID_ABCD_APPLY_YIELD_CORR: usize = 93;
pub const KID_PRIOR_PRECISION_FROM_SIGMA: usize = 94;
pub const KID_DIRECT_HESSIAN_NORMAL_Q: usize = 95;
pub const KID_DIRECT_HESSIAN_ASYM_COMBINE: usize = 96;
pub const KID_DIRECT_HESSIAN_SMOOTH_ABCD_OMEGA: usize = 97;
pub const KID_DIRECT_HESSIAN_FISHER_OMEGA: usize = 98;
pub const KID_DIRECT_HESSIAN_WEIGHTED_JAC_2CH: usize = 99;
pub const KID_DIRECT_HESSIAN_ADD_DIAG_PRIOR: usize = 100;
pub const KID_DIRECT_HESSIAN_CHAIN_HESS_FULL: usize = 101;
pub const KID_DIRECT_HESSIAN_SMOOTH_ABCD_ALPHA_INV: usize = 102;
pub const KID_BB_GAMMA_FULL_LOG_PARAM_X: usize = 103;
pub const KID_BB_GAMMA_FULL_IMPLICIT_JVP: usize = 104;
pub const KID_BB_GAMMA_FULL_CHISQ_THRESHOLD: usize = 105;
pub const KID_BB_GAMMA_FULL_POISSON_THRESHOLD: usize = 106;
pub const KID_BB_GAMMA_FULL_THRESH_BETA: usize = 107;
pub const KID_BB_GAMMA_FULL_THRESH_BETA_MIN: usize = 108;
pub const KID_BB_SUBTRACT_BETAVAR_VARIANCE: usize = 109;
pub const KID_BB_PER_BIN_CHISQ_NLL: usize = 110;
pub const KID_BB_PER_BIN_POISSON_NLL: usize = 111;
pub const KID_BB_PER_BIN_LBETA_GAMMA: usize = 112;
pub const KID_BB_LBETA_NORMAL_ADD_FULL: usize = 113;
pub const KID_BB_DYNAMIC_SPLIT_ZERO_VAR: usize = 114;
pub const KID_BB_COV_NORMAL_MULT_LITE_SYSTEM_A: usize = 115;
pub const KID_BB_COV_NORMAL_MULT_LITE_RHS: usize = 116;
pub const KID_BB_COV_NORMAL_ADD_LITE_SYSTEM_A: usize = 117;
pub const KID_BB_COV_NORMAL_ADD_LITE_RHS: usize = 118;
pub const KID_BB_COV_NORMAL_FULL_SYSTEM_A: usize = 119;
pub const KID_BB_COV_NORMAL_FULL_RHS: usize = 120;
pub const KID_BB_BETAVAR_DBETA: usize = 121;
pub const KID_BB_BETAVAR_APPLY_NORM: usize = 122;
pub const KID_BB_NORMAL_ADD_REDISTRIBUTE: usize = 123;
pub const KID_MCSTAT_JACKKNIFE_W_FULL: usize = 124;
pub const KID_MCSTAT_JACKKNIFE_W_HALF: usize = 125;
pub const KID_FOLD_BOUND_STABILITY_LIMIT: usize = 126;
pub const KID_MCSTAT_FOLD_YIELD_LOG_NORMAL: usize = 127;
pub const KID_MCSTAT_FOLD_YIELD_NORMAL: usize = 128;
pub const KID_KFOLD_U_STAT_COMBINE: usize = 129;
pub const KID_MCSTAT_SPLIT_MEAT_COV_APPLY: usize = 130;
pub const KID_SANDWICH_COV_FORM: usize = 131;
pub const KID_MCSTAT_ADJUSTED_D2NLL: usize = 132;
pub const KID_MCSTAT_GOF_SATTERTHWAITE_C: usize = 133;
pub const KID_MCSTAT_GOF_G_VAR: usize = 134;
pub const KID_SCHUR_FACE_RELEASE_CURVATURE: usize = 135;
pub const KID_QUAD_RATIO_HALF: usize = 136;
pub const KID_CONSTRAINT_RELEASE_STEP_SIZE: usize = 137;
pub const KID_GROUPED_QUADRATURE_IMPACT: usize = 138;
pub const KID_QUADRATURE_SUM_SIGMA: usize = 139;
pub const KID_GROUP_IMPACT_FROM_SOLVE: usize = 140;
pub const KID_COV_TO_CORR_SCALE: usize = 141;
pub const KID_COV_SCALE_SYMMETRIC: usize = 142;
pub const KID_CHI2_FROM_EIGENMODES: usize = 143;
pub const KID_CHI2_FIT_RESPONSE_BB_SHARE_FULL: usize = 144;
pub const KID_GAUSSIAN_ASIMOV_Q: usize = 145;
pub const KID_EXTERNAL_GAUSSIAN_COMBINE_PREC: usize = 146;
pub const KID_EXTERNAL_GAUSSIAN_COMBINE_RHS: usize = 147;
pub const KID_EDM_DOT_HALF: usize = 148;
pub const KID_GAUSSIAN_LOGNORM_FROM_LOGDET: usize = 149;
pub const KID_BB_SUMW2_FROM_KSTAT: usize = 150;
pub const KID_TENSOR_WRITER_LOGK_LOG_NORMAL: usize = 151;
pub const KID_TENSOR_WRITER_LOGK_NORMAL: usize = 152;
pub const KID_ASYM_SYST_CONSERVATIVE: usize = 153;
pub const KID_ASYM_SYST_AVG: usize = 154;
pub const KID_ASYM_SYST_HALFDIFF: usize = 155;
pub const KID_GLOBAL_IMPACTS_BB_VAR: usize = 156;
pub const KID_INV_PRECISION_TO_VAR: usize = 157;
pub const KID_TRUST_REGION_PRED_REDUCTION: usize = 158;
pub const KID_TRUST_REGION_RHO: usize = 159;
pub const KID_TRUST_REGION_CAUCHY_ALPHA: usize = 160;
pub const KID_TRUST_REGION_RADIUS_UPDATE: usize = 161;
pub const KID_COV_TO_CORR_MATRIX: usize = 162;

/// Verified inline helper emitting the NaN-free double-where positive root of
/// `a * x^2 + bb * x + c = 0`.
fn emit_quad_positive_root(
    b: &mut KernelBuilder,
    a: Reg,
    bb: Reg,
    c: Reg,
    expected_rank: Rank,
) -> (root: Reg)
    requires
        old(b).wf(),
        old(b).len() < 9900,
        old(b).has(a),
        old(b).has(bb),
        old(b).has(c),
        a.rank == expected_rank || a.rank == Rank::Scalar,
        bb.rank == expected_rank,
        c.rank == expected_rank,
    ensures
        final(b).wf(),
        final(b).name_id == old(b).name_id,
        final(b).n_params == old(b).n_params,
        final(b).has(root),
        root.rank == expected_rank,
        old(b).len() <= final(b).len() <= old(b).len() + 16,
        forall|j: int|
            0 <= j < old(b).reg_ranks@.len() ==> #[trigger] final(b).reg_ranks@[j] == old(b).reg_ranks@[j],
{
    let c0 = b.c(ConstVal::Int(0));
    let c4 = b.c(ConstVal::Int(4));
    let chalf = b.c(ConstVal::Rat(1, 2));
    let b2 = b.sq(bb);
    let four_a = b.mul(c4, a);
    let four_ac = b.mul(four_a, c);
    let disc_raw = b.sub(b2, four_ac);
    let disc = b.max(disc_raw, c0);
    let sqrt_disc = b.sqrt_safe(disc);
    let neg_b = b.neg(bb);
    let numer_raw = b.add(neg_b, sqrt_disc);
    let numer = b.mul(chalf, numer_raw);
    let root = b.div(numer, a);
    root
}

/// Verified helper emitting the 5th-order Baker-Cousins Horner Taylor polynomial:
/// `u^2 * (1/2 - u * (1/3 - u * (1/4 - u * (1/5 - u/6))))`.
fn emit_bc_taylor_5th(b: &mut KernelBuilder, u: Reg) -> (taylor: Reg)
    requires
        old(b).wf(),
        old(b).len() < 9900,
        old(b).has(u),
        u.rank == Rank::Vec1D,
    ensures
        final(b).wf(),
        final(b).name_id == old(b).name_id,
        final(b).n_params == old(b).n_params,
        final(b).has(taylor),
        taylor.rank == Rank::Vec1D,
        old(b).len() <= final(b).len() <= old(b).len() + 16,
        forall|j: int|
            0 <= j < old(b).reg_ranks@.len() ==> #[trigger] final(b).reg_ranks@[j] == old(b).reg_ranks@[j],
{
    let c_half = b.c(ConstVal::Rat(1, 2));
    let c_third = b.c(ConstVal::Rat(1, 3));
    let c_quarter = b.c(ConstVal::Rat(1, 4));
    let c_fifth = b.c(ConstVal::Rat(1, 5));
    let c_sixth = b.c(ConstVal::Rat(1, 6));
    let u2 = b.mul(u, u);
    let u_sixth = b.mul(u, c_sixth);
    let p1 = b.sub(c_fifth, u_sixth);
    let p2 = b.mul(u, p1);
    let p3 = b.sub(c_quarter, p2);
    let p4 = b.mul(u, p3);
    let p5 = b.sub(c_third, p4);
    let p6 = b.mul(u, p5);
    let p7 = b.sub(c_half, p6);
    let taylor = b.mul(u2, p7);
    taylor
}

// ============================================================================
// Group 1: Systematic Morphing & Expected Yields
// ============================================================================

/// 0: `rabbit_half_mthetaalpha(theta)` — C^2 asymmetric RabbitHalf hinge.
pub fn build_rabbit_half_mthetaalpha() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_RABBIT_HALF_MTHETAALPHA,
        k.n_params == 1,
        k.ret_rank == Rank::Vec1D,
{
    proof {
        lemma_rabbit_half_boundaries();
        lemma_rabbit_half_horner_equiv(1);
        lemma_rabbit_half_odd(1);
        lemma_rabbit_half_c2_and_monotone(1);
    }
    let mut b = KernelBuilder::new(KID_RABBIT_HALF_MTHETAALPHA, vec![Rank::Vec1D]);
    let theta = b.param(0);
    let c2 = b.c(ConstVal::Int(2));
    let c3 = b.c(ConstVal::Int(3));
    let c10 = b.c(ConstVal::Int(10));
    let c15 = b.c(ConstVal::Int(15));
    let c_eighth = b.c(ConstVal::Rat(1, 8));
    let cm1 = b.c(ConstVal::Int(-1));
    let cp1 = b.c(ConstVal::Int(1));

    let twox = b.mul(c2, theta);
    let twox2 = b.mul(twox, twox);
    let t1 = b.mul(c3, twox2);
    let t2 = b.sub(t1, c10);
    let t3 = b.mul(twox2, t2);
    let t4 = b.add(t3, c15);
    let t5 = b.mul(c_eighth, twox);
    let alpha_raw = b.mul(t5, t4);
    let alpha = b.clip(alpha_raw, cm1, cp1);
    let ta = b.mul(theta, alpha);
    let out = b.concat0(theta, ta);
    b.finish(out, Rank::Vec1D)
}

/// 1: `expected_norm_dense_log_normal(norm_dense, logk_2d, mta, rnorm, nb, nproc)`
pub fn build_expected_norm_dense_log_normal() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_EXPECTED_NORM_DENSE_LOG_NORMAL,
        k.n_params == 6,
        k.ret_rank == Rank::Mat2D,
{
    let mut b = KernelBuilder::new(
        KID_EXPECTED_NORM_DENSE_LOG_NORMAL,
        vec![Rank::Mat2D, Rank::Mat2D, Rank::Vec1D, Rank::Mat2D, Rank::Scalar, Rank::Scalar],
    );
    let norm_dense = b.param(0);
    let logk_2d = b.param(1);
    let mta = b.param(2);
    let rnorm = b.param(3);
    let nb = b.param(4);
    let nproc = b.param(5);

    let flat = b.matmul_mv(logk_2d, mta);
    let delta = b.reshape2d(flat, nb, nproc);
    let scale = b.clipped_exp(delta);
    let norm_nb = b.slice_head_2d(norm_dense, nb);
    let morphed = b.mul(norm_nb, scale);
    let out = b.mul(morphed, rnorm);
    b.finish(out, Rank::Mat2D)
}

/// 2: `expected_norm_dense_normal(norm_dense, logk_2d, mta, rnorm, nb, nproc)`
pub fn build_expected_norm_dense_normal() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_EXPECTED_NORM_DENSE_NORMAL,
        k.n_params == 6,
        k.ret_rank == Rank::Mat2D,
{
    let mut b = KernelBuilder::new(
        KID_EXPECTED_NORM_DENSE_NORMAL,
        vec![Rank::Mat2D, Rank::Mat2D, Rank::Vec1D, Rank::Mat2D, Rank::Scalar, Rank::Scalar],
    );
    let norm_dense = b.param(0);
    let logk_2d = b.param(1);
    let mta = b.param(2);
    let rnorm = b.param(3);
    let nb = b.param(4);
    let nproc = b.param(5);

    let flat = b.matmul_mv(logk_2d, mta);
    let delta = b.reshape2d(flat, nb, nproc);
    let norm_nb = b.slice_head_2d(norm_dense, nb);
    let morphed = b.add(norm_nb, delta);
    let out = b.mul(morphed, rnorm);
    b.finish(out, Rank::Mat2D)
}

/// 3: `expected_norm_sparse_log_normal(...)`
pub fn build_expected_norm_sparse_log_normal() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_EXPECTED_NORM_SPARSE_LOG_NORMAL,
        k.n_params == 12,
        k.ret_rank == Rank::Mat2D,
{
    let mut b = KernelBuilder::new(
        KID_EXPECTED_NORM_SPARSE_LOG_NORMAL,
        vec![
            Rank::Vec1D, Rank::Vec1D, Rank::Vec1D,
            Rank::Vec1D, Rank::Vec1D, Rank::Vec1D,
            Rank::Vec1D, Rank::Mat2D,
            Rank::Scalar, Rank::Scalar, Rank::Scalar, Rank::Scalar,
        ],
    );
    let norm_vals = b.param(0);
    let norm_rows = b.param(1);
    let norm_cols = b.param(2);
    let lk_vals = b.param(3);
    let lk_rows = b.param(4);
    let lk_cols = b.param(5);
    let mta = b.param(6);
    let rnorm = b.param(7);
    let nnz_norm = b.param(8);
    let nbinsfull = b.param(9);
    let nproc = b.param(10);
    let nb = b.param(11);

    let gathered = b.gather1d(mta, lk_cols);
    let contribs = b.mul(lk_vals, gathered);
    let logk_sum = b.scatter_add1d(nnz_norm, lk_rows, contribs);
    let scale = b.clipped_exp(logk_sum);
    let scaled_vals = b.mul(norm_vals, scale);
    let norm_mat = b.scatter_add2d(nbinsfull, nproc, norm_rows, norm_cols, scaled_vals);
    let norm_nb = b.slice_head_2d(norm_mat, nb);
    let out = b.mul(norm_nb, rnorm);
    b.finish(out, Rank::Mat2D)
}

/// 4: `expected_norm_sparse_normal(...)`
pub fn build_expected_norm_sparse_normal() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_EXPECTED_NORM_SPARSE_NORMAL,
        k.n_params == 12,
        k.ret_rank == Rank::Mat2D,
{
    let mut b = KernelBuilder::new(
        KID_EXPECTED_NORM_SPARSE_NORMAL,
        vec![
            Rank::Vec1D, Rank::Vec1D, Rank::Vec1D,
            Rank::Vec1D, Rank::Vec1D, Rank::Vec1D,
            Rank::Vec1D, Rank::Mat2D,
            Rank::Scalar, Rank::Scalar, Rank::Scalar, Rank::Scalar,
        ],
    );
    let norm_vals = b.param(0);
    let norm_rows = b.param(1);
    let norm_cols = b.param(2);
    let lk_vals = b.param(3);
    let lk_rows = b.param(4);
    let lk_cols = b.param(5);
    let mta = b.param(6);
    let rnorm = b.param(7);
    let nnz_norm = b.param(8);
    let nbinsfull = b.param(9);
    let nproc = b.param(10);
    let nb = b.param(11);

    let gathered = b.gather1d(mta, lk_cols);
    let contribs = b.mul(lk_vals, gathered);
    let logk_sum = b.scatter_add1d(nnz_norm, lk_rows, contribs);
    let scaled_vals = b.add(norm_vals, logk_sum);
    let norm_mat = b.scatter_add2d(nbinsfull, nproc, norm_rows, norm_cols, scaled_vals);
    let norm_nb = b.slice_head_2d(norm_mat, nb);
    let out = b.mul(norm_nb, rnorm);
    b.finish(out, Rank::Mat2D)
}

// ============================================================================
// Group 2: Data Likelihoods & Nuisance Constraints
// ============================================================================

/// 5: `poisson_saturated_nll(nexp, nobs)` — Cancellation-free Baker-Cousins NLL / 2.
pub fn build_poisson_saturated_nll() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_POISSON_SATURATED_NLL,
        k.n_params == 2,
        k.ret_rank == Rank::Scalar,
{
    proof {
        lemma_bc_taylor_horner_equiv(0);
        lemma_bc_taylor_nonneg(1, 10000);
    }
    let mut b = KernelBuilder::new(KID_POISSON_SATURATED_NLL, vec![Rank::Vec1D, Rank::Vec1D]);
    let nexp = b.param(0);
    let nobs = b.param(1);
    let c0 = b.c(ConstVal::Int(0));
    let c1 = b.c(ConstVal::Int(1));
    let c_min = b.c(ConstVal::MinPos1e300);
    let c_thresh = b.c(ConstVal::TaylorThresh1e4);

    let nexp_pos = b.max(nexp, c_min);
    let pos = b.gt(nobs, c0);
    let n_safe = b.where_(pos, nobs, c1);
    let nexp_for_pos = b.where_(pos, nexp_pos, c1);
    let diff = b.sub(nexp_for_pos, n_safe);
    let u = b.div(diff, n_safe);
    let taylor = emit_bc_taylor_5th(&mut b, u);

    let abs_u = b.abs(u);
    let small = b.lt(abs_u, c_thresh);
    let large = b.not_(small);
    let log_nexp = b.safe_log(nexp_for_pos, large);
    let log_nobs = b.safe_log(n_safe, large);
    let log_ratio = b.sub(log_nexp, log_nobs);
    let n_log_ratio = b.mul(n_safe, log_ratio);
    let exact_pos = b.sub(diff, n_log_ratio);
    let taylor_pos = b.mul(n_safe, taylor);
    let pois_pos = b.where_(small, taylor_pos, exact_pos);
    let per_bin = b.where_(pos, pois_pos, nexp);
    let out = b.sum_all(per_bin);
    b.finish(out, Rank::Scalar)
}

/// 6: `chisq_nll(nexp, nobs, varnobs)`
pub fn build_chisq_nll() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_CHISQ_NLL,
        k.n_params == 3,
        k.ret_rank == Rank::Scalar,
{
    proof {
        lemma_gaussian_and_chisq_nonneg(0, 0, 1);
    }
    let mut b = KernelBuilder::new(KID_CHISQ_NLL, vec![Rank::Vec1D, Rank::Vec1D, Rank::Vec1D]);
    let nexp = b.param(0);
    let nobs = b.param(1);
    let varnobs = b.param(2);
    let c_half = b.c(ConstVal::Rat(1, 2));
    let r = b.sub(nexp, nobs);
    let r2 = b.sq(r);
    let terms = b.div(r2, varnobs);
    let s = b.sum_all(terms);
    let out = b.mul(c_half, s);
    b.finish(out, Rank::Scalar)
}

/// 7: `covariance_nll(nexp, nobs, data_cov_inv)`
pub fn build_covariance_nll() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_COVARIANCE_NLL,
        k.n_params == 3,
        k.ret_rank == Rank::Scalar,
{
    let mut b = KernelBuilder::new(
        KID_COVARIANCE_NLL,
        vec![Rank::Vec1D, Rank::Vec1D, Rank::Mat2D],
    );
    let nexp = b.param(0);
    let nobs = b.param(1);
    let cov_inv = b.param(2);
    let c_half = b.c(ConstVal::Rat(1, 2));
    let r = b.sub(nexp, nobs);
    let quad = b.einsum_quad(r, cov_inv);
    let out = b.mul(c_half, quad);
    b.finish(out, Rank::Scalar)
}

/// 8: `gaussian_constraint_nll(x_phys, x0, cw)`
pub fn build_gaussian_constraint_nll() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_GAUSSIAN_CONSTRAINT_NLL,
        k.n_params == 3,
        k.ret_rank == Rank::Scalar,
{
    proof {
        lemma_gaussian_and_chisq_nonneg(0, 0, 1);
    }
    let mut b = KernelBuilder::new(
        KID_GAUSSIAN_CONSTRAINT_NLL,
        vec![Rank::Vec1D, Rank::Vec1D, Rank::Vec1D],
    );
    let x_phys = b.param(0);
    let x0 = b.param(1);
    let cw = b.param(2);
    let c_half = b.c(ConstVal::Rat(1, 2));
    let dx = b.sub(x_phys, x0);
    let dx2 = b.sq(dx);
    let wdx2 = b.mul(cw, dx2);
    let s = b.sum_all(wdx2);
    let out = b.mul(c_half, s);
    b.finish(out, Rank::Scalar)
}

/// 9: `gaussian_constraint_full_offset(cw)`
pub fn build_gaussian_constraint_full_offset() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_GAUSSIAN_CONSTRAINT_FULL_OFFSET,
        k.n_params == 1,
        k.ret_rank == Rank::Scalar,
{
    let mut b = KernelBuilder::new(KID_GAUSSIAN_CONSTRAINT_FULL_OFFSET, vec![Rank::Vec1D]);
    let cw = b.param(0);
    let c0 = b.c(ConstVal::Int(0));
    let c_half = b.c(ConstVal::Rat(1, 2));
    let c_log2pi = b.c(ConstVal::Log2Pi);
    let con = b.gt(cw, c0);
    let log_cw = b.safe_log(cw, con);
    let diff = b.sub(c_log2pi, log_cw);
    let term = b.mul(c_half, diff);
    let masked = b.where_(con, term, c0);
    let out = b.sum_all(masked);
    b.finish(out, Rank::Scalar)
}

// ============================================================================
// Group 3: Barlow-Beeston Closed-Form Profiles & Constraints
// ============================================================================

/// 10: `solve_quad_eq(a, b, c)`
pub fn build_solve_quad_eq() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_SOLVE_QUAD_EQ,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    proof {
        lemma_solve_quad_eq_root(1, 0, -1, 2);
        lemma_solve_quad_eq_nonneg(1, 0, -1, 2);
    }
    let mut b = KernelBuilder::new(KID_SOLVE_QUAD_EQ, vec![Rank::Any, Rank::Any, Rank::Any]);
    let pa = b.param(0);
    let pb = b.param(1);
    let pc = b.param(2);
    let root = emit_quad_positive_root(&mut b, pa, pb, pc, Rank::Any);
    b.finish(root, Rank::Any)
}

/// 11: `gamma_full_beta(kstat, beta0, den)`
pub fn build_gamma_full_beta() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_GAMMA_FULL_BETA,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(KID_GAMMA_FULL_BETA, vec![Rank::Any, Rank::Any, Rank::Any]);
    let kstat = b.param(0);
    let beta0 = b.param(1);
    let den = b.param(2);
    let c0 = b.c(ConstVal::Int(0));
    let nz = b.ne_(beta0, c0);
    let num = b.mul(kstat, beta0);
    let out = b.safe_div(num, den, nz);
    b.finish(out, Rank::Any)
}

/// 12: `bb_profile_poisson_gamma_lite(n_active_safe, n_zero_var, nobs, kstat, b0, betamask)`
pub fn build_bb_profile_poisson_gamma_lite() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_PROFILE_POISSON_GAMMA_LITE,
        k.n_params == 6,
        k.ret_rank == Rank::Vec1D,
{
    proof {
        lemma_bb_poisson_gamma_lite_kkt(10, 0, 10, 5, 1, 1);
        lemma_bb_poisson_gamma_lite_asimov(10, 0, 5);
    }
    let mut b = KernelBuilder::new(
        KID_BB_PROFILE_POISSON_GAMMA_LITE,
        vec![Rank::Vec1D, Rank::Vec1D, Rank::Vec1D, Rank::Vec1D, Rank::Vec1D, Rank::Vec1D],
    );
    let n_act = b.param(0);
    let n_z = b.param(1);
    let nobs = b.param(2);
    let kstat = b.param(3);
    let b0 = b.param(4);
    let betamask = b.param(5);

    let na_plus_k = b.add(n_act, kstat);
    let abeta = b.mul(n_act, na_plus_k);
    let b0k = b.mul(b0, kstat);
    let nz_minus_nobs = b.sub(n_z, nobs);
    let inner_b = b.sub(nz_minus_nobs, b0k);
    let t1 = b.mul(n_act, inner_b);
    let t2 = b.mul(kstat, n_z);
    let bbeta = b.add(t1, t2);
    let b0knz = b.mul(b0k, n_z);
    let cbeta = b.neg(b0knz);
    let beta_raw = emit_quad_positive_root(&mut b, abeta, bbeta, cbeta, Rank::Vec1D);
    let out = b.where_(betamask, b0, beta_raw);
    b.finish(out, Rank::Vec1D)
}

/// 13: `bb_profile_poisson_normal_mult_lite(...)`
pub fn build_bb_profile_poisson_normal_mult_lite() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_PROFILE_POISSON_NORMAL_MULT_LITE,
        k.n_params == 6,
        k.ret_rank == Rank::Vec1D,
{
    proof {
        lemma_bb_poisson_normal_mult_lite_kkt(10, 0, 10, 5, 1, 1);
        lemma_bb_poisson_normal_mult_lite_asimov(10, 0, 5);
    }
    let mut b = KernelBuilder::new(
        KID_BB_PROFILE_POISSON_NORMAL_MULT_LITE,
        vec![Rank::Vec1D, Rank::Vec1D, Rank::Vec1D, Rank::Vec1D, Rank::Vec1D, Rank::Vec1D],
    );
    let n_act = b.param(0);
    let n_z = b.param(1);
    let nobs = b.param(2);
    let kstat = b.param(3);
    let b0 = b.param(4);
    let betamask = b.param(5);

    let abeta = b.mul(kstat, n_act);
    let na2 = b.sq(n_act);
    let kb0 = b.mul(kstat, b0);
    let kb0na = b.mul(kb0, n_act);
    let knz = b.mul(kstat, n_z);
    let b1 = b.sub(na2, kb0na);
    let bbeta = b.add(b1, knz);
    let nz_m_nobs = b.sub(n_z, nobs);
    let c1 = b.mul(n_act, nz_m_nobs);
    let c2 = b.mul(kb0, n_z);
    let cbeta = b.sub(c1, c2);
    let beta_raw = emit_quad_positive_root(&mut b, abeta, bbeta, cbeta, Rank::Vec1D);
    let out = b.where_(betamask, b0, beta_raw);
    b.finish(out, Rank::Vec1D)
}

/// 14: `bb_profile_poisson_normal_mult_full(...)`
pub fn build_bb_profile_poisson_normal_mult_full() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_PROFILE_POISSON_NORMAL_MULT_FULL,
        k.n_params == 5,
        k.ret_rank == Rank::Mat2D,
{
    let mut b = KernelBuilder::new(
        KID_BB_PROFILE_POISSON_NORMAL_MULT_FULL,
        vec![Rank::Mat2D, Rank::Vec1D, Rank::Mat2D, Rank::Mat2D, Rank::Mat2D],
    );
    let norm_p = b.param(0);
    let nobs = b.param(1);
    let kstat = b.param(2);
    let b0 = b.param(3);
    let betamask = b.param(4);

    let c1 = b.c(ConstVal::Int(1));
    let zeros_n = b.zeros_like(norm_p);
    let norm2 = b.sq(norm_p);
    let norm2_k = b.div(norm2, kstat);
    let n2kstat = b.where_(betamask, zeros_n, norm2_k);
    let b0_norm = b.mul(b0, norm_p);
    let p_inner = b.sub(n2kstat, b0_norm);
    let pbeta = b.sum_last_2d(p_inner);
    let n2k_sum = b.sum_last_2d(n2kstat);
    let neg_nobs = b.neg(nobs);
    let qbeta = b.mul(neg_nobs, n2k_sum);
    let nbeta = emit_quad_positive_root(&mut b, c1, pbeta, qbeta, Rank::Vec1D);
    let c0 = b.c(ConstVal::Int(0));
    let nbeta_pos = b.gt(nbeta, c0);
    let nobs_pos = b.gt(nobs, c0);
    let ratio_raw = b.safe_div(nobs, nbeta, nbeta_pos);
    let ratio_pos = b.where_(nbeta_pos, ratio_raw, c0);
    let ratio = b.where_(nobs_pos, ratio_pos, c0);
    let r_m1 = b.sub(ratio, c1);
    let r_m1_2d = b.expand_last_1d(r_m1);
    let step_num = b.mul(r_m1_2d, norm_p);
    let step = b.div(step_num, kstat);
    let beta_raw = b.add(b0, step);
    let out = b.where_(betamask, b0, beta_raw);
    b.finish(out, Rank::Mat2D)
}

/// 15: `bb_profile_poisson_normal_add_lite(...)`
pub fn build_bb_profile_poisson_normal_add_lite() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_PROFILE_POISSON_NORMAL_ADD_LITE,
        k.n_params == 5,
        k.ret_rank == Rank::Vec1D,
{
    proof {
        lemma_bb_poisson_normal_add_lite_kkt(10, 10, 2, 0, 0);
        lemma_bb_poisson_normal_add_lite_asimov(10, 2);
    }
    let mut b = KernelBuilder::new(
        KID_BB_PROFILE_POISSON_NORMAL_ADD_LITE,
        vec![Rank::Vec1D, Rank::Vec1D, Rank::Vec1D, Rank::Vec1D, Rank::Vec1D],
    );
    let nexp_p = b.param(0);
    let nobs = b.param(1);
    let sbeta = b.param(2);
    let varbeta = b.param(3);
    let b0 = b.param(4);

    let c0 = b.c(ConstVal::Int(0));
    let ones_s = b.ones_like(sbeta);
    let is_zero = b.eq_(varbeta, c0);
    let abeta = b.where_(is_zero, ones_s, sbeta);
    let sb0 = b.mul(sbeta, b0);
    let v_plus_n = b.add(varbeta, nexp_p);
    let bbeta = b.sub(v_plus_n, sb0);
    let diff = b.sub(nexp_p, nobs);
    let c1 = b.mul(sbeta, diff);
    let c2 = b.mul(nexp_p, b0);
    let cbeta = b.sub(c1, c2);
    let beta_raw = emit_quad_positive_root(&mut b, abeta, bbeta, cbeta, Rank::Vec1D);
    let out = b.where_(is_zero, b0, beta_raw);
    b.finish(out, Rank::Vec1D)
}

/// 16: `bb_profile_poisson_normal_add_full(...)`
pub fn build_bb_profile_poisson_normal_add_full() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_PROFILE_POISSON_NORMAL_ADD_FULL,
        k.n_params == 5,
        k.ret_rank == Rank::Mat2D,
{
    let mut b = KernelBuilder::new(
        KID_BB_PROFILE_POISSON_NORMAL_ADD_FULL,
        vec![Rank::Mat2D, Rank::Vec1D, Rank::Mat2D, Rank::Mat2D, Rank::Mat2D],
    );
    let norm_p = b.param(0);
    let nobs = b.param(1);
    let sbeta = b.param(2);
    let varbeta = b.param(3);
    let b0 = b.param(4);

    let c1 = b.c(ConstVal::Int(1));
    let var_sum = b.sum_last_2d(varbeta);
    let neg_nobs = b.neg(nobs);
    let qbeta = b.mul(neg_nobs, var_sum);
    let sb0 = b.mul(sbeta, b0);
    let p1 = b.sub(varbeta, sb0);
    let p2 = b.sub(p1, norm_p);
    let pbeta = b.sum_last_2d(p2);
    let nbeta = emit_quad_positive_root(&mut b, c1, pbeta, qbeta, Rank::Vec1D);
    let c0 = b.c(ConstVal::Int(0));
    let nbeta_pos = b.gt(nbeta, c0);
    let nobs_pos = b.gt(nobs, c0);
    let ratio_raw = b.safe_div(nobs, nbeta, nbeta_pos);
    let ratio_pos = b.where_(nbeta_pos, ratio_raw, c0);
    let ratio = b.where_(nobs_pos, ratio_pos, c0);
    let r_m1 = b.sub(ratio, c1);
    let r_m1_2d = b.expand_last_1d(r_m1);
    let step = b.mul(r_m1_2d, sbeta);
    let out = b.add(b0, step);
    b.finish(out, Rank::Mat2D)
}

/// 17: `bb_profile_chisq_gamma_lite(...)`
pub fn build_bb_profile_chisq_gamma_lite() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_PROFILE_CHISQ_GAMMA_LITE,
        k.n_params == 7,
        k.ret_rank == Rank::Vec1D,
{
    proof {
        lemma_bb_chisq_gamma_lite_kkt(10, 0, 10, 4, 5, 1, 1);
        lemma_bb_chisq_gamma_lite_asimov(10, 0, 4, 5);
    }
    let mut b = KernelBuilder::new(
        KID_BB_PROFILE_CHISQ_GAMMA_LITE,
        vec![
            Rank::Vec1D, Rank::Vec1D, Rank::Vec1D, Rank::Vec1D,
            Rank::Vec1D, Rank::Vec1D, Rank::Vec1D,
        ],
    );
    let n_act = b.param(0);
    let n_z = b.param(1);
    let nobs = b.param(2);
    let varnobs = b.param(3);
    let kstat = b.param(4);
    let b0 = b.param(5);
    let betamask = b.param(6);

    let abeta = b.sq(n_act);
    let kv = b.mul(kstat, varnobs);
    let nz_m_nobs = b.sub(n_z, nobs);
    let term2 = b.mul(nz_m_nobs, n_act);
    let bbeta = b.add(kv, term2);
    let kvb0 = b.mul(kv, b0);
    let cbeta = b.neg(kvb0);
    let beta_raw = emit_quad_positive_root(&mut b, abeta, bbeta, cbeta, Rank::Vec1D);
    let out = b.where_(betamask, b0, beta_raw);
    b.finish(out, Rank::Vec1D)
}

/// 18: `bb_profile_chisq_normal_mult_lite(...)`
pub fn build_bb_profile_chisq_normal_mult_lite() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_PROFILE_CHISQ_NORMAL_MULT_LITE,
        k.n_params == 7,
        k.ret_rank == Rank::Vec1D,
{
    proof {
        lemma_bb_chisq_normal_mult_lite_kkt(10, 0, 10, 4, 5, 1);
        lemma_bb_chisq_normal_mult_lite_asimov(10, 0, 4, 5);
    }
    let mut b = KernelBuilder::new(
        KID_BB_PROFILE_CHISQ_NORMAL_MULT_LITE,
        vec![
            Rank::Vec1D, Rank::Vec1D, Rank::Vec1D, Rank::Vec1D,
            Rank::Vec1D, Rank::Vec1D, Rank::Vec1D,
        ],
    );
    let n_act = b.param(0);
    let n_z = b.param(1);
    let nobs = b.param(2);
    let varnobs = b.param(3);
    let kstat = b.param(4);
    let b0 = b.param(5);
    let betamask = b.param(6);

    let diff = b.sub(nobs, n_z);
    let t1 = b.mul(diff, n_act);
    let t1_v = b.div(t1, varnobs);
    let kb0 = b.mul(kstat, b0);
    let num = b.add(t1_v, kb0);
    let na2 = b.sq(n_act);
    let na2_v = b.div(na2, varnobs);
    let den = b.add(kstat, na2_v);
    let beta_raw = b.div(num, den);
    let out = b.where_(betamask, b0, beta_raw);
    b.finish(out, Rank::Vec1D)
}

/// 19: `bb_profile_chisq_normal_mult_full(...)`
pub fn build_bb_profile_chisq_normal_mult_full() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_PROFILE_CHISQ_NORMAL_MULT_FULL,
        k.n_params == 6,
        k.ret_rank == Rank::Mat2D,
{
    proof {
        lemma_bb_chisq_normal_mult_full_schur(10, 4, 2, 10);
    }
    let mut b = KernelBuilder::new(
        KID_BB_PROFILE_CHISQ_NORMAL_MULT_FULL,
        vec![Rank::Mat2D, Rank::Vec1D, Rank::Vec1D, Rank::Mat2D, Rank::Mat2D, Rank::Mat2D],
    );
    let norm_p = b.param(0);
    let nobs = b.param(1);
    let varnobs = b.param(2);
    let kstat = b.param(3);
    let b0 = b.param(4);
    let betamask = b.param(5);

    let c1 = b.c(ConstVal::Int(1));
    let zeros_n = b.zeros_like(norm_p);
    let norm2 = b.sq(norm_p);
    let norm2_k = b.div(norm2, kstat);
    let n2kstat = b.where_(betamask, zeros_n, norm2_k);
    let n2k_sum = b.sum_last_2d(n2kstat);
    let nobs_v = b.div(nobs, varnobs);
    let t1 = b.mul(nobs_v, n2k_sum);
    let nb0 = b.mul(norm_p, b0);
    let t2 = b.sum_last_2d(nb0);
    let num = b.add(t1, t2);
    let n2k_v = b.div(n2k_sum, varnobs);
    let den = b.add(c1, n2k_v);
    let nbeta = b.div(num, den);
    let res = b.sub(nobs, nbeta);
    let res_v = b.div(res, varnobs);
    let res_v_2d = b.expand_last_1d(res_v);
    let step_num = b.mul(res_v_2d, norm_p);
    let step = b.div(step_num, kstat);
    let beta_raw = b.add(b0, step);
    let out = b.where_(betamask, b0, beta_raw);
    b.finish(out, Rank::Mat2D)
}

/// 20: `bb_profile_chisq_normal_add_lite(...)`
pub fn build_bb_profile_chisq_normal_add_lite() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_PROFILE_CHISQ_NORMAL_ADD_LITE,
        k.n_params == 6,
        k.ret_rank == Rank::Vec1D,
{
    proof {
        lemma_bb_chisq_normal_add_lite_kkt(10, 10, 4, 2, 0);
        lemma_bb_chisq_normal_add_lite_asimov(10, 4, 2);
    }
    let mut b = KernelBuilder::new(
        KID_BB_PROFILE_CHISQ_NORMAL_ADD_LITE,
        vec![Rank::Vec1D, Rank::Vec1D, Rank::Vec1D, Rank::Vec1D, Rank::Vec1D, Rank::Vec1D],
    );
    let nexp_p = b.param(0);
    let nobs = b.param(1);
    let varnobs = b.param(2);
    let sbeta = b.param(3);
    let varbeta = b.param(4);
    let b0 = b.param(5);

    let diff = b.sub(nobs, nexp_p);
    let t1 = b.mul(sbeta, diff);
    let t2 = b.mul(varnobs, b0);
    let num = b.add(t1, t2);
    let den = b.add(varnobs, varbeta);
    let out = b.div(num, den);
    b.finish(out, Rank::Vec1D)
}

/// 21: `bb_profile_chisq_normal_add_full(...)`
pub fn build_bb_profile_chisq_normal_add_full() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_PROFILE_CHISQ_NORMAL_ADD_FULL,
        k.n_params == 6,
        k.ret_rank == Rank::Mat2D,
{
    proof {
        lemma_bb_chisq_normal_add_full_schur(10, 10, 4, 2, 0);
    }
    let mut b = KernelBuilder::new(
        KID_BB_PROFILE_CHISQ_NORMAL_ADD_FULL,
        vec![Rank::Vec1D, Rank::Vec1D, Rank::Vec1D, Rank::Mat2D, Rank::Mat2D, Rank::Mat2D],
    );
    let nexp_p = b.param(0);
    let nobs = b.param(1);
    let varnobs = b.param(2);
    let sbeta = b.param(3);
    let varbeta = b.param(4);
    let b0 = b.param(5);

    let c1 = b.c(ConstVal::Int(1));
    let var_sum = b.sum_last_2d(varbeta);
    let sb0 = b.mul(sbeta, b0);
    let t1 = b.sum_last_2d(sb0);
    let var_v = b.div(var_sum, varnobs);
    let diff = b.sub(nobs, nexp_p);
    let t2 = b.mul(var_v, diff);
    let num = b.add(t1, t2);
    let den = b.add(c1, var_v);
    let nbeta = b.div(num, den);
    let tot = b.add(nexp_p, nbeta);
    let res = b.sub(tot, nobs);
    let res_v = b.div(res, varnobs);
    let res_v_2d = b.expand_last_1d(res_v);
    let step = b.mul(sbeta, res_v_2d);
    let out = b.sub(b0, step);
    b.finish(out, Rank::Mat2D)
}

/// 22: `bb_lbeta_gamma_reduced(beta, b0, lb0, kstat)`
pub fn build_bb_lbeta_gamma_reduced() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_LBETA_GAMMA_REDUCED,
        k.n_params == 4,
        k.ret_rank == Rank::Scalar,
{
    let mut b = KernelBuilder::new(
        KID_BB_LBETA_GAMMA_REDUCED,
        vec![Rank::Any, Rank::Any, Rank::Any, Rank::Any],
    );
    let beta = b.param(0);
    let b0 = b.param(1);
    let lb0 = b.param(2);
    let kstat = b.param(3);

    let c0 = b.c(ConstVal::Int(0));
    let nz = b.ne_(b0, c0);
    let logbeta = b.safe_log(beta, nz);
    let dlog = b.sub(logbeta, lb0);
    let kb0 = b.mul(kstat, b0);
    let t1_pos = b.mul(kb0, dlog);
    let db = b.sub(beta, b0);
    let t2 = b.mul(kstat, db);
    let per = b.sub(t2, t1_pos);
    let out = b.sum_all(per);
    b.finish(out, Rank::Scalar)
}

/// 23: `bb_lbeta_normal_mult(beta, b0, kstat, betamask)`
pub fn build_bb_lbeta_normal_mult() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_LBETA_NORMAL_MULT,
        k.n_params == 4,
        k.ret_rank == Rank::Scalar,
{
    proof {
        lemma_gaussian_and_chisq_nonneg(1, 1, 5);
    }
    let mut b = KernelBuilder::new(
        KID_BB_LBETA_NORMAL_MULT,
        vec![Rank::Any, Rank::Any, Rank::Any, Rank::Any],
    );
    let beta = b.param(0);
    let b0 = b.param(1);
    let kstat = b.param(2);
    let betamask = b.param(3);

    let c_half = b.c(ConstVal::Rat(1, 2));
    let zeros_b = b.zeros_like(beta);
    let db = b.sub(beta, b0);
    let db2 = b.sq(db);
    let half_db2 = b.mul(c_half, db2);
    let val = b.mul(half_db2, kstat);
    let per = b.where_(betamask, zeros_b, val);
    let out = b.sum_all(per);
    b.finish(out, Rank::Scalar)
}

/// 24: `bb_lbeta_normal_add_reduced(beta, b0)`
pub fn build_bb_lbeta_normal_add_reduced() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_LBETA_NORMAL_ADD_REDUCED,
        k.n_params == 2,
        k.ret_rank == Rank::Scalar,
{
    proof {
        lemma_gaussian_and_chisq_nonneg(0, 0, 1);
    }
    let mut b = KernelBuilder::new(KID_BB_LBETA_NORMAL_ADD_REDUCED, vec![Rank::Any, Rank::Any]);
    let beta = b.param(0);
    let b0 = b.param(1);
    let c_half = b.c(ConstVal::Rat(1, 2));
    let db = b.sub(beta, b0);
    let db2 = b.sq(db);
    let per = b.mul(c_half, db2);
    let out = b.sum_all(per);
    b.finish(out, Rank::Scalar)
}

// ============================================================================
// Group 4: Post-Fit Global Impacts
// ============================================================================

/// 25: `global_impacts_x0(cov_t_systs, cw_s)`
pub fn build_global_impacts_x0() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_GLOBAL_IMPACTS_X0,
        k.n_params == 2,
        k.ret_rank == Rank::Mat2D,
{
    let mut b = KernelBuilder::new(KID_GLOBAL_IMPACTS_X0, vec![Rank::Mat2D, Rank::Vec1D]);
    let cov_t_systs = b.param(0);
    let cw_s = b.param(1);
    let c0 = b.c(ConstVal::Int(0));
    let cw_pos = b.max(cw_s, c0);
    let sqrt_cw = b.sqrt_safe(cw_pos);
    let out = b.mul(cov_t_systs, sqrt_cw);
    b.finish(out, Rank::Mat2D)
}

/// 26: `global_impacts_data_stat_rem(var_tot, cov_t, cw, var_bb)`
pub fn build_global_impacts_data_stat_rem() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_GLOBAL_IMPACTS_DATA_STAT_REM,
        k.n_params == 4,
        k.ret_rank == Rank::Vec1D,
{
    proof {
        lemma_clamped_remainder_nonneg(10, 6, 5);
    }
    let mut b = KernelBuilder::new(
        KID_GLOBAL_IMPACTS_DATA_STAT_REM,
        vec![Rank::Vec1D, Rank::Mat2D, Rank::Vec1D, Rank::Vec1D],
    );
    let var_tot = b.param(0);
    let cov_t = b.param(1);
    let cw = b.param(2);
    let var_bb = b.param(3);

    let c0 = b.c(ConstVal::Int(0));
    let cov2 = b.sq(cov_t);
    let cov2_cw = b.mul(cov2, cw);
    let var_x0 = b.sum_last_2d(cov2_cw);
    let r1 = b.sub(var_tot, var_x0);
    let rem = b.sub(r1, var_bb);
    let clamped = b.max(rem, c0);
    let out = b.sqrt_safe(clamped);
    b.finish(out, Rank::Vec1D)
}

// ============================================================================
// Group 5: Parametric Models (`param_models.py`)
// ============================================================================

/// 27: `shared_mu_scale(r, mask)` — `1 + (r - 1) * mask`.
pub fn build_shared_mu_scale() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_SHARED_MU_SCALE,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    proof { lemma_shared_mu_and_mixture_identities(2, 1); }
    let mut b = KernelBuilder::new(KID_SHARED_MU_SCALE, vec![Rank::Any, Rank::Any]);
    let r = b.param(0);
    let mask = b.param(1);
    let c1 = b.c(ConstVal::Int(1));
    let rm1 = b.sub(r, c1);
    let prod = b.mul(rm1, mask);
    let out = b.add(c1, prod);
    b.finish(out, Rank::Any)
}

/// 28: `mixture_weights(param)` — `concat([param, 1 - param])`.
pub fn build_mixture_weights() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_MIXTURE_WEIGHTS,
        k.n_params == 1,
        k.ret_rank == Rank::Vec1D,
{
    proof { lemma_shared_mu_and_mixture_identities(1, 0); }
    let mut b = KernelBuilder::new(KID_MIXTURE_WEIGHTS, vec![Rank::Vec1D]);
    let param = b.param(0);
    let c1 = b.c(ConstVal::Int(1));
    let comp = b.sub(c1, param);
    let out = b.concat0(param, comp);
    b.finish(out, Rank::Vec1D)
}

/// 29: `axis_coord_unit(centers, x_lo, x_hi)` — `(centers - x_lo) / max(x_hi - x_lo, 1e-6)`.
pub fn build_axis_coord_unit() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_AXIS_COORD_UNIT,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    proof { lemma_axis_coords_endpoints(0, 10); }
    let mut b = KernelBuilder::new(KID_AXIS_COORD_UNIT, vec![Rank::Any, Rank::Any, Rank::Any]);
    let centers = b.param(0);
    let x_lo = b.param(1);
    let x_hi = b.param(2);
    let c_floor = b.c(ConstVal::Floor1e6);
    let span_raw = b.sub(x_hi, x_lo);
    let span = b.max(span_raw, c_floor);
    let num = b.sub(centers, x_lo);
    let out = b.div(num, span);
    b.finish(out, Rank::Any)
}

/// 30: `axis_coord_sym(centers, x_lo, x_hi)` — affine map `[x_lo, x_hi] -> [-1, 1]`.
pub fn build_axis_coord_sym() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_AXIS_COORD_SYM,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    proof { lemma_axis_coords_endpoints(0, 10); }
    let mut b = KernelBuilder::new(KID_AXIS_COORD_SYM, vec![Rank::Any, Rank::Any, Rank::Any]);
    let centers = b.param(0);
    let x_lo = b.param(1);
    let x_hi = b.param(2);
    let c0 = b.c(ConstVal::Int(0));
    let c1 = b.c(ConstVal::Int(1));
    let c2 = b.c(ConstVal::Int(2));
    let span = b.sub(x_hi, x_lo);
    let pos = b.gt(span, c0);
    let num = b.sub(centers, x_lo);
    let two_num = b.mul(c2, num);
    let frac = b.safe_div(two_num, span, pos);
    let sym = b.sub(frac, c1);
    let out = b.where_(pos, sym, c0);
    b.finish(out, Rank::Any)
}

/// 31: `axis_exp_eval(ln_ampl, slope, x_m)` — `exp(clip(ln_ampl + slope * x_m, -500, 500))`.
pub fn build_axis_exp_eval() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_AXIS_EXP_EVAL,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(KID_AXIS_EXP_EVAL, vec![Rank::Any, Rank::Any, Rank::Any]);
    let ln_ampl = b.param(0);
    let slope = b.param(1);
    let x_m = b.param(2);
    let prod = b.mul(slope, x_m);
    let expo = b.add(ln_ampl, prod);
    let out = b.clipped_exp(expo);
    b.finish(out, Rank::Any)
}

/// 32: `axis_exp_poly_accum(acc, coeff, basis)` — `acc + coeff * basis`.
pub fn build_axis_exp_poly_accum() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_AXIS_EXP_POLY_ACCUM,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(KID_AXIS_EXP_POLY_ACCUM, vec![Rank::Any, Rank::Any, Rank::Any]);
    let acc = b.param(0);
    let coeff = b.param(1);
    let basis = b.param(2);
    let term = b.mul(coeff, basis);
    let out = b.add(acc, term);
    b.finish(out, Rank::Any)
}

/// 33: `axis_exp_poly_rate(expo)` — `exp(clip(expo, -500, 500))`.
pub fn build_axis_exp_poly_rate() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_AXIS_EXP_POLY_RATE,
        k.n_params == 1,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(KID_AXIS_EXP_POLY_RATE, vec![Rank::Any]);
    let expo = b.param(0);
    let out = b.clipped_exp(expo);
    b.finish(out, Rank::Any)
}

/// 34: `axis_bernstein_eval(raw_c0, raw_c1, x_m)` — `softplus(c0)*(1-x) + softplus(c1)*x`.
pub fn build_axis_bernstein_eval() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_AXIS_BERNSTEIN_EVAL,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    proof { lemma_bernstein_convex_hull(2, 5, 3, 10); }
    let mut b = KernelBuilder::new(KID_AXIS_BERNSTEIN_EVAL, vec![Rank::Any, Rank::Any, Rank::Any]);
    let raw_c0 = b.param(0);
    let raw_c1 = b.param(1);
    let x_m = b.param(2);
    let c1_const = b.c(ConstVal::Int(1));
    let c0 = b.softplus(raw_c0);
    let c1 = b.softplus(raw_c1);
    let omx = b.sub(c1_const, x_m);
    let t0 = b.mul(c0, omx);
    let t1 = b.mul(c1, x_m);
    let out = b.add(t0, t1);
    b.finish(out, Rank::Any)
}

/// 35: `chebyshev_recurrence_step(x_coord, t_prev1, t_prev2)` — `2 * x * T_{k-1} - T_{k-2}`.
pub fn build_chebyshev_recurrence_step() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_CHEBYSHEV_RECURRENCE_STEP,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    proof { lemma_chebyshev_recurrence_identities(1); }
    let mut b = KernelBuilder::new(
        KID_CHEBYSHEV_RECURRENCE_STEP,
        vec![Rank::Any, Rank::Any, Rank::Any],
    );
    let x_coord = b.param(0);
    let t_prev1 = b.param(1);
    let t_prev2 = b.param(2);
    let c2 = b.c(ConstVal::Int(2));
    let two_x = b.mul(c2, x_coord);
    let prod = b.mul(two_x, t_prev1);
    let out = b.sub(prod, t_prev2);
    b.finish(out, Rank::Any)
}

/// 36: `gram_schmidt_project_step(v_vec, u_vec)` — `v - (v·u / safe(u·u)) * u`.
pub fn build_gram_schmidt_project_step() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_GRAM_SCHMIDT_PROJECT_STEP,
        k.n_params == 2,
        k.ret_rank == Rank::Vec1D,
{
    proof { lemma_gram_schmidt_orthogonality(1, 2, 3, 4); }
    let mut b = KernelBuilder::new(KID_GRAM_SCHMIDT_PROJECT_STEP, vec![Rank::Vec1D, Rank::Vec1D]);
    let v_vec = b.param(0);
    let u_vec = b.param(1);
    let c0 = b.c(ConstVal::Int(0));
    let vu_elem = b.mul(v_vec, u_vec);
    let vu = b.sum_all(vu_elem);
    let uu_elem = b.mul(u_vec, u_vec);
    let uu = b.sum_all(uu_elem);
    let pos = b.gt(uu, c0);
    let coeff = b.safe_div(vu, uu, pos);
    let proj = b.mul(coeff, u_vec);
    let out = b.sub(v_vec, proj);
    b.finish(out, Rank::Vec1D)
}

/// 37: `abcd_predict_d(a, b, c)` — `a * c / where(b == 0, 1e-10, b)`.
pub fn build_abcd_predict_d() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_ABCD_PREDICT_D,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    proof { lemma_abcd_and_extended_abcd_identities(2, 3, 4, 1, 1); }
    let mut b = KernelBuilder::new(KID_ABCD_PREDICT_D, vec![Rank::Any, Rank::Any, Rank::Any]);
    let pa = b.param(0);
    let pb = b.param(1);
    let pc = b.param(2);
    let c0 = b.c(ConstVal::Int(0));
    let c_eps = b.c(ConstVal::Floor1e10);
    let is_zero = b.eq_(pb, c0);
    let b_safe = b.where_(is_zero, c_eps, pb);
    let num = b.mul(pa, pc);
    let out = b.div(num, b_safe);
    b.finish(out, Rank::Any)
}

/// 38: `abcd_mc_factor_d(mc_a, mc_b, mc_c, mc_d)`.
pub fn build_abcd_mc_factor_d() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_ABCD_MC_FACTOR_D,
        k.n_params == 4,
        k.ret_rank == Rank::Any,
{
    proof { lemma_abcd_and_extended_abcd_identities(2, 3, 4, 1, 1); }
    let mut b = KernelBuilder::new(
        KID_ABCD_MC_FACTOR_D,
        vec![Rank::Any, Rank::Any, Rank::Any, Rank::Any],
    );
    let mc_a = b.param(0);
    let mc_b = b.param(1);
    let mc_c = b.param(2);
    let mc_d = b.param(3);
    let c0 = b.c(ConstVal::Int(0));
    let c1 = b.c(ConstVal::Int(1));
    let bz = b.eq_(mc_b, c0);
    let dz = b.eq_(mc_d, c0);
    let b_safe = b.where_(bz, c1, mc_b);
    let d_safe = b.where_(dz, c1, mc_d);
    let num = b.mul(mc_a, mc_c);
    let den = b.mul(b_safe, d_safe);
    let out = b.div(num, den);
    b.finish(out, Rank::Any)
}

/// 39: `extended_abcd_predict_d(a, b, c, ax, bx)`.
pub fn build_extended_abcd_predict_d() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_EXTENDED_ABCD_PREDICT_D,
        k.n_params == 5,
        k.ret_rank == Rank::Any,
{
    proof { lemma_abcd_and_extended_abcd_identities(2, 3, 4, 5, 6); }
    let mut b = KernelBuilder::new(
        KID_EXTENDED_ABCD_PREDICT_D,
        vec![Rank::Any, Rank::Any, Rank::Any, Rank::Any, Rank::Any],
    );
    let pa = b.param(0);
    let pb = b.param(1);
    let pc = b.param(2);
    let pax = b.param(3);
    let pbx = b.param(4);
    let c0 = b.c(ConstVal::Int(0));
    let c_eps = b.c(ConstVal::Floor1e10);
    let az = b.eq_(pa, c0);
    let bxz = b.eq_(pbx, c0);
    let a_safe = b.where_(az, c_eps, pa);
    let bx_safe = b.where_(bxz, c_eps, pbx);
    let b2 = b.sq(pb);
    let a2 = b.sq(a_safe);
    let c_ax = b.mul(pc, pax);
    let num = b.mul(c_ax, b2);
    let den = b.mul(bx_safe, a2);
    let out = b.div(num, den);
    b.finish(out, Rank::Any)
}

/// 40: `extended_abcd_mc_factor_d(mc_a, mc_b, mc_c, mc_d, mc_ax, mc_bx)`.
pub fn build_extended_abcd_mc_factor_d() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_EXTENDED_ABCD_MC_FACTOR_D,
        k.n_params == 6,
        k.ret_rank == Rank::Any,
{
    proof { lemma_abcd_and_extended_abcd_identities(2, 3, 4, 5, 6); }
    let mut b = KernelBuilder::new(
        KID_EXTENDED_ABCD_MC_FACTOR_D,
        vec![Rank::Any, Rank::Any, Rank::Any, Rank::Any, Rank::Any, Rank::Any],
    );
    let mc_a = b.param(0);
    let mc_b = b.param(1);
    let mc_c = b.param(2);
    let mc_d = b.param(3);
    let mc_ax = b.param(4);
    let mc_bx = b.param(5);
    let c0 = b.c(ConstVal::Int(0));
    let c1 = b.c(ConstVal::Int(1));
    let az = b.eq_(mc_a, c0);
    let bxz = b.eq_(mc_bx, c0);
    let dz = b.eq_(mc_d, c0);
    let a_safe = b.where_(az, c1, mc_a);
    let bx_safe = b.where_(bxz, c1, mc_bx);
    let d_safe = b.where_(dz, c1, mc_d);
    let b2 = b.sq(mc_b);
    let a2 = b.sq(a_safe);
    let c_ax = b.mul(mc_c, mc_ax);
    let num = b.mul(c_ax, b2);
    let bx_a2 = b.mul(bx_safe, a2);
    let den = b.mul(bx_a2, d_safe);
    let out = b.div(num, den);
    b.finish(out, Rank::Any)
}

/// 41: `smooth_abcd_exp_eval(params_mat, basis_mat)` — `exp(clip(params_mat @ basis_mat, -500, 500))`.
pub fn build_smooth_abcd_exp_eval() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_SMOOTH_ABCD_EXP_EVAL,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(KID_SMOOTH_ABCD_EXP_EVAL, vec![Rank::Any, Rank::Any]);
    let params_mat = b.param(0);
    let basis_mat = b.param(1);
    let expo = b.matmul_any(params_mat, basis_mat);
    let out = b.clipped_exp(expo);
    b.finish(out, Rank::Any)
}

// ============================================================================
// Group 6: Analytical Hessian, Hinge Derivatives & Likelihood Weights
// ============================================================================

/// 42: `rabbit_half_hinge_d1(theta)` — exact C^1 derivative `f'(theta)` of `RabbitHalf` hinge.
pub fn build_rabbit_half_hinge_d1() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_RABBIT_HALF_HINGE_D1,
        k.n_params == 1,
        k.ret_rank == Rank::Vec1D,
{
    proof { lemma_rabbit_half_hinge_d1_d2_c2(1); }
    let mut b = KernelBuilder::new(KID_RABBIT_HALF_HINGE_D1, vec![Rank::Vec1D]);
    let theta = b.param(0);
    let c0 = b.c(ConstVal::Int(0));
    let c1 = b.c(ConstVal::Int(1));
    let cm1 = b.c(ConstVal::Int(-1));
    let chalf = b.c(ConstVal::Rat(1, 2));
    let c75 = b.c(ConstVal::Rat(15, 2));
    let cm40 = b.c(ConstVal::Int(-40));
    let c72 = b.c(ConstVal::Int(72));

    let abs_t = b.abs(theta);
    let in_mid = b.lt(abs_t, chalf);
    let t2 = b.mul(theta, theta);
    let p1 = b.mul(c72, t2);
    let p2 = b.add(cm40, p1);
    let p3 = b.mul(t2, p2);
    let p4 = b.add(c75, p3);
    let fp_mid = b.mul(theta, p4);
    let ge0 = b.ge(theta, c0);
    let fp_out = b.where_(ge0, c1, cm1);
    let out = b.where_(in_mid, fp_mid, fp_out);
    b.finish(out, Rank::Vec1D)
}

/// 43: `rabbit_half_hinge_d2(theta)` — exact C^2 2nd derivative `f''(theta)` of `RabbitHalf` hinge.
pub fn build_rabbit_half_hinge_d2() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_RABBIT_HALF_HINGE_D2,
        k.n_params == 1,
        k.ret_rank == Rank::Vec1D,
{
    proof { lemma_rabbit_half_hinge_d1_d2_c2(1); }
    let mut b = KernelBuilder::new(KID_RABBIT_HALF_HINGE_D2, vec![Rank::Vec1D]);
    let theta = b.param(0);
    let c0 = b.c(ConstVal::Int(0));
    let chalf = b.c(ConstVal::Rat(1, 2));
    let c75 = b.c(ConstVal::Rat(15, 2));
    let cm120 = b.c(ConstVal::Int(-120));
    let c360 = b.c(ConstVal::Int(360));

    let abs_t = b.abs(theta);
    let in_mid = b.lt(abs_t, chalf);
    let t2 = b.mul(theta, theta);
    let p1 = b.mul(c360, t2);
    let p2 = b.add(cm120, p1);
    let p3 = b.mul(t2, p2);
    let fpp_mid = b.add(c75, p3);
    let out = b.where_(in_mid, fpp_mid, c0);
    b.finish(out, Rank::Vec1D)
}

/// 44: `direct_hessian_log_normal_q(norm_obs, eta)`.
pub fn build_direct_hessian_log_normal_q() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_DIRECT_HESSIAN_LOG_NORMAL_Q,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(KID_DIRECT_HESSIAN_LOG_NORMAL_Q, vec![Rank::Any, Rank::Any]);
    let norm_obs = b.param(0);
    let eta = b.param(1);
    let scale = b.clipped_exp(eta);
    let out = b.mul(norm_obs, scale);
    b.finish(out, Rank::Any)
}

/// 45: `direct_hessian_log_normal_dq(q, eta)`.
pub fn build_direct_hessian_log_normal_dq() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_DIRECT_HESSIAN_LOG_NORMAL_DQ,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(KID_DIRECT_HESSIAN_LOG_NORMAL_DQ, vec![Rank::Any, Rank::Any]);
    let q = b.param(0);
    let eta = b.param(1);
    let c0 = b.c(ConstVal::Int(0));
    let lo = b.c(ConstVal::NegExpClip500);
    let hi = b.c(ConstVal::ExpClip500);
    let gt_lo = b.gt(eta, lo);
    let lt_hi = b.lt(eta, hi);
    let in_clip = b.and_(gt_lo, lt_hi);
    let out = b.where_(in_clip, q, c0);
    b.finish(out, Rank::Any)
}

/// 46: `direct_hessian_prior_grad(grad_phys, x_phys, x0, cw)`.
pub fn build_direct_hessian_prior_grad() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_DIRECT_HESSIAN_PRIOR_GRAD,
        k.n_params == 4,
        k.ret_rank == Rank::Vec1D,
{
    let mut b = KernelBuilder::new(
        KID_DIRECT_HESSIAN_PRIOR_GRAD,
        vec![Rank::Vec1D, Rank::Vec1D, Rank::Vec1D, Rank::Vec1D],
    );
    let grad_phys = b.param(0);
    let x_phys = b.param(1);
    let x0 = b.param(2);
    let cw = b.param(3);
    let dx = b.sub(x_phys, x0);
    let prior_g = b.mul(cw, dx);
    let out = b.add(grad_phys, prior_g);
    b.finish(out, Rank::Vec1D)
}

/// 47: `direct_hessian_chain_grad(phi_d1, grad_phys)`.
pub fn build_direct_hessian_chain_grad() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_DIRECT_HESSIAN_CHAIN_GRAD,
        k.n_params == 2,
        k.ret_rank == Rank::Vec1D,
{
    let mut b = KernelBuilder::new(
        KID_DIRECT_HESSIAN_CHAIN_GRAD,
        vec![Rank::Vec1D, Rank::Vec1D],
    );
    let phi_d1 = b.param(0);
    let grad_phys = b.param(1);
    let out = b.mul(phi_d1, grad_phys);
    b.finish(out, Rank::Vec1D)
}

/// 48: `direct_hessian_chain_hess(phi_d1, hess_phys)`.
pub fn build_direct_hessian_chain_hess() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_DIRECT_HESSIAN_CHAIN_HESS,
        k.n_params == 2,
        k.ret_rank == Rank::Mat2D,
{
    let mut b = KernelBuilder::new(
        KID_DIRECT_HESSIAN_CHAIN_HESS,
        vec![Rank::Vec1D, Rank::Mat2D],
    );
    let phi_d1 = b.param(0);
    let hess_phys = b.param(1);
    let col = b.expand_last_1d(phi_d1);
    let row = b.expand_first_1d(phi_d1);
    let left = b.mul(col, hess_phys);
    let out = b.mul(left, row);
    b.finish(out, Rank::Mat2D)
}

/// 49: `direct_hessian_symmetrize(hess_mat)` — `0.5 * (H + H^T)`.
pub fn build_direct_hessian_symmetrize() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_DIRECT_HESSIAN_SYMMETRIZE,
        k.n_params == 1,
        k.ret_rank == Rank::Mat2D,
{
    let mut b = KernelBuilder::new(KID_DIRECT_HESSIAN_SYMMETRIZE, vec![Rank::Mat2D]);
    let hess_mat = b.param(0);
    let chalf = b.c(ConstVal::Rat(1, 2));
    let ht = b.transpose_2d(hess_mat);
    let s = b.add(hess_mat, ht);
    let out = b.mul(chalf, s);
    b.finish(out, Rank::Mat2D)
}

/// 50: `poisson_nll_d1(nexp, nobs)` — exact `dL/dnexp` of saturated Poisson NLL.
pub fn build_poisson_nll_d1() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_POISSON_NLL_D1,
        k.n_params == 2,
        k.ret_rank == Rank::Vec1D,
{
    proof { lemma_poisson_and_chisq_derivs_asimov(10, 10); }
    let mut b = KernelBuilder::new(KID_POISSON_NLL_D1, vec![Rank::Vec1D, Rank::Vec1D]);
    let nexp = b.param(0);
    let nobs = b.param(1);
    let c0 = b.c(ConstVal::Int(0));
    let c1 = b.c(ConstVal::Int(1));
    let c_min = b.c(ConstVal::MinPos1e300);
    let above = b.gt(nexp, c_min);
    let nexp_safe = b.max(nexp, c_min);
    let pos = b.gt(nobs, c0);
    let ratio_raw = b.div(nobs, nexp_safe);
    let ratio = b.where_(pos, ratio_raw, c0);
    let d1 = b.sub(c1, ratio);
    let out = b.where_(above, d1, c0);
    b.finish(out, Rank::Vec1D)
}

/// 51: `poisson_nll_d2(nexp, nobs)` — exact `d^2L/dnexp^2` of saturated Poisson NLL.
pub fn build_poisson_nll_d2() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_POISSON_NLL_D2,
        k.n_params == 2,
        k.ret_rank == Rank::Vec1D,
{
    proof { lemma_poisson_and_chisq_derivs_asimov(10, 10); }
    let mut b = KernelBuilder::new(KID_POISSON_NLL_D2, vec![Rank::Vec1D, Rank::Vec1D]);
    let nexp = b.param(0);
    let nobs = b.param(1);
    let c0 = b.c(ConstVal::Int(0));
    let c_min = b.c(ConstVal::MinPos1e300);
    let above = b.gt(nexp, c_min);
    let pos = b.gt(nobs, c0);
    let active = b.and_(above, pos);
    let nexp_safe = b.max(nexp, c_min);
    let nexp2 = b.sq(nexp_safe);
    let d2 = b.div(nobs, nexp2);
    let out = b.where_(active, d2, c0);
    b.finish(out, Rank::Vec1D)
}

/// 52: `chisq_nll_d1(nexp, nobs, varnobs)` — `(nexp - nobs) / varnobs`.
pub fn build_chisq_nll_d1() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_CHISQ_NLL_D1,
        k.n_params == 3,
        k.ret_rank == Rank::Vec1D,
{
    proof { lemma_poisson_and_chisq_derivs_asimov(10, 10); }
    let mut b = KernelBuilder::new(KID_CHISQ_NLL_D1, vec![Rank::Vec1D, Rank::Vec1D, Rank::Vec1D]);
    let nexp = b.param(0);
    let nobs = b.param(1);
    let varnobs = b.param(2);
    let diff = b.sub(nexp, nobs);
    let out = b.div(diff, varnobs);
    b.finish(out, Rank::Vec1D)
}

/// 53: `chisq_nll_d2(varnobs)` — `1 / varnobs`.
pub fn build_chisq_nll_d2() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_CHISQ_NLL_D2,
        k.n_params == 1,
        k.ret_rank == Rank::Vec1D,
{
    let mut b = KernelBuilder::new(KID_CHISQ_NLL_D2, vec![Rank::Vec1D]);
    let varnobs = b.param(0);
    let c1 = b.c(ConstVal::Int(1));
    let out = b.div(c1, varnobs);
    b.finish(out, Rank::Vec1D)
}

// ============================================================================
// Group 7: MC-Stat Debiasing & K-Fold Cross-Fit (`mcstat.py`)
// ============================================================================

/// 54: `continuous_m_penalty_kernel(x_vec, hess_m)` — `-0.5 * x^T M x`.
pub fn build_continuous_m_penalty() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_CONTINUOUS_M_PENALTY,
        k.n_params == 2,
        k.ret_rank == Rank::Scalar,
{
    let mut b = KernelBuilder::new(KID_CONTINUOUS_M_PENALTY, vec![Rank::Vec1D, Rank::Mat2D]);
    let x_vec = b.param(0);
    let hess_m = b.param(1);
    let c_neg_half = b.c(ConstVal::Rat(-1, 2));
    let quad = b.einsum_quad(x_vec, hess_m);
    let out = b.mul(c_neg_half, quad);
    b.finish(out, Rank::Scalar)
}

/// 55: `mcstat_bb_noise_scale(norm_val, sumw, sumw2, betamask)` — AD-safe noise scale.
pub fn build_mcstat_bb_noise_scale() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_MCSTAT_BB_NOISE_SCALE,
        k.n_params == 4,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_MCSTAT_BB_NOISE_SCALE,
        vec![Rank::Any, Rank::Any, Rank::Any, Rank::Any],
    );
    let norm_val = b.param(0);
    let sumw = b.param(1);
    let sumw2 = b.param(2);
    let betamask = b.param(3);
    let c0 = b.c(ConstVal::Int(0));
    let sw_nz = b.ne_(sumw, c0);
    let sw2_pos = b.gt(sumw2, c0);
    let unmasked = b.eq_(betamask, c0);
    let ok1 = b.and_(sw_nz, sw2_pos);
    let ok = b.and_(ok1, unmasked);
    let sw2_masked = b.where_(ok, sumw2, c0);
    let sqrt_sw2 = b.sqrt_safe(sw2_masked);
    let scale = b.safe_div(sqrt_sw2, sumw, ok);
    let prod = b.mul(scale, norm_val);
    let out = b.where_(ok, prod, c0);
    b.finish(out, Rank::Any)
}

/// 56: `mcstat_bb_compensator_log(u_sq_sum, dref, vref)`.
pub fn build_mcstat_bb_compensator_log() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_MCSTAT_BB_COMPENSATOR_LOG,
        k.n_params == 3,
        k.ret_rank == Rank::Scalar,
{
    proof { lemma_bb_compensator_reference_zero_and_monotone(10, 10, 8); }
    let mut b = KernelBuilder::new(
        KID_MCSTAT_BB_COMPENSATOR_LOG,
        vec![Rank::Vec1D, Rank::Vec1D, Rank::Vec1D],
    );
    let u_sq_sum = b.param(0);
    let dref = b.param(1);
    let vref = b.param(2);
    let c0 = b.c(ConstVal::Int(0));
    let c1 = b.c(ConstVal::Int(1));
    let chalf = b.c(ConstVal::Rat(1, 2));
    let ok = b.gt(vref, c0);
    let vref_safe = b.where_(ok, vref, c1);
    let v_raw = b.add(dref, u_sq_sum);
    let v_cur = b.where_(ok, v_raw, vref_safe);
    let ratio = b.div(v_cur, vref_safe);
    let pos_r = b.gt(ratio, c0);
    let guard = b.and_(ok, pos_r);
    let lg = b.safe_log(ratio, guard);
    let terms = b.where_(guard, lg, c0);
    let s = b.sum_all(terms);
    let out = b.mul(chalf, s);
    b.finish(out, Rank::Scalar)
}

/// 57: `mcstat_bb_compensator_fold(u_sq_sum, dref, vref)`.
pub fn build_mcstat_bb_compensator_fold() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_MCSTAT_BB_COMPENSATOR_FOLD,
        k.n_params == 3,
        k.ret_rank == Rank::Scalar,
{
    proof { lemma_bb_compensator_reference_zero_and_monotone(12, 10, 8); }
    let mut b = KernelBuilder::new(
        KID_MCSTAT_BB_COMPENSATOR_FOLD,
        vec![Rank::Vec1D, Rank::Vec1D, Rank::Vec1D],
    );
    let u_sq_sum = b.param(0);
    let dref = b.param(1);
    let vref = b.param(2);
    let c0 = b.c(ConstVal::Int(0));
    let c1 = b.c(ConstVal::Int(1));
    let chalf = b.c(ConstVal::Rat(1, 2));
    let ok = b.gt(vref, c0);
    let vref_safe = b.where_(ok, vref, c1);
    let v_raw = b.add(dref, u_sq_sum);
    let v_cur = b.where_(ok, v_raw, vref_safe);
    let inv_vref = b.div(c1, vref_safe);
    let inv_v = b.div(c1, v_cur);
    let diff = b.sub(inv_vref, inv_v);
    let prod = b.mul(dref, diff);
    let terms = b.where_(ok, prod, c0);
    let s = b.sum_all(terms);
    let out = b.mul(chalf, s);
    b.finish(out, Rank::Scalar)
}

/// 58: `fold_bound_taper(x_dev, kappa)` — `x / (1 + (x/kappa)^2)` bounded in `[-k/2, k/2]`.
pub fn build_fold_bound_taper() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_FOLD_BOUND_TAPER,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    proof { lemma_fold_bound_taper_properties(3, 2); }
    let mut b = KernelBuilder::new(KID_FOLD_BOUND_TAPER, vec![Rank::Any, Rank::Any]);
    let x_dev = b.param(0);
    let kappa = b.param(1);
    let c0 = b.c(ConstVal::Int(0));
    let c1 = b.c(ConstVal::Int(1));
    let pos = b.gt(kappa, c0);
    let ratio = b.safe_div(x_dev, kappa, pos);
    let r2 = b.sq(ratio);
    let den = b.add(c1, r2);
    let tapered = b.div(x_dev, den);
    let out = b.where_(pos, tapered, x_dev);
    b.finish(out, Rank::Any)
}

/// 59: `fold_bound_tanh(x_dev, kappa)` — `kappa * tanh(x / kappa)`.
pub fn build_fold_bound_tanh() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_FOLD_BOUND_TANH,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(KID_FOLD_BOUND_TANH, vec![Rank::Any, Rank::Any]);
    let x_dev = b.param(0);
    let kappa = b.param(1);
    let c0 = b.c(ConstVal::Int(0));
    let pos = b.gt(kappa, c0);
    let ratio = b.safe_div(x_dev, kappa, pos);
    let th = b.tanh(ratio);
    let bounded = b.mul(kappa, th);
    let out = b.where_(pos, bounded, x_dev);
    b.finish(out, Rank::Any)
}

/// 60: `mcstat_jackknife_combine(l_full, l_a, l_b, w_full, w_a, w_b)`.
pub fn build_mcstat_jackknife_combine() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_MCSTAT_JACKKNIFE_COMBINE,
        k.n_params == 6,
        k.ret_rank == Rank::Any,
{
    proof { lemma_jackknife_weights_unbiased(2, 3); }
    let mut b = KernelBuilder::new(
        KID_MCSTAT_JACKKNIFE_COMBINE,
        vec![Rank::Any, Rank::Any, Rank::Any, Rank::Any, Rank::Any, Rank::Any],
    );
    let l_full = b.param(0);
    let l_a = b.param(1);
    let l_b = b.param(2);
    let w_full = b.param(3);
    let w_a = b.param(4);
    let w_b = b.param(5);
    let t_full = b.mul(w_full, l_full);
    let t_a = b.mul(w_a, l_a);
    let t_b = b.mul(w_b, l_b);
    let d1 = b.sub(t_full, t_a);
    let out = b.sub(d1, t_b);
    b.finish(out, Rank::Any)
}

/// 61: `kfold_u_stat_diag_weights(var_tot)` — `where(var_tot > 0, 1 / safe(var_tot), 0)`.
pub fn build_kfold_u_stat_diag_weights() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_KFOLD_U_STAT_DIAG_WEIGHTS,
        k.n_params == 1,
        k.ret_rank == Rank::Vec1D,
{
    let mut b = KernelBuilder::new(KID_KFOLD_U_STAT_DIAG_WEIGHTS, vec![Rank::Vec1D]);
    let var_tot = b.param(0);
    let c0 = b.c(ConstVal::Int(0));
    let c1 = b.c(ConstVal::Int(1));
    let pos = b.gt(var_tot, c0);
    let inv = b.safe_div(c1, var_tot, pos);
    let out = b.where_(pos, inv, c0);
    b.finish(out, Rank::Vec1D)
}

/// 62: `mcstat_scan_adj_ratio(num, den)` — `where(den > 0, num / safe(den), 1.0)`.
pub fn build_mcstat_scan_adj_ratio() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_MCSTAT_SCAN_ADJ_RATIO,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(KID_MCSTAT_SCAN_ADJ_RATIO, vec![Rank::Any, Rank::Any]);
    let num = b.param(0);
    let den = b.param(1);
    let c0 = b.c(ConstVal::Int(0));
    let c1 = b.c(ConstVal::Int(1));
    let pos = b.gt(den, c0);
    let ratio = b.safe_div(num, den, pos);
    let out = b.where_(pos, ratio, c1);
    b.finish(out, Rank::Any)
}

/// 63: `mcstat_debias_sigma(var_reported, var_curv)` — `sqrt_safe(max(var_reported - var_curv, 0))`.
pub fn build_mcstat_debias_sigma() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_MCSTAT_DEBIAS_SIGMA,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(KID_MCSTAT_DEBIAS_SIGMA, vec![Rank::Any, Rank::Any]);
    let var_reported = b.param(0);
    let var_curv = b.param(1);
    let c0 = b.c(ConstVal::Int(0));
    let diff = b.sub(var_reported, var_curv);
    let clamped = b.max(diff, c0);
    let out = b.sqrt_safe(clamped);
    b.finish(out, Rank::Any)
}

// ============================================================================
// Group 8: Barlow-Beeston Moments, Dynamic Variance & Gamma-Full (`bbstat.py`)
// ============================================================================

/// 64: `bb_kstat_from_moments(sumw, sumw2, betamask)`.
pub fn build_bb_kstat_from_moments() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_KSTAT_FROM_MOMENTS,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    proof { lemma_bb_dynamic_nominal_fixed_point(10, 4, 1, 1); }
    let mut b = KernelBuilder::new(
        KID_BB_KSTAT_FROM_MOMENTS,
        vec![Rank::Any, Rank::Any, Rank::Any],
    );
    let sumw = b.param(0);
    let sumw2 = b.param(1);
    let betamask = b.param(2);
    let c0 = b.c(ConstVal::Int(0));
    let c1 = b.c(ConstVal::Int(1));
    let unmasked = b.eq_(betamask, c0);
    let sw2 = b.sq(sumw);
    let ratio = b.safe_div(sw2, sumw2, unmasked);
    let out = b.where_(betamask, c1, ratio);
    b.finish(out, Rank::Any)
}

/// 65: `bb_dynamic_variance(norm_p, sumw, sumw2)`.
pub fn build_bb_dynamic_variance() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_DYNAMIC_VARIANCE,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    proof { lemma_bb_dynamic_nominal_fixed_point(10, 4, 1, 1); }
    let mut b = KernelBuilder::new(
        KID_BB_DYNAMIC_VARIANCE,
        vec![Rank::Any, Rank::Any, Rank::Any],
    );
    let norm_p = b.param(0);
    let sumw = b.param(1);
    let sumw2 = b.param(2);
    let c0 = b.c(ConstVal::Int(0));
    let c1 = b.c(ConstVal::Int(1));
    let nz = b.ne_(sumw, c0);
    let ratio_raw = b.safe_div(norm_p, sumw, nz);
    let ratio = b.where_(nz, ratio_raw, c1);
    let ratio2 = b.sq(ratio);
    let weighted = b.mul(sumw2, ratio2);
    let out = b.sum_last_any(weighted);
    b.finish(out, Rank::Any)
}

/// 66: `bb_dynamic_scale_factor(kstat, var_dyn, n_active, betamask)`.
pub fn build_bb_dynamic_scale_factor() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_DYNAMIC_SCALE_FACTOR,
        k.n_params == 4,
        k.ret_rank == Rank::Any,
{
    proof { lemma_bb_dynamic_nominal_fixed_point(10, 4, 1, 1); }
    let mut b = KernelBuilder::new(
        KID_BB_DYNAMIC_SCALE_FACTOR,
        vec![Rank::Any, Rank::Any, Rank::Any, Rank::Any],
    );
    let kstat = b.param(0);
    let var_dyn = b.param(1);
    let n_active = b.param(2);
    let betamask = b.param(3);
    let c0 = b.c(ConstVal::Int(0));
    let c1 = b.c(ConstVal::Int(1));
    let var_ok = b.gt(var_dyn, c0);
    let na_ok = b.gt(n_active, c0);
    let unmasked = b.eq_(betamask, c0);
    let ok1 = b.and_(var_ok, na_ok);
    let s_ok = b.and_(ok1, unmasked);
    let var_safe = b.where_(s_ok, var_dyn, c1);
    let kv = b.mul(kstat, var_safe);
    let sq_kv = b.sqrt_safe(kv);
    let ratio = b.safe_div(sq_kv, n_active, s_ok);
    let out = b.where_(s_ok, ratio, c1);
    b.finish(out, Rank::Any)
}

/// 67: `bb_dynamic_reparam_beta(beta, s_dyn)` — `1 + s_dyn * (beta - 1)`.
pub fn build_bb_dynamic_reparam_beta() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_DYNAMIC_REPARAM_BETA,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    proof { lemma_bb_dynamic_nominal_fixed_point(10, 4, 2, 1); }
    let mut b = KernelBuilder::new(KID_BB_DYNAMIC_REPARAM_BETA, vec![Rank::Any, Rank::Any]);
    let beta = b.param(0);
    let s_dyn = b.param(1);
    let c1 = b.c(ConstVal::Int(1));
    let bm1 = b.sub(beta, c1);
    let scaled = b.mul(s_dyn, bm1);
    let out = b.add(c1, scaled);
    b.finish(out, Rank::Any)
}

/// 68: `bb_gamma_full_poisson_den(x_val, nobs, norm_profile, kstat)`.
pub fn build_bb_gamma_full_poisson_den() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_GAMMA_FULL_POISSON_DEN,
        k.n_params == 4,
        k.ret_rank == Rank::Mat2D,
{
    proof { lemma_bb_gamma_full_asimov_den(10, 5, 20); }
    let mut b = KernelBuilder::new(
        KID_BB_GAMMA_FULL_POISSON_DEN,
        vec![Rank::Vec1D, Rank::Vec1D, Rank::Mat2D, Rank::Mat2D],
    );
    let x_val = b.param(0);
    let nobs = b.param(1);
    let norm_profile = b.param(2);
    let kstat = b.param(3);
    let c0 = b.c(ConstVal::Int(0));
    let c1 = b.c(ConstVal::Int(1));
    let x_pos = b.gt(x_val, c0);
    let ratio = b.safe_div(nobs, x_val, x_pos);
    let fac1d = b.sub(c1, ratio);
    let fac2d = b.expand_last_1d(fac1d);
    let prod = b.mul(fac2d, norm_profile);
    let out = b.add(prod, kstat);
    b.finish(out, Rank::Mat2D)
}

/// 69: `bb_gamma_full_chisq_den(x_val, nobs, varnobs, norm_profile, kstat)`.
pub fn build_bb_gamma_full_chisq_den() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_GAMMA_FULL_CHISQ_DEN,
        k.n_params == 5,
        k.ret_rank == Rank::Mat2D,
{
    proof { lemma_bb_gamma_full_asimov_den(10, 5, 20); }
    let mut b = KernelBuilder::new(
        KID_BB_GAMMA_FULL_CHISQ_DEN,
        vec![Rank::Vec1D, Rank::Vec1D, Rank::Vec1D, Rank::Mat2D, Rank::Mat2D],
    );
    let x_val = b.param(0);
    let nobs = b.param(1);
    let varnobs = b.param(2);
    let norm_profile = b.param(3);
    let kstat = b.param(4);
    let diff = b.sub(x_val, nobs);
    let fac1d = b.div(diff, varnobs);
    let fac2d = b.expand_last_1d(fac1d);
    let prod = b.mul(fac2d, norm_profile);
    let out = b.add(kstat, prod);
    b.finish(out, Rank::Mat2D)
}

/// 70: `bb_gamma_full_newton_step(g_val, h_val)` — `clip(g / max(h, 1e-8), -1, 1)`.
pub fn build_bb_gamma_full_newton_step() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_GAMMA_FULL_NEWTON_STEP,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    proof { lemma_bb_newton_edm_nonneg(0, 1); }
    let mut b = KernelBuilder::new(KID_BB_GAMMA_FULL_NEWTON_STEP, vec![Rank::Any, Rank::Any]);
    let g_val = b.param(0);
    let h_val = b.param(1);
    let c_floor = b.c(ConstVal::Floor1e8);
    let cm1 = b.c(ConstVal::Int(-1));
    let cp1 = b.c(ConstVal::Int(1));
    let safe_h = b.max(h_val, c_floor);
    let raw = b.div(g_val, safe_h);
    let out = b.clip(raw, cm1, cp1);
    b.finish(out, Rank::Any)
}

/// 71: `bb_gamma_full_newton_edm(g_val, h_val)` — `0.5 * g^2 / max(h, 1e-8)`.
pub fn build_bb_gamma_full_newton_edm() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_GAMMA_FULL_NEWTON_EDM,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    proof { lemma_bb_newton_edm_nonneg(3, 1); }
    let mut b = KernelBuilder::new(KID_BB_GAMMA_FULL_NEWTON_EDM, vec![Rank::Any, Rank::Any]);
    let g_val = b.param(0);
    let h_val = b.param(1);
    let chalf = b.c(ConstVal::Rat(1, 2));
    let c_floor = b.c(ConstVal::Floor1e8);
    let safe_h = b.max(h_val, c_floor);
    let g2 = b.sq(g_val);
    let half_g2 = b.mul(chalf, g2);
    let out = b.div(half_g2, safe_h);
    b.finish(out, Rank::Any)
}

/// 72: `bb_residuals_beta0_var_gamma(beta0, kstat, betamask)`.
pub fn build_bb_residuals_beta0_var_gamma() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_RESIDUALS_BETA0_VAR_GAMMA,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_BB_RESIDUALS_BETA0_VAR_GAMMA,
        vec![Rank::Any, Rank::Any, Rank::Any],
    );
    let beta0 = b.param(0);
    let kstat = b.param(1);
    let betamask = b.param(2);
    let c0 = b.c(ConstVal::Int(0));
    let unmasked = b.eq_(betamask, c0);
    let ratio = b.safe_div(beta0, kstat, unmasked);
    let out = b.where_(betamask, c0, ratio);
    b.finish(out, Rank::Any)
}

/// 73: `bb_residuals_beta0_var_normal_mult(kstat, betamask)`.
pub fn build_bb_residuals_beta0_var_normal_mult() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_RESIDUALS_BETA0_VAR_NORMAL_MULT,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_BB_RESIDUALS_BETA0_VAR_NORMAL_MULT,
        vec![Rank::Any, Rank::Any],
    );
    let kstat = b.param(0);
    let betamask = b.param(1);
    let c0 = b.c(ConstVal::Int(0));
    let c1 = b.c(ConstVal::Int(1));
    let unmasked = b.eq_(betamask, c0);
    let ratio = b.safe_div(c1, kstat, unmasked);
    let out = b.where_(betamask, c0, ratio);
    b.finish(out, Rank::Any)
}

/// 74: `bb_constraint_width_gamma(beta0, kstat, betamask)`.
pub fn build_bb_constraint_width_gamma() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_CONSTRAINT_WIDTH_GAMMA,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_BB_CONSTRAINT_WIDTH_GAMMA,
        vec![Rank::Any, Rank::Any, Rank::Any],
    );
    let beta0 = b.param(0);
    let kstat = b.param(1);
    let betamask = b.param(2);
    let c0 = b.c(ConstVal::Int(0));
    let unmasked = b.eq_(betamask, c0);
    let b0_pos = b.max(beta0, c0);
    let var_val = b.safe_div(b0_pos, kstat, unmasked);
    let width = b.sqrt_safe(var_val);
    let out = b.where_(betamask, c0, width);
    b.finish(out, Rank::Any)
}

/// 75: `bb_constraint_width_normal_mult(kstat, betamask)`.
pub fn build_bb_constraint_width_normal_mult() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_CONSTRAINT_WIDTH_NORMAL_MULT,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_BB_CONSTRAINT_WIDTH_NORMAL_MULT,
        vec![Rank::Any, Rank::Any],
    );
    let kstat = b.param(0);
    let betamask = b.param(1);
    let c0 = b.c(ConstVal::Int(0));
    let c1 = b.c(ConstVal::Int(1));
    let unmasked = b.eq_(betamask, c0);
    let inv_k = b.safe_div(c1, kstat, unmasked);
    let width = b.sqrt_safe(inv_k);
    let out = b.where_(betamask, c0, width);
    b.finish(out, Rank::Any)
}

// ============================================================================
// Group 9: Hard Constraints, External Terms & Asymptotic Diagnostics
// ============================================================================

/// 76: `linear_constraint_eval(a_mat, x_vec, offset)` — `A @ x + offset`.
pub fn build_linear_constraint_eval() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_LINEAR_CONSTRAINT_EVAL,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_LINEAR_CONSTRAINT_EVAL,
        vec![Rank::Any, Rank::Vec1D, Rank::Any],
    );
    let a_mat = b.param(0);
    let x_vec = b.param(1);
    let offset = b.param(2);
    let ax = b.matmul_any(a_mat, x_vec);
    let out = b.add(ax, offset);
    b.finish(out, Rank::Any)
}

/// 77: `constraint_violation_vec(cval, lower, upper)` — `max(max(lower - c, c - upper), 0)`.
pub fn build_constraint_violation_vec() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_CONSTRAINT_VIOLATION_VEC,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    proof { lemma_constraint_violation_and_barrier_nonneg(5, 0, 10, 1, 2, 3); }
    let mut b = KernelBuilder::new(
        KID_CONSTRAINT_VIOLATION_VEC,
        vec![Rank::Any, Rank::Any, Rank::Any],
    );
    let cval = b.param(0);
    let lower = b.param(1);
    let upper = b.param(2);
    let c0 = b.c(ConstVal::Int(0));
    let v_lo = b.sub(lower, cval);
    let v_hi = b.sub(cval, upper);
    let v_max = b.max(v_lo, v_hi);
    let out = b.max(v_max, c0);
    b.finish(out, Rank::Any)
}

/// 78: `constraint_centred_barrier_terms(side, mu, dist)`.
pub fn build_constraint_centred_barrier_terms() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_CONSTRAINT_CENTRED_BARRIER_TERMS,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    proof { lemma_constraint_violation_and_barrier_nonneg(5, 0, 10, 1, 2, 3); }
    let mut b = KernelBuilder::new(
        KID_CONSTRAINT_CENTRED_BARRIER_TERMS,
        vec![Rank::Any, Rank::Any, Rank::Any],
    );
    let side = b.param(0);
    let mu = b.param(1);
    let dist = b.param(2);
    let c0 = b.c(ConstVal::Int(0));
    let sm = b.mul(side, mu);
    let sm_pos = b.max(sm, c0);
    let d_pos = b.max(dist, c0);
    let out = b.mul(sm_pos, d_pos);
    b.finish(out, Rank::Any)
}

/// 79: `constraint_edm_quad(grad_vec, cov_mat)` — `0.5 * g^T C g`.
pub fn build_constraint_edm_quad() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_CONSTRAINT_EDM_QUAD,
        k.n_params == 2,
        k.ret_rank == Rank::Scalar,
{
    let mut b = KernelBuilder::new(KID_CONSTRAINT_EDM_QUAD, vec![Rank::Vec1D, Rank::Mat2D]);
    let grad_vec = b.param(0);
    let cov_mat = b.param(1);
    let chalf = b.c(ConstVal::Rat(1, 2));
    let quad = b.einsum_quad(grad_vec, cov_mat);
    let out = b.mul(chalf, quad);
    b.finish(out, Rank::Scalar)
}

/// 80: `constraint_traditional_impacts(cov_t, var_diag)`.
pub fn build_constraint_traditional_impacts() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_CONSTRAINT_TRADITIONAL_IMPACTS,
        k.n_params == 2,
        k.ret_rank == Rank::Mat2D,
{
    let mut b = KernelBuilder::new(
        KID_CONSTRAINT_TRADITIONAL_IMPACTS,
        vec![Rank::Mat2D, Rank::Vec1D],
    );
    let cov_t = b.param(0);
    let var_diag = b.param(1);
    let c0 = b.c(ConstVal::Int(0));
    let v_pos = b.max(var_diag, c0);
    let sigma = b.sqrt_safe(v_pos);
    let sig_pos = b.gt(sigma, c0);
    let sigma_row = b.expand_first_1d(sigma);
    let pos_row = b.expand_first_1d(sig_pos);
    let out = b.safe_div(cov_t, sigma_row, pos_row);
    b.finish(out, Rank::Mat2D)
}

/// 81: `external_quad_nll(dx, hess_mat, grad_vec)` — `0.5 * dx^T H dx + grad · dx`.
pub fn build_external_quad_nll() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_EXTERNAL_QUAD_NLL,
        k.n_params == 3,
        k.ret_rank == Rank::Scalar,
{
    let mut b = KernelBuilder::new(
        KID_EXTERNAL_QUAD_NLL,
        vec![Rank::Vec1D, Rank::Mat2D, Rank::Vec1D],
    );
    let dx = b.param(0);
    let hess_mat = b.param(1);
    let grad_vec = b.param(2);
    let chalf = b.c(ConstVal::Rat(1, 2));
    let quad = b.einsum_quad(dx, hess_mat);
    let half_q = b.mul(chalf, quad);
    let gx = b.mul(grad_vec, dx);
    let lin = b.sum_all(gx);
    let out = b.add(half_q, lin);
    b.finish(out, Rank::Scalar)
}

/// 82: `asymptotic_cls_z(qmu, q_asimov)` — CCGV Eq. 16 piecewise `z`.
pub fn build_asymptotic_cls_z() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_ASYMPTOTIC_CLS_Z,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    proof { lemma_asymptotic_cls_z_boundary_and_amgm(9, 4); }
    let mut b = KernelBuilder::new(KID_ASYMPTOTIC_CLS_Z, vec![Rank::Any, Rank::Any]);
    let qmu = b.param(0);
    let q_asimov = b.param(1);
    let c0 = b.c(ConstVal::Int(0));
    let c2 = b.c(ConstVal::Int(2));
    let qa_pos = b.max(q_asimov, c0);
    let qm_pos = b.max(qmu, c0);
    let sqrt_qa = b.sqrt_safe(qa_pos);
    let sqrt_qm = b.sqrt_safe(qm_pos);
    let gt_a = b.gt(qmu, q_asimov);
    let sq_pos = b.gt(sqrt_qa, c0);
    let above = b.and_(gt_a, sq_pos);
    let num = b.add(qmu, q_asimov);
    let den = b.mul(c2, sqrt_qa);
    let z_above = b.safe_div(num, den, above);
    let out = b.where_(above, z_above, sqrt_qm);
    b.finish(out, Rank::Any)
}

/// 83: `profile_q_stat(nll, nll_min, factor)` — `factor * max(2 * (nll - nll_min), 0)`.
pub fn build_profile_q_stat() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_PROFILE_Q_STAT,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(KID_PROFILE_Q_STAT, vec![Rank::Any, Rank::Any, Rank::Any]);
    let nll = b.param(0);
    let nll_min = b.param(1);
    let factor = b.param(2);
    let c0 = b.c(ConstVal::Int(0));
    let c2 = b.c(ConstVal::Int(2));
    let diff = b.sub(nll, nll_min);
    let two_diff = b.mul(c2, diff);
    let pos = b.max(two_diff, c0);
    let out = b.mul(factor, pos);
    b.finish(out, Rank::Any)
}

/// 84: `gaussian_profile_qmu(mu, mu0, xobs, xobs_err)`.
pub fn build_gaussian_profile_qmu() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_GAUSSIAN_PROFILE_QMU,
        k.n_params == 4,
        k.ret_rank == Rank::Any,
{
    proof { lemma_gaussian_profile_qmu_continuity(5, 1); }
    let mut b = KernelBuilder::new(
        KID_GAUSSIAN_PROFILE_QMU,
        vec![Rank::Any, Rank::Any, Rank::Any, Rank::Any],
    );
    let mu = b.param(0);
    let mu0 = b.param(1);
    let xobs = b.param(2);
    let xobs_err = b.param(3);
    let c0 = b.c(ConstVal::Int(0));
    let c2 = b.c(ConstVal::Int(2));
    let err_nz = b.ne_(xobs_err, c0);
    let err2 = b.sq(xobs_err);
    let dm0 = b.sub(mu, mu0);
    let d0x = b.sub(mu0, xobs);
    let two_d0x = b.mul(c2, d0x);
    let inner = b.add(dm0, two_d0x);
    let neg_num = b.mul(dm0, inner);
    let q_neg = b.safe_div(neg_num, err2, err_nz);
    let dmx = b.sub(mu, xobs);
    let dmx_pos = b.max(dmx, c0);
    let pos_num = b.sq(dmx_pos);
    let q_pos = b.safe_div(pos_num, err2, err_nz);
    let below = b.lt(xobs, mu0);
    let out = b.where_(below, q_neg, q_pos);
    b.finish(out, Rank::Any)
}

/// 85: `chi2_fit_response_bb_share(kb2, curv)`.
pub fn build_chi2_fit_response_bb_share() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_CHI2_FIT_RESPONSE_BB_SHARE,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    proof { lemma_chi2_bb_share_bounds(3, 5); }
    let mut b = KernelBuilder::new(KID_CHI2_FIT_RESPONSE_BB_SHARE, vec![Rank::Any, Rank::Any]);
    let kb2 = b.param(0);
    let curv = b.param(1);
    let c0 = b.c(ConstVal::Int(0));
    let c1 = b.c(ConstVal::Int(1));
    let kb_pos = b.gt(kb2, c0);
    let c_pos = b.gt(curv, c0);
    let c_nonpos = b.le(curv, c0);
    let active = b.and_(kb_pos, c_pos);
    let free = b.and_(kb_pos, c_nonpos);
    let ratio_raw = b.safe_div(kb2, curv, c_pos);
    let ratio = b.where_(active, ratio_raw, c0);
    let den = b.add(c1, ratio);
    let share = b.div(c1, den);
    let out = b.where_(free, c0, share);
    b.finish(out, Rank::Any)
}

// ============================================================================
// Group 4: Extended Param-Model & Direct-Hessian Kernels (86..102)
// ============================================================================

/// 86: `gram_schmidt_center(v_vec)` — zero-mean centering of a 1D basis vector.
pub fn build_gram_schmidt_center() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_GRAM_SCHMIDT_CENTER,
        k.n_params == 1,
        k.ret_rank == Rank::Vec1D,
{
    proof { lemma_gram_schmidt_center_zero_sum(3, 5); }
    let mut b = KernelBuilder::new(KID_GRAM_SCHMIDT_CENTER, vec![Rank::Vec1D]);
    let v_vec = b.param(0);
    let c1 = b.c(ConstVal::Int(1));
    let ones = b.ones_like(v_vec);
    let n_elem = b.sum_all(ones);
    let n_safe = b.max(n_elem, c1);
    let sum_v = b.sum_all(v_vec);
    let mean_v = b.div(sum_v, n_safe);
    let out = b.sub(v_vec, mean_v);
    b.finish(out, Rank::Vec1D)
}

/// 87: `gram_schmidt_rms_norm(v_vec)` — root-mean-square norm `sqrt(mean(v^2))`.
pub fn build_gram_schmidt_rms_norm() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_GRAM_SCHMIDT_RMS_NORM,
        k.n_params == 1,
        k.ret_rank == Rank::Scalar,
{
    let mut b = KernelBuilder::new(KID_GRAM_SCHMIDT_RMS_NORM, vec![Rank::Vec1D]);
    let v_vec = b.param(0);
    let c1 = b.c(ConstVal::Int(1));
    let ones = b.ones_like(v_vec);
    let n_elem = b.sum_all(ones);
    let n_safe = b.max(n_elem, c1);
    let v2 = b.sq(v_vec);
    let sum_v2 = b.sum_all(v2);
    let mean_v2 = b.div(sum_v2, n_safe);
    let out = b.sqrt_safe(mean_v2);
    b.finish(out, Rank::Scalar)
}

/// 88: `gram_schmidt_normalize_by_rms(v_vec, rms_val)` — AD-safe normalization by RMS.
pub fn build_gram_schmidt_normalize_by_rms() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_GRAM_SCHMIDT_NORMALIZE_BY_RMS,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(KID_GRAM_SCHMIDT_NORMALIZE_BY_RMS, vec![Rank::Any, Rank::Any]);
    let v_vec = b.param(0);
    let rms_val = b.param(1);
    let c0 = b.c(ConstVal::Int(0));
    let pos = b.gt(rms_val, c0);
    let ratio = b.safe_div(v_vec, rms_val, pos);
    let out = b.where_(pos, ratio, c0);
    b.finish(out, Rank::Any)
}

/// 89: `softplus_inv_pos(y_val)` — overflow-free inverse softplus for `y > 0`.
pub fn build_softplus_inv_pos() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_SOFTPLUS_INV_POS,
        k.n_params == 1,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(KID_SOFTPLUS_INV_POS, vec![Rank::Any]);
    let y_val = b.param(0);
    let c0 = b.c(ConstVal::Int(0));
    let c1 = b.c(ConstVal::Int(1));
    let c20 = b.c(ConstVal::Int(20));
    let pos = b.gt(y_val, c0);
    let big = b.gt(y_val, c20);
    let not_big = b.not_(big);
    let mid = b.and_(pos, not_big);
    let y_mid = b.where_(mid, y_val, c1);
    let ex = b.clipped_exp(y_mid);
    let em1 = b.sub(ex, c1);
    let em1_pos = b.gt(em1, c0);
    let ok = b.and_(mid, em1_pos);
    let lg = b.safe_log(em1, ok);
    let mid_val = b.where_(ok, lg, c0);
    let out = b.where_(big, y_val, mid_val);
    b.finish(out, Rank::Any)
}

/// 90: `positivity_square_map(u_vec)` — positivity squaring transform `u^2`.
pub fn build_positivity_square_map() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_POSITIVITY_SQUARE_MAP,
        k.n_params == 1,
        k.ret_rank == Rank::Any,
{
    proof { lemma_positivity_square_chain_rule(3); }
    let mut b = KernelBuilder::new(KID_POSITIVITY_SQUARE_MAP, vec![Rank::Any]);
    let u_vec = b.param(0);
    let out = b.sq(u_vec);
    b.finish(out, Rank::Any)
}

/// 91: `positivity_square_d1(u_vec)` — 1st derivative `2*u` of positivity squaring map.
pub fn build_positivity_square_d1() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_POSITIVITY_SQUARE_D1,
        k.n_params == 1,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(KID_POSITIVITY_SQUARE_D1, vec![Rank::Any]);
    let u_vec = b.param(0);
    let c2 = b.c(ConstVal::Int(2));
    let out = b.mul(c2, u_vec);
    b.finish(out, Rank::Any)
}

/// 92: `positivity_sqrt_init(poi_val)` — AD-safe square-root initialization for `u^2`.
pub fn build_positivity_sqrt_init() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_POSITIVITY_SQRT_INIT,
        k.n_params == 1,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(KID_POSITIVITY_SQRT_INIT, vec![Rank::Any]);
    let poi_val = b.param(0);
    let out = b.sqrt_safe(poi_val);
    b.finish(out, Rank::Any)
}

/// 93: `abcd_apply_yield_corr(d_pred, mc_fac)` — ABCD MC yield-correction factor product.
pub fn build_abcd_apply_yield_corr() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_ABCD_APPLY_YIELD_CORR,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(KID_ABCD_APPLY_YIELD_CORR, vec![Rank::Any, Rank::Any]);
    let d_pred = b.param(0);
    let mc_fac = b.param(1);
    let out = b.mul(d_pred, mc_fac);
    b.finish(out, Rank::Any)
}

/// 94: `prior_precision_from_sigma(sigma_vec)` — `1 / sigma^2` where `sigma > 0`, else `0`.
pub fn build_prior_precision_from_sigma() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_PRIOR_PRECISION_FROM_SIGMA,
        k.n_params == 1,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(KID_PRIOR_PRECISION_FROM_SIGMA, vec![Rank::Any]);
    let sigma_vec = b.param(0);
    let c0 = b.c(ConstVal::Int(0));
    let c1 = b.c(ConstVal::Int(1));
    let pos = b.gt(sigma_vec, c0);
    let s2 = b.sq(sigma_vec);
    let inv = b.safe_div(c1, s2, pos);
    let out = b.where_(pos, inv, c0);
    b.finish(out, Rank::Any)
}

/// 95: `direct_hessian_normal_q(norm_obs, eta)` — additive systematic yield `norm_obs + eta`.
pub fn build_direct_hessian_normal_q() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_DIRECT_HESSIAN_NORMAL_Q,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(KID_DIRECT_HESSIAN_NORMAL_Q, vec![Rank::Any, Rank::Any]);
    let norm_obs = b.param(0);
    let eta = b.param(1);
    let out = b.add(norm_obs, eta);
    b.finish(out, Rank::Any)
}

/// 96: `direct_hessian_asym_combine(c0, c1, fp)` — asymmetric hinge contraction `c0 + c1 * fp`.
pub fn build_direct_hessian_asym_combine() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_DIRECT_HESSIAN_ASYM_COMBINE,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_DIRECT_HESSIAN_ASYM_COMBINE,
        vec![Rank::Any, Rank::Any, Rank::Any],
    );
    let c0 = b.param(0);
    let c1 = b.param(1);
    let fp = b.param(2);
    let prod = b.mul(c1, fp);
    let out = b.add(c0, prod);
    b.finish(out, Rank::Any)
}

/// 97: `direct_hessian_smooth_abcd_omega(w_val, q_val, g_val)` — exact SmoothABCD curvature weight `w*q^2 + g*q`.
pub fn build_direct_hessian_smooth_abcd_omega() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_DIRECT_HESSIAN_SMOOTH_ABCD_OMEGA,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_DIRECT_HESSIAN_SMOOTH_ABCD_OMEGA,
        vec![Rank::Any, Rank::Any, Rank::Any],
    );
    let w_val = b.param(0);
    let q_val = b.param(1);
    let g_val = b.param(2);
    let q2 = b.sq(q_val);
    let gn = b.mul(w_val, q2);
    let curv = b.mul(g_val, q_val);
    let out = b.add(gn, curv);
    b.finish(out, Rank::Any)
}

/// 98: `direct_hessian_fisher_omega(w_val, q_val)` — Gauss-Newton Fisher weight `w*q^2`.
pub fn build_direct_hessian_fisher_omega() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_DIRECT_HESSIAN_FISHER_OMEGA,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    proof { lemma_smooth_abcd_omega_nonneg(2, 3); }
    let mut b = KernelBuilder::new(KID_DIRECT_HESSIAN_FISHER_OMEGA, vec![Rank::Any, Rank::Any]);
    let w_val = b.param(0);
    let q_val = b.param(1);
    let q2 = b.sq(q_val);
    let out = b.mul(w_val, q2);
    b.finish(out, Rank::Any)
}

/// 99: `direct_hessian_weighted_jac_2ch(w1, j1, w2, j2)` — 2-channel weighted Jacobian `w1*j1 + w2*j2`.
pub fn build_direct_hessian_weighted_jac_2ch() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_DIRECT_HESSIAN_WEIGHTED_JAC_2CH,
        k.n_params == 4,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_DIRECT_HESSIAN_WEIGHTED_JAC_2CH,
        vec![Rank::Any, Rank::Any, Rank::Any, Rank::Any],
    );
    let w1 = b.param(0);
    let j1 = b.param(1);
    let w2 = b.param(2);
    let j2 = b.param(3);
    let p1 = b.mul(w1, j1);
    let p2 = b.mul(w2, j2);
    let out = b.add(p1, p2);
    b.finish(out, Rank::Any)
}

/// 100: `direct_hessian_add_diag_prior(hess_mat, cw)` — `hess_mat + diag(cw)`.
pub fn build_direct_hessian_add_diag_prior() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_DIRECT_HESSIAN_ADD_DIAG_PRIOR,
        k.n_params == 2,
        k.ret_rank == Rank::Mat2D,
{
    let mut b = KernelBuilder::new(
        KID_DIRECT_HESSIAN_ADD_DIAG_PRIOR,
        vec![Rank::Mat2D, Rank::Vec1D],
    );
    let hess_mat = b.param(0);
    let cw = b.param(1);
    let d_cw = b.diag_1d_to_2d(cw);
    let out = b.add(hess_mat, d_cw);
    b.finish(out, Rank::Mat2D)
}

/// 101: `direct_hessian_chain_hess_full(phi_d1, phi_d2, grad_phys, hess_mat)`.
pub fn build_direct_hessian_chain_hess_full() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_DIRECT_HESSIAN_CHAIN_HESS_FULL,
        k.n_params == 4,
        k.ret_rank == Rank::Mat2D,
{
    let mut b = KernelBuilder::new(
        KID_DIRECT_HESSIAN_CHAIN_HESS_FULL,
        vec![Rank::Vec1D, Rank::Vec1D, Rank::Vec1D, Rank::Mat2D],
    );
    let phi_d1 = b.param(0);
    let phi_d2 = b.param(1);
    let grad_phys = b.param(2);
    let hess_mat = b.param(3);
    let col = b.expand_last_1d(phi_d1);
    let row = b.expand_first_1d(phi_d1);
    let t1 = b.mul(col, hess_mat);
    let t2 = b.mul(t1, row);
    let curv_vec = b.mul(phi_d2, grad_phys);
    let curv_diag = b.diag_1d_to_2d(curv_vec);
    let out = b.add(t2, curv_diag);
    b.finish(out, Rank::Mat2D)
}

/// 102: `direct_hessian_smooth_abcd_alpha_inv(val_r, neg_power)` — zero-guarded log-exponent.
pub fn build_direct_hessian_smooth_abcd_alpha_inv() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_DIRECT_HESSIAN_SMOOTH_ABCD_ALPHA_INV,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_DIRECT_HESSIAN_SMOOTH_ABCD_ALPHA_INV,
        vec![Rank::Any, Rank::Any],
    );
    let val_r = b.param(0);
    let neg_power = b.param(1);
    let c0 = b.c(ConstVal::Int(0));
    let is_z = b.eq_(val_r, c0);
    let out = b.where_(is_z, c0, neg_power);
    b.finish(out, Rank::Any)
}

// ============================================================================
// Group 5: Extended Barlow-Beeston, Gamma-Full, Covariance-Fit, & Beta-Var (103..123)
// ============================================================================

/// 103: `bb_gamma_full_log_param_x(threshold, u_val)` — `threshold + exp(clip(u))`.
pub fn build_bb_gamma_full_log_param_x() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_GAMMA_FULL_LOG_PARAM_X,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(KID_BB_GAMMA_FULL_LOG_PARAM_X, vec![Rank::Any, Rank::Any]);
    let threshold = b.param(0);
    let u_val = b.param(1);
    let eu = b.clipped_exp(u_val);
    let out = b.add(threshold, eu);
    b.finish(out, Rank::Any)
}

/// 104: `bb_gamma_full_implicit_jvp(df_dz, df_du)` — implicit JVP `-df_dz / max(df_du, 1e-8)`.
pub fn build_bb_gamma_full_implicit_jvp() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_GAMMA_FULL_IMPLICIT_JVP,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(KID_BB_GAMMA_FULL_IMPLICIT_JVP, vec![Rank::Any, Rank::Any]);
    let df_dz = b.param(0);
    let df_du = b.param(1);
    let fl = b.c(ConstVal::Floor1e8);
    let neg_dz = b.neg(df_dz);
    let safe_h = b.max(df_du, fl);
    let out = b.div(neg_dz, safe_h);
    b.finish(out, Rank::Any)
}

/// 105: `bb_gamma_full_chisq_threshold(nobs, varnobs, min_f)` — `nobs - varnobs * min_f`.
pub fn build_bb_gamma_full_chisq_threshold() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_GAMMA_FULL_CHISQ_THRESHOLD,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_BB_GAMMA_FULL_CHISQ_THRESHOLD,
        vec![Rank::Any, Rank::Any, Rank::Any],
    );
    let nobs = b.param(0);
    let varnobs = b.param(1);
    let min_f = b.param(2);
    let prod = b.mul(varnobs, min_f);
    let out = b.sub(nobs, prod);
    b.finish(out, Rank::Any)
}

/// 106: `bb_gamma_full_poisson_threshold(nobs, min_1pr, has_min)`.
pub fn build_bb_gamma_full_poisson_threshold() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_GAMMA_FULL_POISSON_THRESHOLD,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_BB_GAMMA_FULL_POISSON_THRESHOLD,
        vec![Rank::Any, Rank::Any, Rank::Any],
    );
    let nobs = b.param(0);
    let min_1pr = b.param(1);
    let has_min = b.param(2);
    let c0 = b.c(ConstVal::Int(0));
    let hm = b.ne_(has_min, c0);
    let nz = b.ne_(min_1pr, c0);
    let ok = b.and_(hm, nz);
    let ratio = b.safe_div(nobs, min_1pr, ok);
    let out = b.where_(ok, ratio, c0);
    b.finish(out, Rank::Any)
}

/// 107: `bb_gamma_full_thresh_beta(kstat, beta0, norm_val, r_min, free_mask)`.
pub fn build_bb_gamma_full_thresh_beta() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_GAMMA_FULL_THRESH_BETA,
        k.n_params == 5,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_BB_GAMMA_FULL_THRESH_BETA,
        vec![Rank::Any, Rank::Any, Rank::Any, Rank::Any, Rank::Any],
    );
    let kstat = b.param(0);
    let beta0 = b.param(1);
    let norm_val = b.param(2);
    let r_min = b.param(3);
    let free_mask = b.param(4);
    let c0 = b.c(ConstVal::Int(0));
    let is_free = b.ne_(free_mask, c0);
    let nr = b.mul(norm_val, r_min);
    let den = b.sub(kstat, nr);
    let den_pos = b.gt(den, c0);
    let ok = b.and_(is_free, den_pos);
    let num = b.mul(kstat, beta0);
    let ratio = b.safe_div(num, den, ok);
    let out = b.where_(is_free, ratio, beta0);
    b.finish(out, Rank::Any)
}

/// 108: `bb_gamma_full_thresh_beta_min(threshold, nu_rest, norm_min, on_thresh)`.
pub fn build_bb_gamma_full_thresh_beta_min() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_GAMMA_FULL_THRESH_BETA_MIN,
        k.n_params == 4,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_BB_GAMMA_FULL_THRESH_BETA_MIN,
        vec![Rank::Any, Rank::Any, Rank::Any, Rank::Any],
    );
    let threshold = b.param(0);
    let nu_rest = b.param(1);
    let norm_min = b.param(2);
    let on_thresh = b.param(3);
    let c0 = b.c(ConstVal::Int(0));
    let on_b = b.ne_(on_thresh, c0);
    let nz = b.ne_(norm_min, c0);
    let ok = b.and_(on_b, nz);
    let diff = b.sub(threshold, nu_rest);
    let ratio = b.safe_div(diff, norm_min, ok);
    let out = b.where_(ok, ratio, c0);
    b.finish(out, Rank::Any)
}

/// 109: `bb_subtract_betavar_variance(sumw2, var_sq_sum, tol_rel)`.
pub fn build_bb_subtract_betavar_variance() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_SUBTRACT_BETAVAR_VARIANCE,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    proof { lemma_bb_betavar_identity_and_nonneg(10, 4, 5); }
    let mut b = KernelBuilder::new(
        KID_BB_SUBTRACT_BETAVAR_VARIANCE,
        vec![Rank::Any, Rank::Any, Rank::Any],
    );
    let sumw2 = b.param(0);
    let var_sq_sum = b.param(1);
    let tol_rel = b.param(2);
    let c0 = b.c(ConstVal::Int(0));
    let rem = b.sub(sumw2, var_sq_sum);
    let abs_sw2 = b.abs(sumw2);
    let tol = b.mul(tol_rel, abs_sw2);
    let abs_rem = b.abs(rem);
    let small = b.le(abs_rem, tol);
    let snapped = b.where_(small, c0, rem);
    let out = b.max(snapped, c0);
    b.finish(out, Rank::Any)
}

/// 110: `bb_per_bin_chisq_nll(nexp, nobs, varnobs)` — per-bin `0.5 * (nexp - nobs)^2 / varnobs`.
pub fn build_bb_per_bin_chisq_nll() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_PER_BIN_CHISQ_NLL,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_BB_PER_BIN_CHISQ_NLL,
        vec![Rank::Any, Rank::Any, Rank::Any],
    );
    let nexp = b.param(0);
    let nobs = b.param(1);
    let varnobs = b.param(2);
    let c0 = b.c(ConstVal::Int(0));
    let half = b.c(ConstVal::Rat(1, 2));
    let diff = b.sub(nexp, nobs);
    let sq_d = b.sq(diff);
    let v_pos = b.gt(varnobs, c0);
    let ratio = b.safe_div(sq_d, varnobs, v_pos);
    let scaled = b.mul(half, ratio);
    let out = b.where_(v_pos, scaled, c0);
    b.finish(out, Rank::Any)
}

/// 111: `bb_per_bin_poisson_nll(nexp, nobs)` — per-bin cancellation-free Baker-Cousins NLL / 2.
pub fn build_bb_per_bin_poisson_nll() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_PER_BIN_POISSON_NLL,
        k.n_params == 2,
        k.ret_rank == Rank::Vec1D,
{
    let mut b = KernelBuilder::new(KID_BB_PER_BIN_POISSON_NLL, vec![Rank::Vec1D, Rank::Vec1D]);
    let nexp = b.param(0);
    let nobs = b.param(1);
    let c0 = b.c(ConstVal::Int(0));
    let c1 = b.c(ConstVal::Int(1));
    let c_min = b.c(ConstVal::MinPos1e300);
    let c_thresh = b.c(ConstVal::TaylorThresh1e4);

    let nexp_pos = b.max(nexp, c_min);
    let pos = b.gt(nobs, c0);
    let n_safe = b.where_(pos, nobs, c1);
    let nexp_for_pos = b.where_(pos, nexp_pos, c1);
    let diff = b.sub(nexp_for_pos, n_safe);
    let u = b.div(diff, n_safe);
    let taylor = emit_bc_taylor_5th(&mut b, u);

    let abs_u = b.abs(u);
    let small = b.lt(abs_u, c_thresh);
    let large = b.not_(small);
    let log_nexp = b.safe_log(nexp_for_pos, large);
    let log_nobs = b.safe_log(n_safe, large);
    let log_ratio = b.sub(log_nexp, log_nobs);
    let n_log_ratio = b.mul(n_safe, log_ratio);
    let exact_pos = b.sub(diff, n_log_ratio);
    let taylor_pos = b.mul(n_safe, taylor);
    let pois_pos = b.where_(small, taylor_pos, exact_pos);
    let per_bin = b.where_(pos, pois_pos, nexp);
    b.finish(per_bin, Rank::Vec1D)
}

/// 112: `bb_per_bin_lbeta_gamma(beta, b0, lb0, kstat)` — per-bin reduced Gamma constraint NLL.
pub fn build_bb_per_bin_lbeta_gamma() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_PER_BIN_LBETA_GAMMA,
        k.n_params == 4,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_BB_PER_BIN_LBETA_GAMMA,
        vec![Rank::Any, Rank::Any, Rank::Any, Rank::Any],
    );
    let beta = b.param(0);
    let b0 = b.param(1);
    let lb0 = b.param(2);
    let kstat = b.param(3);
    let c0 = b.c(ConstVal::Int(0));
    let b0_nz = b.ne_(b0, c0);
    let beta_pos = b.gt(beta, c0);
    let log_ok = b.and_(b0_nz, beta_pos);
    let lbeta = b.safe_log(beta, log_ok);
    let dlog = b.sub(lbeta, lb0);
    let kb0 = b.mul(kstat, b0);
    let log_term_raw = b.mul(kb0, dlog);
    let log_term = b.where_(b0_nz, log_term_raw, c0);
    let diff = b.sub(beta, b0);
    let lin_term = b.mul(kstat, diff);
    let per_elem = b.sub(lin_term, log_term);
    let out = b.sum_last_any(per_elem);
    b.finish(out, Rank::Any)
}

/// 113: `bb_lbeta_normal_add_full(beta, b0, kstat)` — full normal-additive constraint NLL.
pub fn build_bb_lbeta_normal_add_full() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_LBETA_NORMAL_ADD_FULL,
        k.n_params == 3,
        k.ret_rank == Rank::Scalar,
{
    let mut b = KernelBuilder::new(
        KID_BB_LBETA_NORMAL_ADD_FULL,
        vec![Rank::Any, Rank::Any, Rank::Any],
    );
    let beta = b.param(0);
    let b0 = b.param(1);
    let kstat = b.param(2);
    let c0 = b.c(ConstVal::Int(0));
    let half = b.c(ConstVal::Rat(1, 2));
    let hl2p = b.c(ConstVal::HalfLog2Pi);
    let diff = b.sub(beta, b0);
    let sq_d = b.sq(diff);
    let quad = b.mul(half, sq_d);
    let k_pos = b.gt(kstat, c0);
    let lk = b.safe_log(kstat, k_pos);
    let h_lk = b.mul(half, lk);
    let log_s = b.where_(k_pos, h_lk, c0);
    let q_p = b.add(quad, hl2p);
    let per = b.sub(q_p, log_s);
    let out = b.sum_all(per);
    b.finish(out, Rank::Scalar)
}

/// 114: `bb_dynamic_split_zero_var(n_zero_var, n_active, s_dyn)` — `n_zero_var + n_active * (1 - s_dyn)`.
pub fn build_bb_dynamic_split_zero_var() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_DYNAMIC_SPLIT_ZERO_VAR,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_BB_DYNAMIC_SPLIT_ZERO_VAR,
        vec![Rank::Any, Rank::Any, Rank::Any],
    );
    let n_zero_var = b.param(0);
    let n_active = b.param(1);
    let s_dyn = b.param(2);
    let c1 = b.c(ConstVal::Int(1));
    let om = b.sub(c1, s_dyn);
    let add_term = b.mul(n_active, om);
    let out = b.add(n_zero_var, add_term);
    b.finish(out, Rank::Any)
}

/// 115: `bb_cov_normal_mult_lite_system_a(n_active, data_cov_inv, kstat)`.
pub fn build_bb_cov_normal_mult_lite_system_a() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_COV_NORMAL_MULT_LITE_SYSTEM_A,
        k.n_params == 3,
        k.ret_rank == Rank::Mat2D,
{
    proof { lemma_bb_cov_system_diag_pos(2, 3, 4, 5); }
    let mut b = KernelBuilder::new(
        KID_BB_COV_NORMAL_MULT_LITE_SYSTEM_A,
        vec![Rank::Vec1D, Rank::Mat2D, Rank::Vec1D],
    );
    let n_active = b.param(0);
    let data_cov_inv = b.param(1);
    let kstat = b.param(2);
    let col = b.expand_last_1d(n_active);
    let row = b.expand_first_1d(n_active);
    let t1 = b.mul(col, data_cov_inv);
    let t2 = b.mul(t1, row);
    let dk = b.diag_1d_to_2d(kstat);
    let out = b.add(t2, dk);
    b.finish(out, Rank::Mat2D)
}

/// 116: `bb_cov_normal_mult_lite_rhs(n_active, n_zero_var, nobs, data_cov_inv, kstat, b0)`.
pub fn build_bb_cov_normal_mult_lite_rhs() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_COV_NORMAL_MULT_LITE_RHS,
        k.n_params == 6,
        k.ret_rank == Rank::Vec1D,
{
    let mut b = KernelBuilder::new(
        KID_BB_COV_NORMAL_MULT_LITE_RHS,
        vec![Rank::Vec1D, Rank::Vec1D, Rank::Vec1D, Rank::Mat2D, Rank::Vec1D, Rank::Vec1D],
    );
    let n_active = b.param(0);
    let n_zero_var = b.param(1);
    let nobs = b.param(2);
    let data_cov_inv = b.param(3);
    let kstat = b.param(4);
    let b0 = b.param(5);
    let diff = b.sub(nobs, n_zero_var);
    let mv = b.matmul_mv(data_cov_inv, diff);
    let t1 = b.mul(n_active, mv);
    let t2 = b.mul(kstat, b0);
    let out = b.add(t1, t2);
    b.finish(out, Rank::Vec1D)
}

/// 117: `bb_cov_normal_add_lite_system_a(sbeta, data_cov_inv)`.
pub fn build_bb_cov_normal_add_lite_system_a() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_COV_NORMAL_ADD_LITE_SYSTEM_A,
        k.n_params == 2,
        k.ret_rank == Rank::Mat2D,
{
    let mut b = KernelBuilder::new(
        KID_BB_COV_NORMAL_ADD_LITE_SYSTEM_A,
        vec![Rank::Vec1D, Rank::Mat2D],
    );
    let sbeta = b.param(0);
    let data_cov_inv = b.param(1);
    let col = b.expand_last_1d(sbeta);
    let row = b.expand_first_1d(sbeta);
    let t1 = b.mul(col, data_cov_inv);
    let t2 = b.mul(t1, row);
    let ones = b.ones_like(sbeta);
    let eye = b.diag_1d_to_2d(ones);
    let out = b.add(t2, eye);
    b.finish(out, Rank::Mat2D)
}

/// 118: `bb_cov_normal_add_lite_rhs(sbeta, nexp, nobs, data_cov_inv, b0)`.
pub fn build_bb_cov_normal_add_lite_rhs() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_COV_NORMAL_ADD_LITE_RHS,
        k.n_params == 5,
        k.ret_rank == Rank::Vec1D,
{
    let mut b = KernelBuilder::new(
        KID_BB_COV_NORMAL_ADD_LITE_RHS,
        vec![Rank::Vec1D, Rank::Vec1D, Rank::Vec1D, Rank::Mat2D, Rank::Vec1D],
    );
    let sbeta = b.param(0);
    let nexp = b.param(1);
    let nobs = b.param(2);
    let data_cov_inv = b.param(3);
    let b0 = b.param(4);
    let diff = b.sub(nobs, nexp);
    let mv = b.matmul_mv(data_cov_inv, diff);
    let scaled = b.mul(sbeta, mv);
    let out = b.add(scaled, b0);
    b.finish(out, Rank::Vec1D)
}

/// 119: `bb_cov_normal_full_system_a(diag_weights, data_cov_inv)`.
pub fn build_bb_cov_normal_full_system_a() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_COV_NORMAL_FULL_SYSTEM_A,
        k.n_params == 2,
        k.ret_rank == Rank::Mat2D,
{
    let mut b = KernelBuilder::new(
        KID_BB_COV_NORMAL_FULL_SYSTEM_A,
        vec![Rank::Vec1D, Rank::Mat2D],
    );
    let diag_weights = b.param(0);
    let data_cov_inv = b.param(1);
    let col = b.expand_last_1d(diag_weights);
    let prod = b.mul(col, data_cov_inv);
    let ones = b.ones_like(diag_weights);
    let eye = b.diag_1d_to_2d(ones);
    let out = b.add(prod, eye);
    b.finish(out, Rank::Mat2D)
}

/// 120: `bb_cov_normal_full_rhs(diag_weights, nexp_shift, nobs, data_cov_inv, beta0_sum)`.
pub fn build_bb_cov_normal_full_rhs() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_COV_NORMAL_FULL_RHS,
        k.n_params == 5,
        k.ret_rank == Rank::Vec1D,
{
    let mut b = KernelBuilder::new(
        KID_BB_COV_NORMAL_FULL_RHS,
        vec![Rank::Vec1D, Rank::Vec1D, Rank::Vec1D, Rank::Mat2D, Rank::Vec1D],
    );
    let diag_weights = b.param(0);
    let nexp_shift = b.param(1);
    let nobs = b.param(2);
    let data_cov_inv = b.param(3);
    let beta0_sum = b.param(4);
    let diff = b.sub(nobs, nexp_shift);
    let mv = b.matmul_mv(data_cov_inv, diff);
    let scaled = b.mul(diag_weights, mv);
    let out = b.add(scaled, beta0_sum);
    b.finish(out, Rank::Vec1D)
}

/// 121: `bb_betavar_dbeta(beta, kstat, betamask)`.
pub fn build_bb_betavar_dbeta() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_BETAVAR_DBETA,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_BB_BETAVAR_DBETA,
        vec![Rank::Any, Rank::Any, Rank::Any],
    );
    let beta = b.param(0);
    let kstat = b.param(1);
    let betamask = b.param(2);
    let c0 = b.c(ConstVal::Int(0));
    let c1 = b.c(ConstVal::Int(1));
    let s_k = b.sqrt_safe(kstat);
    let bm1 = b.sub(beta, c1);
    let db = b.mul(s_k, bm1);
    let masked = b.ne_(betamask, c0);
    let out = b.where_(masked, c0, db);
    b.finish(out, Rank::Any)
}

/// 122: `bb_betavar_apply_norm(norm_val, n0, var_val)`.
pub fn build_bb_betavar_apply_norm() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_BETAVAR_APPLY_NORM,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_BB_BETAVAR_APPLY_NORM,
        vec![Rank::Any, Rank::Any, Rank::Any],
    );
    let norm_val = b.param(0);
    let n0 = b.param(1);
    let var_val = b.param(2);
    let c0 = b.c(ConstVal::Int(0));
    let c1 = b.c(ConstVal::Int(1));
    let pos = b.gt(n0, c0);
    let ratio = b.safe_div(var_val, n0, pos);
    let fac = b.add(c1, ratio);
    let scaled = b.mul(norm_val, fac);
    let out = b.where_(pos, scaled, norm_val);
    b.finish(out, Rank::Any)
}

/// 123: `bb_normal_add_redistribute(norm_val, active_norm, n_active_bin, sbeta, beta)`.
pub fn build_bb_normal_add_redistribute() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_NORMAL_ADD_REDISTRIBUTE,
        k.n_params == 5,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_BB_NORMAL_ADD_REDISTRIBUTE,
        vec![Rank::Any, Rank::Any, Rank::Any, Rank::Any, Rank::Any],
    );
    let norm_val = b.param(0);
    let active_norm = b.param(1);
    let n_active_bin = b.param(2);
    let sbeta = b.param(3);
    let beta = b.param(4);
    let c0 = b.c(ConstVal::Int(0));
    let nz = b.ne_(n_active_bin, c0);
    let sb = b.mul(sbeta, beta);
    let num = b.mul(sb, active_norm);
    let add_raw = b.safe_div(num, n_active_bin, nz);
    let add = b.where_(nz, add_raw, c0);
    let out = b.add(norm_val, add);
    b.finish(out, Rank::Any)
}

// ============================================================================
// Group 6: Extended MC-Stat Debiasing, Sandwich Covariance, & GoF (124..134)
// ============================================================================

/// 124: `mcstat_jackknife_w_full(a_val, b_val)` — `(a + b)^2 / (2 a b)`.
pub fn build_mcstat_jackknife_w_full() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_MCSTAT_JACKKNIFE_W_FULL,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(KID_MCSTAT_JACKKNIFE_W_FULL, vec![Rank::Any, Rank::Any]);
    let a_val = b.param(0);
    let b_val = b.param(1);
    let c0 = b.c(ConstVal::Int(0));
    let c2 = b.c(ConstVal::Int(2));
    let k_sum = b.add(a_val, b_val);
    let k2 = b.sq(k_sum);
    let ab = b.mul(a_val, b_val);
    let den = b.mul(c2, ab);
    let pos = b.gt(den, c0);
    let ratio = b.safe_div(k2, den, pos);
    let out = b.where_(pos, ratio, c0);
    b.finish(out, Rank::Any)
}

/// 125: `mcstat_jackknife_w_half(num_val, den_val)` — `num / (2 * den)`.
pub fn build_mcstat_jackknife_w_half() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_MCSTAT_JACKKNIFE_W_HALF,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(KID_MCSTAT_JACKKNIFE_W_HALF, vec![Rank::Any, Rank::Any]);
    let num_val = b.param(0);
    let den_val = b.param(1);
    let c0 = b.c(ConstVal::Int(0));
    let c2 = b.c(ConstVal::Int(2));
    let d2 = b.mul(c2, den_val);
    let pos = b.gt(d2, c0);
    let ratio = b.safe_div(num_val, d2, pos);
    let out = b.where_(pos, ratio, c0);
    b.finish(out, Rank::Any)
}

/// 126: `fold_bound_stability_limit_kernel(k_val, b_val, factor)` — `factor * log(k / b)`.
pub fn build_fold_bound_stability_limit() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_FOLD_BOUND_STABILITY_LIMIT,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_FOLD_BOUND_STABILITY_LIMIT,
        vec![Rank::Any, Rank::Any, Rank::Any],
    );
    let k_val = b.param(0);
    let b_val = b.param(1);
    let factor = b.param(2);
    let c0 = b.c(ConstVal::Int(0));
    let k_pos = b.gt(k_val, c0);
    let b_pos = b.gt(b_val, c0);
    let ok = b.and_(k_pos, b_pos);
    let ratio = b.safe_div(k_val, b_val, ok);
    let lg = b.safe_log(ratio, ok);
    let prod = b.mul(factor, lg);
    let out = b.where_(ok, prod, c0);
    b.finish(out, Rank::Any)
}

/// 127: `mcstat_fold_yield_log_normal(norm_val, rnorm_val, logsnorm)`.
pub fn build_mcstat_fold_yield_log_normal() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_MCSTAT_FOLD_YIELD_LOG_NORMAL,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_MCSTAT_FOLD_YIELD_LOG_NORMAL,
        vec![Rank::Any, Rank::Any, Rank::Any],
    );
    let norm_val = b.param(0);
    let rnorm_val = b.param(1);
    let logsnorm = b.param(2);
    let ex = b.clipped_exp(logsnorm);
    let rn_ex = b.mul(rnorm_val, ex);
    let out = b.mul(rn_ex, norm_val);
    b.finish(out, Rank::Any)
}

/// 128: `mcstat_fold_yield_normal(norm_val, rnorm_val, logsnorm, add_scale)`.
pub fn build_mcstat_fold_yield_normal() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_MCSTAT_FOLD_YIELD_NORMAL,
        k.n_params == 4,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_MCSTAT_FOLD_YIELD_NORMAL,
        vec![Rank::Any, Rank::Any, Rank::Any, Rank::Any],
    );
    let norm_val = b.param(0);
    let rnorm_val = b.param(1);
    let logsnorm = b.param(2);
    let add_scale = b.param(3);
    let base = b.mul(norm_val, rnorm_val);
    let shift = b.mul(add_scale, logsnorm);
    let out = b.add(base, shift);
    b.finish(out, Rank::Any)
}

/// 129: `kfold_u_stat_combine(q_sum, q_f, k_val)` — `0.5 * (k / (k - 1)) * (q_sum - q_f)`.
pub fn build_kfold_u_stat_combine() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_KFOLD_U_STAT_COMBINE,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    proof { lemma_kfold_u_stat_scale_pos(2); }
    let mut b = KernelBuilder::new(
        KID_KFOLD_U_STAT_COMBINE,
        vec![Rank::Any, Rank::Any, Rank::Any],
    );
    let q_sum = b.param(0);
    let q_f = b.param(1);
    let k_val = b.param(2);
    let c0 = b.c(ConstVal::Int(0));
    let c1 = b.c(ConstVal::Int(1));
    let half = b.c(ConstVal::Rat(1, 2));
    let km1 = b.sub(k_val, c1);
    let pos = b.gt(km1, c0);
    let ratio = b.safe_div(k_val, km1, pos);
    let coeff = b.where_(pos, ratio, c1);
    let diff = b.sub(q_sum, q_f);
    let h_c = b.mul(half, coeff);
    let out = b.mul(h_c, diff);
    b.finish(out, Rank::Any)
}

/// 130: `mcstat_split_meat_cov_apply(v_val, u_val, vu_val, vsum_val)`.
pub fn build_mcstat_split_meat_cov_apply() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_MCSTAT_SPLIT_MEAT_COV_APPLY,
        k.n_params == 4,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_MCSTAT_SPLIT_MEAT_COV_APPLY,
        vec![Rank::Any, Rank::Any, Rank::Any, Rank::Any],
    );
    let v_val = b.param(0);
    let u_val = b.param(1);
    let vu_val = b.param(2);
    let vsum_val = b.param(3);
    let c0 = b.c(ConstVal::Int(0));
    let pos = b.gt(vsum_val, c0);
    let ratio = b.safe_div(vu_val, vsum_val, pos);
    let proj = b.where_(pos, ratio, c0);
    let t1 = b.mul(v_val, u_val);
    let t2 = b.mul(v_val, proj);
    let out = b.sub(t1, t2);
    b.finish(out, Rank::Any)
}

/// 131: `sandwich_cov_form(ainv_mat, meat_cov)` — symmetrized `A^{-1} B A^{-1}`.
pub fn build_sandwich_cov_form() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_SANDWICH_COV_FORM,
        k.n_params == 2,
        k.ret_rank == Rank::Mat2D,
{
    let mut b = KernelBuilder::new(KID_SANDWICH_COV_FORM, vec![Rank::Mat2D, Rank::Mat2D]);
    let ainv_mat = b.param(0);
    let meat_cov = b.param(1);
    let half = b.c(ConstVal::Rat(1, 2));
    let ab = b.matmul_mm(ainv_mat, meat_cov);
    let s = b.matmul_mm(ab, ainv_mat);
    let st = b.transpose_2d(s);
    let sum = b.add(s, st);
    let out = b.mul(half, sum);
    b.finish(out, Rank::Mat2D)
}

/// 132: `mcstat_adjusted_d2nll(dnll, factor)` — `2 * dnll * factor`.
pub fn build_mcstat_adjusted_d2nll() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_MCSTAT_ADJUSTED_D2NLL,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(KID_MCSTAT_ADJUSTED_D2NLL, vec![Rank::Any, Rank::Any]);
    let dnll = b.param(0);
    let factor = b.param(1);
    let c2 = b.c(ConstVal::Int(2));
    let t1 = b.mul(c2, dnll);
    let out = b.mul(t1, factor);
    b.finish(out, Rank::Any)
}

/// 133: `mcstat_gof_satterthwaite_c(shrink, rho, n_con)`.
pub fn build_mcstat_gof_satterthwaite_c() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_MCSTAT_GOF_SATTERTHWAITE_C,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    proof { lemma_mcstat_gof_satterthwaite_bounds(2, 1, 3, 5); }
    let mut b = KernelBuilder::new(
        KID_MCSTAT_GOF_SATTERTHWAITE_C,
        vec![Rank::Any, Rank::Any, Rank::Any],
    );
    let shrink = b.param(0);
    let rho = b.param(1);
    let n_con = b.param(2);
    let c0 = b.c(ConstVal::Int(0));
    let c1 = b.c(ConstVal::Int(1));
    let one_p_r = b.add(c1, rho);
    let lam = b.mul(shrink, one_p_r);
    let lam2 = b.sq(lam);
    let sl = b.sum_all(lam);
    let sl2 = b.sum_all(lam2);
    let s1 = b.add(sl, n_con);
    let s2 = b.add(sl2, n_con);
    let pos = b.gt(s1, c0);
    let ratio = b.safe_div(s2, s1, pos);
    let out = b.where_(pos, ratio, c1);
    b.finish(out, Rank::Any)
}

/// 134: `mcstat_gof_g_var(shrink, rho, a_val, b_val)`.
pub fn build_mcstat_gof_g_var() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_MCSTAT_GOF_G_VAR,
        k.n_params == 4,
        k.ret_rank == Rank::Scalar,
{
    let mut b = KernelBuilder::new(
        KID_MCSTAT_GOF_G_VAR,
        vec![Rank::Any, Rank::Any, Rank::Any, Rank::Any],
    );
    let shrink = b.param(0);
    let rho = b.param(1);
    let a_val = b.param(2);
    let b_val = b.param(3);
    let c0 = b.c(ConstVal::Int(0));
    let c1 = b.c(ConstVal::Int(1));
    let c2 = b.c(ConstVal::Int(2));
    let ab = b.mul(a_val, b_val);
    let pos = b.gt(ab, c0);
    let amb = b.sub(a_val, b_val);
    let amb2 = b.sq(amb);
    let asym_raw = b.safe_div(amb2, ab, pos);
    let asym = b.where_(pos, asym_raw, c0);
    let r2 = b.sq(rho);
    let t1 = b.mul(c2, r2);
    let opr = b.add(c1, rho);
    let r_opr = b.mul(opr, rho);
    let t2 = b.mul(r_opr, asym);
    let inner = b.add(t1, t2);
    let s2 = b.sq(shrink);
    let per = b.mul(s2, inner);
    let out = b.sum_all(per);
    b.finish(out, Rank::Scalar)
}

// ============================================================================
// Group 7: Constraints, Diagnostics, Chi2, IO/TensorWriter, & Trust-Region (135..162)
// ============================================================================

/// 135: `schur_face_release_curvature(z_vec, hess_mat, u_vec, cov_t_mat)`.
pub fn build_schur_face_release_curvature() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_SCHUR_FACE_RELEASE_CURVATURE,
        k.n_params == 4,
        k.ret_rank == Rank::Scalar,
{
    let mut b = KernelBuilder::new(
        KID_SCHUR_FACE_RELEASE_CURVATURE,
        vec![Rank::Vec1D, Rank::Mat2D, Rank::Vec1D, Rank::Mat2D],
    );
    let z_vec = b.param(0);
    let hess_mat = b.param(1);
    let u_vec = b.param(2);
    let cov_t_mat = b.param(3);
    let zhz = b.einsum_quad(z_vec, hess_mat);
    let utu = b.einsum_quad(u_vec, cov_t_mat);
    let out = b.sub(zhz, utu);
    b.finish(out, Rank::Scalar)
}

/// 136: `quad_ratio_half(q_val, s_val)` — `0.5 * q^2 / s` where `s > 0`, else `0`.
pub fn build_quad_ratio_half() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_QUAD_RATIO_HALF,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    proof { lemma_schur_and_chi2_nonneg(3, 5, 2, 4); }
    let mut b = KernelBuilder::new(KID_QUAD_RATIO_HALF, vec![Rank::Any, Rank::Any]);
    let q_val = b.param(0);
    let s_val = b.param(1);
    let c0 = b.c(ConstVal::Int(0));
    let half = b.c(ConstVal::Rat(1, 2));
    let pos = b.gt(s_val, c0);
    let q2 = b.sq(q_val);
    let hq2 = b.mul(half, q2);
    let ratio = b.safe_div(hq2, s_val, pos);
    let out = b.where_(pos, ratio, c0);
    b.finish(out, Rank::Any)
}

/// 137: `constraint_release_step_size(slope, curv, j_dot_d)`.
pub fn build_constraint_release_step_size() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_CONSTRAINT_RELEASE_STEP_SIZE,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_CONSTRAINT_RELEASE_STEP_SIZE,
        vec![Rank::Any, Rank::Any, Rank::Any],
    );
    let slope = b.param(0);
    let curv = b.param(1);
    let j_dot_d = b.param(2);
    let c0 = b.c(ConstVal::Int(0));
    let c_step = b.c(ConstVal::Rat(1, 1000));
    let c_min = b.c(ConstVal::MinPos1e300);
    let c_pos = b.gt(curv, c0);
    let neg_s = b.neg(slope);
    let t_newt = b.safe_div(neg_s, curv, c_pos);
    let abs_jd = b.abs(j_dot_d);
    let den_fb = b.max(abs_jd, c_min);
    let t_fb = b.div(c_step, den_fb);
    let out = b.where_(c_pos, t_newt, t_fb);
    b.finish(out, Rank::Any)
}

/// 138: `grouped_quadrature_impact(imp_mat)` — `sqrt(sum_last(imp^2))`.
pub fn build_grouped_quadrature_impact() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_GROUPED_QUADRATURE_IMPACT,
        k.n_params == 1,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(KID_GROUPED_QUADRATURE_IMPACT, vec![Rank::Any]);
    let imp_mat = b.param(0);
    let sq_i = b.sq(imp_mat);
    let s = b.sum_last_any(sq_i);
    let out = b.sqrt_safe(s);
    b.finish(out, Rank::Any)
}

/// 139: `quadrature_sum_sigma(var_a, var_b)` — `sqrt(max(var_a, 0) + max(var_b, 0))`.
pub fn build_quadrature_sum_sigma() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_QUADRATURE_SUM_SIGMA,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(KID_QUADRATURE_SUM_SIGMA, vec![Rank::Any, Rank::Any]);
    let var_a = b.param(0);
    let var_b = b.param(1);
    let c0 = b.c(ConstVal::Int(0));
    let va = b.max(var_a, c0);
    let vb = b.max(var_b, c0);
    let tot = b.add(va, vb);
    let out = b.sqrt_safe(tot);
    b.finish(out, Rank::Any)
}

/// 140: `group_impact_from_solve(vg_mat, sol_mat)` — `sqrt(max(sum_last(vg * sol), 0))`.
pub fn build_group_impact_from_solve() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_GROUP_IMPACT_FROM_SOLVE,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(KID_GROUP_IMPACT_FROM_SOLVE, vec![Rank::Any, Rank::Any]);
    let vg_mat = b.param(0);
    let sol_mat = b.param(1);
    let prod = b.mul(vg_mat, sol_mat);
    let quad = b.sum_last_any(prod);
    let out = b.sqrt_safe(quad);
    b.finish(out, Rank::Any)
}

/// 141: `cov_to_corr_scale(var_vec)` — `1 / sqrt(var)` where `var > 0`, else `0`.
pub fn build_cov_to_corr_scale() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_COV_TO_CORR_SCALE,
        k.n_params == 1,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(KID_COV_TO_CORR_SCALE, vec![Rank::Any]);
    let var_vec = b.param(0);
    let c0 = b.c(ConstVal::Int(0));
    let c1 = b.c(ConstVal::Int(1));
    let pos = b.gt(var_vec, c0);
    let sd = b.sqrt_safe(var_vec);
    let inv = b.safe_div(c1, sd, pos);
    let out = b.where_(pos, inv, c0);
    b.finish(out, Rank::Any)
}

/// 142: `cov_scale_symmetric(cov_mat, scale_vec)` — symmetrized `diag(s) C diag(s)`.
pub fn build_cov_scale_symmetric() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_COV_SCALE_SYMMETRIC,
        k.n_params == 2,
        k.ret_rank == Rank::Mat2D,
{
    let mut b = KernelBuilder::new(KID_COV_SCALE_SYMMETRIC, vec![Rank::Mat2D, Rank::Vec1D]);
    let cov_mat = b.param(0);
    let scale_vec = b.param(1);
    let half = b.c(ConstVal::Rat(1, 2));
    let col = b.expand_last_1d(scale_vec);
    let row = b.expand_first_1d(scale_vec);
    let t1 = b.mul(col, cov_mat);
    let m = b.mul(t1, row);
    let mt = b.transpose_2d(m);
    let sum = b.add(m, mt);
    let out = b.mul(half, sum);
    b.finish(out, Rank::Mat2D)
}

/// 143: `chi2_from_eigenmodes(z_vec, lam_vec, keep_mask)` — `sum(where(keep, z^2 / lam, 0))`.
pub fn build_chi2_from_eigenmodes() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_CHI2_FROM_EIGENMODES,
        k.n_params == 3,
        k.ret_rank == Rank::Scalar,
{
    let mut b = KernelBuilder::new(
        KID_CHI2_FROM_EIGENMODES,
        vec![Rank::Vec1D, Rank::Vec1D, Rank::Vec1D],
    );
    let z_vec = b.param(0);
    let lam_vec = b.param(1);
    let keep_mask = b.param(2);
    let c0 = b.c(ConstVal::Int(0));
    let keep = b.ne_(keep_mask, c0);
    let l_pos = b.gt(lam_vec, c0);
    let ok = b.and_(keep, l_pos);
    let z2 = b.sq(z_vec);
    let ratio = b.safe_div(z2, lam_vec, ok);
    let per = b.where_(ok, ratio, c0);
    let out = b.sum_all(per);
    b.finish(out, Rank::Scalar)
}

/// 144: `chi2_fit_response_bb_share_full(kb2_mat, curv_mat)` — multi-process full-BB share.
pub fn build_chi2_fit_response_bb_share_full() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_CHI2_FIT_RESPONSE_BB_SHARE_FULL,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_CHI2_FIT_RESPONSE_BB_SHARE_FULL,
        vec![Rank::Any, Rank::Any],
    );
    let kb2_mat = b.param(0);
    let curv_mat = b.param(1);
    let c0 = b.c(ConstVal::Int(0));
    let c1 = b.c(ConstVal::Int(1));
    let kb_pos = b.gt(kb2_mat, c0);
    let c_pos = b.gt(curv_mat, c0);
    let c_nonpos = b.le(curv_mat, c0);
    let active = b.and_(kb_pos, c_pos);
    let free_elem = b.and_(kb_pos, c_nonpos);
    let free = b.any_last_any(free_elem);
    let ratio_raw = b.safe_div(kb2_mat, curv_mat, c_pos);
    let ratio = b.where_(active, ratio_raw, c0);
    let r_sum = b.sum_last_any(ratio);
    let den = b.add(c1, r_sum);
    let share = b.div(c1, den);
    let out = b.where_(free, c0, share);
    b.finish(out, Rank::Any)
}

/// 145: `gaussian_asimov_q(mu, mu0, xerr)` — `((mu - mu0) / xerr)^2`.
pub fn build_gaussian_asimov_q() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_GAUSSIAN_ASIMOV_Q,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_GAUSSIAN_ASIMOV_Q,
        vec![Rank::Any, Rank::Any, Rank::Any],
    );
    let mu = b.param(0);
    let mu0 = b.param(1);
    let xerr = b.param(2);
    let c0 = b.c(ConstVal::Int(0));
    let nz = b.ne_(xerr, c0);
    let diff = b.sub(mu, mu0);
    let ratio = b.safe_div(diff, xerr, nz);
    let r_safe = b.where_(nz, ratio, c0);
    let out = b.sq(r_safe);
    b.finish(out, Rank::Any)
}

/// 146: `external_gaussian_combine_prec(hess_p, hess_e)` — symmetrized `H_p + H_e`.
pub fn build_external_gaussian_combine_prec() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_EXTERNAL_GAUSSIAN_COMBINE_PREC,
        k.n_params == 2,
        k.ret_rank == Rank::Mat2D,
{
    let mut b = KernelBuilder::new(
        KID_EXTERNAL_GAUSSIAN_COMBINE_PREC,
        vec![Rank::Mat2D, Rank::Mat2D],
    );
    let hess_p = b.param(0);
    let hess_e = b.param(1);
    let half = b.c(ConstVal::Rat(1, 2));
    let s = b.add(hess_p, hess_e);
    let st = b.transpose_2d(s);
    let sum = b.add(s, st);
    let out = b.mul(half, sum);
    b.finish(out, Rank::Mat2D)
}

/// 147: `external_gaussian_combine_rhs(hess_p, mean_p, hess_e, mean_e)` — `H_p m_p + H_e m_e`.
pub fn build_external_gaussian_combine_rhs() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_EXTERNAL_GAUSSIAN_COMBINE_RHS,
        k.n_params == 4,
        k.ret_rank == Rank::Vec1D,
{
    let mut b = KernelBuilder::new(
        KID_EXTERNAL_GAUSSIAN_COMBINE_RHS,
        vec![Rank::Mat2D, Rank::Vec1D, Rank::Mat2D, Rank::Vec1D],
    );
    let hess_p = b.param(0);
    let mean_p = b.param(1);
    let hess_e = b.param(2);
    let mean_e = b.param(3);
    let t1 = b.matmul_mv(hess_p, mean_p);
    let t2 = b.matmul_mv(hess_e, mean_e);
    let out = b.add(t1, t2);
    b.finish(out, Rank::Vec1D)
}

/// 148: `edm_dot_half(grad_vec, sol_vec)` — `0.5 * dot(grad_vec, sol_vec)`.
pub fn build_edm_dot_half() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_EDM_DOT_HALF,
        k.n_params == 2,
        k.ret_rank == Rank::Scalar,
{
    let mut b = KernelBuilder::new(KID_EDM_DOT_HALF, vec![Rank::Vec1D, Rank::Vec1D]);
    let grad_vec = b.param(0);
    let sol_vec = b.param(1);
    let half = b.c(ConstVal::Rat(1, 2));
    let prod = b.mul(grad_vec, sol_vec);
    let s = b.sum_all(prod);
    let out = b.mul(half, s);
    b.finish(out, Rank::Scalar)
}

/// 149: `gaussian_lognorm_from_logdet(k_dim, logdet)` — `0.5 * (k * log(2*pi) - logdet)`.
pub fn build_gaussian_lognorm_from_logdet() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_GAUSSIAN_LOGNORM_FROM_LOGDET,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_GAUSSIAN_LOGNORM_FROM_LOGDET,
        vec![Rank::Any, Rank::Any],
    );
    let k_dim = b.param(0);
    let logdet = b.param(1);
    let half = b.c(ConstVal::Rat(1, 2));
    let l2p = b.c(ConstVal::Log2Pi);
    let kl = b.mul(k_dim, l2p);
    let diff = b.sub(kl, logdet);
    let out = b.mul(half, diff);
    b.finish(out, Rank::Any)
}

/// 150: `bb_sumw2_from_kstat(sumw, kstat)` — legacy `sumw^2 / kstat` where `kstat != 0`, else `sumw`.
pub fn build_bb_sumw2_from_kstat() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_BB_SUMW2_FROM_KSTAT,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(KID_BB_SUMW2_FROM_KSTAT, vec![Rank::Any, Rank::Any]);
    let sumw = b.param(0);
    let kstat = b.param(1);
    let c0 = b.c(ConstVal::Int(0));
    let nz = b.ne_(kstat, c0);
    let sw2 = b.sq(sumw);
    let ratio = b.safe_div(sw2, kstat, nz);
    let out = b.where_(nz, ratio, sumw);
    b.finish(out, Rank::Any)
}

/// 151: `tensor_writer_logk_log_normal(syst_val, norm_val, kfac, logkepsilon)`.
pub fn build_tensor_writer_logk_log_normal() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_TENSOR_WRITER_LOGK_LOG_NORMAL,
        k.n_params == 4,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_TENSOR_WRITER_LOGK_LOG_NORMAL,
        vec![Rank::Any, Rank::Any, Rank::Any, Rank::Any],
    );
    let syst_val = b.param(0);
    let norm_val = b.param(1);
    let kfac = b.param(2);
    let logkepsilon = b.param(3);
    let c0 = b.c(ConstVal::Int(0));
    let prod = b.mul(norm_val, syst_val);
    let same_sign = b.gt(prod, c0);
    let ratio = b.safe_div(syst_val, norm_val, same_sign);
    let r_pos = b.gt(ratio, c0);
    let ok = b.and_(same_sign, r_pos);
    let lg = b.safe_log(ratio, ok);
    let lk = b.mul(kfac, lg);
    let out = b.where_(ok, lk, logkepsilon);
    b.finish(out, Rank::Any)
}

/// 152: `tensor_writer_logk_normal(syst_val, norm_val, kfac)` — `kfac * (syst - norm)`.
pub fn build_tensor_writer_logk_normal() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_TENSOR_WRITER_LOGK_NORMAL,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_TENSOR_WRITER_LOGK_NORMAL,
        vec![Rank::Any, Rank::Any, Rank::Any],
    );
    let syst_val = b.param(0);
    let norm_val = b.param(1);
    let kfac = b.param(2);
    let diff = b.sub(syst_val, norm_val);
    let out = b.mul(kfac, diff);
    b.finish(out, Rank::Any)
}

/// 153: `asym_syst_conservative(logkup, logkdn)` — envelope `where(|up| > |dn|, up, dn)`.
pub fn build_asym_syst_conservative() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_ASYM_SYST_CONSERVATIVE,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    proof { lemma_asym_syst_identities(3, 3); }
    let mut b = KernelBuilder::new(KID_ASYM_SYST_CONSERVATIVE, vec![Rank::Any, Rank::Any]);
    let logkup = b.param(0);
    let logkdn = b.param(1);
    let au = b.abs(logkup);
    let ad = b.abs(logkdn);
    let gt = b.gt(au, ad);
    let out = b.where_(gt, logkup, logkdn);
    b.finish(out, Rank::Any)
}

/// 154: `asym_syst_avg(logkup, logkdn)` — `0.5 * (logkup + logkdn)`.
pub fn build_asym_syst_avg() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_ASYM_SYST_AVG,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(KID_ASYM_SYST_AVG, vec![Rank::Any, Rank::Any]);
    let logkup = b.param(0);
    let logkdn = b.param(1);
    let half = b.c(ConstVal::Rat(1, 2));
    let s = b.add(logkup, logkdn);
    let out = b.mul(half, s);
    b.finish(out, Rank::Any)
}

/// 155: `asym_syst_halfdiff(logkup, logkdn, diff_fact)` — `0.5 * diff_fact * (logkup - logkdn)`.
pub fn build_asym_syst_halfdiff() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_ASYM_SYST_HALFDIFF,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_ASYM_SYST_HALFDIFF,
        vec![Rank::Any, Rank::Any, Rank::Any],
    );
    let logkup = b.param(0);
    let logkdn = b.param(1);
    let diff_fact = b.param(2);
    let half = b.c(ConstVal::Rat(1, 2));
    let d = b.sub(logkup, logkdn);
    let hd = b.mul(half, diff_fact);
    let out = b.mul(hd, d);
    b.finish(out, Rank::Any)
}

/// 156: `global_impacts_bb_var(dx_db0, var_b0)` — `sum_last(dx_db0^2 * var_b0)`.
pub fn build_global_impacts_bb_var() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_GLOBAL_IMPACTS_BB_VAR,
        k.n_params == 2,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(KID_GLOBAL_IMPACTS_BB_VAR, vec![Rank::Any, Rank::Any]);
    let dx_db0 = b.param(0);
    let var_b0 = b.param(1);
    let dx2 = b.sq(dx_db0);
    let prod = b.mul(dx2, var_b0);
    let out = b.sum_last_any(prod);
    b.finish(out, Rank::Any)
}

/// 157: `inv_precision_to_var(cw)` — `1 / cw` where `cw > 0`, else `0`.
pub fn build_inv_precision_to_var() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_INV_PRECISION_TO_VAR,
        k.n_params == 1,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(KID_INV_PRECISION_TO_VAR, vec![Rank::Any]);
    let cw = b.param(0);
    let c0 = b.c(ConstVal::Int(0));
    let c1 = b.c(ConstVal::Int(1));
    let pos = b.gt(cw, c0);
    let inv = b.safe_div(c1, cw, pos);
    let out = b.where_(pos, inv, c0);
    b.finish(out, Rank::Any)
}

/// 158: `trust_region_pred_reduction(grad_vec, step_vec, hess_mat)` — `-(g^T p + 0.5 p^T H p)`.
pub fn build_trust_region_pred_reduction() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_TRUST_REGION_PRED_REDUCTION,
        k.n_params == 3,
        k.ret_rank == Rank::Scalar,
{
    let mut b = KernelBuilder::new(
        KID_TRUST_REGION_PRED_REDUCTION,
        vec![Rank::Vec1D, Rank::Vec1D, Rank::Mat2D],
    );
    let grad_vec = b.param(0);
    let step_vec = b.param(1);
    let hess_mat = b.param(2);
    let half = b.c(ConstVal::Rat(1, 2));
    let gp_v = b.mul(grad_vec, step_vec);
    let gp = b.sum_all(gp_v);
    let php = b.einsum_quad(step_vec, hess_mat);
    let h_php = b.mul(half, php);
    let dm = b.add(gp, h_php);
    let out = b.neg(dm);
    b.finish(out, Rank::Scalar)
}

/// 159: `trust_region_rho(f_old, f_new, pred_red)` — `(f_old - f_new) / pred_red` where `pred_red > 0`.
pub fn build_trust_region_rho() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_TRUST_REGION_RHO,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    let mut b = KernelBuilder::new(
        KID_TRUST_REGION_RHO,
        vec![Rank::Any, Rank::Any, Rank::Any],
    );
    let f_old = b.param(0);
    let f_new = b.param(1);
    let pred_red = b.param(2);
    let c0 = b.c(ConstVal::Int(0));
    let ok = b.gt(pred_red, c0);
    let act_red = b.sub(f_old, f_new);
    let ratio = b.safe_div(act_red, pred_red, ok);
    let out = b.where_(ok, ratio, c0);
    b.finish(out, Rank::Any)
}

/// 160: `trust_region_cauchy_alpha(grad_vec, hess_mat, tr_radius)`.
pub fn build_trust_region_cauchy_alpha() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_TRUST_REGION_CAUCHY_ALPHA,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
{
    proof { lemma_trust_region_cauchy_pred_reduction_pos(4, 3); }
    let mut b = KernelBuilder::new(
        KID_TRUST_REGION_CAUCHY_ALPHA,
        vec![Rank::Vec1D, Rank::Mat2D, Rank::Any],
    );
    let grad_vec = b.param(0);
    let hess_mat = b.param(1);
    let tr_radius = b.param(2);
    let c0 = b.c(ConstVal::Int(0));
    let g_sq = b.sq(grad_vec);
    let g2 = b.sum_all(g_sq);
    let gnorm = b.sqrt_safe(g2);
    let ghg = b.einsum_quad(grad_vec, hess_mat);
    let g_pos = b.gt(gnorm, c0);
    let ghg_pos = b.gt(ghg, c0);
    let unc = b.safe_div(g2, ghg, ghg_pos);
    let bnd_raw = b.safe_div(tr_radius, gnorm, g_pos);
    let bnd = b.where_(g_pos, bnd_raw, c0);
    let capped = b.min(unc, bnd);
    let out = b.where_(ghg_pos, capped, bnd);
    b.finish(out, Rank::Any)
}

/// 161: `trust_region_radius_update(tr_radius, step_norm, rho, max_radius)`.
pub fn build_trust_region_radius_update() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_TRUST_REGION_RADIUS_UPDATE,
        k.n_params == 4,
        k.ret_rank == Rank::Any,
{
    proof { lemma_trust_region_radius_pos(2, 10); }
    let mut b = KernelBuilder::new(
        KID_TRUST_REGION_RADIUS_UPDATE,
        vec![Rank::Any, Rank::Any, Rank::Any, Rank::Any],
    );
    let tr_radius = b.param(0);
    let step_norm = b.param(1);
    let rho = b.param(2);
    let max_radius = b.param(3);
    let c_q = b.c(ConstVal::Rat(1, 4));
    let c_3q = b.c(ConstVal::Rat(3, 4));
    let c_99 = b.c(ConstVal::Rat(99, 100));
    let c2 = b.c(ConstVal::Int(2));
    let shrink_c = b.lt(rho, c_q);
    let shrunk = b.mul(c_q, tr_radius);
    let rho_hi = b.gt(rho, c_3q);
    let thresh = b.mul(c_99, tr_radius);
    let on_bnd = b.ge(step_norm, thresh);
    let grow_c = b.and_(rho_hi, on_bnd);
    let dbl = b.mul(c2, tr_radius);
    let grown = b.min(dbl, max_radius);
    let kept_or_grown = b.where_(grow_c, grown, tr_radius);
    let out = b.where_(shrink_c, shrunk, kept_or_grown);
    b.finish(out, Rank::Any)
}

/// 162: `cov_to_corr_matrix(cov_mat)` — full covariance-to-correlation matrix.
pub fn build_cov_to_corr_matrix() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        k.name_id == KID_COV_TO_CORR_MATRIX,
        k.n_params == 1,
        k.ret_rank == Rank::Mat2D,
{
    let mut b = KernelBuilder::new(KID_COV_TO_CORR_MATRIX, vec![Rank::Mat2D]);
    let cov_mat = b.param(0);
    let c0 = b.c(ConstVal::Int(0));
    let c1 = b.c(ConstVal::Int(1));
    let half = b.c(ConstVal::Rat(1, 2));
    let d = b.diag_2d_to_1d(cov_mat);
    let pos = b.gt(d, c0);
    let sd = b.sqrt_safe(d);
    let inv_raw = b.safe_div(c1, sd, pos);
    let inv_sd = b.where_(pos, inv_raw, c0);
    let col = b.expand_last_1d(inv_sd);
    let row = b.expand_first_1d(inv_sd);
    let t1 = b.mul(col, cov_mat);
    let m = b.mul(t1, row);
    let mt = b.transpose_2d(m);
    let sum = b.add(m, mt);
    let out = b.mul(half, sum);
    b.finish(out, Rank::Mat2D)
}

/// Verified helper pushing one verified kernel while preserving the `forall` invariant in O(1) Z3 work.
fn push_verified(ks: &mut Vec<Kernel>, k: Kernel)
    requires
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id < 163,
        forall|i: int| 0 <= i < old(ks)@.len() ==> {
            let prev = #[trigger] old(ks)@[i];
            spec_well_scoped_kernel(prev) && spec_ad_safe_kernel(prev) && prev.name_id < 163
        },
    ensures
        final(ks)@.len() == old(ks)@.len() + 1,
        forall|i: int| 0 <= i < final(ks)@.len() ==> {
            let cur = #[trigger] final(ks)@[i];
            spec_well_scoped_kernel(cur) && spec_ad_safe_kernel(cur) && cur.name_id < 163
        },
{
    ks.push(k);
}

fn push_group_core(ks: &mut Vec<Kernel>)
    requires
        forall|i: int| 0 <= i < old(ks)@.len() ==> {
            let prev = #[trigger] old(ks)@[i];
            spec_well_scoped_kernel(prev) && spec_ad_safe_kernel(prev) && prev.name_id < 163
        },
    ensures
        final(ks)@.len() == old(ks)@.len() + 27,
        forall|i: int| 0 <= i < final(ks)@.len() ==> {
            let cur = #[trigger] final(ks)@[i];
            spec_well_scoped_kernel(cur) && spec_ad_safe_kernel(cur) && cur.name_id < 163
        },
{
    push_verified(ks, build_rabbit_half_mthetaalpha());
    push_verified(ks, build_expected_norm_dense_log_normal());
    push_verified(ks, build_expected_norm_dense_normal());
    push_verified(ks, build_expected_norm_sparse_log_normal());
    push_verified(ks, build_expected_norm_sparse_normal());
    push_verified(ks, build_poisson_saturated_nll());
    push_verified(ks, build_chisq_nll());
    push_verified(ks, build_covariance_nll());
    push_verified(ks, build_gaussian_constraint_nll());
    push_verified(ks, build_gaussian_constraint_full_offset());
    push_verified(ks, build_solve_quad_eq());
    push_verified(ks, build_gamma_full_beta());
    push_verified(ks, build_bb_profile_poisson_gamma_lite());
    push_verified(ks, build_bb_profile_poisson_normal_mult_lite());
    push_verified(ks, build_bb_profile_poisson_normal_mult_full());
    push_verified(ks, build_bb_profile_poisson_normal_add_lite());
    push_verified(ks, build_bb_profile_poisson_normal_add_full());
    push_verified(ks, build_bb_profile_chisq_gamma_lite());
    push_verified(ks, build_bb_profile_chisq_normal_mult_lite());
    push_verified(ks, build_bb_profile_chisq_normal_mult_full());
    push_verified(ks, build_bb_profile_chisq_normal_add_lite());
    push_verified(ks, build_bb_profile_chisq_normal_add_full());
    push_verified(ks, build_bb_lbeta_gamma_reduced());
    push_verified(ks, build_bb_lbeta_normal_mult());
    push_verified(ks, build_bb_lbeta_normal_add_reduced());
    push_verified(ks, build_global_impacts_x0());
    push_verified(ks, build_global_impacts_data_stat_rem());
}

fn push_group_param_and_hess(ks: &mut Vec<Kernel>)
    requires
        forall|i: int| 0 <= i < old(ks)@.len() ==> {
            let prev = #[trigger] old(ks)@[i];
            spec_well_scoped_kernel(prev) && spec_ad_safe_kernel(prev) && prev.name_id < 163
        },
    ensures
        final(ks)@.len() == old(ks)@.len() + 27,
        forall|i: int| 0 <= i < final(ks)@.len() ==> {
            let cur = #[trigger] final(ks)@[i];
            spec_well_scoped_kernel(cur) && spec_ad_safe_kernel(cur) && cur.name_id < 163
        },
{
    push_verified(ks, build_shared_mu_scale());
    push_verified(ks, build_mixture_weights());
    push_verified(ks, build_axis_coord_unit());
    push_verified(ks, build_axis_coord_sym());
    push_verified(ks, build_axis_exp_eval());
    push_verified(ks, build_axis_exp_poly_accum());
    push_verified(ks, build_axis_exp_poly_rate());
    push_verified(ks, build_axis_bernstein_eval());
    push_verified(ks, build_chebyshev_recurrence_step());
    push_verified(ks, build_gram_schmidt_project_step());
    push_verified(ks, build_abcd_predict_d());
    push_verified(ks, build_abcd_mc_factor_d());
    push_verified(ks, build_extended_abcd_predict_d());
    push_verified(ks, build_extended_abcd_mc_factor_d());
    push_verified(ks, build_smooth_abcd_exp_eval());
    push_verified(ks, build_rabbit_half_hinge_d1());
    push_verified(ks, build_rabbit_half_hinge_d2());
    push_verified(ks, build_direct_hessian_log_normal_q());
    push_verified(ks, build_direct_hessian_log_normal_dq());
    push_verified(ks, build_direct_hessian_prior_grad());
    push_verified(ks, build_direct_hessian_chain_grad());
    push_verified(ks, build_direct_hessian_chain_hess());
    push_verified(ks, build_direct_hessian_symmetrize());
    push_verified(ks, build_poisson_nll_d1());
    push_verified(ks, build_poisson_nll_d2());
    push_verified(ks, build_chisq_nll_d1());
    push_verified(ks, build_chisq_nll_d2());
}

fn push_group_mcstat_bb_cons(ks: &mut Vec<Kernel>)
    requires
        forall|i: int| 0 <= i < old(ks)@.len() ==> {
            let prev = #[trigger] old(ks)@[i];
            spec_well_scoped_kernel(prev) && spec_ad_safe_kernel(prev) && prev.name_id < 163
        },
    ensures
        final(ks)@.len() == old(ks)@.len() + 32,
        forall|i: int| 0 <= i < final(ks)@.len() ==> {
            let cur = #[trigger] final(ks)@[i];
            spec_well_scoped_kernel(cur) && spec_ad_safe_kernel(cur) && cur.name_id < 163
        },
{
    push_verified(ks, build_continuous_m_penalty());
    push_verified(ks, build_mcstat_bb_noise_scale());
    push_verified(ks, build_mcstat_bb_compensator_log());
    push_verified(ks, build_mcstat_bb_compensator_fold());
    push_verified(ks, build_fold_bound_taper());
    push_verified(ks, build_fold_bound_tanh());
    push_verified(ks, build_mcstat_jackknife_combine());
    push_verified(ks, build_kfold_u_stat_diag_weights());
    push_verified(ks, build_mcstat_scan_adj_ratio());
    push_verified(ks, build_mcstat_debias_sigma());
    push_verified(ks, build_bb_kstat_from_moments());
    push_verified(ks, build_bb_dynamic_variance());
    push_verified(ks, build_bb_dynamic_scale_factor());
    push_verified(ks, build_bb_dynamic_reparam_beta());
    push_verified(ks, build_bb_gamma_full_poisson_den());
    push_verified(ks, build_bb_gamma_full_chisq_den());
    push_verified(ks, build_bb_gamma_full_newton_step());
    push_verified(ks, build_bb_gamma_full_newton_edm());
    push_verified(ks, build_bb_residuals_beta0_var_gamma());
    push_verified(ks, build_bb_residuals_beta0_var_normal_mult());
    push_verified(ks, build_bb_constraint_width_gamma());
    push_verified(ks, build_bb_constraint_width_normal_mult());
    push_verified(ks, build_linear_constraint_eval());
    push_verified(ks, build_constraint_violation_vec());
    push_verified(ks, build_constraint_centred_barrier_terms());
    push_verified(ks, build_constraint_edm_quad());
    push_verified(ks, build_constraint_traditional_impacts());
    push_verified(ks, build_external_quad_nll());
    push_verified(ks, build_asymptotic_cls_z());
    push_verified(ks, build_profile_q_stat());
    push_verified(ks, build_gaussian_profile_qmu());
    push_verified(ks, build_chi2_fit_response_bb_share());
}

fn push_group_param_and_dh_ext(ks: &mut Vec<Kernel>)
    requires
        forall|i: int| 0 <= i < old(ks)@.len() ==> {
            let prev = #[trigger] old(ks)@[i];
            spec_well_scoped_kernel(prev) && spec_ad_safe_kernel(prev) && prev.name_id < 163
        },
    ensures
        final(ks)@.len() == old(ks)@.len() + 17,
        forall|i: int| 0 <= i < final(ks)@.len() ==> {
            let cur = #[trigger] final(ks)@[i];
            spec_well_scoped_kernel(cur) && spec_ad_safe_kernel(cur) && cur.name_id < 163
        },
{
    push_verified(ks, build_gram_schmidt_center());
    push_verified(ks, build_gram_schmidt_rms_norm());
    push_verified(ks, build_gram_schmidt_normalize_by_rms());
    push_verified(ks, build_softplus_inv_pos());
    push_verified(ks, build_positivity_square_map());
    push_verified(ks, build_positivity_square_d1());
    push_verified(ks, build_positivity_sqrt_init());
    push_verified(ks, build_abcd_apply_yield_corr());
    push_verified(ks, build_prior_precision_from_sigma());
    push_verified(ks, build_direct_hessian_normal_q());
    push_verified(ks, build_direct_hessian_asym_combine());
    push_verified(ks, build_direct_hessian_smooth_abcd_omega());
    push_verified(ks, build_direct_hessian_fisher_omega());
    push_verified(ks, build_direct_hessian_weighted_jac_2ch());
    push_verified(ks, build_direct_hessian_add_diag_prior());
    push_verified(ks, build_direct_hessian_chain_hess_full());
    push_verified(ks, build_direct_hessian_smooth_abcd_alpha_inv());
}

fn push_group_bb_ext(ks: &mut Vec<Kernel>)
    requires
        forall|i: int| 0 <= i < old(ks)@.len() ==> {
            let prev = #[trigger] old(ks)@[i];
            spec_well_scoped_kernel(prev) && spec_ad_safe_kernel(prev) && prev.name_id < 163
        },
    ensures
        final(ks)@.len() == old(ks)@.len() + 21,
        forall|i: int| 0 <= i < final(ks)@.len() ==> {
            let cur = #[trigger] final(ks)@[i];
            spec_well_scoped_kernel(cur) && spec_ad_safe_kernel(cur) && cur.name_id < 163
        },
{
    push_verified(ks, build_bb_gamma_full_log_param_x());
    push_verified(ks, build_bb_gamma_full_implicit_jvp());
    push_verified(ks, build_bb_gamma_full_chisq_threshold());
    push_verified(ks, build_bb_gamma_full_poisson_threshold());
    push_verified(ks, build_bb_gamma_full_thresh_beta());
    push_verified(ks, build_bb_gamma_full_thresh_beta_min());
    push_verified(ks, build_bb_subtract_betavar_variance());
    push_verified(ks, build_bb_per_bin_chisq_nll());
    push_verified(ks, build_bb_per_bin_poisson_nll());
    push_verified(ks, build_bb_per_bin_lbeta_gamma());
    push_verified(ks, build_bb_lbeta_normal_add_full());
    push_verified(ks, build_bb_dynamic_split_zero_var());
    push_verified(ks, build_bb_cov_normal_mult_lite_system_a());
    push_verified(ks, build_bb_cov_normal_mult_lite_rhs());
    push_verified(ks, build_bb_cov_normal_add_lite_system_a());
    push_verified(ks, build_bb_cov_normal_add_lite_rhs());
    push_verified(ks, build_bb_cov_normal_full_system_a());
    push_verified(ks, build_bb_cov_normal_full_rhs());
    push_verified(ks, build_bb_betavar_dbeta());
    push_verified(ks, build_bb_betavar_apply_norm());
    push_verified(ks, build_bb_normal_add_redistribute());
}

fn push_group_mcstat_ext(ks: &mut Vec<Kernel>)
    requires
        forall|i: int| 0 <= i < old(ks)@.len() ==> {
            let prev = #[trigger] old(ks)@[i];
            spec_well_scoped_kernel(prev) && spec_ad_safe_kernel(prev) && prev.name_id < 163
        },
    ensures
        final(ks)@.len() == old(ks)@.len() + 11,
        forall|i: int| 0 <= i < final(ks)@.len() ==> {
            let cur = #[trigger] final(ks)@[i];
            spec_well_scoped_kernel(cur) && spec_ad_safe_kernel(cur) && cur.name_id < 163
        },
{
    push_verified(ks, build_mcstat_jackknife_w_full());
    push_verified(ks, build_mcstat_jackknife_w_half());
    push_verified(ks, build_fold_bound_stability_limit());
    push_verified(ks, build_mcstat_fold_yield_log_normal());
    push_verified(ks, build_mcstat_fold_yield_normal());
    push_verified(ks, build_kfold_u_stat_combine());
    push_verified(ks, build_mcstat_split_meat_cov_apply());
    push_verified(ks, build_sandwich_cov_form());
    push_verified(ks, build_mcstat_adjusted_d2nll());
    push_verified(ks, build_mcstat_gof_satterthwaite_c());
    push_verified(ks, build_mcstat_gof_g_var());
}

fn push_group_cons_diag_tr_ext(ks: &mut Vec<Kernel>)
    requires
        forall|i: int| 0 <= i < old(ks)@.len() ==> {
            let prev = #[trigger] old(ks)@[i];
            spec_well_scoped_kernel(prev) && spec_ad_safe_kernel(prev) && prev.name_id < 163
        },
    ensures
        final(ks)@.len() == old(ks)@.len() + 28,
        forall|i: int| 0 <= i < final(ks)@.len() ==> {
            let cur = #[trigger] final(ks)@[i];
            spec_well_scoped_kernel(cur) && spec_ad_safe_kernel(cur) && cur.name_id < 163
        },
{
    push_verified(ks, build_schur_face_release_curvature());
    push_verified(ks, build_quad_ratio_half());
    push_verified(ks, build_constraint_release_step_size());
    push_verified(ks, build_grouped_quadrature_impact());
    push_verified(ks, build_quadrature_sum_sigma());
    push_verified(ks, build_group_impact_from_solve());
    push_verified(ks, build_cov_to_corr_scale());
    push_verified(ks, build_cov_scale_symmetric());
    push_verified(ks, build_chi2_from_eigenmodes());
    push_verified(ks, build_chi2_fit_response_bb_share_full());
    push_verified(ks, build_gaussian_asimov_q());
    push_verified(ks, build_external_gaussian_combine_prec());
    push_verified(ks, build_external_gaussian_combine_rhs());
    push_verified(ks, build_edm_dot_half());
    push_verified(ks, build_gaussian_lognorm_from_logdet());
    push_verified(ks, build_bb_sumw2_from_kstat());
    push_verified(ks, build_tensor_writer_logk_log_normal());
    push_verified(ks, build_tensor_writer_logk_normal());
    push_verified(ks, build_asym_syst_conservative());
    push_verified(ks, build_asym_syst_avg());
    push_verified(ks, build_asym_syst_halfdiff());
    push_verified(ks, build_global_impacts_bb_var());
    push_verified(ks, build_inv_precision_to_var());
    push_verified(ks, build_trust_region_pred_reduction());
    push_verified(ks, build_trust_region_rho());
    push_verified(ks, build_trust_region_cauchy_alpha());
    push_verified(ks, build_trust_region_radius_update());
    push_verified(ks, build_cov_to_corr_matrix());
}

/// Collect all 163 Verus-verified Rabbit kernels in canonical order.
pub fn build_all_verified_kernels() -> (ks: Vec<Kernel>)
    ensures
        ks@.len() == 163,
        forall|i: int| 0 <= i < ks@.len() ==> {
            let k = #[trigger] ks@[i];
            spec_well_scoped_kernel(k) && spec_ad_safe_kernel(k) && k.name_id < 163
        },
{
    let mut ks: Vec<Kernel> = Vec::new();
    push_group_core(&mut ks);
    push_group_param_and_hess(&mut ks);
    push_group_mcstat_bb_cons(&mut ks);
    push_group_param_and_dh_ext(&mut ks);
    push_group_bb_ext(&mut ks);
    push_group_mcstat_ext(&mut ks);
    push_group_cons_diag_tr_ext(&mut ks);
    ks
}

} // verus!
