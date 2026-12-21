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
pub const KID_STUDENT_T_CONSTRAINT_NLL: usize = 27;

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

/// 27: `student_t_constraint_nll(x_phys, x0, cw, nu)` — heavy-tailed Student-t nuisance constraint penalty.
pub fn build_student_t_constraint_nll() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id == KID_STUDENT_T_CONSTRAINT_NLL,
        k.n_params == 4,
        k.ret_rank == Rank::Scalar,
{
    let mut b = KernelBuilder::new(
        KID_STUDENT_T_CONSTRAINT_NLL,
        vec![Rank::Vec1D, Rank::Vec1D, Rank::Vec1D, Rank::Vec1D],
    );
    let x_phys = b.param(0);
    let x0 = b.param(1);
    let cw = b.param(2);
    let nu = b.param(3);
    let c0 = b.c(ConstVal::Int(0));
    let c1 = b.c(ConstVal::Int(1));
    let c_half = b.c(ConstVal::Rat(1, 2));
    let nu_pos = b.gt(nu, c0);
    let dx = b.sub(x_phys, x0);
    let dx2 = b.sq(dx);
    let ratio = b.safe_div(dx2, nu, nu_pos);
    let log_term = b.safe_log1p(ratio, nu_pos);
    let nu_plus_1 = b.add(nu, c1);
    let w_nu = b.mul(cw, nu_plus_1);
    let terms = b.mul(w_nu, log_term);
    let s = b.sum_all(terms);
    let out = b.mul(c_half, s);
    b.finish(out, Rank::Scalar)
}

/// Exact parameter count for each verified kernel ID `0..28`.
pub open spec fn spec_kernel_n_params(name_id: usize) -> usize {
    if name_id == KID_RABBIT_HALF_MTHETAALPHA { 1 }
    else if name_id == KID_EXPECTED_NORM_DENSE_LOG_NORMAL { 6 }
    else if name_id == KID_EXPECTED_NORM_DENSE_NORMAL { 6 }
    else if name_id == KID_EXPECTED_NORM_SPARSE_LOG_NORMAL { 12 }
    else if name_id == KID_EXPECTED_NORM_SPARSE_NORMAL { 12 }
    else if name_id == KID_POISSON_SATURATED_NLL { 2 }
    else if name_id == KID_CHISQ_NLL { 3 }
    else if name_id == KID_COVARIANCE_NLL { 3 }
    else if name_id == KID_GAUSSIAN_CONSTRAINT_NLL { 3 }
    else if name_id == KID_GAUSSIAN_CONSTRAINT_FULL_OFFSET { 1 }
    else if name_id == KID_SOLVE_QUAD_EQ { 3 }
    else if name_id == KID_GAMMA_FULL_BETA { 3 }
    else if name_id == KID_BB_PROFILE_POISSON_GAMMA_LITE { 6 }
    else if name_id == KID_BB_PROFILE_POISSON_NORMAL_MULT_LITE { 6 }
    else if name_id == KID_BB_PROFILE_POISSON_NORMAL_MULT_FULL { 5 }
    else if name_id == KID_BB_PROFILE_POISSON_NORMAL_ADD_LITE { 5 }
    else if name_id == KID_BB_PROFILE_POISSON_NORMAL_ADD_FULL { 5 }
    else if name_id == KID_BB_PROFILE_CHISQ_GAMMA_LITE { 7 }
    else if name_id == KID_BB_PROFILE_CHISQ_NORMAL_MULT_LITE { 7 }
    else if name_id == KID_BB_PROFILE_CHISQ_NORMAL_MULT_FULL { 6 }
    else if name_id == KID_BB_PROFILE_CHISQ_NORMAL_ADD_LITE { 6 }
    else if name_id == KID_BB_PROFILE_CHISQ_NORMAL_ADD_FULL { 6 }
    else if name_id == KID_BB_LBETA_GAMMA_REDUCED { 4 }
    else if name_id == KID_BB_LBETA_NORMAL_MULT { 4 }
    else if name_id == KID_BB_LBETA_NORMAL_ADD_REDUCED { 2 }
    else if name_id == KID_GLOBAL_IMPACTS_X0 { 2 }
    else if name_id == KID_GLOBAL_IMPACTS_DATA_STAT_REM { 4 }
    else if name_id == KID_STUDENT_T_CONSTRAINT_NLL { 4 }
    else { 0 }
}

/// Collect all 28 Verus-verified Rabbit kernels in canonical order.
pub fn build_all_verified_kernels() -> (ks: Vec<Kernel>)
    ensures
        ks@.len() == 28,
        forall|i: int| 0 <= i < ks@.len() ==> {
            let k = #[trigger] ks@[i];
            spec_well_scoped_kernel(k)
                && spec_ad_safe_kernel(k)
                && k.name_id == (i as usize)
                && k.name_id < 28
                && k.n_params == spec_kernel_n_params(k.name_id)
        },
{
    let mut ks: Vec<Kernel> = Vec::new();
    ks.push(build_rabbit_half_mthetaalpha());
    ks.push(build_expected_norm_dense_log_normal());
    ks.push(build_expected_norm_dense_normal());
    ks.push(build_expected_norm_sparse_log_normal());
    ks.push(build_expected_norm_sparse_normal());
    ks.push(build_poisson_saturated_nll());
    ks.push(build_chisq_nll());
    ks.push(build_covariance_nll());
    ks.push(build_gaussian_constraint_nll());
    ks.push(build_gaussian_constraint_full_offset());
    ks.push(build_solve_quad_eq());
    ks.push(build_gamma_full_beta());
    ks.push(build_bb_profile_poisson_gamma_lite());
    ks.push(build_bb_profile_poisson_normal_mult_lite());
    ks.push(build_bb_profile_poisson_normal_mult_full());
    ks.push(build_bb_profile_poisson_normal_add_lite());
    ks.push(build_bb_profile_poisson_normal_add_full());
    ks.push(build_bb_profile_chisq_gamma_lite());
    ks.push(build_bb_profile_chisq_normal_mult_lite());
    ks.push(build_bb_profile_chisq_normal_mult_full());
    ks.push(build_bb_profile_chisq_normal_add_lite());
    ks.push(build_bb_profile_chisq_normal_add_full());
    ks.push(build_bb_lbeta_gamma_reduced());
    ks.push(build_bb_lbeta_normal_mult());
    ks.push(build_bb_lbeta_normal_add_reduced());
    ks.push(build_global_impacts_x0());
    ks.push(build_global_impacts_data_stat_rem());
    ks.push(build_student_t_constraint_nll());
    ks
}

} // verus!
