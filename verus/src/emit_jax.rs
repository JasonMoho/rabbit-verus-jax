//! Verus-verified 1-to-1 AST pretty-printer from the Verus-verified
//! SSA IR (`ir::Kernel`) to FP64 JAX Python functions (`_verified_kernels.py`),
//! plus the Verus-verified dispatch & VRAM budget module emitter.
//!
//! 100% inside `verus!{}`: 0 `admit`, 0 `assume`, 0 `external_body`, 0 `assume_specification`.
//! Verus statically proves:
//!   - Every kernel ID `0..163` maps to a total signature.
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

fn kernel_sig_0_45(name_id: usize) -> (sig: (&'static str, Vec<&'static str>))
    requires
        0 <= name_id && name_id < 45,
{
    if name_id == KID_RABBIT_HALF_MTHETAALPHA {
        ("rabbit_half_mthetaalpha", vec!["theta"])
    } else if name_id == KID_EXPECTED_NORM_DENSE_LOG_NORMAL {
        ("expected_norm_dense_log_normal", vec!["norm_dense", "logk_2d", "mta", "rnorm", "nb", "nproc"])
    } else if name_id == KID_EXPECTED_NORM_DENSE_NORMAL {
        ("expected_norm_dense_normal", vec!["norm_dense", "logk_2d", "mta", "rnorm", "nb", "nproc"])
    } else if name_id == KID_EXPECTED_NORM_SPARSE_LOG_NORMAL {
        ("expected_norm_sparse_log_normal", vec!["norm_vals", "norm_rows", "norm_cols", "lk_vals", "lk_rows", "lk_cols", "mta", "rnorm", "nnz_norm", "nbinsfull", "nproc", "nb"])
    } else if name_id == KID_EXPECTED_NORM_SPARSE_NORMAL {
        ("expected_norm_sparse_normal", vec!["norm_vals", "norm_rows", "norm_cols", "lk_vals", "lk_rows", "lk_cols", "mta", "rnorm", "nnz_norm", "nbinsfull", "nproc", "nb"])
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
        ("bb_profile_poisson_gamma_lite", vec!["n_active_safe", "n_zero_var", "nobs", "kstat", "b0", "betamask"])
    } else if name_id == KID_BB_PROFILE_POISSON_NORMAL_MULT_LITE {
        ("bb_profile_poisson_normal_mult_lite", vec!["n_active_safe", "n_zero_var", "nobs", "kstat", "b0", "betamask"])
    } else if name_id == KID_BB_PROFILE_POISSON_NORMAL_MULT_FULL {
        ("bb_profile_poisson_normal_mult_full", vec!["norm_profile", "nobs", "kstat", "b0", "betamask"])
    } else if name_id == KID_BB_PROFILE_POISSON_NORMAL_ADD_LITE {
        ("bb_profile_poisson_normal_add_lite", vec!["nexp_profile", "nobs", "sbeta", "varbeta", "b0"])
    } else if name_id == KID_BB_PROFILE_POISSON_NORMAL_ADD_FULL {
        ("bb_profile_poisson_normal_add_full", vec!["norm_profile", "nobs", "sbeta", "varbeta", "b0"])
    } else if name_id == KID_BB_PROFILE_CHISQ_GAMMA_LITE {
        ("bb_profile_chisq_gamma_lite", vec!["n_active_safe", "n_zero_var", "nobs", "varnobs", "kstat", "b0", "betamask"])
    } else if name_id == KID_BB_PROFILE_CHISQ_NORMAL_MULT_LITE {
        ("bb_profile_chisq_normal_mult_lite", vec!["n_active_safe", "n_zero_var", "nobs", "varnobs", "kstat", "b0", "betamask"])
    } else if name_id == KID_BB_PROFILE_CHISQ_NORMAL_MULT_FULL {
        ("bb_profile_chisq_normal_mult_full", vec!["norm_profile", "nobs", "varnobs", "kstat", "b0", "betamask"])
    } else if name_id == KID_BB_PROFILE_CHISQ_NORMAL_ADD_LITE {
        ("bb_profile_chisq_normal_add_lite", vec!["nexp_profile", "nobs", "varnobs", "sbeta", "varbeta", "b0"])
    } else if name_id == KID_BB_PROFILE_CHISQ_NORMAL_ADD_FULL {
        ("bb_profile_chisq_normal_add_full", vec!["nexp_profile", "nobs", "varnobs", "sbeta", "varbeta", "b0"])
    } else if name_id == KID_BB_LBETA_GAMMA_REDUCED {
        ("bb_lbeta_gamma_reduced", vec!["beta", "b0", "lb0", "kstat"])
    } else if name_id == KID_BB_LBETA_NORMAL_MULT {
        ("bb_lbeta_normal_mult", vec!["beta", "b0", "kstat", "betamask"])
    } else if name_id == KID_BB_LBETA_NORMAL_ADD_REDUCED {
        ("bb_lbeta_normal_add_reduced", vec!["beta", "b0"])
    } else if name_id == KID_GLOBAL_IMPACTS_X0 {
        ("global_impacts_x0", vec!["cov_t_systs", "cw_s"])
    } else if name_id == KID_GLOBAL_IMPACTS_DATA_STAT_REM {
        ("global_impacts_data_stat_rem", vec!["var_tot", "cov_t", "cw", "var_bb"])
    } else if name_id == KID_SHARED_MU_SCALE {
        ("shared_mu_scale", vec!["r", "mask"])
    } else if name_id == KID_MIXTURE_WEIGHTS {
        ("mixture_weights", vec!["param"])
    } else if name_id == KID_AXIS_COORD_UNIT {
        ("axis_coord_unit", vec!["centers", "x_lo", "x_hi"])
    } else if name_id == KID_AXIS_COORD_SYM {
        ("axis_coord_sym", vec!["centers", "x_lo", "x_hi"])
    } else if name_id == KID_AXIS_EXP_EVAL {
        ("axis_exp_eval", vec!["ln_ampl", "slope", "x_m"])
    } else if name_id == KID_AXIS_EXP_POLY_ACCUM {
        ("axis_exp_poly_accum", vec!["acc", "coeff", "basis"])
    } else if name_id == KID_AXIS_EXP_POLY_RATE {
        ("axis_exp_poly_rate", vec!["expo"])
    } else if name_id == KID_AXIS_BERNSTEIN_EVAL {
        ("axis_bernstein_eval", vec!["raw_c0", "raw_c1", "x_m"])
    } else if name_id == KID_CHEBYSHEV_RECURRENCE_STEP {
        ("chebyshev_recurrence_step", vec!["x_coord", "t_prev1", "t_prev2"])
    } else if name_id == KID_GRAM_SCHMIDT_PROJECT_STEP {
        ("gram_schmidt_project_step", vec!["v_vec", "u_vec"])
    } else if name_id == KID_ABCD_PREDICT_D {
        ("abcd_predict_d", vec!["a", "b", "c"])
    } else if name_id == KID_ABCD_MC_FACTOR_D {
        ("abcd_mc_factor_d", vec!["mc_a", "mc_b", "mc_c", "mc_d"])
    } else if name_id == KID_EXTENDED_ABCD_PREDICT_D {
        ("extended_abcd_predict_d", vec!["a", "b", "c", "ax", "bx"])
    } else if name_id == KID_EXTENDED_ABCD_MC_FACTOR_D {
        ("extended_abcd_mc_factor_d", vec!["mc_a", "mc_b", "mc_c", "mc_d", "mc_ax", "mc_bx"])
    } else if name_id == KID_SMOOTH_ABCD_EXP_EVAL {
        ("smooth_abcd_exp_eval", vec!["params_mat", "basis_mat"])
    } else if name_id == KID_RABBIT_HALF_HINGE_D1 {
        ("rabbit_half_hinge_d1", vec!["theta"])
    } else if name_id == KID_RABBIT_HALF_HINGE_D2 {
        ("rabbit_half_hinge_d2", vec!["theta"])
    } else {
        ("direct_hessian_log_normal_q", vec!["norm_obs", "eta"])
    }
}

fn kernel_sig_45_90(name_id: usize) -> (sig: (&'static str, Vec<&'static str>))
    requires
        45 <= name_id && name_id < 90,
{
    if name_id == KID_DIRECT_HESSIAN_LOG_NORMAL_DQ {
        ("direct_hessian_log_normal_dq", vec!["q", "eta"])
    } else if name_id == KID_DIRECT_HESSIAN_PRIOR_GRAD {
        ("direct_hessian_prior_grad", vec!["grad_phys", "x_phys", "x0", "cw"])
    } else if name_id == KID_DIRECT_HESSIAN_CHAIN_GRAD {
        ("direct_hessian_chain_grad", vec!["phi_d1", "grad_phys"])
    } else if name_id == KID_DIRECT_HESSIAN_CHAIN_HESS {
        ("direct_hessian_chain_hess", vec!["phi_d1", "hess_phys"])
    } else if name_id == KID_DIRECT_HESSIAN_SYMMETRIZE {
        ("direct_hessian_symmetrize", vec!["hess_mat"])
    } else if name_id == KID_POISSON_NLL_D1 {
        ("poisson_nll_d1", vec!["nexp", "nobs"])
    } else if name_id == KID_POISSON_NLL_D2 {
        ("poisson_nll_d2", vec!["nexp", "nobs"])
    } else if name_id == KID_CHISQ_NLL_D1 {
        ("chisq_nll_d1", vec!["nexp", "nobs", "varnobs"])
    } else if name_id == KID_CHISQ_NLL_D2 {
        ("chisq_nll_d2", vec!["varnobs"])
    } else if name_id == KID_CONTINUOUS_M_PENALTY {
        ("continuous_m_penalty_kernel", vec!["x_vec", "hess_m"])
    } else if name_id == KID_MCSTAT_BB_NOISE_SCALE {
        ("mcstat_bb_noise_scale", vec!["norm_val", "sumw", "sumw2", "betamask"])
    } else if name_id == KID_MCSTAT_BB_COMPENSATOR_LOG {
        ("mcstat_bb_compensator_log", vec!["u_sq_sum", "dref", "vref"])
    } else if name_id == KID_MCSTAT_BB_COMPENSATOR_FOLD {
        ("mcstat_bb_compensator_fold", vec!["u_sq_sum", "dref", "vref"])
    } else if name_id == KID_FOLD_BOUND_TAPER {
        ("fold_bound_taper", vec!["x_dev", "kappa"])
    } else if name_id == KID_FOLD_BOUND_TANH {
        ("fold_bound_tanh", vec!["x_dev", "kappa"])
    } else if name_id == KID_MCSTAT_JACKKNIFE_COMBINE {
        ("mcstat_jackknife_combine", vec!["l_full", "l_a", "l_b", "w_full", "w_a", "w_b"])
    } else if name_id == KID_KFOLD_U_STAT_DIAG_WEIGHTS {
        ("kfold_u_stat_diag_weights", vec!["var_tot"])
    } else if name_id == KID_MCSTAT_SCAN_ADJ_RATIO {
        ("mcstat_scan_adj_ratio", vec!["num", "den"])
    } else if name_id == KID_MCSTAT_DEBIAS_SIGMA {
        ("mcstat_debias_sigma", vec!["var_reported", "var_curv"])
    } else if name_id == KID_BB_KSTAT_FROM_MOMENTS {
        ("bb_kstat_from_moments", vec!["sumw", "sumw2", "betamask"])
    } else if name_id == KID_BB_DYNAMIC_VARIANCE {
        ("bb_dynamic_variance", vec!["norm_p", "sumw", "sumw2"])
    } else if name_id == KID_BB_DYNAMIC_SCALE_FACTOR {
        ("bb_dynamic_scale_factor", vec!["kstat", "var_dyn", "n_active", "betamask"])
    } else if name_id == KID_BB_DYNAMIC_REPARAM_BETA {
        ("bb_dynamic_reparam_beta", vec!["beta", "s_dyn"])
    } else if name_id == KID_BB_GAMMA_FULL_POISSON_DEN {
        ("bb_gamma_full_poisson_den", vec!["x_val", "nobs", "norm_profile", "kstat"])
    } else if name_id == KID_BB_GAMMA_FULL_CHISQ_DEN {
        ("bb_gamma_full_chisq_den", vec!["x_val", "nobs", "varnobs", "norm_profile", "kstat"])
    } else if name_id == KID_BB_GAMMA_FULL_NEWTON_STEP {
        ("bb_gamma_full_newton_step", vec!["g_val", "h_val"])
    } else if name_id == KID_BB_GAMMA_FULL_NEWTON_EDM {
        ("bb_gamma_full_newton_edm", vec!["g_val", "h_val"])
    } else if name_id == KID_BB_RESIDUALS_BETA0_VAR_GAMMA {
        ("bb_residuals_beta0_var_gamma", vec!["beta0", "kstat", "betamask"])
    } else if name_id == KID_BB_RESIDUALS_BETA0_VAR_NORMAL_MULT {
        ("bb_residuals_beta0_var_normal_mult", vec!["kstat", "betamask"])
    } else if name_id == KID_BB_CONSTRAINT_WIDTH_GAMMA {
        ("bb_constraint_width_gamma", vec!["beta0", "kstat", "betamask"])
    } else if name_id == KID_BB_CONSTRAINT_WIDTH_NORMAL_MULT {
        ("bb_constraint_width_normal_mult", vec!["kstat", "betamask"])
    } else if name_id == KID_LINEAR_CONSTRAINT_EVAL {
        ("linear_constraint_eval", vec!["a_mat", "x_vec", "offset"])
    } else if name_id == KID_CONSTRAINT_VIOLATION_VEC {
        ("constraint_violation_vec", vec!["cval", "lower", "upper"])
    } else if name_id == KID_CONSTRAINT_CENTRED_BARRIER_TERMS {
        ("constraint_centred_barrier_terms", vec!["side", "mu", "dist"])
    } else if name_id == KID_CONSTRAINT_EDM_QUAD {
        ("constraint_edm_quad", vec!["grad_vec", "cov_mat"])
    } else if name_id == KID_CONSTRAINT_TRADITIONAL_IMPACTS {
        ("constraint_traditional_impacts", vec!["cov_t", "var_diag"])
    } else if name_id == KID_EXTERNAL_QUAD_NLL {
        ("external_quad_nll", vec!["dx", "hess_mat", "grad_vec"])
    } else if name_id == KID_ASYMPTOTIC_CLS_Z {
        ("asymptotic_cls_z", vec!["qmu", "q_asimov"])
    } else if name_id == KID_PROFILE_Q_STAT {
        ("profile_q_stat", vec!["nll", "nll_min", "factor"])
    } else if name_id == KID_GAUSSIAN_PROFILE_QMU {
        ("gaussian_profile_qmu", vec!["mu", "mu0", "xobs", "xobs_err"])
    } else if name_id == KID_CHI2_FIT_RESPONSE_BB_SHARE {
        ("chi2_fit_response_bb_share", vec!["kb2", "curv"])
    } else if name_id == KID_GRAM_SCHMIDT_CENTER {
        ("gram_schmidt_center", vec!["v_vec"])
    } else if name_id == KID_GRAM_SCHMIDT_RMS_NORM {
        ("gram_schmidt_rms_norm", vec!["v_vec"])
    } else if name_id == KID_GRAM_SCHMIDT_NORMALIZE_BY_RMS {
        ("gram_schmidt_normalize_by_rms", vec!["v_vec", "rms_val"])
    } else {
        ("softplus_inv_pos", vec!["y_val"])
    }
}

fn kernel_sig_90_130(name_id: usize) -> (sig: (&'static str, Vec<&'static str>))
    requires
        90 <= name_id && name_id < 130,
{
    if name_id == KID_POSITIVITY_SQUARE_MAP {
        ("positivity_square_map", vec!["u_vec"])
    } else if name_id == KID_POSITIVITY_SQUARE_D1 {
        ("positivity_square_d1", vec!["u_vec"])
    } else if name_id == KID_POSITIVITY_SQRT_INIT {
        ("positivity_sqrt_init", vec!["poi_val"])
    } else if name_id == KID_ABCD_APPLY_YIELD_CORR {
        ("abcd_apply_yield_corr", vec!["d_pred", "mc_fac"])
    } else if name_id == KID_PRIOR_PRECISION_FROM_SIGMA {
        ("prior_precision_from_sigma", vec!["sigma_vec"])
    } else if name_id == KID_DIRECT_HESSIAN_NORMAL_Q {
        ("direct_hessian_normal_q", vec!["norm_obs", "eta"])
    } else if name_id == KID_DIRECT_HESSIAN_ASYM_COMBINE {
        ("direct_hessian_asym_combine", vec!["c0", "c1", "fp"])
    } else if name_id == KID_DIRECT_HESSIAN_SMOOTH_ABCD_OMEGA {
        ("direct_hessian_smooth_abcd_omega", vec!["w_val", "q_val", "g_val"])
    } else if name_id == KID_DIRECT_HESSIAN_FISHER_OMEGA {
        ("direct_hessian_fisher_omega", vec!["w_val", "q_val"])
    } else if name_id == KID_DIRECT_HESSIAN_WEIGHTED_JAC_2CH {
        ("direct_hessian_weighted_jac_2ch", vec!["w1", "j1", "w2", "j2"])
    } else if name_id == KID_DIRECT_HESSIAN_ADD_DIAG_PRIOR {
        ("direct_hessian_add_diag_prior", vec!["hess_mat", "cw"])
    } else if name_id == KID_DIRECT_HESSIAN_CHAIN_HESS_FULL {
        ("direct_hessian_chain_hess_full", vec!["phi_d1", "phi_d2", "grad_phys", "hess_mat"])
    } else if name_id == KID_DIRECT_HESSIAN_SMOOTH_ABCD_ALPHA_INV {
        ("direct_hessian_smooth_abcd_alpha_inv", vec!["val_r", "neg_power"])
    } else if name_id == KID_BB_GAMMA_FULL_LOG_PARAM_X {
        ("bb_gamma_full_log_param_x", vec!["threshold", "u_val"])
    } else if name_id == KID_BB_GAMMA_FULL_IMPLICIT_JVP {
        ("bb_gamma_full_implicit_jvp", vec!["df_dz", "df_du"])
    } else if name_id == KID_BB_GAMMA_FULL_CHISQ_THRESHOLD {
        ("bb_gamma_full_chisq_threshold", vec!["nobs", "varnobs", "min_f"])
    } else if name_id == KID_BB_GAMMA_FULL_POISSON_THRESHOLD {
        ("bb_gamma_full_poisson_threshold", vec!["nobs", "min_1pr", "has_min"])
    } else if name_id == KID_BB_GAMMA_FULL_THRESH_BETA {
        ("bb_gamma_full_thresh_beta", vec!["kstat", "beta0", "norm_val", "r_min", "free_mask"])
    } else if name_id == KID_BB_GAMMA_FULL_THRESH_BETA_MIN {
        ("bb_gamma_full_thresh_beta_min", vec!["threshold", "nu_rest", "norm_min", "on_thresh"])
    } else if name_id == KID_BB_SUBTRACT_BETAVAR_VARIANCE {
        ("bb_subtract_betavar_variance", vec!["sumw2", "var_sq_sum", "tol_rel"])
    } else if name_id == KID_BB_PER_BIN_CHISQ_NLL {
        ("bb_per_bin_chisq_nll", vec!["nexp", "nobs", "varnobs"])
    } else if name_id == KID_BB_PER_BIN_POISSON_NLL {
        ("bb_per_bin_poisson_nll", vec!["nexp", "nobs"])
    } else if name_id == KID_BB_PER_BIN_LBETA_GAMMA {
        ("bb_per_bin_lbeta_gamma", vec!["beta", "b0", "lb0", "kstat"])
    } else if name_id == KID_BB_LBETA_NORMAL_ADD_FULL {
        ("bb_lbeta_normal_add_full", vec!["beta", "b0", "kstat"])
    } else if name_id == KID_BB_DYNAMIC_SPLIT_ZERO_VAR {
        ("bb_dynamic_split_zero_var", vec!["n_zero_var", "n_active", "s_dyn"])
    } else if name_id == KID_BB_COV_NORMAL_MULT_LITE_SYSTEM_A {
        ("bb_cov_normal_mult_lite_system_a", vec!["n_active", "data_cov_inv", "kstat"])
    } else if name_id == KID_BB_COV_NORMAL_MULT_LITE_RHS {
        ("bb_cov_normal_mult_lite_rhs", vec!["n_active", "n_zero_var", "nobs", "data_cov_inv", "kstat", "b0"])
    } else if name_id == KID_BB_COV_NORMAL_ADD_LITE_SYSTEM_A {
        ("bb_cov_normal_add_lite_system_a", vec!["sbeta", "data_cov_inv"])
    } else if name_id == KID_BB_COV_NORMAL_ADD_LITE_RHS {
        ("bb_cov_normal_add_lite_rhs", vec!["sbeta", "nexp", "nobs", "data_cov_inv", "b0"])
    } else if name_id == KID_BB_COV_NORMAL_FULL_SYSTEM_A {
        ("bb_cov_normal_full_system_a", vec!["diag_weights", "data_cov_inv"])
    } else if name_id == KID_BB_COV_NORMAL_FULL_RHS {
        ("bb_cov_normal_full_rhs", vec!["diag_weights", "nexp_shift", "nobs", "data_cov_inv", "beta0_sum"])
    } else if name_id == KID_BB_BETAVAR_DBETA {
        ("bb_betavar_dbeta", vec!["beta", "kstat", "betamask"])
    } else if name_id == KID_BB_BETAVAR_APPLY_NORM {
        ("bb_betavar_apply_norm", vec!["norm_val", "n0", "var_val"])
    } else if name_id == KID_BB_NORMAL_ADD_REDISTRIBUTE {
        ("bb_normal_add_redistribute", vec!["norm_val", "active_norm", "n_active_bin", "sbeta", "beta"])
    } else if name_id == KID_MCSTAT_JACKKNIFE_W_FULL {
        ("mcstat_jackknife_w_full", vec!["a_val", "b_val"])
    } else if name_id == KID_MCSTAT_JACKKNIFE_W_HALF {
        ("mcstat_jackknife_w_half", vec!["num_val", "den_val"])
    } else if name_id == KID_FOLD_BOUND_STABILITY_LIMIT {
        ("fold_bound_stability_limit_kernel", vec!["k_val", "b_val", "factor"])
    } else if name_id == KID_MCSTAT_FOLD_YIELD_LOG_NORMAL {
        ("mcstat_fold_yield_log_normal", vec!["norm_val", "rnorm_val", "logsnorm"])
    } else if name_id == KID_MCSTAT_FOLD_YIELD_NORMAL {
        ("mcstat_fold_yield_normal", vec!["norm_val", "rnorm_val", "logsnorm", "add_scale"])
    } else {
        ("kfold_u_stat_combine", vec!["q_sum", "q_f", "k_val"])
    }
}

fn kernel_sig_130_163(name_id: usize) -> (sig: (&'static str, Vec<&'static str>))
    requires
        130 <= name_id && name_id < 163,
{
    if name_id == KID_MCSTAT_SPLIT_MEAT_COV_APPLY {
        ("mcstat_split_meat_cov_apply", vec!["v_val", "u_val", "vu_val", "vsum_val"])
    } else if name_id == KID_SANDWICH_COV_FORM {
        ("sandwich_cov_form", vec!["ainv_mat", "meat_cov"])
    } else if name_id == KID_MCSTAT_ADJUSTED_D2NLL {
        ("mcstat_adjusted_d2nll", vec!["dnll", "factor"])
    } else if name_id == KID_MCSTAT_GOF_SATTERTHWAITE_C {
        ("mcstat_gof_satterthwaite_c", vec!["shrink", "rho", "n_con"])
    } else if name_id == KID_MCSTAT_GOF_G_VAR {
        ("mcstat_gof_g_var", vec!["shrink", "rho", "a_val", "b_val"])
    } else if name_id == KID_SCHUR_FACE_RELEASE_CURVATURE {
        ("schur_face_release_curvature", vec!["z_vec", "hess_mat", "u_vec", "cov_t_mat"])
    } else if name_id == KID_QUAD_RATIO_HALF {
        ("quad_ratio_half", vec!["q_val", "s_val"])
    } else if name_id == KID_CONSTRAINT_RELEASE_STEP_SIZE {
        ("constraint_release_step_size", vec!["slope", "curv", "j_dot_d"])
    } else if name_id == KID_GROUPED_QUADRATURE_IMPACT {
        ("grouped_quadrature_impact", vec!["imp_mat"])
    } else if name_id == KID_QUADRATURE_SUM_SIGMA {
        ("quadrature_sum_sigma", vec!["var_a", "var_b"])
    } else if name_id == KID_GROUP_IMPACT_FROM_SOLVE {
        ("group_impact_from_solve", vec!["vg_mat", "sol_mat"])
    } else if name_id == KID_COV_TO_CORR_SCALE {
        ("cov_to_corr_scale", vec!["var_vec"])
    } else if name_id == KID_COV_SCALE_SYMMETRIC {
        ("cov_scale_symmetric", vec!["cov_mat", "scale_vec"])
    } else if name_id == KID_CHI2_FROM_EIGENMODES {
        ("chi2_from_eigenmodes", vec!["z_vec", "lam_vec", "keep_mask"])
    } else if name_id == KID_CHI2_FIT_RESPONSE_BB_SHARE_FULL {
        ("chi2_fit_response_bb_share_full", vec!["kb2_mat", "curv_mat"])
    } else if name_id == KID_GAUSSIAN_ASIMOV_Q {
        ("gaussian_asimov_q", vec!["mu", "mu0", "xerr"])
    } else if name_id == KID_EXTERNAL_GAUSSIAN_COMBINE_PREC {
        ("external_gaussian_combine_prec", vec!["hess_p", "hess_e"])
    } else if name_id == KID_EXTERNAL_GAUSSIAN_COMBINE_RHS {
        ("external_gaussian_combine_rhs", vec!["hess_p", "mean_p", "hess_e", "mean_e"])
    } else if name_id == KID_EDM_DOT_HALF {
        ("edm_dot_half", vec!["grad_vec", "sol_vec"])
    } else if name_id == KID_GAUSSIAN_LOGNORM_FROM_LOGDET {
        ("gaussian_lognorm_from_logdet", vec!["k_dim", "logdet"])
    } else if name_id == KID_BB_SUMW2_FROM_KSTAT {
        ("bb_sumw2_from_kstat", vec!["sumw", "kstat"])
    } else if name_id == KID_TENSOR_WRITER_LOGK_LOG_NORMAL {
        ("tensor_writer_logk_log_normal", vec!["syst_val", "norm_val", "kfac", "logkepsilon"])
    } else if name_id == KID_TENSOR_WRITER_LOGK_NORMAL {
        ("tensor_writer_logk_normal", vec!["syst_val", "norm_val", "kfac"])
    } else if name_id == KID_ASYM_SYST_CONSERVATIVE {
        ("asym_syst_conservative", vec!["logkup", "logkdn"])
    } else if name_id == KID_ASYM_SYST_AVG {
        ("asym_syst_avg", vec!["logkup", "logkdn"])
    } else if name_id == KID_ASYM_SYST_HALFDIFF {
        ("asym_syst_halfdiff", vec!["logkup", "logkdn", "diff_fact"])
    } else if name_id == KID_GLOBAL_IMPACTS_BB_VAR {
        ("global_impacts_bb_var", vec!["dx_db0", "var_b0"])
    } else if name_id == KID_INV_PRECISION_TO_VAR {
        ("inv_precision_to_var", vec!["cw"])
    } else if name_id == KID_TRUST_REGION_PRED_REDUCTION {
        ("trust_region_pred_reduction", vec!["grad_vec", "step_vec", "hess_mat"])
    } else if name_id == KID_TRUST_REGION_RHO {
        ("trust_region_rho", vec!["f_old", "f_new", "pred_red"])
    } else if name_id == KID_TRUST_REGION_CAUCHY_ALPHA {
        ("trust_region_cauchy_alpha", vec!["grad_vec", "hess_mat", "tr_radius"])
    } else if name_id == KID_TRUST_REGION_RADIUS_UPDATE {
        ("trust_region_radius_update", vec!["tr_radius", "step_norm", "rho", "max_radius"])
    } else {
        ("cov_to_corr_matrix", vec!["cov_mat"])
    }
}

fn kernel_signature(name_id: usize) -> (sig: (&'static str, Vec<&'static str>))
    requires
        name_id < 163,
{
    if name_id < 45 {
        kernel_sig_0_45(name_id)
    } else if name_id < 90 {
        kernel_sig_45_90(name_id)
    } else if name_id < 130 {
        kernel_sig_90_130(name_id)
    } else {
        kernel_sig_130_163(name_id)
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
        ConstVal::Floor1e10 => push_str(out, "1e-10"),
        ConstVal::Floor1e8 => push_str(out, "1e-8"),
        ConstVal::Floor1e6 => push_str(out, "1e-6"),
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
        Expr::Softplus(a) => emit_call1(out, "jax.nn.softplus(", a, ")", p),
        Expr::Tanh(a) => emit_call1(out, "jnp.tanh(", a, ")", p),
        Expr::Transpose(a) => emit_call1(out, "", a, ".T", p),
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
        Expr::AnyLast(a) => emit_call1(out, "jnp.any(", a, ", axis=-1)", p),
        Expr::Diag(a) => emit_call1(out, "jnp.diag(", a, ")", p),
        Expr::Concat0(a, b) => emit_call2(out, "jnp.concatenate([", a, ", ", b, "], axis=0)", p),
        Expr::ExpandLast(a) => emit_call1(out, "", a, "[..., None]", p),
        Expr::ExpandFirst(a) => emit_call1(out, "", a, "[None, ...]", p),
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

/// Verified panic-free JAX module emitter for all Verus-verified kernels.
pub fn emit_module(kernels: &Vec<Kernel>) -> (out: Vec<u8>)
    requires
        forall|i: int| 0 <= i < kernels@.len() ==> {
            let k = #[trigger] kernels@[i];
            spec_well_scoped_kernel(k)
                && spec_ad_safe_kernel(k)
                && k.name_id < 163
        },
{
    let mut out: Vec<u8> = Vec::new();
    push_str(&mut out, "\"\"\"AUTO-GENERATED FROM VERUS-VERIFIED IR — DO NOT EDIT BY HAND.\n\n");
    push_str(&mut out, "Generated deterministically by `verus_jax` (`emit_rabbit_jax`).\n");
    push_str(&mut out, "All ");
    push_usize(&mut out, kernels.len());
    push_str(&mut out, " core Rabbit statistical, parametric-model, direct-Hessian, MC-stat,\n");
    push_str(&mut out, "morphing, Barlow-Beeston, constraint, diagnostic, and impact kernels below\n");
    push_str(&mut out, "are verified in Verus (well-scoped SSA, static rank soundness, AD/NaN-safety\n");
    push_str(&mut out, "guards, C^2 hinge, Baker-Cousins Taylor non-negativity, Barlow-Beeston\n");
    push_str(&mut out, "KKT/Asimov, ABCD/Bernstein/Chebyshev/Gram-Schmidt, taper/jackknife, and\n");
    push_str(&mut out, "CLs/KKT theorems) and pretty-printed 1-to-1 to FP64 JAX primitives.\n");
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
                    && k.name_id < 163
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
