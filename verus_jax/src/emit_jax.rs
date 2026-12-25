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
        KID_SHARED_MU_SCALE => ("shared_mu_scale", &["r", "mask"]),
        KID_MIXTURE_WEIGHTS => ("mixture_weights", &["param"]),
        KID_AXIS_COORD_UNIT => ("axis_coord_unit", &["centers", "x_lo", "x_hi"]),
        KID_AXIS_COORD_SYM => ("axis_coord_sym", &["centers", "x_lo", "x_hi"]),
        KID_AXIS_EXP_EVAL => ("axis_exp_eval", &["ln_ampl", "slope", "x_m"]),
        KID_AXIS_EXP_POLY_ACCUM => ("axis_exp_poly_accum", &["acc", "coeff", "basis"]),
        KID_AXIS_EXP_POLY_RATE => ("axis_exp_poly_rate", &["expo"]),
        KID_AXIS_BERNSTEIN_EVAL => ("axis_bernstein_eval", &["raw_c0", "raw_c1", "x_m"]),
        KID_CHEBYSHEV_RECURRENCE_STEP => (
            "chebyshev_recurrence_step",
            &["x_coord", "t_prev1", "t_prev2"],
        ),
        KID_GRAM_SCHMIDT_PROJECT_STEP => ("gram_schmidt_project_step", &["v_vec", "u_vec"]),
        KID_ABCD_PREDICT_D => ("abcd_predict_d", &["a", "b", "c"]),
        KID_ABCD_MC_FACTOR_D => ("abcd_mc_factor_d", &["mc_a", "mc_b", "mc_c", "mc_d"]),
        KID_EXTENDED_ABCD_PREDICT_D => ("extended_abcd_predict_d", &["a", "b", "c", "ax", "bx"]),
        KID_EXTENDED_ABCD_MC_FACTOR_D => (
            "extended_abcd_mc_factor_d",
            &["mc_a", "mc_b", "mc_c", "mc_d", "mc_ax", "mc_bx"],
        ),
        KID_SMOOTH_ABCD_EXP_EVAL => ("smooth_abcd_exp_eval", &["params_mat", "basis_mat"]),
        KID_RABBIT_HALF_HINGE_D1 => ("rabbit_half_hinge_d1", &["theta"]),
        KID_RABBIT_HALF_HINGE_D2 => ("rabbit_half_hinge_d2", &["theta"]),
        KID_DIRECT_HESSIAN_LOG_NORMAL_Q => ("direct_hessian_log_normal_q", &["norm_obs", "eta"]),
        KID_DIRECT_HESSIAN_LOG_NORMAL_DQ => ("direct_hessian_log_normal_dq", &["q", "eta"]),
        KID_DIRECT_HESSIAN_PRIOR_GRAD => (
            "direct_hessian_prior_grad",
            &["grad_phys", "x_phys", "x0", "cw"],
        ),
        KID_DIRECT_HESSIAN_CHAIN_GRAD => ("direct_hessian_chain_grad", &["phi_d1", "grad_phys"]),
        KID_DIRECT_HESSIAN_CHAIN_HESS => ("direct_hessian_chain_hess", &["phi_d1", "hess_phys"]),
        KID_DIRECT_HESSIAN_SYMMETRIZE => ("direct_hessian_symmetrize", &["hess_mat"]),
        KID_POISSON_NLL_D1 => ("poisson_nll_d1", &["nexp", "nobs"]),
        KID_POISSON_NLL_D2 => ("poisson_nll_d2", &["nexp", "nobs"]),
        KID_CHISQ_NLL_D1 => ("chisq_nll_d1", &["nexp", "nobs", "varnobs"]),
        KID_CHISQ_NLL_D2 => ("chisq_nll_d2", &["varnobs"]),
        KID_CONTINUOUS_M_PENALTY => ("continuous_m_penalty_kernel", &["x_vec", "hess_m"]),
        KID_MCSTAT_BB_NOISE_SCALE => (
            "mcstat_bb_noise_scale",
            &["norm_val", "sumw", "sumw2", "betamask"],
        ),
        KID_MCSTAT_BB_COMPENSATOR_LOG => (
            "mcstat_bb_compensator_log",
            &["u_sq_sum", "dref", "vref"],
        ),
        KID_MCSTAT_BB_COMPENSATOR_FOLD => (
            "mcstat_bb_compensator_fold",
            &["u_sq_sum", "dref", "vref"],
        ),
        KID_FOLD_BOUND_TAPER => ("fold_bound_taper", &["x_dev", "kappa"]),
        KID_FOLD_BOUND_TANH => ("fold_bound_tanh", &["x_dev", "kappa"]),
        KID_MCSTAT_JACKKNIFE_COMBINE => (
            "mcstat_jackknife_combine",
            &["l_full", "l_a", "l_b", "w_full", "w_a", "w_b"],
        ),
        KID_KFOLD_U_STAT_DIAG_WEIGHTS => ("kfold_u_stat_diag_weights", &["var_tot"]),
        KID_MCSTAT_SCAN_ADJ_RATIO => ("mcstat_scan_adj_ratio", &["num", "den"]),
        KID_MCSTAT_DEBIAS_SIGMA => ("mcstat_debias_sigma", &["var_reported", "var_curv"]),
        KID_BB_KSTAT_FROM_MOMENTS => ("bb_kstat_from_moments", &["sumw", "sumw2", "betamask"]),
        KID_BB_DYNAMIC_VARIANCE => ("bb_dynamic_variance", &["norm_p", "sumw", "sumw2"]),
        KID_BB_DYNAMIC_SCALE_FACTOR => (
            "bb_dynamic_scale_factor",
            &["kstat", "var_dyn", "n_active", "betamask"],
        ),
        KID_BB_DYNAMIC_REPARAM_BETA => ("bb_dynamic_reparam_beta", &["beta", "s_dyn"]),
        KID_BB_GAMMA_FULL_POISSON_DEN => (
            "bb_gamma_full_poisson_den",
            &["x_val", "nobs", "norm_profile", "kstat"],
        ),
        KID_BB_GAMMA_FULL_CHISQ_DEN => (
            "bb_gamma_full_chisq_den",
            &["x_val", "nobs", "varnobs", "norm_profile", "kstat"],
        ),
        KID_BB_GAMMA_FULL_NEWTON_STEP => ("bb_gamma_full_newton_step", &["g_val", "h_val"]),
        KID_BB_GAMMA_FULL_NEWTON_EDM => ("bb_gamma_full_newton_edm", &["g_val", "h_val"]),
        KID_BB_RESIDUALS_BETA0_VAR_GAMMA => (
            "bb_residuals_beta0_var_gamma",
            &["beta0", "kstat", "betamask"],
        ),
        KID_BB_RESIDUALS_BETA0_VAR_NORMAL_MULT => (
            "bb_residuals_beta0_var_normal_mult",
            &["kstat", "betamask"],
        ),
        KID_BB_CONSTRAINT_WIDTH_GAMMA => (
            "bb_constraint_width_gamma",
            &["beta0", "kstat", "betamask"],
        ),
        KID_BB_CONSTRAINT_WIDTH_NORMAL_MULT => (
            "bb_constraint_width_normal_mult",
            &["kstat", "betamask"],
        ),
        KID_LINEAR_CONSTRAINT_EVAL => ("linear_constraint_eval", &["a_mat", "x_vec", "offset"]),
        KID_CONSTRAINT_VIOLATION_VEC => (
            "constraint_violation_vec",
            &["cval", "lower", "upper"],
        ),
        KID_CONSTRAINT_CENTRED_BARRIER_TERMS => (
            "constraint_centred_barrier_terms",
            &["side", "mu", "dist"],
        ),
        KID_CONSTRAINT_EDM_QUAD => ("constraint_edm_quad", &["grad_vec", "cov_mat"]),
        KID_CONSTRAINT_TRADITIONAL_IMPACTS => (
            "constraint_traditional_impacts",
            &["cov_t", "var_diag"],
        ),
        KID_EXTERNAL_QUAD_NLL => ("external_quad_nll", &["dx", "hess_mat", "grad_vec"]),
        KID_ASYMPTOTIC_CLS_Z => ("asymptotic_cls_z", &["qmu", "q_asimov"]),
        KID_PROFILE_Q_STAT => ("profile_q_stat", &["nll", "nll_min", "factor"]),
        KID_GAUSSIAN_PROFILE_QMU => ("gaussian_profile_qmu", &["mu", "mu0", "xobs", "xobs_err"]),
        KID_CHI2_FIT_RESPONSE_BB_SHARE => ("chi2_fit_response_bb_share", &["kb2", "curv"]),
        KID_GRAM_SCHMIDT_CENTER => ("gram_schmidt_center", &["v_vec"]),
        KID_GRAM_SCHMIDT_RMS_NORM => ("gram_schmidt_rms_norm", &["v_vec"]),
        KID_GRAM_SCHMIDT_NORMALIZE_BY_RMS => ("gram_schmidt_normalize_by_rms", &["v_vec", "rms_val"]),
        KID_SOFTPLUS_INV_POS => ("softplus_inv_pos", &["y_val"]),
        KID_POSITIVITY_SQUARE_MAP => ("positivity_square_map", &["u_vec"]),
        KID_POSITIVITY_SQUARE_D1 => ("positivity_square_d1", &["u_vec"]),
        KID_POSITIVITY_SQRT_INIT => ("positivity_sqrt_init", &["poi_val"]),
        KID_ABCD_APPLY_YIELD_CORR => ("abcd_apply_yield_corr", &["d_pred", "mc_fac"]),
        KID_PRIOR_PRECISION_FROM_SIGMA => ("prior_precision_from_sigma", &["sigma_vec"]),
        KID_DIRECT_HESSIAN_NORMAL_Q => ("direct_hessian_normal_q", &["norm_obs", "eta"]),
        KID_DIRECT_HESSIAN_ASYM_COMBINE => ("direct_hessian_asym_combine", &["c0", "c1", "fp"]),
        KID_DIRECT_HESSIAN_SMOOTH_ABCD_OMEGA => ("direct_hessian_smooth_abcd_omega", &["w_val", "q_val", "g_val"]),
        KID_DIRECT_HESSIAN_FISHER_OMEGA => ("direct_hessian_fisher_omega", &["w_val", "q_val"]),
        KID_DIRECT_HESSIAN_WEIGHTED_JAC_2CH => ("direct_hessian_weighted_jac_2ch", &["w1", "j1", "w2", "j2"]),
        KID_DIRECT_HESSIAN_ADD_DIAG_PRIOR => ("direct_hessian_add_diag_prior", &["hess_mat", "cw"]),
        KID_DIRECT_HESSIAN_CHAIN_HESS_FULL => ("direct_hessian_chain_hess_full", &["phi_d1", "phi_d2", "grad_phys", "hess_mat"]),
        KID_DIRECT_HESSIAN_SMOOTH_ABCD_ALPHA_INV => ("direct_hessian_smooth_abcd_alpha_inv", &["val_r", "neg_power"]),
        KID_BB_GAMMA_FULL_LOG_PARAM_X => ("bb_gamma_full_log_param_x", &["threshold", "u_val"]),
        KID_BB_GAMMA_FULL_IMPLICIT_JVP => ("bb_gamma_full_implicit_jvp", &["df_dz", "df_du"]),
        KID_BB_GAMMA_FULL_CHISQ_THRESHOLD => ("bb_gamma_full_chisq_threshold", &["nobs", "varnobs", "min_f"]),
        KID_BB_GAMMA_FULL_POISSON_THRESHOLD => ("bb_gamma_full_poisson_threshold", &["nobs", "min_1pr", "has_min"]),
        KID_BB_GAMMA_FULL_THRESH_BETA => ("bb_gamma_full_thresh_beta", &["kstat", "beta0", "norm_val", "r_min", "free_mask"]),
        KID_BB_GAMMA_FULL_THRESH_BETA_MIN => ("bb_gamma_full_thresh_beta_min", &["threshold", "nu_rest", "norm_min", "on_thresh"]),
        KID_BB_SUBTRACT_BETAVAR_VARIANCE => ("bb_subtract_betavar_variance", &["sumw2", "var_sq_sum", "tol_rel"]),
        KID_BB_PER_BIN_CHISQ_NLL => ("bb_per_bin_chisq_nll", &["nexp", "nobs", "varnobs"]),
        KID_BB_PER_BIN_POISSON_NLL => ("bb_per_bin_poisson_nll", &["nexp", "nobs"]),
        KID_BB_PER_BIN_LBETA_GAMMA => ("bb_per_bin_lbeta_gamma", &["beta", "b0", "lb0", "kstat"]),
        KID_BB_LBETA_NORMAL_ADD_FULL => ("bb_lbeta_normal_add_full", &["beta", "b0", "kstat"]),
        KID_BB_DYNAMIC_SPLIT_ZERO_VAR => ("bb_dynamic_split_zero_var", &["n_zero_var", "n_active", "s_dyn"]),
        KID_BB_COV_NORMAL_MULT_LITE_SYSTEM_A => ("bb_cov_normal_mult_lite_system_a", &["n_active", "data_cov_inv", "kstat"]),
        KID_BB_COV_NORMAL_MULT_LITE_RHS => ("bb_cov_normal_mult_lite_rhs", &["n_active", "n_zero_var", "nobs", "data_cov_inv", "kstat", "b0"]),
        KID_BB_COV_NORMAL_ADD_LITE_SYSTEM_A => ("bb_cov_normal_add_lite_system_a", &["sbeta", "data_cov_inv"]),
        KID_BB_COV_NORMAL_ADD_LITE_RHS => ("bb_cov_normal_add_lite_rhs", &["sbeta", "nexp", "nobs", "data_cov_inv", "b0"]),
        KID_BB_COV_NORMAL_FULL_SYSTEM_A => ("bb_cov_normal_full_system_a", &["diag_weights", "data_cov_inv"]),
        KID_BB_COV_NORMAL_FULL_RHS => ("bb_cov_normal_full_rhs", &["diag_weights", "nexp_shift", "nobs", "data_cov_inv", "beta0_sum"]),
        KID_BB_BETAVAR_DBETA => ("bb_betavar_dbeta", &["beta", "kstat", "betamask"]),
        KID_BB_BETAVAR_APPLY_NORM => ("bb_betavar_apply_norm", &["norm_val", "n0", "var_val"]),
        KID_BB_NORMAL_ADD_REDISTRIBUTE => ("bb_normal_add_redistribute", &["norm_val", "active_norm", "n_active_bin", "sbeta", "beta"]),
        KID_MCSTAT_JACKKNIFE_W_FULL => ("mcstat_jackknife_w_full", &["a_val", "b_val"]),
        KID_MCSTAT_JACKKNIFE_W_HALF => ("mcstat_jackknife_w_half", &["num_val", "den_val"]),
        KID_FOLD_BOUND_STABILITY_LIMIT => ("fold_bound_stability_limit_kernel", &["k_val", "b_val", "factor"]),
        KID_MCSTAT_FOLD_YIELD_LOG_NORMAL => ("mcstat_fold_yield_log_normal", &["norm_val", "rnorm_val", "logsnorm"]),
        KID_MCSTAT_FOLD_YIELD_NORMAL => ("mcstat_fold_yield_normal", &["norm_val", "rnorm_val", "logsnorm", "add_scale"]),
        KID_KFOLD_U_STAT_COMBINE => ("kfold_u_stat_combine", &["q_sum", "q_f", "k_val"]),
        KID_MCSTAT_SPLIT_MEAT_COV_APPLY => ("mcstat_split_meat_cov_apply", &["v_val", "u_val", "vu_val", "vsum_val"]),
        KID_SANDWICH_COV_FORM => ("sandwich_cov_form", &["ainv_mat", "meat_cov"]),
        KID_MCSTAT_ADJUSTED_D2NLL => ("mcstat_adjusted_d2nll", &["dnll", "factor"]),
        KID_MCSTAT_GOF_SATTERTHWAITE_C => ("mcstat_gof_satterthwaite_c", &["shrink", "rho", "n_con"]),
        KID_MCSTAT_GOF_G_VAR => ("mcstat_gof_g_var", &["shrink", "rho", "a_val", "b_val"]),
        KID_SCHUR_FACE_RELEASE_CURVATURE => ("schur_face_release_curvature", &["z_vec", "hess_mat", "u_vec", "cov_t_mat"]),
        KID_QUAD_RATIO_HALF => ("quad_ratio_half", &["q_val", "s_val"]),
        KID_CONSTRAINT_RELEASE_STEP_SIZE => ("constraint_release_step_size", &["slope", "curv", "j_dot_d"]),
        KID_GROUPED_QUADRATURE_IMPACT => ("grouped_quadrature_impact", &["imp_mat"]),
        KID_QUADRATURE_SUM_SIGMA => ("quadrature_sum_sigma", &["var_a", "var_b"]),
        KID_GROUP_IMPACT_FROM_SOLVE => ("group_impact_from_solve", &["vg_mat", "sol_mat"]),
        KID_COV_TO_CORR_SCALE => ("cov_to_corr_scale", &["var_vec"]),
        KID_COV_SCALE_SYMMETRIC => ("cov_scale_symmetric", &["cov_mat", "scale_vec"]),
        KID_CHI2_FROM_EIGENMODES => ("chi2_from_eigenmodes", &["z_vec", "lam_vec", "keep_mask"]),
        KID_CHI2_FIT_RESPONSE_BB_SHARE_FULL => ("chi2_fit_response_bb_share_full", &["kb2_mat", "curv_mat"]),
        KID_GAUSSIAN_ASIMOV_Q => ("gaussian_asimov_q", &["mu", "mu0", "xerr"]),
        KID_EXTERNAL_GAUSSIAN_COMBINE_PREC => ("external_gaussian_combine_prec", &["hess_p", "hess_e"]),
        KID_EXTERNAL_GAUSSIAN_COMBINE_RHS => ("external_gaussian_combine_rhs", &["hess_p", "mean_p", "hess_e", "mean_e"]),
        KID_EDM_DOT_HALF => ("edm_dot_half", &["grad_vec", "sol_vec"]),
        KID_GAUSSIAN_LOGNORM_FROM_LOGDET => ("gaussian_lognorm_from_logdet", &["k_dim", "logdet"]),
        KID_BB_SUMW2_FROM_KSTAT => ("bb_sumw2_from_kstat", &["sumw", "kstat"]),
        KID_TENSOR_WRITER_LOGK_LOG_NORMAL => ("tensor_writer_logk_log_normal", &["syst_val", "norm_val", "kfac", "logkepsilon"]),
        KID_TENSOR_WRITER_LOGK_NORMAL => ("tensor_writer_logk_normal", &["syst_val", "norm_val", "kfac"]),
        KID_ASYM_SYST_CONSERVATIVE => ("asym_syst_conservative", &["logkup", "logkdn"]),
        KID_ASYM_SYST_AVG => ("asym_syst_avg", &["logkup", "logkdn"]),
        KID_ASYM_SYST_HALFDIFF => ("asym_syst_halfdiff", &["logkup", "logkdn", "diff_fact"]),
        KID_GLOBAL_IMPACTS_BB_VAR => ("global_impacts_bb_var", &["dx_db0", "var_b0"]),
        KID_INV_PRECISION_TO_VAR => ("inv_precision_to_var", &["cw"]),
        KID_TRUST_REGION_PRED_REDUCTION => ("trust_region_pred_reduction", &["grad_vec", "step_vec", "hess_mat"]),
        KID_TRUST_REGION_RHO => ("trust_region_rho", &["f_old", "f_new", "pred_red"]),
        KID_TRUST_REGION_CAUCHY_ALPHA => ("trust_region_cauchy_alpha", &["grad_vec", "hess_mat", "tr_radius"]),
        KID_TRUST_REGION_RADIUS_UPDATE => ("trust_region_radius_update", &["tr_radius", "step_norm", "rho", "max_radius"]),
        KID_COV_TO_CORR_MATRIX => ("cov_to_corr_matrix", &["cov_mat"]),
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
        ConstVal::Floor1e10 => "1e-10".to_string(),
        ConstVal::Floor1e8 => "1e-8".to_string(),
        ConstVal::Floor1e6 => "1e-6".to_string(),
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
        Expr::Softplus(a) => format!("jax.nn.softplus({})", r(a)),
        Expr::Tanh(a) => format!("jnp.tanh({})", r(a)),
        Expr::Transpose(a) => format!("{}.T", r(a)),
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
        Expr::AnyLast(a) => format!("jnp.any({}, axis=-1)", r(a)),
        Expr::Diag(a) => format!("jnp.diag({})", r(a)),
        Expr::Concat0(a, b) => format!("jnp.concatenate([{}, {}], axis=0)", r(a), r(b)),
        Expr::ExpandLast(a) => format!("{}[..., None]", r(a)),
        Expr::ExpandFirst(a) => format!("{}[None, ...]", r(a)),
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
    out.push_str(&format!(
        "All {} core Rabbit statistical, parametric-model, direct-Hessian, MC-stat,\n",
        kernels.len()
    ));
    out.push_str("morphing, Barlow-Beeston, constraint, diagnostic, and impact kernels below\n");
    out.push_str("are verified in Verus (well-scoped SSA, static rank soundness, AD/NaN-safety\n");
    out.push_str("guards, C^2 hinge, Baker-Cousins Taylor non-negativity, Barlow-Beeston\n");
    out.push_str("KKT/Asimov, ABCD/Bernstein/Chebyshev/Gram-Schmidt, taper/jackknife, and\n");
    out.push_str("CLs/KKT theorems) and pretty-printed 1-to-1 to FP64 JAX primitives.\n");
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
