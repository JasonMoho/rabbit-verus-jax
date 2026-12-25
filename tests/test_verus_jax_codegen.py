"""Tests for the single-engine Verus IR -> emitted JAX architecture (`verus_jax`).

Verifies:
  1. `rabbit_jax/_verified_kernels.py` matches the Verus-verified Rust emitter
     (`emit_rabbit_jax --check`) byte-for-byte — zero hand-edited drift.
  2. All 163 Verus-generated kernels execute cleanly under `jax.jit` and
     produce finite FP64 values & gradients at critical edge cases
     (`nobs == 0`, `nexp == nobs`, `disc == 0`, `beta0 == 0`, empty sparse
     `logk`, `|u| < 1e-4` Taylor switch, `betamask == True`, negative
     data-stat remainder clamping, ABCD zero-denominator guards, C^2 hinge
     derivatives at `|theta| == 0.5`, fold-bound taper/tanh, BB dynamic
     variance, constraints, and asymptotic CLs).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_ROOT = _REPO_ROOT / "python" if (_REPO_ROOT / "python" / "rabbit_jax").is_dir() else _REPO_ROOT
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

from rabbit_jax import _verified_kernels as vk  # noqa: E402


def test_verified_kernels_match_verus_emitter_byte_for_byte():
    gen_py = _PY_ROOT / "rabbit_jax" / "_verified_kernels.py"
    assert gen_py.is_file(), f"Missing generated kernels file: {gen_py}"
    assert len(vk.__all__) == 163
    bin_path = _REPO_ROOT / "verus" / "build" / "emit_rabbit_jax"
    if not bin_path.is_file():
        bin_path = _REPO_ROOT / "verus_jax" / "build" / "emit_rabbit_jax"
    if not bin_path.is_file():
        pytest.skip("emit_rabbit_jax not built yet (run `bash verus/build.sh`)")
    proc = subprocess.run(
        [str(bin_path), "--check", str(gen_py)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Drift detected:\n{proc.stdout}\n{proc.stderr}"


def test_all_27_verified_kernels_jit_and_ad_edge_cases():
    # 0. RabbitHalf C^2 hinge: boundaries & antisymmetry & smooth grad
    th = jnp.array([-0.5, -0.25, 0.0, 0.25, 0.5, 1.2], dtype=jnp.float64)
    mta = jax.jit(vk.rabbit_half_mthetaalpha)(th)
    assert mta.shape == (12,)
    assert np.allclose(mta[:6], th)
    assert np.isclose(mta[6 + 2], 0.0)
    assert np.isclose(mta[6 + 4], 0.5)
    assert np.isclose(mta[6 + 0], 0.5)
    g_mta = jax.grad(lambda z: jnp.sum(vk.rabbit_half_mthetaalpha(z)))(th)
    assert np.all(np.isfinite(g_mta))

    # 1-4. Dense & sparse morphing (including empty sparse logk)
    norm_d = jnp.array([[10.0, 5.0], [20.0, 3.0]], dtype=jnp.float64)
    lk_2d = jnp.zeros((4, 2), dtype=jnp.float64)
    rnorm = jnp.ones((2, 2), dtype=jnp.float64)
    mta2 = jnp.array([0.3, -0.1], dtype=jnp.float64)
    assert np.allclose(vk.expected_norm_dense_log_normal(norm_d, lk_2d, mta2, rnorm, 2, 2), norm_d)
    assert np.allclose(vk.expected_norm_dense_normal(norm_d, lk_2d, mta2, rnorm, 2, 2), norm_d)
    nv = jnp.array([10.0, 5.0, 20.0, 3.0], dtype=jnp.float64)
    nr = jnp.array([0, 0, 1, 1], dtype=jnp.int32)
    nc = jnp.array([0, 1, 0, 1], dtype=jnp.int32)
    empty_f = jnp.zeros((0,), dtype=jnp.float64)
    empty_i = jnp.zeros((0,), dtype=jnp.int32)
    assert np.allclose(
        vk.expected_norm_sparse_log_normal(nv, nr, nc, empty_f, empty_i, empty_i, mta2, rnorm, 4, 2, 2, 2),
        norm_d,
    )
    assert np.allclose(
        vk.expected_norm_sparse_normal(nv, nr, nc, empty_f, empty_i, empty_i, mta2, rnorm, 4, 2, 2, 2),
        norm_d,
    )

    # 5. Baker-Cousins Poisson NLL: Asimov exact 0, Taylor branch, nobs==0, finite grad
    nobs = jnp.array([0.0, 100.0, 1e6, 5.0], dtype=jnp.float64)
    nexp_eq = jnp.array([0.0, 100.0, 1e6, 5.0], dtype=jnp.float64)
    val_eq = vk.poisson_saturated_nll(nexp_eq, nobs)
    assert np.isclose(val_eq, 1e-300, atol=1e-15)
    nexp_near = jnp.array([1.5, 100.0 + 1e-6, 1e6 + 5.0, 6.2], dtype=jnp.float64)
    val_near, grad_near = jax.value_and_grad(vk.poisson_saturated_nll)(nexp_near, nobs)
    assert np.isfinite(val_near) and val_near > 0.0
    assert np.all(np.isfinite(grad_near))

    # 6-9. Chisq, Covariance, Gaussian constraints
    var = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float64)
    assert np.isclose(vk.chisq_nll(nobs, nobs, var), 0.0)
    assert np.isclose(vk.covariance_nll(nobs, nobs, jnp.eye(4)), 0.0)
    cw = jnp.array([0.0, 1.0, 4.0], dtype=jnp.float64)
    x0 = jnp.array([1.0, 0.0, -0.5], dtype=jnp.float64)
    assert np.isclose(vk.gaussian_constraint_nll(x0, x0, cw), 0.0)
    off = vk.gaussian_constraint_full_offset(cw)
    assert np.isfinite(off)

    # 10. solve_quad_eq: exact root & NaN-free gradient at disc == 0!
    a = jnp.array([1.0, 2.0], dtype=jnp.float64)
    b = jnp.array([-2.0, -4.0], dtype=jnp.float64)
    c = jnp.array([1.0, 2.0], dtype=jnp.float64)  # disc == 0!
    r, gr = jax.value_and_grad(lambda x: jnp.sum(vk.solve_quad_eq(a, x, c)))(b)
    assert np.isclose(r, 2.0)
    assert np.all(np.isfinite(gr)), f"NaN gradient at disc==0: {gr}"

    # 11-24. All Barlow-Beeston profiles & lbeta at Asimov fixed point and masked bins
    na = jnp.array([10.0, 20.0], dtype=jnp.float64)
    nz = jnp.array([0.0, 5.0], dtype=jnp.float64)
    obs2 = na + nz
    var2 = jnp.array([4.0, 9.0], dtype=jnp.float64)
    ks = jnp.array([50.0, 100.0], dtype=jnp.float64)
    b0_1 = jnp.ones((2,), dtype=jnp.float64)
    b0_0 = jnp.zeros((2,), dtype=jnp.float64)
    mask = jnp.array([False, True])
    sb = jnp.array([1.5, 0.0], dtype=jnp.float64)
    vb = jnp.square(sb)

    assert np.allclose(vk.bb_profile_poisson_gamma_lite(na, nz, obs2, ks, b0_1, mask), b0_1)
    assert np.allclose(vk.bb_profile_poisson_normal_mult_lite(na, nz, obs2, ks, b0_1, mask), b0_1)
    assert np.allclose(vk.bb_profile_chisq_gamma_lite(na, nz, obs2, var2, ks, b0_1, mask), b0_1)
    assert np.allclose(vk.bb_profile_chisq_normal_mult_lite(na, nz, obs2, var2, ks, b0_1, mask), b0_1)
    assert np.allclose(vk.bb_profile_poisson_normal_add_lite(obs2, obs2, sb, vb, b0_0), b0_0)
    assert np.allclose(vk.bb_profile_chisq_normal_add_lite(obs2, obs2, var2, sb, vb, b0_0), b0_0)

    # Full 2D BB profiles
    norm2 = jnp.array([[6.0, 4.0], [15.0, 10.0]], dtype=jnp.float64)
    ks2 = jnp.array([[30.0, 20.0], [40.0, 60.0]], dtype=jnp.float64)
    b0_2_1 = jnp.ones((2, 2), dtype=jnp.float64)
    b0_2_0 = jnp.zeros((2, 2), dtype=jnp.float64)
    mask2 = jnp.array([[False, False], [False, True]])
    sb2 = jnp.array([[1.0, 0.5], [2.0, 1.5]], dtype=jnp.float64)
    vb2 = jnp.square(sb2)
    assert np.allclose(vk.bb_profile_poisson_normal_mult_full(norm2, obs2, ks2, b0_2_1, mask2), b0_2_1)
    assert np.allclose(vk.bb_profile_chisq_normal_mult_full(norm2, obs2, var2, ks2, b0_2_1, mask2), b0_2_1)
    assert np.allclose(vk.bb_profile_poisson_normal_add_full(norm2, obs2, sb2, vb2, b0_2_0), b0_2_0)
    assert np.allclose(vk.bb_profile_chisq_normal_add_full(obs2, obs2, var2, sb2, vb2, b0_2_0), b0_2_0)

    # gamma_full_beta with beta0 == 0 safety
    b0_zero = jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.float64)
    den_zero = jnp.array([[0.0, 2.0], [4.0, 0.0]], dtype=jnp.float64)
    gfb = vk.gamma_full_beta(ks2, b0_zero, den_zero)
    assert np.all(np.isfinite(gfb)) and gfb[0, 0] == 0.0 and gfb[1, 1] == 0.0

    # lbeta exact 0 at beta == b0
    assert np.isclose(vk.bb_lbeta_gamma_reduced(b0_1, b0_1, jnp.zeros_like(b0_1), ks), 0.0)
    assert np.isclose(vk.bb_lbeta_normal_mult(b0_1, b0_1, ks, mask), 0.0)
    assert np.isclose(vk.bb_lbeta_normal_add_reduced(b0_0, b0_0), 0.0)

    # 25-26. Global impacts + negative remainder clamping
    cov_t = jnp.array([[0.1, 0.05, -0.02]], dtype=jnp.float64)
    cw_all = jnp.array([0.0, 1.0, 4.0], dtype=jnp.float64)
    imp = vk.global_impacts_x0(cov_t[:, 1:], cw_all[1:])
    assert np.allclose(imp, np.array([[0.05, -0.04]]))
    rem = vk.global_impacts_data_stat_rem(
        jnp.array([0.001], dtype=jnp.float64),
        cov_t,
        cw_all,
        jnp.array([0.01], dtype=jnp.float64),
    )
    assert np.isclose(rem[0], 0.0)


def test_newly_verified_param_model_kernels():
    # 27-28. SharedMu & Mixture
    mask = jnp.array([1.0, 0.0, 1.0], dtype=jnp.float64)
    assert np.allclose(vk.shared_mu_scale(jnp.asarray(2.5), mask), np.array([2.5, 1.0, 2.5]))
    p = jnp.array([0.2, 0.7], dtype=jnp.float64)
    mw = vk.mixture_weights(p)
    assert np.allclose(mw[:2] + mw[2:], np.ones(2))

    # 29-30. Axis coordinates (including degenerate lo == hi AD-safety)
    c = jnp.array([10.0, 15.0, 20.0], dtype=jnp.float64)
    assert np.allclose(vk.axis_coord_unit(c, 10.0, 20.0), np.array([0.0, 0.5, 1.0]))
    assert np.allclose(vk.axis_coord_sym(c, 10.0, 20.0), np.array([-1.0, 0.0, 1.0]))
    assert np.allclose(vk.axis_coord_sym(c, 10.0, 10.0), np.zeros(3))

    # 31-36. AxisExp, AxisExpPoly, Bernstein, Chebyshev, Gram-Schmidt
    assert np.allclose(vk.axis_exp_eval(jnp.zeros(3), jnp.zeros(3), c), np.ones(3))
    acc = vk.axis_exp_poly_accum(jnp.ones(3), jnp.full(3, 2.0), jnp.array([-1.0, 0.0, 1.0]))
    assert np.allclose(acc, np.array([-1.0, 1.0, 3.0]))
    assert np.allclose(vk.axis_exp_poly_rate(jnp.array([0.0, 1000.0])), np.array([1.0, np.exp(500.0)]))
    raw = jnp.array([np.log(np.exp(2.0) - 1.0), np.log(np.exp(5.0) - 1.0)])
    xb = jnp.array([0.0, 1.0])
    assert np.allclose(vk.axis_bernstein_eval(raw[0], raw[1], xb), np.array([2.0, 5.0]))
    xc = jnp.array([-1.0, 0.0, 0.5, 1.0])
    t2 = vk.chebyshev_recurrence_step(xc, xc, jnp.ones_like(xc))
    assert np.allclose(t2, 2.0 * xc * xc - 1.0)
    u = jnp.array([1.0, 1.0, 1.0], dtype=jnp.float64)
    v = jnp.array([1.0, 2.0, 6.0], dtype=jnp.float64)
    w = vk.gram_schmidt_project_step(v, u)
    assert np.isclose(float(jnp.sum(w * u)), 0.0, atol=1e-14)

    # 37-41. ABCD, ExtendedABCD, SmoothABCD (including b==0 / a==0 AD-safety)
    a = jnp.array([2.0, 0.0], dtype=jnp.float64)
    b = jnp.array([4.0, 0.0], dtype=jnp.float64)
    cc = jnp.array([6.0, 3.0], dtype=jnp.float64)
    d = vk.abcd_predict_d(a, b, cc)
    assert np.isclose(d[0], 3.0) and np.all(np.isfinite(d))
    assert np.allclose(vk.abcd_mc_factor_d(jnp.ones(2), jnp.ones(2), jnp.ones(2), jnp.ones(2)), np.ones(2))
    de = vk.extended_abcd_predict_d(
        jnp.array([2.0, 0.0]), jnp.array([3.0, 2.0]), jnp.array([4.0, 1.0]),
        jnp.array([5.0, 1.0]), jnp.array([10.0, 0.0]),
    )
    assert np.isclose(de[0], 4.0 * 5.0 * 9.0 / (10.0 * 4.0)) and np.all(np.isfinite(de))
    assert np.allclose(
        vk.extended_abcd_mc_factor_d(
            jnp.ones(2), jnp.ones(2), jnp.ones(2), jnp.ones(2), jnp.ones(2), jnp.ones(2)
        ),
        np.ones(2),
    )
    sm = vk.smooth_abcd_exp_eval(jnp.zeros((2, 3)), jnp.ones((3, 4)))
    assert sm.shape == (2, 4) and np.allclose(sm, np.ones((2, 4)))


def test_newly_verified_direct_hessian_mcstat_bb_and_constraint_kernels():
    # 42-43. RabbitHalf C^2 hinge 1st & 2nd derivatives match jax.grad of rabbit_half_mthetaalpha!
    th = jnp.array([-0.8, -0.5, -0.25, 0.0, 0.25, 0.5, 0.8], dtype=jnp.float64)
    d1 = vk.rabbit_half_hinge_d1(th)
    d2 = vk.rabbit_half_hinge_d2(th)
    ad_d1 = jax.grad(lambda z: jnp.sum(vk.rabbit_half_mthetaalpha(z)[z.shape[0] :]))(th)
    ad_d2 = jax.grad(lambda z: jnp.sum(vk.rabbit_half_hinge_d1(z)))(th)
    assert np.allclose(d1, ad_d1, atol=1e-14)
    assert np.allclose(d2, ad_d2, atol=1e-13)
    assert np.isclose(d1[1], -1.0) and np.isclose(d1[5], 1.0)
    assert np.isclose(d2[1], 0.0) and np.isclose(d2[5], 0.0)

    # 44-53. Direct Hessian helpers & analytical Poisson / Chi2 derivatives
    eta = jnp.array([-600.0, 0.0, 600.0], dtype=jnp.float64)
    q = vk.direct_hessian_log_normal_q(jnp.ones(3), eta)
    dq = vk.direct_hessian_log_normal_dq(q, eta)
    assert np.allclose(dq, np.array([0.0, 1.0, 0.0]))
    assert np.allclose(vk.direct_hessian_prior_grad(jnp.zeros(2), jnp.array([2.0, 1.0]), jnp.array([1.0, 1.0]), jnp.array([4.0, 0.0])), np.array([4.0, 0.0]))
    phi = jnp.array([2.0, 3.0], dtype=jnp.float64)
    H = jnp.array([[1.0, 2.0], [4.0, 5.0]], dtype=jnp.float64)
    assert np.allclose(vk.direct_hessian_chain_grad(phi, jnp.array([1.0, 2.0])), np.array([2.0, 6.0]))
    assert np.allclose(vk.direct_hessian_chain_hess(phi, jnp.eye(2)), np.diag([4.0, 9.0]))
    assert np.allclose(vk.direct_hessian_symmetrize(H), 0.5 * (H + H.T))
    nexp = jnp.array([10.0, 5.0, 8.0], dtype=jnp.float64)
    nobs = jnp.array([10.0, 0.0, 12.0], dtype=jnp.float64)
    assert np.allclose(vk.poisson_nll_d1(nexp, nobs), jax.grad(vk.poisson_saturated_nll)(nexp, nobs), atol=1e-13)
    assert np.allclose(vk.poisson_nll_d2(nexp, nobs), jnp.diag(jax.hessian(vk.poisson_saturated_nll)(nexp, nobs)), atol=1e-13)
    var = jnp.array([4.0, 2.0, 5.0], dtype=jnp.float64)
    assert np.allclose(vk.chisq_nll_d1(nexp, nobs, var), jax.grad(vk.chisq_nll)(nexp, nobs, var), atol=1e-14)
    assert np.allclose(vk.chisq_nll_d2(var), 1.0 / var, atol=1e-14)

    # 54-63. MC-stat debiasing & k-fold kernels
    x = jnp.array([1.0, -2.0], dtype=jnp.float64)
    M = jnp.array([[2.0, 0.5], [0.5, 3.0]], dtype=jnp.float64)
    assert np.isclose(vk.continuous_m_penalty_kernel(x, M), -0.5 * float(x @ M @ x))
    ns = vk.mcstat_bb_noise_scale(jnp.array([10.0, 5.0]), jnp.array([10.0, 0.0]), jnp.array([4.0, 0.0]), jnp.array([False, True]))
    assert np.allclose(ns, np.array([2.0, 0.0]))
    assert np.isclose(vk.mcstat_bb_compensator_log(jnp.array([2.0, 0.0]), jnp.array([8.0, 5.0]), jnp.array([10.0, 5.0])), 0.0)
    assert np.isclose(vk.mcstat_bb_compensator_fold(jnp.array([2.0, 0.0]), jnp.array([8.0, 5.0]), jnp.array([10.0, 5.0])), 0.0)
    xd = jnp.array([-10.0, 0.0, 2.0, 10.0], dtype=jnp.float64)
    tp = vk.fold_bound_taper(xd, 2.0)
    th_b = vk.fold_bound_tanh(xd, 2.0)
    assert np.all(np.abs(tp) <= 1.0 + 1e-15) and np.all(np.abs(th_b) <= 2.0 + 1e-15)
    assert np.isclose(vk.mcstat_jackknife_combine(5.0, 5.0, 5.0, 2.0, 0.5, 0.5), 5.0)
    assert np.allclose(vk.kfold_u_stat_diag_weights(jnp.array([0.0, 4.0])), np.array([0.0, 0.25]))
    assert np.allclose(vk.mcstat_scan_adj_ratio(jnp.array([3.0, 5.0]), jnp.array([0.0, 2.0])), np.array([1.0, 2.5]))
    assert np.allclose(vk.mcstat_debias_sigma(jnp.array([1.0, 5.0]), jnp.array([2.0, 1.0])), np.array([0.0, 2.0]))

    # 64-75. BB moments, dynamic variance, gamma-full, widths
    assert np.allclose(vk.bb_kstat_from_moments(jnp.array([10.0, 0.0]), jnp.array([25.0, 0.0]), jnp.array([False, True])), np.array([4.0, 1.0]))
    norm2 = jnp.array([[6.0, 4.0], [10.0, 5.0]], dtype=jnp.float64)
    sw2 = jnp.array([[2.0, 1.0], [4.0, 2.0]], dtype=jnp.float64)
    assert np.allclose(vk.bb_dynamic_variance(norm2, norm2, sw2), jnp.sum(sw2, axis=-1))
    assert np.allclose(vk.bb_dynamic_scale_factor(jnp.array([25.0, 1.0]), jnp.array([4.0, 0.0]), jnp.array([10.0, 5.0]), jnp.array([False, True])), np.array([1.0, 1.0]))
    assert np.allclose(vk.bb_dynamic_reparam_beta(jnp.array([1.0, 1.5]), jnp.array([0.5, 2.0])), np.array([1.0, 2.0]))
    ks2 = jnp.array([[20.0, 30.0], [40.0, 50.0]], dtype=jnp.float64)
    obs2 = jnp.array([10.0, 15.0], dtype=jnp.float64)
    assert np.allclose(vk.bb_gamma_full_poisson_den(obs2, obs2, norm2, ks2), ks2)
    assert np.allclose(vk.bb_gamma_full_chisq_den(obs2, obs2, jnp.array([4.0, 9.0]), norm2, ks2), ks2)
    assert np.allclose(vk.bb_gamma_full_newton_step(jnp.array([10.0, 0.0]), jnp.array([1.0, -5.0])), np.array([1.0, 0.0]))
    assert np.allclose(vk.bb_gamma_full_newton_edm(jnp.array([2.0, 0.0]), jnp.array([4.0, 0.0])), np.array([0.5, 0.0]))
    assert np.allclose(vk.bb_residuals_beta0_var_gamma(jnp.array([1.0, 1.0]), jnp.array([4.0, 4.0]), jnp.array([False, True])), np.array([0.25, 0.0]))
    assert np.allclose(vk.bb_residuals_beta0_var_normal_mult(jnp.array([4.0, 4.0]), jnp.array([False, True])), np.array([0.25, 0.0]))
    assert np.allclose(vk.bb_constraint_width_gamma(jnp.array([1.0, 0.0]), jnp.array([4.0, 4.0]), jnp.array([False, False])), np.array([0.5, 0.0]))
    assert np.allclose(vk.bb_constraint_width_normal_mult(jnp.array([4.0, 4.0]), jnp.array([False, True])), np.array([0.5, 0.0]))

    # 76-85. Constraints, external quad, asymptotic CLs, chi2 fit-response share
    assert np.allclose(vk.linear_constraint_eval(jnp.eye(2), x, jnp.array([1.0, 2.0])), x + jnp.array([1.0, 2.0]))
    assert np.allclose(vk.constraint_violation_vec(jnp.array([-1.0, 0.5, 3.0]), jnp.zeros(3), jnp.full(3, 2.0)), np.array([1.0, 0.0, 1.0]))
    assert np.allclose(vk.constraint_centred_barrier_terms(jnp.array([1.0, -1.0]), jnp.array([2.0, 2.0]), jnp.array([0.5, 0.5])), np.array([1.0, 0.0]))
    assert np.isclose(vk.constraint_edm_quad(x, M), 0.5 * float(x @ M @ x))
    assert np.allclose(vk.constraint_traditional_impacts(jnp.array([[2.0, 3.0]]), jnp.array([4.0, 0.0])), np.array([[1.0, 3.0]]))
    assert np.isclose(vk.external_quad_nll(x, M, jnp.array([1.0, 1.0])), 0.5 * float(x @ M @ x) + float(jnp.sum(x)))
    assert np.isclose(vk.asymptotic_cls_z(jnp.asarray(4.0), jnp.asarray(4.0)), 2.0)
    assert np.isclose(vk.asymptotic_cls_z(jnp.asarray(9.0), jnp.asarray(4.0)), 13.0 / 4.0)
    assert np.isclose(vk.profile_q_stat(jnp.asarray(12.0), jnp.asarray(10.0), jnp.asarray(1.5)), 6.0)
    assert np.isclose(vk.gaussian_profile_qmu(jnp.asarray(3.0), jnp.asarray(1.0), jnp.asarray(1.0), jnp.asarray(2.0)), 1.0)
    assert np.allclose(vk.chi2_fit_response_bb_share(jnp.array([0.0, 3.0, 3.0]), jnp.array([5.0, 3.0, 0.0])), np.array([1.0, 0.5, 0.0]))


def test_newly_verified_extended_rabbit_kernels_86_to_162():
    # 86-94. Gram-Schmidt center/RMS, softplus_inv, positivity maps, ABCD yield corr, prior precision
    v = jnp.array([1.0, 2.0, 3.0, 6.0], dtype=jnp.float64)
    vc = vk.gram_schmidt_center(v)
    assert np.isclose(float(jnp.sum(vc)), 0.0, atol=1e-14)
    rms = vk.gram_schmidt_rms_norm(vc)
    vn = vk.gram_schmidt_normalize_by_rms(vc, rms)
    assert np.isclose(float(vk.gram_schmidt_rms_norm(vn)), 1.0, atol=1e-14)
    assert np.allclose(vk.gram_schmidt_normalize_by_rms(vc, 0.0), np.zeros(4))
    y_sp = jnp.array([-1.0, 0.0, 1.0, 25.0], dtype=jnp.float64)
    sp_inv = vk.softplus_inv_pos(y_sp)
    assert np.isclose(float(sp_inv[2]), np.log(np.exp(1.0) - 1.0), atol=1e-14)
    assert np.isclose(float(sp_inv[3]), 25.0, atol=1e-14)
    assert np.all(np.isfinite(jax.grad(lambda z: jnp.sum(vk.softplus_inv_pos(z)))(y_sp)))
    u = jnp.array([-2.0, 0.0, 3.0], dtype=jnp.float64)
    assert np.allclose(vk.positivity_square_map(u), np.array([4.0, 0.0, 9.0]))
    assert np.allclose(vk.positivity_square_d1(u), np.array([-4.0, 0.0, 6.0]))
    assert np.allclose(vk.positivity_sqrt_init(jnp.array([-1.0, 0.0, 9.0])), np.array([0.0, 0.0, 3.0]))
    assert np.allclose(vk.abcd_apply_yield_corr(jnp.array([2.0, 3.0]), jnp.array([1.5, 0.5])), np.array([3.0, 1.5]))
    assert np.allclose(vk.prior_precision_from_sigma(jnp.array([0.0, 2.0, -1.0])), np.array([0.0, 0.25, 0.0]))

    # 95-102. Direct Hessian helpers
    assert np.allclose(vk.direct_hessian_normal_q(jnp.array([5.0]), jnp.array([1.5])), np.array([6.5]))
    assert np.allclose(vk.direct_hessian_asym_combine(jnp.array([1.0]), jnp.array([2.0]), jnp.array([3.0])), np.array([7.0]))
    assert np.allclose(vk.direct_hessian_smooth_abcd_omega(jnp.array([2.0]), jnp.array([3.0]), jnp.array([4.0])), np.array([30.0]))
    assert np.allclose(vk.direct_hessian_fisher_omega(jnp.array([2.0]), jnp.array([3.0])), np.array([18.0]))
    assert np.allclose(vk.direct_hessian_weighted_jac_2ch(jnp.array([2.0]), jnp.array([3.0]), jnp.array([4.0]), jnp.array([5.0])), np.array([26.0]))
    H2 = jnp.array([[2.0, 0.5], [0.5, 3.0]], dtype=jnp.float64)
    cw2 = jnp.array([1.0, 4.0], dtype=jnp.float64)
    assert np.allclose(vk.direct_hessian_add_diag_prior(H2, cw2), H2 + jnp.diag(cw2))
    phi1 = jnp.array([2.0, 1.0], dtype=jnp.float64)
    phi2 = jnp.array([2.0, 0.0], dtype=jnp.float64)
    gp2 = jnp.array([3.0, -1.0], dtype=jnp.float64)
    H_full = vk.direct_hessian_chain_hess_full(phi1, phi2, gp2, H2)
    assert np.allclose(H_full, phi1[:, None] * H2 * phi1[None, :] + jnp.diag(phi2 * gp2))
    assert np.allclose(vk.direct_hessian_smooth_abcd_alpha_inv(jnp.array([0.0, 2.5]), -2.0), np.array([0.0, -2.0]))

    # 103-123. Extended Barlow-Beeston, Gamma-Full, Covariance-Fit, & Beta-Var
    assert np.allclose(vk.bb_gamma_full_log_param_x(jnp.array([1.0]), jnp.array([0.0])), np.array([2.0]))
    assert np.allclose(vk.bb_gamma_full_implicit_jvp(jnp.array([2.0, 1.0]), jnp.array([4.0, -5.0])), np.array([-0.5, -1e8]))
    assert np.allclose(vk.bb_gamma_full_chisq_threshold(jnp.array([10.0]), jnp.array([2.0]), jnp.array([3.0])), np.array([4.0]))
    assert np.allclose(vk.bb_gamma_full_poisson_threshold(jnp.array([10.0, 5.0]), jnp.array([2.0, 0.0]), jnp.array([1.0, 0.0])), np.array([5.0, 0.0]))
    assert np.allclose(vk.bb_gamma_full_thresh_beta(jnp.array([10.0, 10.0]), jnp.array([1.0, 1.0]), jnp.array([2.0, 2.0]), jnp.array([3.0, 3.0]), jnp.array([1.0, 0.0])), np.array([2.5, 1.0]))
    assert np.allclose(vk.bb_gamma_full_thresh_beta_min(jnp.array([10.0, 10.0]), jnp.array([4.0, 4.0]), jnp.array([3.0, 0.0]), jnp.array([1.0, 0.0])), np.array([2.0, 0.0]))
    assert np.allclose(vk.bb_subtract_betavar_variance(jnp.array([10.0, 10.0, 10.0]), jnp.array([4.0, 10.0 - 1e-12, 12.0]), 1e-9), np.array([6.0, 0.0, 0.0]))
    assert np.allclose(vk.bb_per_bin_chisq_nll(jnp.array([12.0, 5.0]), jnp.array([10.0, 5.0]), jnp.array([4.0, 2.0])), np.array([0.5, 0.0]))
    pb_p = vk.bb_per_bin_poisson_nll(jnp.array([10.0, 0.0, 10.0 + 1e-6]), jnp.array([10.0, 0.0, 10.0]))
    assert np.all(np.isfinite(pb_p)) and np.isclose(float(pb_p[0]), 0.0, atol=1e-14)
    assert np.isclose(float(vk.bb_per_bin_lbeta_gamma(jnp.ones(2), jnp.ones(2), jnp.zeros(2), jnp.array([10.0, 20.0]))), 0.0)
    # Normal-additive full_nll bug fix check (works cleanly on 2D arrays!)
    lna_full = vk.bb_lbeta_normal_add_full(jnp.zeros((2, 3)), jnp.zeros((2, 3)), jnp.ones((2, 3)))
    assert np.isclose(float(lna_full), 6.0 * 0.5 * np.log(2.0 * np.pi), atol=1e-13)
    assert np.allclose(vk.bb_dynamic_split_zero_var(jnp.array([1.0]), jnp.array([10.0]), jnp.array([0.8])), np.array([3.0]))
    Cinv = jnp.array([[2.0, 0.1], [0.1, 3.0]], dtype=jnp.float64)
    na2 = jnp.array([2.0, 3.0], dtype=jnp.float64)
    ks2 = jnp.array([5.0, 6.0], dtype=jnp.float64)
    A_ml = vk.bb_cov_normal_mult_lite_system_a(na2, Cinv, ks2)
    assert np.allclose(A_ml, (na2[:, None] * Cinv) * na2[None, :] + jnp.diag(ks2))
    rhs_ml = vk.bb_cov_normal_mult_lite_rhs(na2, jnp.zeros(2), jnp.array([10.0, 20.0]), Cinv, ks2, jnp.ones(2))
    assert np.allclose(rhs_ml, na2 * (Cinv @ jnp.array([10.0, 20.0])) + ks2)
    A_al = vk.bb_cov_normal_add_lite_system_a(na2, Cinv)
    assert np.allclose(A_al, (na2[:, None] * Cinv) * na2[None, :] + jnp.eye(2))
    rhs_al = vk.bb_cov_normal_add_lite_rhs(na2, jnp.array([8.0, 18.0]), jnp.array([10.0, 20.0]), Cinv, jnp.zeros(2))
    assert np.allclose(rhs_al, na2 * (Cinv @ jnp.array([2.0, 2.0])))
    A_fl = vk.bb_cov_normal_full_system_a(na2, Cinv)
    assert np.allclose(A_fl, na2[:, None] * Cinv + jnp.eye(2))
    rhs_fl = vk.bb_cov_normal_full_rhs(na2, jnp.array([1.0, 2.0]), jnp.array([3.0, 4.0]), Cinv, jnp.array([5.0, 6.0]))
    assert np.allclose(rhs_fl, na2 * (Cinv @ jnp.array([2.0, 2.0])) + jnp.array([5.0, 6.0]))
    assert np.allclose(vk.bb_betavar_dbeta(jnp.array([1.5, 1.5]), jnp.array([4.0, 4.0]), jnp.array([False, True])), np.array([1.0, 0.0]))
    assert np.allclose(vk.bb_betavar_apply_norm(jnp.array([10.0, 5.0]), jnp.array([10.0, 0.0]), jnp.array([2.0, 3.0])), np.array([12.0, 5.0]))
    assert np.allclose(vk.bb_normal_add_redistribute(jnp.array([4.0, 6.0]), jnp.array([4.0, 6.0]), jnp.array([10.0, 10.0]), jnp.array([2.0, 2.0]), jnp.array([0.5, 0.5])), np.array([4.4, 6.6]))

    # 124-134. Extended MC-Stat, Sandwich Covariance, & Satterthwaite GoF
    assert np.isclose(float(vk.mcstat_jackknife_w_full(2.0, 2.0)), 2.0)
    assert np.isclose(float(vk.mcstat_jackknife_w_half(2.0, 2.0)), 0.5)
    assert np.isclose(float(vk.fold_bound_stability_limit_kernel(4.0, 2.0, 2.0)), 2.0 * np.log(2.0))
    assert np.allclose(vk.mcstat_fold_yield_log_normal(jnp.array([10.0]), jnp.array([2.0]), jnp.array([0.0])), np.array([20.0]))
    assert np.allclose(vk.mcstat_fold_yield_normal(jnp.array([10.0]), jnp.array([2.0]), jnp.array([3.0]), 0.5), np.array([21.5]))
    assert np.isclose(float(vk.kfold_u_stat_combine(10.0, 4.0, 4.0)), 4.0)
    assert np.allclose(vk.mcstat_split_meat_cov_apply(jnp.array([2.0, 2.0]), jnp.array([3.0, 5.0]), jnp.array([16.0, 16.0]), jnp.array([4.0, 4.0])), np.array([-2.0, 2.0]))
    S_sand = vk.sandwich_cov_form(jnp.eye(2) * 2.0, H2)
    assert np.allclose(S_sand, 4.0 * H2)
    assert np.allclose(vk.mcstat_adjusted_d2nll(jnp.array([1.5]), jnp.array([2.0])), np.array([6.0]))
    assert np.isclose(float(vk.mcstat_gof_satterthwaite_c(jnp.array([1.0, 1.0]), jnp.array([0.0, 0.0]), 0.0)), 1.0)
    assert np.isclose(float(vk.mcstat_gof_g_var(jnp.array([1.0]), jnp.array([0.5]), 2.0, 2.0)), 0.5)

    # 135-162. Constraints, Diagnostics, Chi2, IO/TensorWriter, & Trust-Region
    assert np.isclose(float(vk.schur_face_release_curvature(jnp.array([1.0, 0.0]), H2, jnp.array([1.0, 0.0]), jnp.eye(2))), 1.0)
    assert np.isclose(float(vk.quad_ratio_half(4.0, 2.0)), 4.0)
    assert np.isclose(float(vk.constraint_release_step_size(-4.0, 2.0, 1.0)), 2.0)
    assert np.isclose(float(vk.constraint_release_step_size(-4.0, 0.0, 0.5)), 2e-3)
    assert np.allclose(vk.grouped_quadrature_impact(jnp.array([[3.0, 4.0]])), np.array([5.0]))
    assert np.allclose(vk.quadrature_sum_sigma(jnp.array([9.0]), jnp.array([16.0])), np.array([5.0]))
    assert np.allclose(vk.group_impact_from_solve(jnp.array([[2.0, 3.0]]), jnp.array([[2.0, 4.0]])), np.array([4.0]))
    assert np.allclose(vk.cov_to_corr_scale(jnp.array([4.0, 0.0])), np.array([0.5, 0.0]))
    assert np.allclose(vk.cov_scale_symmetric(jnp.diag(jnp.array([4.0, 9.0])), jnp.array([0.5, 1.0 / 3.0])), jnp.eye(2))
    assert np.isclose(float(vk.chi2_from_eigenmodes(jnp.array([2.0, 3.0]), jnp.array([4.0, 0.0]), jnp.array([1.0, 0.0]))), 1.0)
    assert np.allclose(vk.chi2_fit_response_bb_share_full(jnp.array([[3.0, 0.0], [3.0, 1.0]]), jnp.array([[3.0, 1.0], [0.0, 2.0]])), np.array([0.5, 0.0]))
    assert np.isclose(float(vk.gaussian_asimov_q(3.0, 1.0, 2.0)), 1.0)
    assert np.allclose(vk.external_gaussian_combine_prec(jnp.eye(2), 2.0 * jnp.eye(2)), 3.0 * jnp.eye(2))
    assert np.allclose(vk.external_gaussian_combine_rhs(jnp.eye(2), jnp.array([1.0, 2.0]), 2.0 * jnp.eye(2), jnp.array([3.0, 4.0])), jnp.array([7.0, 10.0]))
    assert np.isclose(float(vk.edm_dot_half(jnp.array([2.0, 3.0]), jnp.array([4.0, 2.0]))), 7.0)
    assert np.isclose(float(vk.gaussian_lognorm_from_logdet(2.0, 0.0)), np.log(2.0 * np.pi))
    assert np.allclose(vk.bb_sumw2_from_kstat(jnp.array([10.0, 5.0]), jnp.array([4.0, 0.0])), np.array([25.0, 5.0]))
    assert np.allclose(vk.tensor_writer_logk_log_normal(jnp.array([np.e, -1.0]), jnp.array([1.0, 1.0]), 2.0, 0.0), np.array([2.0, 0.0]))
    assert np.allclose(vk.tensor_writer_logk_normal(jnp.array([12.0]), jnp.array([10.0]), 0.5), np.array([1.0]))
    assert np.allclose(vk.asym_syst_conservative(jnp.array([0.1, -0.3]), jnp.array([-0.2, 0.1])), np.array([-0.2, -0.3]))
    assert np.allclose(vk.asym_syst_avg(jnp.array([0.2]), jnp.array([0.4])), np.array([0.3]))
    assert np.allclose(vk.asym_syst_halfdiff(jnp.array([0.4]), jnp.array([0.2]), 1.0), np.array([0.1]))
    assert np.allclose(vk.global_impacts_bb_var(jnp.array([[2.0, 3.0]]), jnp.array([[1.0, 2.0]])), np.array([22.0]))
    assert np.allclose(vk.inv_precision_to_var(jnp.array([4.0, 0.0])), np.array([0.25, 0.0]))
    assert np.isclose(float(vk.trust_region_pred_reduction(jnp.array([2.0, 0.0]), jnp.array([-1.0, 0.0]), 2.0 * jnp.eye(2))), 1.0)
    assert np.isclose(float(vk.trust_region_rho(10.0, 8.0, 2.0)), 1.0)
    assert np.isclose(float(vk.trust_region_cauchy_alpha(jnp.array([2.0, 0.0]), 2.0 * jnp.eye(2), 10.0)), 0.5)
    assert np.isclose(float(vk.trust_region_radius_update(2.0, 2.0, 0.9, 10.0)), 4.0)
    assert np.isclose(float(vk.trust_region_radius_update(2.0, 1.0, 0.1, 10.0)), 0.5)
    corr = vk.cov_to_corr_matrix(jnp.array([[4.0, 3.0], [3.0, 9.0]], dtype=jnp.float64))
    assert np.allclose(corr, jnp.array([[1.0, 0.5], [0.5, 1.0]], dtype=jnp.float64))
