"""AUTO-GENERATED FROM VERUS-VERIFIED IR — DO NOT EDIT BY HAND.

Generated deterministically by `verus_jax` (`emit_rabbit_jax`).
All 163 core Rabbit statistical, parametric-model, direct-Hessian, MC-stat,
morphing, Barlow-Beeston, constraint, diagnostic, and impact kernels below
are verified in Verus (well-scoped SSA, static rank soundness, AD/NaN-safety
guards, C^2 hinge, Baker-Cousins Taylor non-negativity, Barlow-Beeston
KKT/Asimov, ABCD/Bernstein/Chebyshev/Gram-Schmidt, taper/jackknife, and
CLs/KKT theorems) and pretty-printed 1-to-1 to FP64 JAX primitives.
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

def rabbit_half_mthetaalpha(theta):
    _v1 = 2.0
    _v2 = 3.0
    _v3 = 10.0
    _v4 = 15.0
    _v5 = (1.0 / 8.0)
    _v6 = -1.0
    _v7 = 1.0
    _v8 = (_v1 * theta)
    _v9 = (_v8 * _v8)
    _v10 = (_v2 * _v9)
    _v11 = (_v10 - _v3)
    _v12 = (_v9 * _v11)
    _v13 = (_v12 + _v4)
    _v14 = (_v5 * _v8)
    _v15 = (_v14 * _v13)
    _v16 = jnp.clip(_v15, _v6, _v7)
    _v17 = (theta * _v16)
    _v18 = jnp.concatenate([theta, _v17], axis=0)
    return _v18


def expected_norm_dense_log_normal(norm_dense, logk_2d, mta, rnorm, nb, nproc):
    _v6 = jnp.matmul(logk_2d, mta)
    _v7 = _v6.reshape((int(nb), int(nproc)))
    _v8 = jnp.exp(jnp.clip(_v7, -500.0, 500.0))
    _v9 = norm_dense[:int(nb)]
    _v10 = (_v9 * _v8)
    _v11 = (_v10 * rnorm)
    return _v11


def expected_norm_dense_normal(norm_dense, logk_2d, mta, rnorm, nb, nproc):
    _v6 = jnp.matmul(logk_2d, mta)
    _v7 = _v6.reshape((int(nb), int(nproc)))
    _v8 = norm_dense[:int(nb)]
    _v9 = (_v8 + _v7)
    _v10 = (_v9 * rnorm)
    return _v10


def expected_norm_sparse_log_normal(norm_vals, norm_rows, norm_cols, lk_vals, lk_rows, lk_cols, mta, rnorm, nnz_norm, nbinsfull, nproc, nb):
    _v12 = mta[lk_cols]
    _v13 = (lk_vals * _v12)
    _v14 = jnp.zeros((int(nnz_norm),), dtype=jnp.float64).at[lk_rows].add(_v13)
    _v15 = jnp.exp(jnp.clip(_v14, -500.0, 500.0))
    _v16 = (norm_vals * _v15)
    _v17 = jnp.zeros((int(nbinsfull), int(nproc)), dtype=jnp.float64).at[norm_rows, norm_cols].add(_v16)
    _v18 = _v17[:int(nb)]
    _v19 = (_v18 * rnorm)
    return _v19


def expected_norm_sparse_normal(norm_vals, norm_rows, norm_cols, lk_vals, lk_rows, lk_cols, mta, rnorm, nnz_norm, nbinsfull, nproc, nb):
    _v12 = mta[lk_cols]
    _v13 = (lk_vals * _v12)
    _v14 = jnp.zeros((int(nnz_norm),), dtype=jnp.float64).at[lk_rows].add(_v13)
    _v15 = (norm_vals + _v14)
    _v16 = jnp.zeros((int(nbinsfull), int(nproc)), dtype=jnp.float64).at[norm_rows, norm_cols].add(_v15)
    _v17 = _v16[:int(nb)]
    _v18 = (_v17 * rnorm)
    return _v18


def poisson_saturated_nll(nexp, nobs):
    _v2 = 0.0
    _v3 = 1.0
    _v4 = 1e-300
    _v5 = 1e-4
    _v6 = jnp.maximum(nexp, _v4)
    _v7 = (nobs > _v2)
    _v8 = jnp.where(_v7, nobs, _v3)
    _v9 = jnp.where(_v7, _v6, _v3)
    _v10 = (_v9 - _v8)
    _v11 = (_v10 / _v8)
    _v12 = (1.0 / 2.0)
    _v13 = (1.0 / 3.0)
    _v14 = (1.0 / 4.0)
    _v15 = (1.0 / 5.0)
    _v16 = (1.0 / 6.0)
    _v17 = (_v11 * _v11)
    _v18 = (_v11 * _v16)
    _v19 = (_v15 - _v18)
    _v20 = (_v11 * _v19)
    _v21 = (_v14 - _v20)
    _v22 = (_v11 * _v21)
    _v23 = (_v13 - _v22)
    _v24 = (_v11 * _v23)
    _v25 = (_v12 - _v24)
    _v26 = (_v17 * _v25)
    _v27 = jnp.abs(_v11)
    _v28 = (_v27 < _v5)
    _v29 = (~_v28)
    _v30 = jnp.log(jnp.where(_v29, _v9, 1.0))
    _v31 = jnp.log(jnp.where(_v29, _v8, 1.0))
    _v32 = (_v30 - _v31)
    _v33 = (_v8 * _v32)
    _v34 = (_v10 - _v33)
    _v35 = (_v8 * _v26)
    _v36 = jnp.where(_v28, _v35, _v34)
    _v37 = jnp.where(_v7, _v36, nexp)
    _v38 = jnp.sum(_v37)
    return _v38


def chisq_nll(nexp, nobs, varnobs):
    _v3 = (1.0 / 2.0)
    _v4 = (nexp - nobs)
    _v5 = jnp.square(_v4)
    _v6 = (_v5 / varnobs)
    _v7 = jnp.sum(_v6)
    _v8 = (_v3 * _v7)
    return _v8


def covariance_nll(nexp, nobs, data_cov_inv):
    _v3 = (1.0 / 2.0)
    _v4 = (nexp - nobs)
    _v5 = jnp.einsum("i,ij,j->", _v4, data_cov_inv, _v4)
    _v6 = (_v3 * _v5)
    return _v6


def gaussian_constraint_nll(x_phys, x0, cw):
    _v3 = (1.0 / 2.0)
    _v4 = (x_phys - x0)
    _v5 = jnp.square(_v4)
    _v6 = (cw * _v5)
    _v7 = jnp.sum(_v6)
    _v8 = (_v3 * _v7)
    return _v8


def gaussian_constraint_full_offset(cw):
    _v1 = 0.0
    _v2 = (1.0 / 2.0)
    _v3 = 1.8378770664093453
    _v4 = (cw > _v1)
    _v5 = jnp.log(jnp.where(_v4, cw, 1.0))
    _v6 = (_v3 - _v5)
    _v7 = (_v2 * _v6)
    _v8 = jnp.where(_v4, _v7, _v1)
    _v9 = jnp.sum(_v8)
    return _v9


def solve_quad_eq(a, b, c):
    _v3 = 0.0
    _v4 = 4.0
    _v5 = (1.0 / 2.0)
    _v6 = jnp.square(b)
    _v7 = (_v4 * a)
    _v8 = (_v7 * c)
    _v9 = (_v6 - _v8)
    _v10 = jnp.maximum(_v9, _v3)
    _v11 = jnp.where(_v10 > 0.0, jnp.sqrt(jnp.where(_v10 > 0.0, _v10, 1.0)), 0.0)
    _v12 = (-b)
    _v13 = (_v12 + _v11)
    _v14 = (_v5 * _v13)
    _v15 = (_v14 / a)
    return _v15


def gamma_full_beta(kstat, beta0, den):
    _v3 = 0.0
    _v4 = (beta0 != _v3)
    _v5 = (kstat * beta0)
    _v6 = (_v5 / jnp.where(_v4, den, 1.0))
    return _v6


def bb_profile_poisson_gamma_lite(n_active_safe, n_zero_var, nobs, kstat, b0, betamask):
    _v6 = (n_active_safe + kstat)
    _v7 = (n_active_safe * _v6)
    _v8 = (b0 * kstat)
    _v9 = (n_zero_var - nobs)
    _v10 = (_v9 - _v8)
    _v11 = (n_active_safe * _v10)
    _v12 = (kstat * n_zero_var)
    _v13 = (_v11 + _v12)
    _v14 = (_v8 * n_zero_var)
    _v15 = (-_v14)
    _v16 = 0.0
    _v17 = 4.0
    _v18 = (1.0 / 2.0)
    _v19 = jnp.square(_v13)
    _v20 = (_v17 * _v7)
    _v21 = (_v20 * _v15)
    _v22 = (_v19 - _v21)
    _v23 = jnp.maximum(_v22, _v16)
    _v24 = jnp.where(_v23 > 0.0, jnp.sqrt(jnp.where(_v23 > 0.0, _v23, 1.0)), 0.0)
    _v25 = (-_v13)
    _v26 = (_v25 + _v24)
    _v27 = (_v18 * _v26)
    _v28 = (_v27 / _v7)
    _v29 = jnp.where(betamask, b0, _v28)
    return _v29


def bb_profile_poisson_normal_mult_lite(n_active_safe, n_zero_var, nobs, kstat, b0, betamask):
    _v6 = (kstat * n_active_safe)
    _v7 = jnp.square(n_active_safe)
    _v8 = (kstat * b0)
    _v9 = (_v8 * n_active_safe)
    _v10 = (kstat * n_zero_var)
    _v11 = (_v7 - _v9)
    _v12 = (_v11 + _v10)
    _v13 = (n_zero_var - nobs)
    _v14 = (n_active_safe * _v13)
    _v15 = (_v8 * n_zero_var)
    _v16 = (_v14 - _v15)
    _v17 = 0.0
    _v18 = 4.0
    _v19 = (1.0 / 2.0)
    _v20 = jnp.square(_v12)
    _v21 = (_v18 * _v6)
    _v22 = (_v21 * _v16)
    _v23 = (_v20 - _v22)
    _v24 = jnp.maximum(_v23, _v17)
    _v25 = jnp.where(_v24 > 0.0, jnp.sqrt(jnp.where(_v24 > 0.0, _v24, 1.0)), 0.0)
    _v26 = (-_v12)
    _v27 = (_v26 + _v25)
    _v28 = (_v19 * _v27)
    _v29 = (_v28 / _v6)
    _v30 = jnp.where(betamask, b0, _v29)
    return _v30


def bb_profile_poisson_normal_mult_full(norm_profile, nobs, kstat, b0, betamask):
    _v5 = 1.0
    _v6 = jnp.zeros_like(norm_profile)
    _v7 = jnp.square(norm_profile)
    _v8 = (_v7 / kstat)
    _v9 = jnp.where(betamask, _v6, _v8)
    _v10 = (b0 * norm_profile)
    _v11 = (_v9 - _v10)
    _v12 = jnp.sum(_v11, axis=-1)
    _v13 = jnp.sum(_v9, axis=-1)
    _v14 = (-nobs)
    _v15 = (_v14 * _v13)
    _v16 = 0.0
    _v17 = 4.0
    _v18 = (1.0 / 2.0)
    _v19 = jnp.square(_v12)
    _v20 = (_v17 * _v5)
    _v21 = (_v20 * _v15)
    _v22 = (_v19 - _v21)
    _v23 = jnp.maximum(_v22, _v16)
    _v24 = jnp.where(_v23 > 0.0, jnp.sqrt(jnp.where(_v23 > 0.0, _v23, 1.0)), 0.0)
    _v25 = (-_v12)
    _v26 = (_v25 + _v24)
    _v27 = (_v18 * _v26)
    _v28 = (_v27 / _v5)
    _v29 = 0.0
    _v30 = (_v28 > _v29)
    _v31 = (nobs > _v29)
    _v32 = (nobs / jnp.where(_v30, _v28, 1.0))
    _v33 = jnp.where(_v30, _v32, _v29)
    _v34 = jnp.where(_v31, _v33, _v29)
    _v35 = (_v34 - _v5)
    _v36 = _v35[..., None]
    _v37 = (_v36 * norm_profile)
    _v38 = (_v37 / kstat)
    _v39 = (b0 + _v38)
    _v40 = jnp.where(betamask, b0, _v39)
    return _v40


def bb_profile_poisson_normal_add_lite(nexp_profile, nobs, sbeta, varbeta, b0):
    _v5 = 0.0
    _v6 = jnp.ones_like(sbeta)
    _v7 = (varbeta == _v5)
    _v8 = jnp.where(_v7, _v6, sbeta)
    _v9 = (sbeta * b0)
    _v10 = (varbeta + nexp_profile)
    _v11 = (_v10 - _v9)
    _v12 = (nexp_profile - nobs)
    _v13 = (sbeta * _v12)
    _v14 = (nexp_profile * b0)
    _v15 = (_v13 - _v14)
    _v16 = 0.0
    _v17 = 4.0
    _v18 = (1.0 / 2.0)
    _v19 = jnp.square(_v11)
    _v20 = (_v17 * _v8)
    _v21 = (_v20 * _v15)
    _v22 = (_v19 - _v21)
    _v23 = jnp.maximum(_v22, _v16)
    _v24 = jnp.where(_v23 > 0.0, jnp.sqrt(jnp.where(_v23 > 0.0, _v23, 1.0)), 0.0)
    _v25 = (-_v11)
    _v26 = (_v25 + _v24)
    _v27 = (_v18 * _v26)
    _v28 = (_v27 / _v8)
    _v29 = jnp.where(_v7, b0, _v28)
    return _v29


def bb_profile_poisson_normal_add_full(norm_profile, nobs, sbeta, varbeta, b0):
    _v5 = 1.0
    _v6 = jnp.sum(varbeta, axis=-1)
    _v7 = (-nobs)
    _v8 = (_v7 * _v6)
    _v9 = (sbeta * b0)
    _v10 = (varbeta - _v9)
    _v11 = (_v10 - norm_profile)
    _v12 = jnp.sum(_v11, axis=-1)
    _v13 = 0.0
    _v14 = 4.0
    _v15 = (1.0 / 2.0)
    _v16 = jnp.square(_v12)
    _v17 = (_v14 * _v5)
    _v18 = (_v17 * _v8)
    _v19 = (_v16 - _v18)
    _v20 = jnp.maximum(_v19, _v13)
    _v21 = jnp.where(_v20 > 0.0, jnp.sqrt(jnp.where(_v20 > 0.0, _v20, 1.0)), 0.0)
    _v22 = (-_v12)
    _v23 = (_v22 + _v21)
    _v24 = (_v15 * _v23)
    _v25 = (_v24 / _v5)
    _v26 = 0.0
    _v27 = (_v25 > _v26)
    _v28 = (nobs > _v26)
    _v29 = (nobs / jnp.where(_v27, _v25, 1.0))
    _v30 = jnp.where(_v27, _v29, _v26)
    _v31 = jnp.where(_v28, _v30, _v26)
    _v32 = (_v31 - _v5)
    _v33 = _v32[..., None]
    _v34 = (_v33 * sbeta)
    _v35 = (b0 + _v34)
    return _v35


def bb_profile_chisq_gamma_lite(n_active_safe, n_zero_var, nobs, varnobs, kstat, b0, betamask):
    _v7 = jnp.square(n_active_safe)
    _v8 = (kstat * varnobs)
    _v9 = (n_zero_var - nobs)
    _v10 = (_v9 * n_active_safe)
    _v11 = (_v8 + _v10)
    _v12 = (_v8 * b0)
    _v13 = (-_v12)
    _v14 = 0.0
    _v15 = 4.0
    _v16 = (1.0 / 2.0)
    _v17 = jnp.square(_v11)
    _v18 = (_v15 * _v7)
    _v19 = (_v18 * _v13)
    _v20 = (_v17 - _v19)
    _v21 = jnp.maximum(_v20, _v14)
    _v22 = jnp.where(_v21 > 0.0, jnp.sqrt(jnp.where(_v21 > 0.0, _v21, 1.0)), 0.0)
    _v23 = (-_v11)
    _v24 = (_v23 + _v22)
    _v25 = (_v16 * _v24)
    _v26 = (_v25 / _v7)
    _v27 = jnp.where(betamask, b0, _v26)
    return _v27


def bb_profile_chisq_normal_mult_lite(n_active_safe, n_zero_var, nobs, varnobs, kstat, b0, betamask):
    _v7 = (nobs - n_zero_var)
    _v8 = (_v7 * n_active_safe)
    _v9 = (_v8 / varnobs)
    _v10 = (kstat * b0)
    _v11 = (_v9 + _v10)
    _v12 = jnp.square(n_active_safe)
    _v13 = (_v12 / varnobs)
    _v14 = (kstat + _v13)
    _v15 = (_v11 / _v14)
    _v16 = jnp.where(betamask, b0, _v15)
    return _v16


def bb_profile_chisq_normal_mult_full(norm_profile, nobs, varnobs, kstat, b0, betamask):
    _v6 = 1.0
    _v7 = jnp.zeros_like(norm_profile)
    _v8 = jnp.square(norm_profile)
    _v9 = (_v8 / kstat)
    _v10 = jnp.where(betamask, _v7, _v9)
    _v11 = jnp.sum(_v10, axis=-1)
    _v12 = (nobs / varnobs)
    _v13 = (_v12 * _v11)
    _v14 = (norm_profile * b0)
    _v15 = jnp.sum(_v14, axis=-1)
    _v16 = (_v13 + _v15)
    _v17 = (_v11 / varnobs)
    _v18 = (_v6 + _v17)
    _v19 = (_v16 / _v18)
    _v20 = (nobs - _v19)
    _v21 = (_v20 / varnobs)
    _v22 = _v21[..., None]
    _v23 = (_v22 * norm_profile)
    _v24 = (_v23 / kstat)
    _v25 = (b0 + _v24)
    _v26 = jnp.where(betamask, b0, _v25)
    return _v26


def bb_profile_chisq_normal_add_lite(nexp_profile, nobs, varnobs, sbeta, varbeta, b0):
    _v6 = (nobs - nexp_profile)
    _v7 = (sbeta * _v6)
    _v8 = (varnobs * b0)
    _v9 = (_v7 + _v8)
    _v10 = (varnobs + varbeta)
    _v11 = (_v9 / _v10)
    return _v11


def bb_profile_chisq_normal_add_full(nexp_profile, nobs, varnobs, sbeta, varbeta, b0):
    _v6 = 1.0
    _v7 = jnp.sum(varbeta, axis=-1)
    _v8 = (sbeta * b0)
    _v9 = jnp.sum(_v8, axis=-1)
    _v10 = (_v7 / varnobs)
    _v11 = (nobs - nexp_profile)
    _v12 = (_v10 * _v11)
    _v13 = (_v9 + _v12)
    _v14 = (_v6 + _v10)
    _v15 = (_v13 / _v14)
    _v16 = (nexp_profile + _v15)
    _v17 = (_v16 - nobs)
    _v18 = (_v17 / varnobs)
    _v19 = _v18[..., None]
    _v20 = (sbeta * _v19)
    _v21 = (b0 - _v20)
    return _v21


def bb_lbeta_gamma_reduced(beta, b0, lb0, kstat):
    _v4 = 0.0
    _v5 = (b0 != _v4)
    _v6 = jnp.log(jnp.where(_v5, beta, 1.0))
    _v7 = (_v6 - lb0)
    _v8 = (kstat * b0)
    _v9 = (_v8 * _v7)
    _v10 = (beta - b0)
    _v11 = (kstat * _v10)
    _v12 = (_v11 - _v9)
    _v13 = jnp.sum(_v12)
    return _v13


def bb_lbeta_normal_mult(beta, b0, kstat, betamask):
    _v4 = (1.0 / 2.0)
    _v5 = jnp.zeros_like(beta)
    _v6 = (beta - b0)
    _v7 = jnp.square(_v6)
    _v8 = (_v4 * _v7)
    _v9 = (_v8 * kstat)
    _v10 = jnp.where(betamask, _v5, _v9)
    _v11 = jnp.sum(_v10)
    return _v11


def bb_lbeta_normal_add_reduced(beta, b0):
    _v2 = (1.0 / 2.0)
    _v3 = (beta - b0)
    _v4 = jnp.square(_v3)
    _v5 = (_v2 * _v4)
    _v6 = jnp.sum(_v5)
    return _v6


def global_impacts_x0(cov_t_systs, cw_s):
    _v2 = 0.0
    _v3 = jnp.maximum(cw_s, _v2)
    _v4 = jnp.where(_v3 > 0.0, jnp.sqrt(jnp.where(_v3 > 0.0, _v3, 1.0)), 0.0)
    _v5 = (cov_t_systs * _v4)
    return _v5


def global_impacts_data_stat_rem(var_tot, cov_t, cw, var_bb):
    _v4 = 0.0
    _v5 = jnp.square(cov_t)
    _v6 = (_v5 * cw)
    _v7 = jnp.sum(_v6, axis=-1)
    _v8 = (var_tot - _v7)
    _v9 = (_v8 - var_bb)
    _v10 = jnp.maximum(_v9, _v4)
    _v11 = jnp.where(_v10 > 0.0, jnp.sqrt(jnp.where(_v10 > 0.0, _v10, 1.0)), 0.0)
    return _v11


def shared_mu_scale(r, mask):
    _v2 = 1.0
    _v3 = (r - _v2)
    _v4 = (_v3 * mask)
    _v5 = (_v2 + _v4)
    return _v5


def mixture_weights(param):
    _v1 = 1.0
    _v2 = (_v1 - param)
    _v3 = jnp.concatenate([param, _v2], axis=0)
    return _v3


def axis_coord_unit(centers, x_lo, x_hi):
    _v3 = 1e-6
    _v4 = (x_hi - x_lo)
    _v5 = jnp.maximum(_v4, _v3)
    _v6 = (centers - x_lo)
    _v7 = (_v6 / _v5)
    return _v7


def axis_coord_sym(centers, x_lo, x_hi):
    _v3 = 0.0
    _v4 = 1.0
    _v5 = 2.0
    _v6 = (x_hi - x_lo)
    _v7 = (_v6 > _v3)
    _v8 = (centers - x_lo)
    _v9 = (_v5 * _v8)
    _v10 = (_v9 / jnp.where(_v7, _v6, 1.0))
    _v11 = (_v10 - _v4)
    _v12 = jnp.where(_v7, _v11, _v3)
    return _v12


def axis_exp_eval(ln_ampl, slope, x_m):
    _v3 = (slope * x_m)
    _v4 = (ln_ampl + _v3)
    _v5 = jnp.exp(jnp.clip(_v4, -500.0, 500.0))
    return _v5


def axis_exp_poly_accum(acc, coeff, basis):
    _v3 = (coeff * basis)
    _v4 = (acc + _v3)
    return _v4


def axis_exp_poly_rate(expo):
    _v1 = jnp.exp(jnp.clip(expo, -500.0, 500.0))
    return _v1


def axis_bernstein_eval(raw_c0, raw_c1, x_m):
    _v3 = 1.0
    _v4 = jax.nn.softplus(raw_c0)
    _v5 = jax.nn.softplus(raw_c1)
    _v6 = (_v3 - x_m)
    _v7 = (_v4 * _v6)
    _v8 = (_v5 * x_m)
    _v9 = (_v7 + _v8)
    return _v9


def chebyshev_recurrence_step(x_coord, t_prev1, t_prev2):
    _v3 = 2.0
    _v4 = (_v3 * x_coord)
    _v5 = (_v4 * t_prev1)
    _v6 = (_v5 - t_prev2)
    return _v6


def gram_schmidt_project_step(v_vec, u_vec):
    _v2 = 0.0
    _v3 = (v_vec * u_vec)
    _v4 = jnp.sum(_v3)
    _v5 = (u_vec * u_vec)
    _v6 = jnp.sum(_v5)
    _v7 = (_v6 > _v2)
    _v8 = (_v4 / jnp.where(_v7, _v6, 1.0))
    _v9 = (_v8 * u_vec)
    _v10 = (v_vec - _v9)
    return _v10


def abcd_predict_d(a, b, c):
    _v3 = 0.0
    _v4 = 1e-10
    _v5 = (b == _v3)
    _v6 = jnp.where(_v5, _v4, b)
    _v7 = (a * c)
    _v8 = (_v7 / _v6)
    return _v8


def abcd_mc_factor_d(mc_a, mc_b, mc_c, mc_d):
    _v4 = 0.0
    _v5 = 1.0
    _v6 = (mc_b == _v4)
    _v7 = (mc_d == _v4)
    _v8 = jnp.where(_v6, _v5, mc_b)
    _v9 = jnp.where(_v7, _v5, mc_d)
    _v10 = (mc_a * mc_c)
    _v11 = (_v8 * _v9)
    _v12 = (_v10 / _v11)
    return _v12


def extended_abcd_predict_d(a, b, c, ax, bx):
    _v5 = 0.0
    _v6 = 1e-10
    _v7 = (a == _v5)
    _v8 = (bx == _v5)
    _v9 = jnp.where(_v7, _v6, a)
    _v10 = jnp.where(_v8, _v6, bx)
    _v11 = jnp.square(b)
    _v12 = jnp.square(_v9)
    _v13 = (c * ax)
    _v14 = (_v13 * _v11)
    _v15 = (_v10 * _v12)
    _v16 = (_v14 / _v15)
    return _v16


def extended_abcd_mc_factor_d(mc_a, mc_b, mc_c, mc_d, mc_ax, mc_bx):
    _v6 = 0.0
    _v7 = 1.0
    _v8 = (mc_a == _v6)
    _v9 = (mc_bx == _v6)
    _v10 = (mc_d == _v6)
    _v11 = jnp.where(_v8, _v7, mc_a)
    _v12 = jnp.where(_v9, _v7, mc_bx)
    _v13 = jnp.where(_v10, _v7, mc_d)
    _v14 = jnp.square(mc_b)
    _v15 = jnp.square(_v11)
    _v16 = (mc_c * mc_ax)
    _v17 = (_v16 * _v14)
    _v18 = (_v12 * _v15)
    _v19 = (_v18 * _v13)
    _v20 = (_v17 / _v19)
    return _v20


def smooth_abcd_exp_eval(params_mat, basis_mat):
    _v2 = jnp.matmul(params_mat, basis_mat)
    _v3 = jnp.exp(jnp.clip(_v2, -500.0, 500.0))
    return _v3


def rabbit_half_hinge_d1(theta):
    _v1 = 0.0
    _v2 = 1.0
    _v3 = -1.0
    _v4 = (1.0 / 2.0)
    _v5 = (15.0 / 2.0)
    _v6 = -40.0
    _v7 = 72.0
    _v8 = jnp.abs(theta)
    _v9 = (_v8 < _v4)
    _v10 = (theta * theta)
    _v11 = (_v7 * _v10)
    _v12 = (_v6 + _v11)
    _v13 = (_v10 * _v12)
    _v14 = (_v5 + _v13)
    _v15 = (theta * _v14)
    _v16 = (theta >= _v1)
    _v17 = jnp.where(_v16, _v2, _v3)
    _v18 = jnp.where(_v9, _v15, _v17)
    return _v18


def rabbit_half_hinge_d2(theta):
    _v1 = 0.0
    _v2 = (1.0 / 2.0)
    _v3 = (15.0 / 2.0)
    _v4 = -120.0
    _v5 = 360.0
    _v6 = jnp.abs(theta)
    _v7 = (_v6 < _v2)
    _v8 = (theta * theta)
    _v9 = (_v5 * _v8)
    _v10 = (_v4 + _v9)
    _v11 = (_v8 * _v10)
    _v12 = (_v3 + _v11)
    _v13 = jnp.where(_v7, _v12, _v1)
    return _v13


def direct_hessian_log_normal_q(norm_obs, eta):
    _v2 = jnp.exp(jnp.clip(eta, -500.0, 500.0))
    _v3 = (norm_obs * _v2)
    return _v3


def direct_hessian_log_normal_dq(q, eta):
    _v2 = 0.0
    _v3 = -500.0
    _v4 = 500.0
    _v5 = (eta > _v3)
    _v6 = (eta < _v4)
    _v7 = (_v5 & _v6)
    _v8 = jnp.where(_v7, q, _v2)
    return _v8


def direct_hessian_prior_grad(grad_phys, x_phys, x0, cw):
    _v4 = (x_phys - x0)
    _v5 = (cw * _v4)
    _v6 = (grad_phys + _v5)
    return _v6


def direct_hessian_chain_grad(phi_d1, grad_phys):
    _v2 = (phi_d1 * grad_phys)
    return _v2


def direct_hessian_chain_hess(phi_d1, hess_phys):
    _v2 = phi_d1[..., None]
    _v3 = phi_d1[None, ...]
    _v4 = (_v2 * hess_phys)
    _v5 = (_v4 * _v3)
    return _v5


def direct_hessian_symmetrize(hess_mat):
    _v1 = (1.0 / 2.0)
    _v2 = hess_mat.T
    _v3 = (hess_mat + _v2)
    _v4 = (_v1 * _v3)
    return _v4


def poisson_nll_d1(nexp, nobs):
    _v2 = 0.0
    _v3 = 1.0
    _v4 = 1e-300
    _v5 = (nexp > _v4)
    _v6 = jnp.maximum(nexp, _v4)
    _v7 = (nobs > _v2)
    _v8 = (nobs / _v6)
    _v9 = jnp.where(_v7, _v8, _v2)
    _v10 = (_v3 - _v9)
    _v11 = jnp.where(_v5, _v10, _v2)
    return _v11


def poisson_nll_d2(nexp, nobs):
    _v2 = 0.0
    _v3 = 1e-300
    _v4 = (nexp > _v3)
    _v5 = (nobs > _v2)
    _v6 = (_v4 & _v5)
    _v7 = jnp.maximum(nexp, _v3)
    _v8 = jnp.square(_v7)
    _v9 = (nobs / _v8)
    _v10 = jnp.where(_v6, _v9, _v2)
    return _v10


def chisq_nll_d1(nexp, nobs, varnobs):
    _v3 = (nexp - nobs)
    _v4 = (_v3 / varnobs)
    return _v4


def chisq_nll_d2(varnobs):
    _v1 = 1.0
    _v2 = (_v1 / varnobs)
    return _v2


def continuous_m_penalty_kernel(x_vec, hess_m):
    _v2 = (-1.0 / 2.0)
    _v3 = jnp.einsum("i,ij,j->", x_vec, hess_m, x_vec)
    _v4 = (_v2 * _v3)
    return _v4


def mcstat_bb_noise_scale(norm_val, sumw, sumw2, betamask):
    _v4 = 0.0
    _v5 = (sumw != _v4)
    _v6 = (sumw2 > _v4)
    _v7 = (betamask == _v4)
    _v8 = (_v5 & _v6)
    _v9 = (_v8 & _v7)
    _v10 = jnp.where(_v9, sumw2, _v4)
    _v11 = jnp.where(_v10 > 0.0, jnp.sqrt(jnp.where(_v10 > 0.0, _v10, 1.0)), 0.0)
    _v12 = (_v11 / jnp.where(_v9, sumw, 1.0))
    _v13 = (_v12 * norm_val)
    _v14 = jnp.where(_v9, _v13, _v4)
    return _v14


def mcstat_bb_compensator_log(u_sq_sum, dref, vref):
    _v3 = 0.0
    _v4 = 1.0
    _v5 = (1.0 / 2.0)
    _v6 = (vref > _v3)
    _v7 = jnp.where(_v6, vref, _v4)
    _v8 = (dref + u_sq_sum)
    _v9 = jnp.where(_v6, _v8, _v7)
    _v10 = (_v9 / _v7)
    _v11 = (_v10 > _v3)
    _v12 = (_v6 & _v11)
    _v13 = jnp.log(jnp.where(_v12, _v10, 1.0))
    _v14 = jnp.where(_v12, _v13, _v3)
    _v15 = jnp.sum(_v14)
    _v16 = (_v5 * _v15)
    return _v16


def mcstat_bb_compensator_fold(u_sq_sum, dref, vref):
    _v3 = 0.0
    _v4 = 1.0
    _v5 = (1.0 / 2.0)
    _v6 = (vref > _v3)
    _v7 = jnp.where(_v6, vref, _v4)
    _v8 = (dref + u_sq_sum)
    _v9 = jnp.where(_v6, _v8, _v7)
    _v10 = (_v4 / _v7)
    _v11 = (_v4 / _v9)
    _v12 = (_v10 - _v11)
    _v13 = (dref * _v12)
    _v14 = jnp.where(_v6, _v13, _v3)
    _v15 = jnp.sum(_v14)
    _v16 = (_v5 * _v15)
    return _v16


def fold_bound_taper(x_dev, kappa):
    _v2 = 0.0
    _v3 = 1.0
    _v4 = (kappa > _v2)
    _v5 = (x_dev / jnp.where(_v4, kappa, 1.0))
    _v6 = jnp.square(_v5)
    _v7 = (_v3 + _v6)
    _v8 = (x_dev / _v7)
    _v9 = jnp.where(_v4, _v8, x_dev)
    return _v9


def fold_bound_tanh(x_dev, kappa):
    _v2 = 0.0
    _v3 = (kappa > _v2)
    _v4 = (x_dev / jnp.where(_v3, kappa, 1.0))
    _v5 = jnp.tanh(_v4)
    _v6 = (kappa * _v5)
    _v7 = jnp.where(_v3, _v6, x_dev)
    return _v7


def mcstat_jackknife_combine(l_full, l_a, l_b, w_full, w_a, w_b):
    _v6 = (w_full * l_full)
    _v7 = (w_a * l_a)
    _v8 = (w_b * l_b)
    _v9 = (_v6 - _v7)
    _v10 = (_v9 - _v8)
    return _v10


def kfold_u_stat_diag_weights(var_tot):
    _v1 = 0.0
    _v2 = 1.0
    _v3 = (var_tot > _v1)
    _v4 = (_v2 / jnp.where(_v3, var_tot, 1.0))
    _v5 = jnp.where(_v3, _v4, _v1)
    return _v5


def mcstat_scan_adj_ratio(num, den):
    _v2 = 0.0
    _v3 = 1.0
    _v4 = (den > _v2)
    _v5 = (num / jnp.where(_v4, den, 1.0))
    _v6 = jnp.where(_v4, _v5, _v3)
    return _v6


def mcstat_debias_sigma(var_reported, var_curv):
    _v2 = 0.0
    _v3 = (var_reported - var_curv)
    _v4 = jnp.maximum(_v3, _v2)
    _v5 = jnp.where(_v4 > 0.0, jnp.sqrt(jnp.where(_v4 > 0.0, _v4, 1.0)), 0.0)
    return _v5


def bb_kstat_from_moments(sumw, sumw2, betamask):
    _v3 = 0.0
    _v4 = 1.0
    _v5 = (betamask == _v3)
    _v6 = jnp.square(sumw)
    _v7 = (_v6 / jnp.where(_v5, sumw2, 1.0))
    _v8 = jnp.where(betamask, _v4, _v7)
    return _v8


def bb_dynamic_variance(norm_p, sumw, sumw2):
    _v3 = 0.0
    _v4 = 1.0
    _v5 = (sumw != _v3)
    _v6 = (norm_p / jnp.where(_v5, sumw, 1.0))
    _v7 = jnp.where(_v5, _v6, _v4)
    _v8 = jnp.square(_v7)
    _v9 = (sumw2 * _v8)
    _v10 = jnp.sum(_v9, axis=-1)
    return _v10


def bb_dynamic_scale_factor(kstat, var_dyn, n_active, betamask):
    _v4 = 0.0
    _v5 = 1.0
    _v6 = (var_dyn > _v4)
    _v7 = (n_active > _v4)
    _v8 = (betamask == _v4)
    _v9 = (_v6 & _v7)
    _v10 = (_v9 & _v8)
    _v11 = jnp.where(_v10, var_dyn, _v5)
    _v12 = (kstat * _v11)
    _v13 = jnp.where(_v12 > 0.0, jnp.sqrt(jnp.where(_v12 > 0.0, _v12, 1.0)), 0.0)
    _v14 = (_v13 / jnp.where(_v10, n_active, 1.0))
    _v15 = jnp.where(_v10, _v14, _v5)
    return _v15


def bb_dynamic_reparam_beta(beta, s_dyn):
    _v2 = 1.0
    _v3 = (beta - _v2)
    _v4 = (s_dyn * _v3)
    _v5 = (_v2 + _v4)
    return _v5


def bb_gamma_full_poisson_den(x_val, nobs, norm_profile, kstat):
    _v4 = 0.0
    _v5 = 1.0
    _v6 = (x_val > _v4)
    _v7 = (nobs / jnp.where(_v6, x_val, 1.0))
    _v8 = (_v5 - _v7)
    _v9 = _v8[..., None]
    _v10 = (_v9 * norm_profile)
    _v11 = (_v10 + kstat)
    return _v11


def bb_gamma_full_chisq_den(x_val, nobs, varnobs, norm_profile, kstat):
    _v5 = (x_val - nobs)
    _v6 = (_v5 / varnobs)
    _v7 = _v6[..., None]
    _v8 = (_v7 * norm_profile)
    _v9 = (kstat + _v8)
    return _v9


def bb_gamma_full_newton_step(g_val, h_val):
    _v2 = 1e-8
    _v3 = -1.0
    _v4 = 1.0
    _v5 = jnp.maximum(h_val, _v2)
    _v6 = (g_val / _v5)
    _v7 = jnp.clip(_v6, _v3, _v4)
    return _v7


def bb_gamma_full_newton_edm(g_val, h_val):
    _v2 = (1.0 / 2.0)
    _v3 = 1e-8
    _v4 = jnp.maximum(h_val, _v3)
    _v5 = jnp.square(g_val)
    _v6 = (_v2 * _v5)
    _v7 = (_v6 / _v4)
    return _v7


def bb_residuals_beta0_var_gamma(beta0, kstat, betamask):
    _v3 = 0.0
    _v4 = (betamask == _v3)
    _v5 = (beta0 / jnp.where(_v4, kstat, 1.0))
    _v6 = jnp.where(betamask, _v3, _v5)
    return _v6


def bb_residuals_beta0_var_normal_mult(kstat, betamask):
    _v2 = 0.0
    _v3 = 1.0
    _v4 = (betamask == _v2)
    _v5 = (_v3 / jnp.where(_v4, kstat, 1.0))
    _v6 = jnp.where(betamask, _v2, _v5)
    return _v6


def bb_constraint_width_gamma(beta0, kstat, betamask):
    _v3 = 0.0
    _v4 = (betamask == _v3)
    _v5 = jnp.maximum(beta0, _v3)
    _v6 = (_v5 / jnp.where(_v4, kstat, 1.0))
    _v7 = jnp.where(_v6 > 0.0, jnp.sqrt(jnp.where(_v6 > 0.0, _v6, 1.0)), 0.0)
    _v8 = jnp.where(betamask, _v3, _v7)
    return _v8


def bb_constraint_width_normal_mult(kstat, betamask):
    _v2 = 0.0
    _v3 = 1.0
    _v4 = (betamask == _v2)
    _v5 = (_v3 / jnp.where(_v4, kstat, 1.0))
    _v6 = jnp.where(_v5 > 0.0, jnp.sqrt(jnp.where(_v5 > 0.0, _v5, 1.0)), 0.0)
    _v7 = jnp.where(betamask, _v2, _v6)
    return _v7


def linear_constraint_eval(a_mat, x_vec, offset):
    _v3 = jnp.matmul(a_mat, x_vec)
    _v4 = (_v3 + offset)
    return _v4


def constraint_violation_vec(cval, lower, upper):
    _v3 = 0.0
    _v4 = (lower - cval)
    _v5 = (cval - upper)
    _v6 = jnp.maximum(_v4, _v5)
    _v7 = jnp.maximum(_v6, _v3)
    return _v7


def constraint_centred_barrier_terms(side, mu, dist):
    _v3 = 0.0
    _v4 = (side * mu)
    _v5 = jnp.maximum(_v4, _v3)
    _v6 = jnp.maximum(dist, _v3)
    _v7 = (_v5 * _v6)
    return _v7


def constraint_edm_quad(grad_vec, cov_mat):
    _v2 = (1.0 / 2.0)
    _v3 = jnp.einsum("i,ij,j->", grad_vec, cov_mat, grad_vec)
    _v4 = (_v2 * _v3)
    return _v4


def constraint_traditional_impacts(cov_t, var_diag):
    _v2 = 0.0
    _v3 = jnp.maximum(var_diag, _v2)
    _v4 = jnp.where(_v3 > 0.0, jnp.sqrt(jnp.where(_v3 > 0.0, _v3, 1.0)), 0.0)
    _v5 = (_v4 > _v2)
    _v6 = _v4[None, ...]
    _v7 = _v5[None, ...]
    _v8 = (cov_t / jnp.where(_v7, _v6, 1.0))
    return _v8


def external_quad_nll(dx, hess_mat, grad_vec):
    _v3 = (1.0 / 2.0)
    _v4 = jnp.einsum("i,ij,j->", dx, hess_mat, dx)
    _v5 = (_v3 * _v4)
    _v6 = (grad_vec * dx)
    _v7 = jnp.sum(_v6)
    _v8 = (_v5 + _v7)
    return _v8


def asymptotic_cls_z(qmu, q_asimov):
    _v2 = 0.0
    _v3 = 2.0
    _v4 = jnp.maximum(q_asimov, _v2)
    _v5 = jnp.maximum(qmu, _v2)
    _v6 = jnp.where(_v4 > 0.0, jnp.sqrt(jnp.where(_v4 > 0.0, _v4, 1.0)), 0.0)
    _v7 = jnp.where(_v5 > 0.0, jnp.sqrt(jnp.where(_v5 > 0.0, _v5, 1.0)), 0.0)
    _v8 = (qmu > q_asimov)
    _v9 = (_v6 > _v2)
    _v10 = (_v8 & _v9)
    _v11 = (qmu + q_asimov)
    _v12 = (_v3 * _v6)
    _v13 = (_v11 / jnp.where(_v10, _v12, 1.0))
    _v14 = jnp.where(_v10, _v13, _v7)
    return _v14


def profile_q_stat(nll, nll_min, factor):
    _v3 = 0.0
    _v4 = 2.0
    _v5 = (nll - nll_min)
    _v6 = (_v4 * _v5)
    _v7 = jnp.maximum(_v6, _v3)
    _v8 = (factor * _v7)
    return _v8


def gaussian_profile_qmu(mu, mu0, xobs, xobs_err):
    _v4 = 0.0
    _v5 = 2.0
    _v6 = (xobs_err != _v4)
    _v7 = jnp.square(xobs_err)
    _v8 = (mu - mu0)
    _v9 = (mu0 - xobs)
    _v10 = (_v5 * _v9)
    _v11 = (_v8 + _v10)
    _v12 = (_v8 * _v11)
    _v13 = (_v12 / jnp.where(_v6, _v7, 1.0))
    _v14 = (mu - xobs)
    _v15 = jnp.maximum(_v14, _v4)
    _v16 = jnp.square(_v15)
    _v17 = (_v16 / jnp.where(_v6, _v7, 1.0))
    _v18 = (xobs < mu0)
    _v19 = jnp.where(_v18, _v13, _v17)
    return _v19


def chi2_fit_response_bb_share(kb2, curv):
    _v2 = 0.0
    _v3 = 1.0
    _v4 = (kb2 > _v2)
    _v5 = (curv > _v2)
    _v6 = (curv <= _v2)
    _v7 = (_v4 & _v5)
    _v8 = (_v4 & _v6)
    _v9 = (kb2 / jnp.where(_v5, curv, 1.0))
    _v10 = jnp.where(_v7, _v9, _v2)
    _v11 = (_v3 + _v10)
    _v12 = (_v3 / _v11)
    _v13 = jnp.where(_v8, _v2, _v12)
    return _v13


def gram_schmidt_center(v_vec):
    _v1 = 1.0
    _v2 = jnp.ones_like(v_vec)
    _v3 = jnp.sum(_v2)
    _v4 = jnp.maximum(_v3, _v1)
    _v5 = jnp.sum(v_vec)
    _v6 = (_v5 / _v4)
    _v7 = (v_vec - _v6)
    return _v7


def gram_schmidt_rms_norm(v_vec):
    _v1 = 1.0
    _v2 = jnp.ones_like(v_vec)
    _v3 = jnp.sum(_v2)
    _v4 = jnp.maximum(_v3, _v1)
    _v5 = jnp.square(v_vec)
    _v6 = jnp.sum(_v5)
    _v7 = (_v6 / _v4)
    _v8 = jnp.where(_v7 > 0.0, jnp.sqrt(jnp.where(_v7 > 0.0, _v7, 1.0)), 0.0)
    return _v8


def gram_schmidt_normalize_by_rms(v_vec, rms_val):
    _v2 = 0.0
    _v3 = (rms_val > _v2)
    _v4 = (v_vec / jnp.where(_v3, rms_val, 1.0))
    _v5 = jnp.where(_v3, _v4, _v2)
    return _v5


def softplus_inv_pos(y_val):
    _v1 = 0.0
    _v2 = 1.0
    _v3 = 20.0
    _v4 = (y_val > _v1)
    _v5 = (y_val > _v3)
    _v6 = (~_v5)
    _v7 = (_v4 & _v6)
    _v8 = jnp.where(_v7, y_val, _v2)
    _v9 = jnp.exp(jnp.clip(_v8, -500.0, 500.0))
    _v10 = (_v9 - _v2)
    _v11 = (_v10 > _v1)
    _v12 = (_v7 & _v11)
    _v13 = jnp.log(jnp.where(_v12, _v10, 1.0))
    _v14 = jnp.where(_v12, _v13, _v1)
    _v15 = jnp.where(_v5, y_val, _v14)
    return _v15


def positivity_square_map(u_vec):
    _v1 = jnp.square(u_vec)
    return _v1


def positivity_square_d1(u_vec):
    _v1 = 2.0
    _v2 = (_v1 * u_vec)
    return _v2


def positivity_sqrt_init(poi_val):
    _v1 = jnp.where(poi_val > 0.0, jnp.sqrt(jnp.where(poi_val > 0.0, poi_val, 1.0)), 0.0)
    return _v1


def abcd_apply_yield_corr(d_pred, mc_fac):
    _v2 = (d_pred * mc_fac)
    return _v2


def prior_precision_from_sigma(sigma_vec):
    _v1 = 0.0
    _v2 = 1.0
    _v3 = (sigma_vec > _v1)
    _v4 = jnp.square(sigma_vec)
    _v5 = (_v2 / jnp.where(_v3, _v4, 1.0))
    _v6 = jnp.where(_v3, _v5, _v1)
    return _v6


def direct_hessian_normal_q(norm_obs, eta):
    _v2 = (norm_obs + eta)
    return _v2


def direct_hessian_asym_combine(c0, c1, fp):
    _v3 = (c1 * fp)
    _v4 = (c0 + _v3)
    return _v4


def direct_hessian_smooth_abcd_omega(w_val, q_val, g_val):
    _v3 = jnp.square(q_val)
    _v4 = (w_val * _v3)
    _v5 = (g_val * q_val)
    _v6 = (_v4 + _v5)
    return _v6


def direct_hessian_fisher_omega(w_val, q_val):
    _v2 = jnp.square(q_val)
    _v3 = (w_val * _v2)
    return _v3


def direct_hessian_weighted_jac_2ch(w1, j1, w2, j2):
    _v4 = (w1 * j1)
    _v5 = (w2 * j2)
    _v6 = (_v4 + _v5)
    return _v6


def direct_hessian_add_diag_prior(hess_mat, cw):
    _v2 = jnp.diag(cw)
    _v3 = (hess_mat + _v2)
    return _v3


def direct_hessian_chain_hess_full(phi_d1, phi_d2, grad_phys, hess_mat):
    _v4 = phi_d1[..., None]
    _v5 = phi_d1[None, ...]
    _v6 = (_v4 * hess_mat)
    _v7 = (_v6 * _v5)
    _v8 = (phi_d2 * grad_phys)
    _v9 = jnp.diag(_v8)
    _v10 = (_v7 + _v9)
    return _v10


def direct_hessian_smooth_abcd_alpha_inv(val_r, neg_power):
    _v2 = 0.0
    _v3 = (val_r == _v2)
    _v4 = jnp.where(_v3, _v2, neg_power)
    return _v4


def bb_gamma_full_log_param_x(threshold, u_val):
    _v2 = jnp.exp(jnp.clip(u_val, -500.0, 500.0))
    _v3 = (threshold + _v2)
    return _v3


def bb_gamma_full_implicit_jvp(df_dz, df_du):
    _v2 = 1e-8
    _v3 = (-df_dz)
    _v4 = jnp.maximum(df_du, _v2)
    _v5 = (_v3 / _v4)
    return _v5


def bb_gamma_full_chisq_threshold(nobs, varnobs, min_f):
    _v3 = (varnobs * min_f)
    _v4 = (nobs - _v3)
    return _v4


def bb_gamma_full_poisson_threshold(nobs, min_1pr, has_min):
    _v3 = 0.0
    _v4 = (has_min != _v3)
    _v5 = (min_1pr != _v3)
    _v6 = (_v4 & _v5)
    _v7 = (nobs / jnp.where(_v6, min_1pr, 1.0))
    _v8 = jnp.where(_v6, _v7, _v3)
    return _v8


def bb_gamma_full_thresh_beta(kstat, beta0, norm_val, r_min, free_mask):
    _v5 = 0.0
    _v6 = (free_mask != _v5)
    _v7 = (norm_val * r_min)
    _v8 = (kstat - _v7)
    _v9 = (_v8 > _v5)
    _v10 = (_v6 & _v9)
    _v11 = (kstat * beta0)
    _v12 = (_v11 / jnp.where(_v10, _v8, 1.0))
    _v13 = jnp.where(_v6, _v12, beta0)
    return _v13


def bb_gamma_full_thresh_beta_min(threshold, nu_rest, norm_min, on_thresh):
    _v4 = 0.0
    _v5 = (on_thresh != _v4)
    _v6 = (norm_min != _v4)
    _v7 = (_v5 & _v6)
    _v8 = (threshold - nu_rest)
    _v9 = (_v8 / jnp.where(_v7, norm_min, 1.0))
    _v10 = jnp.where(_v7, _v9, _v4)
    return _v10


def bb_subtract_betavar_variance(sumw2, var_sq_sum, tol_rel):
    _v3 = 0.0
    _v4 = (sumw2 - var_sq_sum)
    _v5 = jnp.abs(sumw2)
    _v6 = (tol_rel * _v5)
    _v7 = jnp.abs(_v4)
    _v8 = (_v7 <= _v6)
    _v9 = jnp.where(_v8, _v3, _v4)
    _v10 = jnp.maximum(_v9, _v3)
    return _v10


def bb_per_bin_chisq_nll(nexp, nobs, varnobs):
    _v3 = 0.0
    _v4 = (1.0 / 2.0)
    _v5 = (nexp - nobs)
    _v6 = jnp.square(_v5)
    _v7 = (varnobs > _v3)
    _v8 = (_v6 / jnp.where(_v7, varnobs, 1.0))
    _v9 = (_v4 * _v8)
    _v10 = jnp.where(_v7, _v9, _v3)
    return _v10


def bb_per_bin_poisson_nll(nexp, nobs):
    _v2 = 0.0
    _v3 = 1.0
    _v4 = 1e-300
    _v5 = 1e-4
    _v6 = jnp.maximum(nexp, _v4)
    _v7 = (nobs > _v2)
    _v8 = jnp.where(_v7, nobs, _v3)
    _v9 = jnp.where(_v7, _v6, _v3)
    _v10 = (_v9 - _v8)
    _v11 = (_v10 / _v8)
    _v12 = (1.0 / 2.0)
    _v13 = (1.0 / 3.0)
    _v14 = (1.0 / 4.0)
    _v15 = (1.0 / 5.0)
    _v16 = (1.0 / 6.0)
    _v17 = (_v11 * _v11)
    _v18 = (_v11 * _v16)
    _v19 = (_v15 - _v18)
    _v20 = (_v11 * _v19)
    _v21 = (_v14 - _v20)
    _v22 = (_v11 * _v21)
    _v23 = (_v13 - _v22)
    _v24 = (_v11 * _v23)
    _v25 = (_v12 - _v24)
    _v26 = (_v17 * _v25)
    _v27 = jnp.abs(_v11)
    _v28 = (_v27 < _v5)
    _v29 = (~_v28)
    _v30 = jnp.log(jnp.where(_v29, _v9, 1.0))
    _v31 = jnp.log(jnp.where(_v29, _v8, 1.0))
    _v32 = (_v30 - _v31)
    _v33 = (_v8 * _v32)
    _v34 = (_v10 - _v33)
    _v35 = (_v8 * _v26)
    _v36 = jnp.where(_v28, _v35, _v34)
    _v37 = jnp.where(_v7, _v36, nexp)
    return _v37


def bb_per_bin_lbeta_gamma(beta, b0, lb0, kstat):
    _v4 = 0.0
    _v5 = (b0 != _v4)
    _v6 = (beta > _v4)
    _v7 = (_v5 & _v6)
    _v8 = jnp.log(jnp.where(_v7, beta, 1.0))
    _v9 = (_v8 - lb0)
    _v10 = (kstat * b0)
    _v11 = (_v10 * _v9)
    _v12 = jnp.where(_v5, _v11, _v4)
    _v13 = (beta - b0)
    _v14 = (kstat * _v13)
    _v15 = (_v14 - _v12)
    _v16 = jnp.sum(_v15, axis=-1)
    return _v16


def bb_lbeta_normal_add_full(beta, b0, kstat):
    _v3 = 0.0
    _v4 = (1.0 / 2.0)
    _v5 = 0.9189385332046727
    _v6 = (beta - b0)
    _v7 = jnp.square(_v6)
    _v8 = (_v4 * _v7)
    _v9 = (kstat > _v3)
    _v10 = jnp.log(jnp.where(_v9, kstat, 1.0))
    _v11 = (_v4 * _v10)
    _v12 = jnp.where(_v9, _v11, _v3)
    _v13 = (_v8 + _v5)
    _v14 = (_v13 - _v12)
    _v15 = jnp.sum(_v14)
    return _v15


def bb_dynamic_split_zero_var(n_zero_var, n_active, s_dyn):
    _v3 = 1.0
    _v4 = (_v3 - s_dyn)
    _v5 = (n_active * _v4)
    _v6 = (n_zero_var + _v5)
    return _v6


def bb_cov_normal_mult_lite_system_a(n_active, data_cov_inv, kstat):
    _v3 = n_active[..., None]
    _v4 = n_active[None, ...]
    _v5 = (_v3 * data_cov_inv)
    _v6 = (_v5 * _v4)
    _v7 = jnp.diag(kstat)
    _v8 = (_v6 + _v7)
    return _v8


def bb_cov_normal_mult_lite_rhs(n_active, n_zero_var, nobs, data_cov_inv, kstat, b0):
    _v6 = (nobs - n_zero_var)
    _v7 = jnp.matmul(data_cov_inv, _v6)
    _v8 = (n_active * _v7)
    _v9 = (kstat * b0)
    _v10 = (_v8 + _v9)
    return _v10


def bb_cov_normal_add_lite_system_a(sbeta, data_cov_inv):
    _v2 = sbeta[..., None]
    _v3 = sbeta[None, ...]
    _v4 = (_v2 * data_cov_inv)
    _v5 = (_v4 * _v3)
    _v6 = jnp.ones_like(sbeta)
    _v7 = jnp.diag(_v6)
    _v8 = (_v5 + _v7)
    return _v8


def bb_cov_normal_add_lite_rhs(sbeta, nexp, nobs, data_cov_inv, b0):
    _v5 = (nobs - nexp)
    _v6 = jnp.matmul(data_cov_inv, _v5)
    _v7 = (sbeta * _v6)
    _v8 = (_v7 + b0)
    return _v8


def bb_cov_normal_full_system_a(diag_weights, data_cov_inv):
    _v2 = diag_weights[..., None]
    _v3 = (_v2 * data_cov_inv)
    _v4 = jnp.ones_like(diag_weights)
    _v5 = jnp.diag(_v4)
    _v6 = (_v3 + _v5)
    return _v6


def bb_cov_normal_full_rhs(diag_weights, nexp_shift, nobs, data_cov_inv, beta0_sum):
    _v5 = (nobs - nexp_shift)
    _v6 = jnp.matmul(data_cov_inv, _v5)
    _v7 = (diag_weights * _v6)
    _v8 = (_v7 + beta0_sum)
    return _v8


def bb_betavar_dbeta(beta, kstat, betamask):
    _v3 = 0.0
    _v4 = 1.0
    _v5 = jnp.where(kstat > 0.0, jnp.sqrt(jnp.where(kstat > 0.0, kstat, 1.0)), 0.0)
    _v6 = (beta - _v4)
    _v7 = (_v5 * _v6)
    _v8 = (betamask != _v3)
    _v9 = jnp.where(_v8, _v3, _v7)
    return _v9


def bb_betavar_apply_norm(norm_val, n0, var_val):
    _v3 = 0.0
    _v4 = 1.0
    _v5 = (n0 > _v3)
    _v6 = (var_val / jnp.where(_v5, n0, 1.0))
    _v7 = (_v4 + _v6)
    _v8 = (norm_val * _v7)
    _v9 = jnp.where(_v5, _v8, norm_val)
    return _v9


def bb_normal_add_redistribute(norm_val, active_norm, n_active_bin, sbeta, beta):
    _v5 = 0.0
    _v6 = (n_active_bin != _v5)
    _v7 = (sbeta * beta)
    _v8 = (_v7 * active_norm)
    _v9 = (_v8 / jnp.where(_v6, n_active_bin, 1.0))
    _v10 = jnp.where(_v6, _v9, _v5)
    _v11 = (norm_val + _v10)
    return _v11


def mcstat_jackknife_w_full(a_val, b_val):
    _v2 = 0.0
    _v3 = 2.0
    _v4 = (a_val + b_val)
    _v5 = jnp.square(_v4)
    _v6 = (a_val * b_val)
    _v7 = (_v3 * _v6)
    _v8 = (_v7 > _v2)
    _v9 = (_v5 / jnp.where(_v8, _v7, 1.0))
    _v10 = jnp.where(_v8, _v9, _v2)
    return _v10


def mcstat_jackknife_w_half(num_val, den_val):
    _v2 = 0.0
    _v3 = 2.0
    _v4 = (_v3 * den_val)
    _v5 = (_v4 > _v2)
    _v6 = (num_val / jnp.where(_v5, _v4, 1.0))
    _v7 = jnp.where(_v5, _v6, _v2)
    return _v7


def fold_bound_stability_limit_kernel(k_val, b_val, factor):
    _v3 = 0.0
    _v4 = (k_val > _v3)
    _v5 = (b_val > _v3)
    _v6 = (_v4 & _v5)
    _v7 = (k_val / jnp.where(_v6, b_val, 1.0))
    _v8 = jnp.log(jnp.where(_v6, _v7, 1.0))
    _v9 = (factor * _v8)
    _v10 = jnp.where(_v6, _v9, _v3)
    return _v10


def mcstat_fold_yield_log_normal(norm_val, rnorm_val, logsnorm):
    _v3 = jnp.exp(jnp.clip(logsnorm, -500.0, 500.0))
    _v4 = (rnorm_val * _v3)
    _v5 = (_v4 * norm_val)
    return _v5


def mcstat_fold_yield_normal(norm_val, rnorm_val, logsnorm, add_scale):
    _v4 = (norm_val * rnorm_val)
    _v5 = (add_scale * logsnorm)
    _v6 = (_v4 + _v5)
    return _v6


def kfold_u_stat_combine(q_sum, q_f, k_val):
    _v3 = 0.0
    _v4 = 1.0
    _v5 = (1.0 / 2.0)
    _v6 = (k_val - _v4)
    _v7 = (_v6 > _v3)
    _v8 = (k_val / jnp.where(_v7, _v6, 1.0))
    _v9 = jnp.where(_v7, _v8, _v4)
    _v10 = (q_sum - q_f)
    _v11 = (_v5 * _v9)
    _v12 = (_v11 * _v10)
    return _v12


def mcstat_split_meat_cov_apply(v_val, u_val, vu_val, vsum_val):
    _v4 = 0.0
    _v5 = (vsum_val > _v4)
    _v6 = (vu_val / jnp.where(_v5, vsum_val, 1.0))
    _v7 = jnp.where(_v5, _v6, _v4)
    _v8 = (v_val * u_val)
    _v9 = (v_val * _v7)
    _v10 = (_v8 - _v9)
    return _v10


def sandwich_cov_form(ainv_mat, meat_cov):
    _v2 = (1.0 / 2.0)
    _v3 = jnp.matmul(ainv_mat, meat_cov)
    _v4 = jnp.matmul(_v3, ainv_mat)
    _v5 = _v4.T
    _v6 = (_v4 + _v5)
    _v7 = (_v2 * _v6)
    return _v7


def mcstat_adjusted_d2nll(dnll, factor):
    _v2 = 2.0
    _v3 = (_v2 * dnll)
    _v4 = (_v3 * factor)
    return _v4


def mcstat_gof_satterthwaite_c(shrink, rho, n_con):
    _v3 = 0.0
    _v4 = 1.0
    _v5 = (_v4 + rho)
    _v6 = (shrink * _v5)
    _v7 = jnp.square(_v6)
    _v8 = jnp.sum(_v6)
    _v9 = jnp.sum(_v7)
    _v10 = (_v8 + n_con)
    _v11 = (_v9 + n_con)
    _v12 = (_v10 > _v3)
    _v13 = (_v11 / jnp.where(_v12, _v10, 1.0))
    _v14 = jnp.where(_v12, _v13, _v4)
    return _v14


def mcstat_gof_g_var(shrink, rho, a_val, b_val):
    _v4 = 0.0
    _v5 = 1.0
    _v6 = 2.0
    _v7 = (a_val * b_val)
    _v8 = (_v7 > _v4)
    _v9 = (a_val - b_val)
    _v10 = jnp.square(_v9)
    _v11 = (_v10 / jnp.where(_v8, _v7, 1.0))
    _v12 = jnp.where(_v8, _v11, _v4)
    _v13 = jnp.square(rho)
    _v14 = (_v6 * _v13)
    _v15 = (_v5 + rho)
    _v16 = (_v15 * rho)
    _v17 = (_v16 * _v12)
    _v18 = (_v14 + _v17)
    _v19 = jnp.square(shrink)
    _v20 = (_v19 * _v18)
    _v21 = jnp.sum(_v20)
    return _v21


def schur_face_release_curvature(z_vec, hess_mat, u_vec, cov_t_mat):
    _v4 = jnp.einsum("i,ij,j->", z_vec, hess_mat, z_vec)
    _v5 = jnp.einsum("i,ij,j->", u_vec, cov_t_mat, u_vec)
    _v6 = (_v4 - _v5)
    return _v6


def quad_ratio_half(q_val, s_val):
    _v2 = 0.0
    _v3 = (1.0 / 2.0)
    _v4 = (s_val > _v2)
    _v5 = jnp.square(q_val)
    _v6 = (_v3 * _v5)
    _v7 = (_v6 / jnp.where(_v4, s_val, 1.0))
    _v8 = jnp.where(_v4, _v7, _v2)
    return _v8


def constraint_release_step_size(slope, curv, j_dot_d):
    _v3 = 0.0
    _v4 = (1.0 / 1000.0)
    _v5 = 1e-300
    _v6 = (curv > _v3)
    _v7 = (-slope)
    _v8 = (_v7 / jnp.where(_v6, curv, 1.0))
    _v9 = jnp.abs(j_dot_d)
    _v10 = jnp.maximum(_v9, _v5)
    _v11 = (_v4 / _v10)
    _v12 = jnp.where(_v6, _v8, _v11)
    return _v12


def grouped_quadrature_impact(imp_mat):
    _v1 = jnp.square(imp_mat)
    _v2 = jnp.sum(_v1, axis=-1)
    _v3 = jnp.where(_v2 > 0.0, jnp.sqrt(jnp.where(_v2 > 0.0, _v2, 1.0)), 0.0)
    return _v3


def quadrature_sum_sigma(var_a, var_b):
    _v2 = 0.0
    _v3 = jnp.maximum(var_a, _v2)
    _v4 = jnp.maximum(var_b, _v2)
    _v5 = (_v3 + _v4)
    _v6 = jnp.where(_v5 > 0.0, jnp.sqrt(jnp.where(_v5 > 0.0, _v5, 1.0)), 0.0)
    return _v6


def group_impact_from_solve(vg_mat, sol_mat):
    _v2 = (vg_mat * sol_mat)
    _v3 = jnp.sum(_v2, axis=-1)
    _v4 = jnp.where(_v3 > 0.0, jnp.sqrt(jnp.where(_v3 > 0.0, _v3, 1.0)), 0.0)
    return _v4


def cov_to_corr_scale(var_vec):
    _v1 = 0.0
    _v2 = 1.0
    _v3 = (var_vec > _v1)
    _v4 = jnp.where(var_vec > 0.0, jnp.sqrt(jnp.where(var_vec > 0.0, var_vec, 1.0)), 0.0)
    _v5 = (_v2 / jnp.where(_v3, _v4, 1.0))
    _v6 = jnp.where(_v3, _v5, _v1)
    return _v6


def cov_scale_symmetric(cov_mat, scale_vec):
    _v2 = (1.0 / 2.0)
    _v3 = scale_vec[..., None]
    _v4 = scale_vec[None, ...]
    _v5 = (_v3 * cov_mat)
    _v6 = (_v5 * _v4)
    _v7 = _v6.T
    _v8 = (_v6 + _v7)
    _v9 = (_v2 * _v8)
    return _v9


def chi2_from_eigenmodes(z_vec, lam_vec, keep_mask):
    _v3 = 0.0
    _v4 = (keep_mask != _v3)
    _v5 = (lam_vec > _v3)
    _v6 = (_v4 & _v5)
    _v7 = jnp.square(z_vec)
    _v8 = (_v7 / jnp.where(_v6, lam_vec, 1.0))
    _v9 = jnp.where(_v6, _v8, _v3)
    _v10 = jnp.sum(_v9)
    return _v10


def chi2_fit_response_bb_share_full(kb2_mat, curv_mat):
    _v2 = 0.0
    _v3 = 1.0
    _v4 = (kb2_mat > _v2)
    _v5 = (curv_mat > _v2)
    _v6 = (curv_mat <= _v2)
    _v7 = (_v4 & _v5)
    _v8 = (_v4 & _v6)
    _v9 = jnp.any(_v8, axis=-1)
    _v10 = (kb2_mat / jnp.where(_v5, curv_mat, 1.0))
    _v11 = jnp.where(_v7, _v10, _v2)
    _v12 = jnp.sum(_v11, axis=-1)
    _v13 = (_v3 + _v12)
    _v14 = (_v3 / _v13)
    _v15 = jnp.where(_v9, _v2, _v14)
    return _v15


def gaussian_asimov_q(mu, mu0, xerr):
    _v3 = 0.0
    _v4 = (xerr != _v3)
    _v5 = (mu - mu0)
    _v6 = (_v5 / jnp.where(_v4, xerr, 1.0))
    _v7 = jnp.where(_v4, _v6, _v3)
    _v8 = jnp.square(_v7)
    return _v8


def external_gaussian_combine_prec(hess_p, hess_e):
    _v2 = (1.0 / 2.0)
    _v3 = (hess_p + hess_e)
    _v4 = _v3.T
    _v5 = (_v3 + _v4)
    _v6 = (_v2 * _v5)
    return _v6


def external_gaussian_combine_rhs(hess_p, mean_p, hess_e, mean_e):
    _v4 = jnp.matmul(hess_p, mean_p)
    _v5 = jnp.matmul(hess_e, mean_e)
    _v6 = (_v4 + _v5)
    return _v6


def edm_dot_half(grad_vec, sol_vec):
    _v2 = (1.0 / 2.0)
    _v3 = (grad_vec * sol_vec)
    _v4 = jnp.sum(_v3)
    _v5 = (_v2 * _v4)
    return _v5


def gaussian_lognorm_from_logdet(k_dim, logdet):
    _v2 = (1.0 / 2.0)
    _v3 = 1.8378770664093453
    _v4 = (k_dim * _v3)
    _v5 = (_v4 - logdet)
    _v6 = (_v2 * _v5)
    return _v6


def bb_sumw2_from_kstat(sumw, kstat):
    _v2 = 0.0
    _v3 = (kstat != _v2)
    _v4 = jnp.square(sumw)
    _v5 = (_v4 / jnp.where(_v3, kstat, 1.0))
    _v6 = jnp.where(_v3, _v5, sumw)
    return _v6


def tensor_writer_logk_log_normal(syst_val, norm_val, kfac, logkepsilon):
    _v4 = 0.0
    _v5 = (norm_val * syst_val)
    _v6 = (_v5 > _v4)
    _v7 = (syst_val / jnp.where(_v6, norm_val, 1.0))
    _v8 = (_v7 > _v4)
    _v9 = (_v6 & _v8)
    _v10 = jnp.log(jnp.where(_v9, _v7, 1.0))
    _v11 = (kfac * _v10)
    _v12 = jnp.where(_v9, _v11, logkepsilon)
    return _v12


def tensor_writer_logk_normal(syst_val, norm_val, kfac):
    _v3 = (syst_val - norm_val)
    _v4 = (kfac * _v3)
    return _v4


def asym_syst_conservative(logkup, logkdn):
    _v2 = jnp.abs(logkup)
    _v3 = jnp.abs(logkdn)
    _v4 = (_v2 > _v3)
    _v5 = jnp.where(_v4, logkup, logkdn)
    return _v5


def asym_syst_avg(logkup, logkdn):
    _v2 = (1.0 / 2.0)
    _v3 = (logkup + logkdn)
    _v4 = (_v2 * _v3)
    return _v4


def asym_syst_halfdiff(logkup, logkdn, diff_fact):
    _v3 = (1.0 / 2.0)
    _v4 = (logkup - logkdn)
    _v5 = (_v3 * diff_fact)
    _v6 = (_v5 * _v4)
    return _v6


def global_impacts_bb_var(dx_db0, var_b0):
    _v2 = jnp.square(dx_db0)
    _v3 = (_v2 * var_b0)
    _v4 = jnp.sum(_v3, axis=-1)
    return _v4


def inv_precision_to_var(cw):
    _v1 = 0.0
    _v2 = 1.0
    _v3 = (cw > _v1)
    _v4 = (_v2 / jnp.where(_v3, cw, 1.0))
    _v5 = jnp.where(_v3, _v4, _v1)
    return _v5


def trust_region_pred_reduction(grad_vec, step_vec, hess_mat):
    _v3 = (1.0 / 2.0)
    _v4 = (grad_vec * step_vec)
    _v5 = jnp.sum(_v4)
    _v6 = jnp.einsum("i,ij,j->", step_vec, hess_mat, step_vec)
    _v7 = (_v3 * _v6)
    _v8 = (_v5 + _v7)
    _v9 = (-_v8)
    return _v9


def trust_region_rho(f_old, f_new, pred_red):
    _v3 = 0.0
    _v4 = (pred_red > _v3)
    _v5 = (f_old - f_new)
    _v6 = (_v5 / jnp.where(_v4, pred_red, 1.0))
    _v7 = jnp.where(_v4, _v6, _v3)
    return _v7


def trust_region_cauchy_alpha(grad_vec, hess_mat, tr_radius):
    _v3 = 0.0
    _v4 = jnp.square(grad_vec)
    _v5 = jnp.sum(_v4)
    _v6 = jnp.where(_v5 > 0.0, jnp.sqrt(jnp.where(_v5 > 0.0, _v5, 1.0)), 0.0)
    _v7 = jnp.einsum("i,ij,j->", grad_vec, hess_mat, grad_vec)
    _v8 = (_v6 > _v3)
    _v9 = (_v7 > _v3)
    _v10 = (_v5 / jnp.where(_v9, _v7, 1.0))
    _v11 = (tr_radius / jnp.where(_v8, _v6, 1.0))
    _v12 = jnp.where(_v8, _v11, _v3)
    _v13 = jnp.minimum(_v10, _v12)
    _v14 = jnp.where(_v9, _v13, _v12)
    return _v14


def trust_region_radius_update(tr_radius, step_norm, rho, max_radius):
    _v4 = (1.0 / 4.0)
    _v5 = (3.0 / 4.0)
    _v6 = (99.0 / 100.0)
    _v7 = 2.0
    _v8 = (rho < _v4)
    _v9 = (_v4 * tr_radius)
    _v10 = (rho > _v5)
    _v11 = (_v6 * tr_radius)
    _v12 = (step_norm >= _v11)
    _v13 = (_v10 & _v12)
    _v14 = (_v7 * tr_radius)
    _v15 = jnp.minimum(_v14, max_radius)
    _v16 = jnp.where(_v13, _v15, tr_radius)
    _v17 = jnp.where(_v8, _v9, _v16)
    return _v17


def cov_to_corr_matrix(cov_mat):
    _v1 = 0.0
    _v2 = 1.0
    _v3 = (1.0 / 2.0)
    _v4 = jnp.diag(cov_mat)
    _v5 = (_v4 > _v1)
    _v6 = jnp.where(_v4 > 0.0, jnp.sqrt(jnp.where(_v4 > 0.0, _v4, 1.0)), 0.0)
    _v7 = (_v2 / jnp.where(_v5, _v6, 1.0))
    _v8 = jnp.where(_v5, _v7, _v1)
    _v9 = _v8[..., None]
    _v10 = _v8[None, ...]
    _v11 = (_v9 * cov_mat)
    _v12 = (_v11 * _v10)
    _v13 = _v12.T
    _v14 = (_v12 + _v13)
    _v15 = (_v3 * _v14)
    return _v15


__all__ = [
    "rabbit_half_mthetaalpha",
    "expected_norm_dense_log_normal",
    "expected_norm_dense_normal",
    "expected_norm_sparse_log_normal",
    "expected_norm_sparse_normal",
    "poisson_saturated_nll",
    "chisq_nll",
    "covariance_nll",
    "gaussian_constraint_nll",
    "gaussian_constraint_full_offset",
    "solve_quad_eq",
    "gamma_full_beta",
    "bb_profile_poisson_gamma_lite",
    "bb_profile_poisson_normal_mult_lite",
    "bb_profile_poisson_normal_mult_full",
    "bb_profile_poisson_normal_add_lite",
    "bb_profile_poisson_normal_add_full",
    "bb_profile_chisq_gamma_lite",
    "bb_profile_chisq_normal_mult_lite",
    "bb_profile_chisq_normal_mult_full",
    "bb_profile_chisq_normal_add_lite",
    "bb_profile_chisq_normal_add_full",
    "bb_lbeta_gamma_reduced",
    "bb_lbeta_normal_mult",
    "bb_lbeta_normal_add_reduced",
    "global_impacts_x0",
    "global_impacts_data_stat_rem",
    "shared_mu_scale",
    "mixture_weights",
    "axis_coord_unit",
    "axis_coord_sym",
    "axis_exp_eval",
    "axis_exp_poly_accum",
    "axis_exp_poly_rate",
    "axis_bernstein_eval",
    "chebyshev_recurrence_step",
    "gram_schmidt_project_step",
    "abcd_predict_d",
    "abcd_mc_factor_d",
    "extended_abcd_predict_d",
    "extended_abcd_mc_factor_d",
    "smooth_abcd_exp_eval",
    "rabbit_half_hinge_d1",
    "rabbit_half_hinge_d2",
    "direct_hessian_log_normal_q",
    "direct_hessian_log_normal_dq",
    "direct_hessian_prior_grad",
    "direct_hessian_chain_grad",
    "direct_hessian_chain_hess",
    "direct_hessian_symmetrize",
    "poisson_nll_d1",
    "poisson_nll_d2",
    "chisq_nll_d1",
    "chisq_nll_d2",
    "continuous_m_penalty_kernel",
    "mcstat_bb_noise_scale",
    "mcstat_bb_compensator_log",
    "mcstat_bb_compensator_fold",
    "fold_bound_taper",
    "fold_bound_tanh",
    "mcstat_jackknife_combine",
    "kfold_u_stat_diag_weights",
    "mcstat_scan_adj_ratio",
    "mcstat_debias_sigma",
    "bb_kstat_from_moments",
    "bb_dynamic_variance",
    "bb_dynamic_scale_factor",
    "bb_dynamic_reparam_beta",
    "bb_gamma_full_poisson_den",
    "bb_gamma_full_chisq_den",
    "bb_gamma_full_newton_step",
    "bb_gamma_full_newton_edm",
    "bb_residuals_beta0_var_gamma",
    "bb_residuals_beta0_var_normal_mult",
    "bb_constraint_width_gamma",
    "bb_constraint_width_normal_mult",
    "linear_constraint_eval",
    "constraint_violation_vec",
    "constraint_centred_barrier_terms",
    "constraint_edm_quad",
    "constraint_traditional_impacts",
    "external_quad_nll",
    "asymptotic_cls_z",
    "profile_q_stat",
    "gaussian_profile_qmu",
    "chi2_fit_response_bb_share",
    "gram_schmidt_center",
    "gram_schmidt_rms_norm",
    "gram_schmidt_normalize_by_rms",
    "softplus_inv_pos",
    "positivity_square_map",
    "positivity_square_d1",
    "positivity_sqrt_init",
    "abcd_apply_yield_corr",
    "prior_precision_from_sigma",
    "direct_hessian_normal_q",
    "direct_hessian_asym_combine",
    "direct_hessian_smooth_abcd_omega",
    "direct_hessian_fisher_omega",
    "direct_hessian_weighted_jac_2ch",
    "direct_hessian_add_diag_prior",
    "direct_hessian_chain_hess_full",
    "direct_hessian_smooth_abcd_alpha_inv",
    "bb_gamma_full_log_param_x",
    "bb_gamma_full_implicit_jvp",
    "bb_gamma_full_chisq_threshold",
    "bb_gamma_full_poisson_threshold",
    "bb_gamma_full_thresh_beta",
    "bb_gamma_full_thresh_beta_min",
    "bb_subtract_betavar_variance",
    "bb_per_bin_chisq_nll",
    "bb_per_bin_poisson_nll",
    "bb_per_bin_lbeta_gamma",
    "bb_lbeta_normal_add_full",
    "bb_dynamic_split_zero_var",
    "bb_cov_normal_mult_lite_system_a",
    "bb_cov_normal_mult_lite_rhs",
    "bb_cov_normal_add_lite_system_a",
    "bb_cov_normal_add_lite_rhs",
    "bb_cov_normal_full_system_a",
    "bb_cov_normal_full_rhs",
    "bb_betavar_dbeta",
    "bb_betavar_apply_norm",
    "bb_normal_add_redistribute",
    "mcstat_jackknife_w_full",
    "mcstat_jackknife_w_half",
    "fold_bound_stability_limit_kernel",
    "mcstat_fold_yield_log_normal",
    "mcstat_fold_yield_normal",
    "kfold_u_stat_combine",
    "mcstat_split_meat_cov_apply",
    "sandwich_cov_form",
    "mcstat_adjusted_d2nll",
    "mcstat_gof_satterthwaite_c",
    "mcstat_gof_g_var",
    "schur_face_release_curvature",
    "quad_ratio_half",
    "constraint_release_step_size",
    "grouped_quadrature_impact",
    "quadrature_sum_sigma",
    "group_impact_from_solve",
    "cov_to_corr_scale",
    "cov_scale_symmetric",
    "chi2_from_eigenmodes",
    "chi2_fit_response_bb_share_full",
    "gaussian_asimov_q",
    "external_gaussian_combine_prec",
    "external_gaussian_combine_rhs",
    "edm_dot_half",
    "gaussian_lognorm_from_logdet",
    "bb_sumw2_from_kstat",
    "tensor_writer_logk_log_normal",
    "tensor_writer_logk_normal",
    "asym_syst_conservative",
    "asym_syst_avg",
    "asym_syst_halfdiff",
    "global_impacts_bb_var",
    "inv_precision_to_var",
    "trust_region_pred_reduction",
    "trust_region_rho",
    "trust_region_cauchy_alpha",
    "trust_region_radius_update",
    "cov_to_corr_matrix",
]
