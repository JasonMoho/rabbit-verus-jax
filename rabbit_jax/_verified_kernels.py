"""AUTO-GENERATED FROM VERUS-VERIFIED IR — DO NOT EDIT BY HAND.

Generated deterministically by `verus_jax` (`emit_rabbit_jax`).
All 28 core Rabbit statistical, morphing, Barlow-Beeston, constraint,
and impact kernels below are verified in Verus (well-scoped SSA,
static rank soundness, AD/NaN-safety guards, C^2 hinge, Baker-Cousins
Taylor non-negativity, and Barlow-Beeston KKT/Asimov theorems) and
pretty-printed 1-to-1 to FP64 JAX primitives.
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


def student_t_constraint_nll(x_phys, x0, cw, nu):
    _v4 = 0.0
    _v5 = 1.0
    _v6 = (1.0 / 2.0)
    _v7 = (nu > _v4)
    _v8 = (x_phys - x0)
    _v9 = jnp.square(_v8)
    _v10 = (_v9 / jnp.where(_v7, nu, 1.0))
    _v11 = jnp.log1p(jnp.where(_v7, _v10, 0.0))
    _v12 = (nu + _v5)
    _v13 = (cw * _v12)
    _v14 = (_v13 * _v11)
    _v15 = jnp.sum(_v14)
    _v16 = (_v6 * _v15)
    return _v16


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
    "student_t_constraint_nll",
]
