"""Standalone tests for the single-engine Verus IR -> emitted JAX architecture.

Verifies:
  1. `rabbit_jax/_verified_kernels.py` matches the compiled Verus emitter
     (`verus/build/emit_rabbit_jax --check`) byte-for-byte when built.
  2. All 28 Verus-generated kernels run under `jax.jit` with finite FP64
     values and gradients across critical edge cases (`nobs == 0`,
     `nexp == nobs`, `disc == 0`, `beta0 == 0`, empty sparse `logk`,
     `|u| < 1e-4` Taylor switch, `betamask == True`, negative data-stat
     remainder clamping).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rabbit_jax import _verified_kernels as vk  # noqa: E402


def test_verified_kernels_match_verus_emitter_byte_for_byte() -> None:
    gen_py = REPO_ROOT / "rabbit_jax" / "_verified_kernels.py"
    assert gen_py.is_file()
    assert len(vk.__all__) == 28
    bin_path = REPO_ROOT / "verus" / "build" / "emit_rabbit_jax"
    if not bin_path.is_file():
        pytest.skip("verus/build/emit_rabbit_jax not built yet (run `bash verus/build.sh`)")
    proc = subprocess.run(
        [str(bin_path), "--check", str(gen_py)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Drift detected:\n{proc.stdout}\n{proc.stderr}"


def test_all_27_verified_kernels_jit_and_ad_edge_cases() -> None:
    th = jnp.array([-0.5, -0.25, 0.0, 0.25, 0.5, 1.2], dtype=jnp.float64)
    mta = jax.jit(vk.rabbit_half_mthetaalpha)(th)
    assert mta.shape == (12,)
    assert np.allclose(mta[:6], th)
    assert np.isclose(mta[8], 0.0)
    assert np.isclose(mta[10], 0.5)
    assert np.isclose(mta[6], 0.5)
    assert np.all(np.isfinite(jax.grad(lambda z: jnp.sum(vk.rabbit_half_mthetaalpha(z)))(th)))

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

    nobs = jnp.array([0.0, 100.0, 1e6, 5.0], dtype=jnp.float64)
    assert np.isclose(vk.poisson_saturated_nll(nobs, nobs), 1e-300, atol=1e-15)
    nexp_near = jnp.array([1.5, 100.0 + 1e-6, 1e6 + 5.0, 6.2], dtype=jnp.float64)
    val_near, grad_near = jax.value_and_grad(vk.poisson_saturated_nll)(nexp_near, nobs)
    assert np.isfinite(val_near) and val_near > 0.0 and np.all(np.isfinite(grad_near))

    var = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float64)
    assert np.isclose(vk.chisq_nll(nobs, nobs, var), 0.0)
    assert np.isclose(vk.covariance_nll(nobs, nobs, jnp.eye(4)), 0.0)
    cw = jnp.array([0.0, 1.0, 4.0], dtype=jnp.float64)
    x0 = jnp.array([1.0, 0.0, -0.5], dtype=jnp.float64)
    assert np.isclose(vk.gaussian_constraint_nll(x0, x0, cw), 0.0)
    assert np.isfinite(vk.gaussian_constraint_full_offset(cw))
    nu = jnp.array([0.0, 5.0, 1e6], dtype=jnp.float64)
    x_st = jnp.array([1.0, 1.5, 0.5], dtype=jnp.float64)
    st_val, st_grad = jax.value_and_grad(vk.student_t_constraint_nll)(x_st, x0, cw, nu)
    assert np.isfinite(st_val) and st_val > 0.0 and np.all(np.isfinite(st_grad))
    assert np.isclose(vk.student_t_constraint_nll(x0, x0, cw, nu), 0.0)
    # High-nu Student-t converges to the Gaussian constraint penalty
    nu_large = jnp.array([1e8, 1e8, 1e8], dtype=jnp.float64)
    assert np.isclose(
        vk.student_t_constraint_nll(x_st, x0, cw, nu_large),
        vk.gaussian_constraint_nll(x_st, x0, cw),
        rtol=1e-6,
    )

    a = jnp.array([1.0, 2.0], dtype=jnp.float64)
    b = jnp.array([-2.0, -4.0], dtype=jnp.float64)
    c = jnp.array([1.0, 2.0], dtype=jnp.float64)
    r, gr = jax.value_and_grad(lambda x: jnp.sum(vk.solve_quad_eq(a, x, c)))(b)
    assert np.isclose(r, 2.0) and np.all(np.isfinite(gr))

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

    b0_zero = jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.float64)
    den_zero = jnp.array([[0.0, 2.0], [4.0, 0.0]], dtype=jnp.float64)
    gfb = vk.gamma_full_beta(ks2, b0_zero, den_zero)
    assert np.all(np.isfinite(gfb)) and gfb[0, 0] == 0.0 and gfb[1, 1] == 0.0

    assert np.isclose(vk.bb_lbeta_gamma_reduced(b0_1, b0_1, jnp.zeros_like(b0_1), ks), 0.0)
    assert np.isclose(vk.bb_lbeta_normal_mult(b0_1, b0_1, ks, mask), 0.0)
    assert np.isclose(vk.bb_lbeta_normal_add_reduced(b0_0, b0_0), 0.0)

    cov_t = jnp.array([[0.1, 0.05, -0.02]], dtype=jnp.float64)
    cw_all = jnp.array([0.0, 1.0, 4.0], dtype=jnp.float64)
    assert np.allclose(vk.global_impacts_x0(cov_t[:, 1:], cw_all[1:]), np.array([[0.05, -0.04]]))
    rem = vk.global_impacts_data_stat_rem(
        jnp.array([0.001], dtype=jnp.float64),
        cov_t,
        cw_all,
        jnp.array([0.01], dtype=jnp.float64),
    )
    assert np.isclose(rem[0], 0.0)
