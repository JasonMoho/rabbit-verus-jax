"""Comprehensive tests for GPU-native Moré–Sorensen trust-exact minimizer."""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest
import scipy.optimize
from scipy.optimize._trustregion_exact import IterativeSubproblem as ScipyIterativeSubproblem

from rabbit_jax.fitter import _FitterCallback
from rabbit_jax.gpu_trust_exact import (
    TrustExactSubproblemJAX,
    _eigh_subproblem_fallback,
    minimize_trust_exact_jax,
    solve_trust_subproblem_jax,
)


# ---------------------------------------------------------------------------
# Helpers: benchmark objectives
# ---------------------------------------------------------------------------


def _rosenbrock_fg(x: np.ndarray) -> tuple[float, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    val = float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))
    g = np.zeros_like(x)
    g[:-1] += -400.0 * x[:-1] * (x[1:] - x[:-1] ** 2) - 2.0 * (1.0 - x[:-1])
    g[1:] += 200.0 * (x[1:] - x[:-1] ** 2)
    return val, g


def _rosenbrock_hess(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    H = np.zeros((n, n), dtype=np.float64)
    for i in range(n - 1):
        H[i, i] += 1200.0 * x[i] ** 2 - 400.0 * x[i + 1] + 2.0
        H[i, i + 1] += -400.0 * x[i]
        H[i + 1, i] += -400.0 * x[i]
        H[i + 1, i + 1] += 200.0
    return H


def _make_ill_conditioned_poisson(n: int = 50, cond: float = 1e8, seed: int = 42):
    """Smooth Poisson-like NLL + anisotropic quadratic prior with condition number ~cond."""
    rng = np.random.default_rng(seed)
    # Random orthogonal basis
    A = rng.standard_normal((n, n))
    Q, _ = np.linalg.qr(A)
    eigs = np.geomspace(1e-4, 1e-4 * cond, n)
    H_prior = (Q * eigs) @ Q.T
    H_prior = 0.5 * (H_prior + H_prior.T)

    # Smooth Poisson-like log-rate term: sum_j (exp(w_j^T x) - y_j * (w_j^T x))
    m_bins = 2 * n
    W = rng.standard_normal((m_bins, n)) / np.sqrt(n)
    x_true = rng.uniform(-0.15, 0.15, size=n)
    y_obs = np.exp(W @ x_true)

    W_jax = jnp.asarray(W, dtype=jnp.float64)
    y_jax = jnp.asarray(y_obs, dtype=jnp.float64)
    H_prior_jax = jnp.asarray(H_prior, dtype=jnp.float64)
    x_true_jax = jnp.asarray(x_true, dtype=jnp.float64)

    @jax.jit
    def _nll(x: jax.Array) -> jax.Array:
        eta = W_jax @ x
        # Normalized Poisson deviance (exact minimum near x_true)
        poisson = jnp.sum(jnp.exp(eta) - y_jax * eta)
        dx = x - x_true_jax
        prior = 0.5 * jnp.dot(dx, H_prior_jax @ dx)
        return poisson + prior

    _vg = jax.jit(jax.value_and_grad(_nll))
    _hess = jax.jit(jax.hessian(_nll))

    def fun_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        v, g = _vg(jnp.asarray(x, dtype=jnp.float64))
        return float(v), np.asarray(g, dtype=np.float64)

    def hess_jax(x: np.ndarray) -> jax.Array:
        return _hess(jnp.asarray(x, dtype=jnp.float64))

    def hess_np(x: np.ndarray) -> np.ndarray:
        return np.asarray(_hess(jnp.asarray(x, dtype=jnp.float64)), dtype=np.float64)

    x0 = x_true + rng.uniform(-0.05, 0.05, size=n)
    return fun_and_grad, hess_jax, hess_np, x0


# ---------------------------------------------------------------------------
# 1. Convex quadratic (unconstrained 1-step Newton & trust-radius constrained)
# ---------------------------------------------------------------------------


def test_convex_quadratic_unconstrained_one_step():
    rng = np.random.default_rng(7)
    n = 12
    M = rng.standard_normal((n, n))
    H = M.T @ M + 2.0 * np.eye(n)
    H = 0.5 * (H + H.T)
    x_star = rng.standard_normal(n)
    g0 = -H @ x_star
    H_dev = jnp.asarray(H, dtype=jnp.float64)

    def fg(x: np.ndarray) -> tuple[float, np.ndarray]:
        return float(0.5 * x @ (H @ x) + g0 @ x), H @ x + g0

    res = minimize_trust_exact_jax(
        fg,
        np.zeros(n),
        lambda _x: H_dev,
        gtol=1e-12,
        initial_trust_radius=100.0,
        max_trust_radius=1000.0,
    )

    assert res.success is True
    assert res.status == 0
    assert res.nit == 1
    assert res.nhev == 1
    assert np.linalg.norm(res.x - x_star) < 1e-12
    assert abs(res.fun - fg(x_star)[0]) < 1e-13
    assert res.optimality < 1e-12
    assert res.hess is None  # H was a jax.Array, never copied to host


def test_convex_quadratic_boundary_constrained():
    H = np.diag([1.0, 4.0, 9.0, 16.0])
    g = np.array([10.0, -8.0, 12.0, -6.0])
    tr_radius = 1.0

    # Direct boundary-constrained subproblem solve vs SciPy with tight tolerance
    p_jax, hb_jax = solve_trust_subproblem_jax(
        g, jnp.asarray(H), tr_radius, k_easy=1e-12, k_hard=1e-12
    )
    sub_scipy = ScipyIterativeSubproblem(
        np.zeros(4), lambda _x: 0.0, lambda _x: g, lambda _x: H, k_easy=1e-12, k_hard=1e-12
    )
    p_scipy, hb_scipy = sub_scipy.solve(tr_radius)

    assert hb_jax is True
    assert hb_scipy is True
    assert abs(np.linalg.norm(p_jax) - tr_radius) < 1e-11
    assert np.linalg.norm(p_jax - p_scipy) < 1e-11

    # Full minimization starting far away with small initial trust radius
    def fg(x: np.ndarray) -> tuple[float, np.ndarray]:
        return float(0.5 * x @ (H @ x) + g @ x), H @ x + g

    res_jax = minimize_trust_exact_jax(
        fg, np.zeros(4), lambda _x: jnp.asarray(H), gtol=1e-12, initial_trust_radius=0.5
    )
    res_scipy = scipy.optimize.minimize(
        fg,
        np.zeros(4),
        method="trust-exact",
        jac=True,
        hess=lambda _x: H,
        options={"gtol": 1e-12, "initial_trust_radius": 0.5},
    )

    assert res_jax.success is True
    assert res_jax.status == 0
    assert np.linalg.norm(res_jax.x - res_scipy.x) < 1e-11
    assert abs(res_jax.fun - res_scipy.fun) < 1e-13


# ---------------------------------------------------------------------------
# 2. Rosenbrock 2D and 10D
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "x0",
    [
        np.array([-1.2, 1.0], dtype=np.float64),
        np.zeros(10, dtype=np.float64),
    ],
    ids=["rosenbrock_2d", "rosenbrock_10d"],
)
def test_rosenbrock_matches_scipy(x0: np.ndarray):
    res_jax = minimize_trust_exact_jax(
        _rosenbrock_fg,
        x0,
        lambda z: jnp.asarray(_rosenbrock_hess(z), dtype=jnp.float64),
        gtol=1e-10,
        initial_trust_radius=1.0,
        max_trust_radius=1000.0,
    )
    res_scipy = scipy.optimize.minimize(
        _rosenbrock_fg,
        x0,
        method="trust-exact",
        jac=True,
        hess=_rosenbrock_hess,
        options={"gtol": 1e-10, "initial_trust_radius": 1.0, "max_trust_radius": 1000.0},
    )

    assert res_jax.success is True
    assert res_jax.status == 0
    assert res_scipy.success is True
    assert abs(res_jax.fun - res_scipy.fun) < 1e-12
    assert np.linalg.norm(res_jax.x - res_scipy.x) < 1e-9
    assert np.linalg.norm(res_jax.x - np.ones_like(x0)) < 1e-9


# ---------------------------------------------------------------------------
# 3. Explicit hard case (g orthogonal to most negative eigenvector)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rotated", [False, True], ids=["diagonal", "orthogonal_rotated"])
def test_explicit_hard_case_subproblem_and_eigh_fallback(rotated: bool):
    eigs = np.array([-2.0, 1.0, 3.0, 5.0], dtype=np.float64)
    g_eig = np.array([0.0, 1.0, -0.5, 0.75], dtype=np.float64)
    if rotated:
        rng = np.random.default_rng(123)
        Q, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    else:
        Q = np.eye(4, dtype=np.float64)

    H = (Q * eigs) @ Q.T
    H = 0.5 * (H + H.T)
    g = Q @ g_eig
    v_min = Q[:, 0]
    assert abs(float(np.dot(g, v_min))) < 1e-14

    tr_radius = 2.0
    # Analytic global minimum of q(p) = g^T p + 0.5 p^T H p on ||p|| <= Delta:
    # lam* = -eigs[0] = 2.0, y_rest = [0, -g_i / (eigs[i] + 2)], tau^2 = Delta^2 - ||y_rest||^2
    lam_star = -eigs[0]
    y_rest = np.array([0.0, -g_eig[1] / (eigs[1] + lam_star), -g_eig[2] / (eigs[2] + lam_star), -g_eig[3] / (eigs[3] + lam_star)])
    tau = np.sqrt(tr_radius**2 - float(np.dot(y_rest, y_rest)))
    y_opt = y_rest.copy()
    y_opt[0] = tau
    q_exact = float(np.dot(g_eig, y_opt) + 0.5 * np.sum(eigs * y_opt**2))

    # Compare against SciPy with tight k_hard (note: SciPy 1.15's own
    # IterativeSubproblem can stall on k_hard=1e-12 in the hard case, so we
    # verify our JAX solver against the closed-form analytic optimum q_exact
    # and require it to be at least as good as SciPy).
    sub_scipy = ScipyIterativeSubproblem(
        np.zeros(4), lambda _x: 0.0, lambda _x: g, lambda _x: H, k_easy=1e-12, k_hard=1e-12
    )
    p_scipy, _hb_scipy = sub_scipy.solve(tr_radius)
    q_scipy = float(g @ p_scipy + 0.5 * p_scipy @ (H @ p_scipy))

    # 1) Moré-Sorensen + automatic fallback with tight k_hard
    p_jax, hb_jax = solve_trust_subproblem_jax(
        g,
        jnp.asarray(H, dtype=jnp.float64),
        tr_radius,
        k_easy=1e-12,
        k_hard=1e-12,
        max_subproblem_iter=20,
    )
    q_jax = float(g @ p_jax + 0.5 * p_jax @ (H @ p_jax))
    assert hb_jax is True
    assert abs(np.linalg.norm(p_jax) - tr_radius) < 1e-10
    assert abs(q_jax - q_exact) < 1e-10
    assert q_jax <= q_scipy + 1e-10

    # 2) Pure Moré-Sorensen with enough iterations (no fallback needed)
    p_ms, hb_ms = solve_trust_subproblem_jax(
        g,
        jnp.asarray(H, dtype=jnp.float64),
        tr_radius,
        k_easy=1e-12,
        k_hard=1e-12,
        max_subproblem_iter=80,
    )
    q_ms = float(g @ p_ms + 0.5 * p_ms @ (H @ p_ms))
    assert hb_ms is True
    assert abs(np.linalg.norm(p_ms) - tr_radius) < 1e-10
    assert abs(q_ms - q_exact) < 1e-10
    assert q_ms <= q_scipy + 1e-10

    # 3) Direct eigh fallback (e.g. forced via max_subproblem_iter=1)
    p_fb, hb_fb = solve_trust_subproblem_jax(
        g,
        jnp.asarray(H, dtype=jnp.float64),
        tr_radius,
        k_easy=1e-12,
        k_hard=1e-12,
        max_subproblem_iter=1,
    )
    q_fb = float(g @ p_fb + 0.5 * p_fb @ (H @ p_fb))
    assert hb_fb is True
    assert abs(np.linalg.norm(p_fb) - tr_radius) < 1e-12
    assert abs(q_fb - q_exact) < 1e-12
    assert q_fb <= q_scipy + 1e-10


def test_hard_case_degenerate_and_exact_saddle_outer_loop():
    """Outer minimization starting directly at a hard-case saddle point."""
    rng = np.random.default_rng(99)
    Q, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    # In eigen-coordinates u = Q^T x:
    # f(u) = -u0^2 + 0.25*u0^4 + 0.5*(u1 - 1)^2 + 1.5*(u2 + 0.5)^2 + 2.0*(u3 - 0.3)^2
    # At x0 = 0: g(x0) = Q @ [0, -1, 1.5, -1.2], H(x0) = Q diag(-2, 1, 3, 4) Q^T
    # => exact hard case at iteration 0 (g^T v_min == 0)!
    # Global minima at u = [+-sqrt(2), 1.0, -0.5, 0.3], f* = -1.0.
    def fg(x: np.ndarray) -> tuple[float, np.ndarray]:
        u = Q.T @ x
        val = (
            -(u[0] ** 2)
            + 0.25 * (u[0] ** 4)
            + 0.5 * (u[1] - 1.0) ** 2
            + 1.5 * (u[2] + 0.5) ** 2
            + 2.0 * (u[3] - 0.3) ** 2
        )
        gu = np.array(
            [
                -2.0 * u[0] + u[0] ** 3,
                u[1] - 1.0,
                3.0 * (u[2] + 0.5),
                4.0 * (u[3] - 0.3),
            ],
            dtype=np.float64,
        )
        return float(val), Q @ gu

    def hess(x: np.ndarray) -> jax.Array:
        u = Q.T @ x
        diag = np.array([-2.0 + 3.0 * u[0] ** 2, 1.0, 3.0, 4.0], dtype=np.float64)
        H = (Q * diag) @ Q.T
        return jnp.asarray(0.5 * (H + H.T), dtype=jnp.float64)

    res_jax = minimize_trust_exact_jax(fg, np.zeros(4), hess, gtol=1e-12)
    res_scipy = scipy.optimize.minimize(
        fg,
        np.zeros(4),
        method="trust-exact",
        jac=True,
        hess=lambda z: np.asarray(hess(z)),
        options={"gtol": 1e-12},
    )

    assert res_jax.success is True
    assert abs(res_jax.fun - (-1.0)) < 1e-12
    assert abs(res_jax.fun - res_scipy.fun) < 1e-12
    u_jax = Q.T @ res_jax.x
    assert abs(abs(u_jax[0]) - np.sqrt(2.0)) < 1e-10
    assert np.linalg.norm(u_jax[1:] - np.array([1.0, -0.5, 0.3])) < 1e-10

    # Also test exact saddle point (g == 0, H indefinite, degenerate bottom eigenvalue)
    H_deg = np.diag([-3.0, -3.0, 2.0, 4.0])
    p_sad, hb_sad = solve_trust_subproblem_jax(
        np.zeros(4), jnp.asarray(H_deg), 1.5, k_hard=1e-10
    )
    q_sad = float(0.5 * p_sad @ (H_deg @ p_sad))
    assert hb_sad is True
    assert abs(np.linalg.norm(p_sad) - 1.5) < 1e-10
    assert abs(q_sad - (0.5 * (-3.0) * 1.5**2)) < 1e-10

    # And singular PSD matrix with g == 0 should NOT jump along null vector
    H_psd = np.diag([0.0, 1.0, 2.0])
    p_psd, hb_psd, q_psd, ok_psd = _eigh_subproblem_fallback(
        jnp.asarray(H_psd), jnp.zeros(3), jnp.asarray(1.0)
    )
    assert bool(ok_psd) is True
    assert bool(hb_psd) is False
    assert np.linalg.norm(np.asarray(p_psd)) == 0.0
    assert float(q_psd) == 0.0


# ---------------------------------------------------------------------------
# 4. Ill-conditioned Poisson-like NLL (n = 50, cond = 1e8)
# ---------------------------------------------------------------------------


def test_ill_conditioned_poisson_nll_50d():
    fg, hess_jax, hess_np, x0 = _make_ill_conditioned_poisson(n=50, cond=1e8, seed=42)

    res_jax = minimize_trust_exact_jax(
        fg,
        x0,
        hess_jax,
        gtol=1e-10,
        initial_trust_radius=1.0,
        max_trust_radius=1000.0,
    )
    res_scipy = scipy.optimize.minimize(
        fg,
        x0,
        method="trust-exact",
        jac=True,
        hess=hess_np,
        options={"gtol": 1e-10, "initial_trust_radius": 1.0, "max_trust_radius": 1000.0},
    )

    assert res_jax.success is True
    assert res_jax.status == 0
    assert res_scipy.success is True
    assert float(np.linalg.norm(res_jax.jac)) < 1e-10
    assert res_jax.optimality < 1e-10
    assert np.linalg.norm(res_jax.x - res_scipy.x) < 1e-9
    assert abs(res_jax.fun - res_scipy.fun) < 1e-12


# ---------------------------------------------------------------------------
# 5. Non-finite trial step handling & non-finite Hessian guard
# ---------------------------------------------------------------------------


def test_nonfinite_barrier_trial_step_recovery():
    """Objective returns +inf / NaN outside a barrier; must shrink radius and converge."""
    # f(x) = 0.5*(x0 - 1)^2 + 2*exp(-0.5*x0^2) + 0.5*(x1 + 0.5)^2 for -5 < x0 < 1.8.
    # At x0 = [0, 0]: f'(0) = -1, f''(0) = 1 - 2 = -1 < 0 (indefinite!), so with
    # initial_trust_radius = 5.0 the very first trial step shoots past x0 = 1.8
    # and hits the non-finite barrier (returning +inf and NaN gradient).
    nonfinite_hits = 0

    def fg_inf(x: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal nonfinite_hits
        if x[0] >= 1.8 or x[0] <= -5.0:
            nonfinite_hits += 1
            return float("inf"), np.array([np.nan, np.nan], dtype=np.float64)
        val = (
            0.5 * (x[0] - 1.0) ** 2
            + 2.0 * np.exp(-0.5 * x[0] ** 2)
            + 0.5 * (x[1] + 0.5) ** 2
        )
        g0 = (x[0] - 1.0) - 2.0 * x[0] * np.exp(-0.5 * x[0] ** 2)
        g1 = x[1] + 0.5
        return float(val), np.array([g0, g1], dtype=np.float64)

    def hess_inf(x: np.ndarray) -> jax.Array:
        h00 = 1.0 - 2.0 * (1.0 - x[0] ** 2) * np.exp(-0.5 * x[0] ** 2)
        return jnp.asarray([[h00, 0.0], [0.0, 1.0]], dtype=jnp.float64)

    res = minimize_trust_exact_jax(
        fg_inf,
        np.array([0.0, 0.0], dtype=np.float64),
        hess_inf,
        gtol=1e-10,
        initial_trust_radius=5.0,
        max_trust_radius=100.0,
    )

    assert nonfinite_hits >= 1  # confirms we actually hit the inf/NaN barrier and recovered
    assert res.success is True
    assert res.status == 0
    assert np.all(np.isfinite(res.x))
    assert res.x[0] < 1.8
    assert float(np.linalg.norm(res.jac)) < 1e-10


def test_nonfinite_hessian_fails_cleanly():
    def fg(x: np.ndarray) -> tuple[float, np.ndarray]:
        return float(0.5 * np.dot(x, x)), x.copy()

    def bad_hess(_x: np.ndarray) -> jax.Array:
        return jnp.array([[1.0, np.nan], [np.nan, 1.0]], dtype=jnp.float64)

    res = minimize_trust_exact_jax(fg, np.array([1.0, 2.0]), bad_hess)
    assert res.success is False
    assert res.status == 2
    assert "non-finite" in res.message.lower()


# ---------------------------------------------------------------------------
# 6. Callback invocation & early-stopping exception propagation
# ---------------------------------------------------------------------------


def test_callback_ndarray_and_exception_propagation():
    visited: list[np.ndarray] = []

    class EarlyStopError(RuntimeError):
        pass

    def cb(xk: np.ndarray) -> None:
        assert isinstance(xk, np.ndarray)
        visited.append(xk.copy())
        if len(visited) == 3:
            raise EarlyStopError("stopped at iter 3")

    with pytest.raises(EarlyStopError, match="stopped at iter 3"):
        minimize_trust_exact_jax(
            _rosenbrock_fg,
            np.array([-1.2, 1.0]),
            lambda z: jnp.asarray(_rosenbrock_hess(z)),
            callback=cb,
        )
    assert len(visited) == 3

    # Also verify StopIteration propagates cleanly
    def cb_stop(_xk: np.ndarray) -> None:
        raise StopIteration("halt")

    with pytest.raises(StopIteration, match="halt"):
        minimize_trust_exact_jax(
            _rosenbrock_fg,
            np.array([-1.2, 1.0]),
            lambda z: jnp.asarray(_rosenbrock_hess(z)),
            callback=cb_stop,
        )


def test_callback_fitter_callback_protocol():
    """Verify compatibility with rabbit_jax.fitter._FitterCallback (intermediate_result)."""
    x0 = np.array([-1.2, 1.0], dtype=np.float64)
    cb = _FitterCallback(x0, early_stopping=50)

    res = minimize_trust_exact_jax(
        _rosenbrock_fg,
        x0,
        lambda z: jnp.asarray(_rosenbrock_hess(z)),
        gtol=1e-10,
        callback=cb,
    )
    assert res.success is True
    assert cb.iiter == res.nit
    assert len(cb.loss_history) == res.nit
    assert np.all(np.isfinite(cb.loss_history))
    assert np.linalg.norm(cb.xval - res.x) < 1e-12

    # Verify _FitterCallback early stopping raises ValueError on stalled objective
    def flat_stalled_fg(x: np.ndarray) -> tuple[float, np.ndarray]:
        # Tiny gradient, constant loss -> rejected steps keep loss flat
        return 1.0, np.array([1.0, 1.0], dtype=np.float64)

    cb_stall = _FitterCallback(np.zeros(2), early_stopping=3)
    with pytest.raises(ValueError, match="early stopping"):
        minimize_trust_exact_jax(
            flat_stalled_fg,
            np.zeros(2),
            lambda _z: jnp.eye(2, dtype=jnp.float64),
            gtol=1e-10,
            callback=cb_stall,
        )
    assert cb_stall.stopped_early is True


# ---------------------------------------------------------------------------
# 7. Both jax.Array and np.ndarray Hessians, plus edge cases
# ---------------------------------------------------------------------------


def test_accepts_both_jax_array_and_numpy_hessian():
    x0 = np.array([-1.2, 1.0], dtype=np.float64)

    res_jax_h = minimize_trust_exact_jax(
        _rosenbrock_fg,
        x0,
        lambda z: jnp.asarray(_rosenbrock_hess(z), dtype=jnp.float64),
        gtol=1e-10,
    )
    res_np_h = minimize_trust_exact_jax(
        _rosenbrock_fg,
        x0,
        _rosenbrock_hess,
        gtol=1e-10,
    )

    assert res_jax_h.success is True
    assert res_np_h.success is True
    assert res_jax_h.nit == res_np_h.nit
    assert np.allclose(res_jax_h.x, res_np_h.x, rtol=0.0, atol=1e-13)
    assert res_jax_h.hess is None  # kept strictly on device


def test_edge_cases_1d_already_converged_maxiter_and_huge_offset():
    # 1D problem with huge constant offset 1e10 (verifies zero fun cancellation)
    offset = 1e10

    def fg_1d(x: np.ndarray) -> tuple[float, np.ndarray]:
        return float(offset + 0.5 * (x[0] - 3.0) ** 2), np.array([x[0] - 3.0])

    res_1d = minimize_trust_exact_jax(
        fg_1d,
        np.array([2.999999]),
        lambda _z: jnp.array([[1.0]], dtype=jnp.float64),
        gtol=1e-12,
    )
    assert res_1d.success is True
    assert res_1d.status == 0
    assert abs(res_1d.x[0] - 3.0) < 1e-12

    # Already converged at x0
    res_zero = minimize_trust_exact_jax(
        fg_1d,
        np.array([3.0]),
        lambda _z: jnp.array([[1.0]], dtype=jnp.float64),
        gtol=1e-8,
    )
    assert res_zero.success is True
    assert res_zero.status == 0
    assert res_zero.nit == 0
    assert res_zero.nhev == 0

    # maxiter reached -> status=1
    res_max = minimize_trust_exact_jax(
        _rosenbrock_fg,
        np.array([-1.2, 1.0]),
        lambda z: jnp.asarray(_rosenbrock_hess(z)),
        gtol=1e-12,
        maxiter=2,
    )
    assert res_max.success is False
    assert res_max.status == 1
    assert res_max.nit == 2


def test_jit_compiles_once_per_dimension():
    """Verify JIT-compiled GPU kernels compile once for a fixed n (zero recompilations)."""
    from rabbit_jax.gpu_trust_exact import (
        _gershgorin_and_metadata,
        _shifted_cholesky_newton_step,
        _try_cholesky_factor,
    )

    # Use a unique dimension n=7 not used by other tests
    n = 7
    x0 = np.zeros(n, dtype=np.float64)
    c_meta_0 = _gershgorin_and_metadata._cache_size()
    c_chol_0 = _try_cholesky_factor._cache_size()
    c_step_0 = _shifted_cholesky_newton_step._cache_size()

    res = minimize_trust_exact_jax(
        _rosenbrock_fg,
        x0,
        lambda z: jnp.asarray(_rosenbrock_hess(z), dtype=jnp.float64),
        gtol=1e-10,
    )
    assert res.success is True
    assert res.nit > 10
    assert _gershgorin_and_metadata._cache_size() - c_meta_0 == 1
    assert _try_cholesky_factor._cache_size() - c_chol_0 == 1
    assert _shifted_cholesky_newton_step._cache_size() - c_step_0 == 1


def test_hessian_reuse_reduces_nhev_with_exact_convergence():
    """Safeguarded chord/SR1 Hessian reuse cuts nhev while matching exact Newton to <= 1e-10."""
    fg, hess_jax, _hess_np, x0 = _make_ill_conditioned_poisson(n=50, cond=1e8, seed=42)

    res_exact = minimize_trust_exact_jax(
        fg,
        x0,
        hess_jax,
        gtol=1e-10,
        initial_trust_radius=1.0,
        max_trust_radius=1000.0,
        max_hess_reuse=0,
    )
    res_reuse = minimize_trust_exact_jax(
        fg,
        x0,
        hess_jax,
        gtol=1e-10,
        initial_trust_radius=1.0,
        max_trust_radius=1000.0,
        max_hess_reuse=3,
    )

    assert res_exact.success is True
    assert res_reuse.success is True
    assert res_reuse.nhev < res_exact.nhev, (
        f"Expected Hessian reuse to cut nhev: reuse={res_reuse.nhev} vs exact={res_exact.nhev}"
    )
    assert float(np.linalg.norm(res_reuse.jac)) < 1e-10
    assert abs(res_reuse.fun - res_exact.fun) < 1e-12
    assert float(np.linalg.norm(res_reuse.x - res_exact.x)) < 1e-10

