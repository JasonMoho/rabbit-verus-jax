"""GPU-native Moré–Sorensen ``trust-exact`` minimizer in pure JAX FP64.

Implements Conn–Gould–Toint Algorithm 7.3.4 / Moré–Sorensen nearly-exact
trust-region minimization with all dense ``(n, n)`` linear algebra (diagonal
shifts, Cholesky factorizations, triangular solves, Gershgorin/norm bounds,
hard-case smallest-singular-vector estimation, and eigendecomposition fallback)
kept strictly on the JAX device.

Key design properties for large-scale fits (e.g. ``n = 6,885``, where a single
FP64 Hessian is ``379 MB``):

- Zero dense ``jnp.eye(n)`` allocations: ``H + lam * I`` is formed via
  ``H.at[diag_idx, diag_idx].set(h_diag + lam)`` reusing a pre-built ``int32``
  index vector.
- Zero host transfers of ``H`` or its Cholesky factor ``L`` when ``hess(z)``
  returns an on-device FP64 ``jax.Array``; only ``O(n)`` step vectors and
  control-flow scalars synchronize with the host.
- Lazy Hessian evaluation: rejected trial steps are judged solely by
  ``fun_and_grad(x + p)`` without evaluating ``hess(x + p)``, and the
  subproblem warm-starts its ``lambda_lb`` bracket across trust-radius shrinks.
- Exact GPU ``jnp.linalg.eigh`` (and Cauchy) fallback guarantees a valid
  descent step even if Moré–Sorensen hits ``max_subproblem_iter`` or encounters
  extreme ill-conditioning / exact hard cases.
- Stopping criterion matches SciPy ``trust-exact`` and TF ``tf-trust-exact``:
  ``||g||_2 < gtol`` (strict inequality so ``gtol=0.0`` escapes exact saddle
  points), while ``res.optimality`` reports ``||g||_inf`` matching
  ``JaxFitter.get_minimizer_record()``.

References
----------
.. [1] A.R. Conn, N.I. Gould, and P.L. Toint, "Trust-Region Methods",
       SIAM, pp. 169–200, 2000.
.. [2] J. Nocedal and S. Wright, "Numerical Optimization", 2nd ed.,
       Springer, pp. 83–91, 2006.
.. [3] J.J. Moré and D.C. Sorensen, "Computing a Trust Region Step",
       SIAM J. Sci. Stat. Comput., vol. 4(3), pp. 553–572, 1983.
"""

from __future__ import annotations

import inspect
import logging
import math
from types import SimpleNamespace
from typing import Any, Callable, Optional

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import jax.scipy.linalg as jla
import numpy as np

logger = logging.getLogger(__name__)

_EPS = float(np.finfo(np.float64).eps)
_UPDATE_COEFF = 0.01  # theta in Conn-Gould-Toint (7.3.14)
_MODEL_FAILURE_RTOL = 1e-12
_MAX_MODEL_SHRINKS = 20

_STATUS_MESSAGES = {
    0: "Optimization terminated successfully.",
    1: "Maximum number of iterations has been exceeded.",
    2: "Trust-region minimization stopped due to radius underflow or numerical stall.",
}


# ---------------------------------------------------------------------------
# JIT-compiled GPU FP64 linear algebra building blocks (fixed shapes per n)
# ---------------------------------------------------------------------------


@jax.jit
def _gershgorin_and_metadata(
    H: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute diagonal, Gershgorin bounds, matrix norms, and finiteness on device."""
    h_diag = jnp.diag(H)
    h_diag_abs = jnp.abs(h_diag)
    row_sums = jnp.sum(jnp.abs(H), axis=1)
    gersh_lb = jnp.min(h_diag + h_diag_abs - row_sums)
    gersh_ub = jnp.max(h_diag - h_diag_abs + row_sums)
    hess_inf = jnp.max(row_sums)
    hess_fro = jnp.sqrt(jnp.sum(H * H))
    h_diag_min = jnp.min(h_diag)
    is_finite = jnp.all(jnp.isfinite(H))
    return h_diag, gersh_lb, gersh_ub, hess_inf, hess_fro, h_diag_min, is_finite


@jax.jit
def _try_cholesky_factor(
    H: jax.Array,
    h_diag: jax.Array,
    diag_idx: jax.Array,
    lam: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Factorize ``H + lam * I = L L^T`` on device without allocating ``eye(n)``.

    JAX ``cho_factor`` never raises on non-PD inputs; it fills ``L`` with NaNs.
    Returns ``(L, is_pd)``.
    """
    H_shifted = H.at[diag_idx, diag_idx].set(h_diag + lam)
    L, _ = jla.cho_factor(H_shifted, lower=True)
    l_diag = jnp.diag(L)
    is_pd = jnp.all(jnp.isfinite(L)) & jnp.all(l_diag > 0.0)
    return L, is_pd


@jax.jit
def _shifted_cholesky_newton_step(
    H: jax.Array,
    L: jax.Array,
    g: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Given PD factor ``L`` of ``H + lam * I``, solve secular quantities on device.

    Computes:
      - ``p = -(L L^T)^{-1} g``
      - ``w = L^{-1} p`` (so ``d||p||/dlam = -||w||^2 / ||p||``)
      - ``pHp = p^T H p`` and ``gp = g^T p``
    """
    p = jla.cho_solve((L, True), -g)
    p_norm = jnp.linalg.norm(p)
    w = jla.solve_triangular(L, p, lower=True)
    w_norm = jnp.linalg.norm(w)
    Hp = H @ p
    pHp = jnp.dot(p, Hp)
    gp = jnp.dot(g, p)
    return p, p_norm, w_norm, pHp, gp


@jax.jit
def _hard_case_min_vec(L: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Estimate smallest singular value/vector ``(s_min, z_min)`` of ``L`` on device.

    Uses deterministic 2-vector block inverse iteration on ``L L^T`` with
    intermediate normalization after each triangular solve to prevent overflow
    when ``H + lam * I`` is near-singular. Two quasi-orthogonal irrational-phase
    starting vectors avoid accidental orthogonality to sparse, constant,
    alternating, or Hadamard eigenvectors.

    Returns ``(s_min, z_min)`` on device with ``||z_min||_2 = 1`` and
    ``s_min = ||L^T z_min||_2`` (upper bound on ``sigma_min(L)``).
    """
    n = L.shape[0]
    idx = jnp.arange(n, dtype=jnp.float64)
    alt = jnp.where((jnp.arange(n, dtype=jnp.int32) % 2) == 0, 1.0, -1.0)
    z0 = jnp.cos(1.618033988749895 * (idx + 1.0)) + 0.25 * alt
    z1 = jnp.sin(2.718281828459045 * (idx + 0.5)) + 0.25 / (idx + 1.0)

    z0 = z0 / jnp.maximum(jnp.linalg.norm(z0), 1e-300)
    z1 = z1 - jnp.dot(z0, z1) * z0
    z1_norm = jnp.linalg.norm(z1)
    z1 = jnp.where(z1_norm > 1e-12, z1 / jnp.maximum(z1_norm, 1e-300), z0)
    Z0 = jnp.stack([z0, z1], axis=1)  # (n, 2)

    def _inv_iter_step(_i: jax.Array, Z: jax.Array) -> jax.Array:
        U = jla.solve_triangular(L, Z, lower=True)
        U_norms = jnp.linalg.norm(U, axis=0, keepdims=True)
        U_ok = jnp.all(jnp.isfinite(U)) & jnp.all(U_norms > 0.0)
        U_unit = jnp.where(U_ok, U / jnp.maximum(U_norms, 1e-300), Z)

        V = jla.solve_triangular(L, U_unit, lower=True, trans="T")
        V_norms = jnp.linalg.norm(V, axis=0, keepdims=True)
        V_ok = jnp.all(jnp.isfinite(V)) & jnp.all(V_norms > 0.0)
        return jnp.where(U_ok & V_ok, V / jnp.maximum(V_norms, 1e-300), Z)

    Z = jax.lax.fori_loop(0, 10, _inv_iter_step, Z0)
    # L is strictly lower triangular (jax.scipy.linalg.cho_factor zeroes upper triangle)
    LTZ = L.T @ Z
    s_vals = jnp.linalg.norm(LTZ, axis=0)
    best = jnp.argmin(s_vals)
    s_min = s_vals[best]
    z_min = Z[:, best]
    z_min = z_min / jnp.maximum(jnp.linalg.norm(z_min), 1e-300)
    return s_min, z_min


@jax.jit
def _model_delta(H: jax.Array, g: jax.Array, p: jax.Array) -> jax.Array:
    """Quadratic model change ``q(p) = g^T p + 0.5 p^T H p`` (avoids ``fun`` cancellation)."""
    return jnp.dot(g, p) + 0.5 * jnp.dot(p, H @ p)


@jax.jit
def _hard_case_candidate(
    H: jax.Array,
    g: jax.Array,
    p: jax.Array,
    z_min: jax.Array,
    step_len: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Form ``p_hat = p + step_len * z_min`` and evaluate ``q(p_hat)`` on device."""
    p_hat = p + step_len * z_min
    return p_hat, _model_delta(H, g, p_hat)


@jax.jit
def _dot_pair(p: jax.Array, z: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return ``(p.p, p.z, z.z)`` on device."""
    return jnp.dot(p, p), jnp.dot(p, z), jnp.dot(z, z)


@jax.jit
def _secant_residual_stats(
    H: jax.Array,
    s: jax.Array,
    y: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute secant residual ``r = y - H @ s`` and scalar norms/inner product on device."""
    r = y - (H @ s)
    return r, jnp.linalg.norm(r), jnp.linalg.norm(y), jnp.linalg.norm(s), jnp.dot(r, s)


@jax.jit
def _sr1_hess_update(
    H: jax.Array,
    r: jax.Array,
    rs: jax.Array,
) -> jax.Array:
    """Apply symmetric rank-1 (SR1) Hessian update ``H + (r r^T) / (r^T s)`` on device."""
    H_new = H + jnp.outer(r, r) / rs
    return 0.5 * (H_new + H_new.T)


@jax.jit
def _eigh_subproblem_fallback(
    H: jax.Array,
    g: jax.Array,
    tr_radius: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Exact GPU eigendecomposition trust-region subproblem solver.

    Minimizes ``g^T p + 0.5 p^T H p`` subject to ``||p||_2 <= tr_radius``.
    Handles positive definite, singular PSD, indefinite, degenerate minimum
    eigenvalues, and exact/near hard cases cleanly without host transfers.

    Returns ``(p, hits_boundary, model_delta, ok)``.
    """
    d, V = jnp.linalg.eigh(H)  # sorted ascending: d[0] <= ... <= d[n-1]
    ok = jnp.all(jnp.isfinite(d)) & jnp.all(jnp.isfinite(V))
    g_hat = V.T @ g
    g_norm = jnp.linalg.norm(g_hat)
    d_min = d[0]
    d_scale = jnp.maximum(1.0, jnp.maximum(jnp.abs(d_min), jnp.abs(d[-1])))

    # 1. Interior unconstrained Newton solution (d_min > 0 and ||y|| <= tr_radius)
    safe_d_pos = jnp.where(d > 0.0, d, 1.0)
    y_interior = jnp.where(d > 0.0, -g_hat / safe_d_pos, 0.0)
    interior_norm = jnp.linalg.norm(y_interior)
    is_interior = (d_min > 0.0) & (interior_norm <= tr_radius) & jnp.isfinite(interior_norm)

    # 2. Hard-case check at lam_pole = max(0, -d_min)
    lam_pole = jnp.maximum(0.0, -d_min)
    eig_tol = 1e-12 * d_scale
    min_mask = (d - d_min) <= eig_tol
    g_min_norm = jnp.linalg.norm(jnp.where(min_mask, g_hat, 0.0))

    denom_pole = d + lam_pole
    safe_denom_pole = jnp.where(min_mask | (denom_pole <= 0.0), 1.0, denom_pole)
    y_orth = jnp.where(min_mask, 0.0, -g_hat / safe_denom_pole)
    y_orth_norm = jnp.linalg.norm(y_orth)
    is_hard_case = (
        (d_min <= 0.0)
        & (g_min_norm <= 1e-12 * jnp.maximum(1.0, g_norm))
        & (y_orth_norm <= tr_radius)
    )
    # Only move along minimum eigenvector if curvature is strictly negative (d_min < 0).
    # For d_min == 0 (flat PSD valley), y_orth is already an exact interior minimizer.
    tau_mag = jnp.where(
        d_min < 0.0,
        jnp.sqrt(jnp.maximum(0.0, tr_radius * tr_radius - y_orth_norm * y_orth_norm)),
        0.0,
    )
    tau_sign = jnp.where(g_hat[0] > 0.0, -1.0, 1.0)
    y_hard = y_orth.at[0].add(tau_sign * tau_mag)

    # 3. Easy / secular boundary case: solve ||y(lam)|| = tr_radius on (lam_pole, hi0]
    lo0 = lam_pole
    pad = jnp.maximum(1.0, 1e-6 * lam_pole)
    hi0 = lam_pole + g_norm / jnp.maximum(tr_radius, 1e-300) + pad
    lam0 = 0.5 * (lo0 + hi0)

    def _secular_step(
        _i: jax.Array, state: tuple[jax.Array, jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        lam, lo, hi = state
        denom = d + lam
        safe_denom = jnp.where(denom > 0.0, denom, 1.0)
        y = jnp.where(denom > 0.0, -g_hat / safe_denom, 0.0)
        y_norm = jnp.linalg.norm(y)

        lo_new = jnp.where(y_norm > tr_radius, lam, lo)
        hi_new = jnp.where(y_norm <= tr_radius, lam, hi)

        # Safeguarded Newton step on psi(lam) = 1/||y|| - 1/Delta
        w_sq = jnp.sum(jnp.where(denom > 0.0, (y * y) / safe_denom, 0.0))
        newton_valid = (
            (y_norm > 0.0)
            & (w_sq > 0.0)
            & jnp.isfinite(y_norm)
            & jnp.isfinite(w_sq)
        )
        lam_newton = lam + (y_norm * y_norm / jnp.maximum(w_sq, 1e-300)) * (
            (y_norm - tr_radius) / jnp.maximum(tr_radius, 1e-300)
        )
        in_bracket = newton_valid & (lam_newton > lo_new) & (lam_newton < hi_new)
        lam_mid = 0.5 * (lo_new + hi_new)
        lam_next = jnp.where(in_bracket, lam_newton, lam_mid)
        return lam_next, lo_new, hi_new

    lam_star, _, hi_star = jax.lax.fori_loop(0, 60, _secular_step, (lam0, lo0, hi0))
    lam_use = jnp.where(lam_star > lam_pole, lam_star, hi_star)
    denom_star = d + lam_use
    safe_denom_star = jnp.where(denom_star > 0.0, denom_star, 1.0)
    y_sec = jnp.where(denom_star > 0.0, -g_hat / safe_denom_star, 0.0)

    # Near-hard-case polish when g_min is tiny (~1e-13) and ||y_sec|| < tr_radius
    y_sec_norm = jnp.linalg.norm(y_sec)
    needs_polish = (d_min < 0.0) & (y_sec_norm < tr_radius * (1.0 - 1e-10))
    b_p = 2.0 * y_sec[0]
    c_p = y_sec_norm * y_sec_norm - tr_radius * tr_radius
    disc = jnp.sqrt(jnp.maximum(0.0, b_p * b_p - 4.0 * c_p))
    t_a = 0.5 * (-b_p + disc)
    t_b = 0.5 * (-b_p - disc)
    q_a = g_hat[0] * t_a + 0.5 * d[0] * (2.0 * y_sec[0] * t_a + t_a * t_a)
    q_b = g_hat[0] * t_b + 0.5 * d[0] * (2.0 * y_sec[0] * t_b + t_b * t_b)
    t_best = jnp.where(q_a <= q_b, t_a, t_b)
    y_sec_polished = jnp.where(needs_polish, y_sec.at[0].add(t_best), y_sec)

    y_boundary = jnp.where(is_hard_case, y_hard, y_sec_polished)
    y_final = jnp.where(is_interior, y_interior, y_boundary)
    p = V @ y_final
    q_val = jnp.dot(g_hat, y_final) + 0.5 * jnp.sum(d * y_final * y_final)
    hits_boundary = (~is_interior) & (~(is_hard_case & (d_min >= 0.0)))
    p_ok = ok & jnp.all(jnp.isfinite(p)) & jnp.isfinite(q_val)
    return p, hits_boundary, q_val, p_ok


@jax.jit
def _cauchy_step(
    H: jax.Array,
    g: jax.Array,
    tr_radius: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact Cauchy step along ``-g`` within ``tr_radius`` on device."""
    g_norm = jnp.linalg.norm(g)
    gHg = jnp.dot(g, H @ g)
    step_unconstrained = (g_norm * g_norm) / jnp.where(gHg > 0.0, gHg, 1.0)
    step_boundary = tr_radius / jnp.maximum(g_norm, 1e-300)
    t = jnp.where(
        g_norm > 0.0,
        jnp.where(gHg > 0.0, jnp.minimum(step_boundary, step_unconstrained), step_boundary),
        0.0,
    )
    p = -t * g
    q_val = -t * (g_norm * g_norm) + 0.5 * (t * t) * gHg
    hits_boundary = (g_norm > 0.0) & ((gHg <= 0.0) | (step_unconstrained >= step_boundary))
    return p, hits_boundary, q_val


# ---------------------------------------------------------------------------
# Pure Python scalar helpers
# ---------------------------------------------------------------------------


def _boundaries_intersections(
    p_norm_sq: float,
    p_dot_z: float,
    z_norm_sq: float,
    tr_radius: float,
) -> tuple[float, float]:
    """Numerically stable roots of ``||p + t z||^2 == tr_radius^2`` (sorted)."""
    a = z_norm_sq
    b = 2.0 * p_dot_z
    c = p_norm_sq - tr_radius * tr_radius
    disc = max(0.0, b * b - 4.0 * a * c)
    sqrt_disc = math.sqrt(disc)
    if a <= 0.0:
        return 0.0, 0.0
    aux = b + math.copysign(sqrt_disc, b)
    if aux == 0.0:
        r = math.sqrt(max(0.0, -c / a))
        return -r, r
    ta = -aux / (2.0 * a)
    tb = -2.0 * c / aux
    return (ta, tb) if ta <= tb else (tb, ta)


def _safeguarded_lambda(lambda_lb: float, lambda_ub: float) -> float:
    """Safeguarded midpoint in ``[lambda_lb, lambda_ub]`` (Conn–Gould–Toint 7.3.14)."""
    geom = math.sqrt(max(0.0, lambda_lb) * max(0.0, lambda_ub))
    lin = lambda_lb + _UPDATE_COEFF * (lambda_ub - lambda_lb)
    return max(geom, lin)


def _wrap_callback(callback: Optional[Callable[[Any], None]]) -> Optional[Callable[[np.ndarray, float, float], None]]:
    """Wrap user callback matching SciPy's ``_wrap_callback`` protocol.

    - If ``callback`` accepts a single parameter named ``intermediate_result``
      (e.g. ``_FitterCallback``), pass a ``SimpleNamespace(x=..., fun=...,
      trust_radius=..., tr_radius=...)`` via keyword ``intermediate_result=...``.
    - Otherwise pass ``np.copy(x)`` positionally (standard ``callback(xk)``).

    Exceptions raised by ``callback`` (including ``StopIteration`` or
    ``ValueError`` from early stopping) are allowed to propagate cleanly.
    """
    if callback is None:
        return None
    use_intermediate_result = False
    try:
        sig = inspect.signature(callback)
        if set(sig.parameters) == {"intermediate_result"}:
            use_intermediate_result = True
    except (TypeError, ValueError):
        use_intermediate_result = False

    if use_intermediate_result:
        def _call(x: np.ndarray, fun_val: float, tr_radius: float) -> None:
            res = SimpleNamespace(
                x=np.copy(x),
                fun=float(fun_val),
                trust_radius=float(tr_radius),
                tr_radius=float(tr_radius),
            )
            callback(intermediate_result=res)
        return _call

    def _call_vec(x: np.ndarray, _fun_val: float, _tr_radius: float) -> None:
        callback(np.copy(x))

    return _call_vec


# ---------------------------------------------------------------------------
# Subproblem solver
# ---------------------------------------------------------------------------


class TrustExactSubproblemJAX:
    """GPU-native Conn–Gould–Toint / Moré–Sorensen trust-region subproblem.

    Constructed once per accepted outer iterate ``x`` and reused across
    trust-radius reductions (warm-starting ``lambda_lb``).
    """

    def __init__(
        self,
        fun_val: float,
        jac: np.ndarray | jax.Array,
        hess: np.ndarray | jax.Array,
        *,
        diag_idx: Optional[jax.Array] = None,
        k_easy: float = 0.1,
        k_hard: float = 0.2,
        subproblem_tol: float = 1e-4,
        max_subproblem_iter: int = 20,
    ) -> None:
        self.fun = float(fun_val)
        # Preserve device residency if hess is already an FP64 jax.Array
        self._hess_from_host = not isinstance(hess, jax.Array)
        self._hess_host_ref: Optional[np.ndarray] = (
            np.asarray(hess, dtype=np.float64) if self._hess_from_host else None
        )
        if isinstance(hess, jax.Array) and hess.dtype == jnp.float64:
            self.hess: jax.Array = hess
        else:
            self.hess = jnp.asarray(hess, dtype=jnp.float64)

        if isinstance(jac, jax.Array) and jac.dtype == jnp.float64:
            self.jac: jax.Array = jac.reshape(-1)
        else:
            self.jac = jnp.asarray(jac, dtype=jnp.float64).reshape(-1)

        self.dimension = int(self.hess.shape[0])
        if self.hess.shape != (self.dimension, self.dimension):
            raise ValueError(f"Hessian must be square, got shape {self.hess.shape}")
        if self.jac.shape != (self.dimension,):
            raise ValueError(
                f"Gradient length {self.jac.shape[0]} does not match Hessian dimension {self.dimension}"
            )

        self.diag_idx = (
            diag_idx
            if diag_idx is not None
            else jnp.arange(self.dimension, dtype=jnp.int32)
        )
        self.k_easy = float(k_easy)
        self.k_hard = float(k_hard)
        self.subproblem_tol = float(subproblem_tol)
        self.max_subproblem_iter = int(max_subproblem_iter)

        self.jac_mag = float(jnp.linalg.norm(self.jac))

        (
            self.hess_diag,
            gersh_lb,
            gersh_ub,
            hess_inf,
            hess_fro,
            h_diag_min,
            hess_finite,
        ) = _gershgorin_and_metadata(self.hess)

        self.hess_gersh_lb = float(gersh_lb)
        self.hess_gersh_ub = float(gersh_ub)
        self.hess_inf = float(hess_inf)
        self.hess_fro = float(hess_fro)
        self.hess_diag_min = float(h_diag_min)
        self.hess_is_finite = bool(hess_finite)

        # Only treat gradient as identically zero near FP64 underflow (not
        # n * eps * ||H||_inf as in SciPy, which prematurely zeroes out valid
        # Newton steps on ill-conditioned Hessians with ||H||_inf ~ 1e8).
        self.close_to_zero = float(np.finfo(np.float64).tiny)

        # Warm-start state across shrinking tr_radius calls at the same x
        self.previous_tr_radius = -1.0
        self.lambda_lb: Optional[float] = None
        self.lambda_current: float = 0.0
        # Cached unshifted PD Cholesky factor L of H (at lam == 0.0) for zero-Cholesky chord reuse
        self._chol_zero: Optional[jax.Array] = None

    def update_gradient_chord(self, fun_val: float, jac: np.ndarray | jax.Array) -> None:
        """Reuse ``self.hess``, metadata, and cached ``_chol_zero`` with a new ``(fun, grad)``."""
        self.fun = float(fun_val)
        if isinstance(jac, jax.Array) and jac.dtype == jnp.float64:
            self.jac = jac.reshape(-1)
        else:
            self.jac = jnp.asarray(jac, dtype=jnp.float64).reshape(-1)
        self.jac_mag = float(jnp.linalg.norm(self.jac))
        self.previous_tr_radius = -1.0
        self.lambda_lb = None
        self.lambda_current = 0.0

    def _initial_values(self, tr_radius: float) -> tuple[float, float, float]:
        """Initial damping factor and bracket [lambda_lb, lambda_ub] (CGT sec. 7.3.8)."""
        hess_norm = min(self.hess_fro, self.hess_inf)
        lambda_ub = max(
            0.0,
            self.jac_mag / tr_radius + min(-self.hess_gersh_lb, hess_norm),
        )
        lambda_lb = max(
            0.0,
            -self.hess_diag_min,
            self.jac_mag / tr_radius - min(self.hess_gersh_ub, hess_norm),
        )

        if tr_radius < self.previous_tr_radius and self.lambda_lb is not None:
            lambda_lb = max(self.lambda_lb, lambda_lb)

        if lambda_ub < lambda_lb:
            lambda_ub = lambda_lb + max(1.0, 0.1 * lambda_lb)

        if lambda_lb == 0.0:
            lambda_initial = 0.0
        else:
            lambda_initial = _safeguarded_lambda(lambda_lb, lambda_ub)

        return lambda_initial, lambda_lb, lambda_ub

    def _solve_fallback(self, tr_radius: float) -> tuple[np.ndarray, bool, float]:
        """Exact GPU ``eigh`` fallback, cascading to Cauchy step if ``eigh`` fails."""
        tr_arr = jnp.asarray(tr_radius, dtype=jnp.float64)
        p_eigh, hb_eigh, q_eigh, ok_eigh = _eigh_subproblem_fallback(
            self.hess, self.jac, tr_arr
        )
        if bool(ok_eigh):
            return np.asarray(p_eigh, dtype=np.float64), bool(hb_eigh), float(-q_eigh)

        logger.warning(
            "GPU trust-exact eigh fallback failed; falling back to exact Cauchy step."
        )
        p_c, hb_c, q_c = _cauchy_step(self.hess, self.jac, tr_arr)
        return np.asarray(p_c, dtype=np.float64), bool(hb_c), float(-q_c)

    def solve(self, tr_radius: float) -> tuple[np.ndarray, bool, float]:
        """Solve the quadratic trust-region subproblem for ``tr_radius``.

        Returns ``(p_np, hits_boundary, predicted_reduction)`` where
        ``predicted_reduction = -(g^T p + 0.5 p^T H p)``.
        """
        if not self.hess_is_finite:
            raise ValueError("Hessian contains non-finite entries.")

        tr_radius = float(tr_radius)
        lambda_current, lambda_lb, lambda_ub = self._initial_values(tr_radius)
        n = self.dimension
        hits_boundary = True
        already_factorized = False
        niter = 0
        bracket_tol = min(self.subproblem_tol, 1e-10)

        p_dev: Optional[jax.Array] = None
        q_val: float = float("inf")
        L: Optional[jax.Array] = None
        factorized_ok = False
        converged = False

        while niter < self.max_subproblem_iter:
            if already_factorized:
                already_factorized = False
            elif lambda_current == 0.0 and self._chol_zero is not None:
                L = self._chol_zero
                factorized_ok = True
            else:
                L, is_pd = _try_cholesky_factor(
                    self.hess,
                    self.hess_diag,
                    self.diag_idx,
                    jnp.asarray(lambda_current, dtype=jnp.float64),
                )
                factorized_ok = bool(is_pd)
                if factorized_ok and lambda_current == 0.0:
                    self._chol_zero = L

            niter += 1

            if factorized_ok and self.jac_mag > self.close_to_zero:
                p_dev, p_norm_a, w_norm_a, pHp_a, gp_a = _shifted_cholesky_newton_step(
                    self.hess, L, self.jac
                )
                p_norm = float(p_norm_a)
                w_norm = float(w_norm_a)
                pHp = float(pHp_a)
                gp = float(gp_a)
                q_val = gp + 0.5 * pHp

                if not (math.isfinite(p_norm) and math.isfinite(q_val)):
                    break  # trigger eigh fallback

                # Fast interior Newton convergence (1 single Cholesky!)
                if p_norm <= tr_radius and lambda_current == 0.0:
                    hits_boundary = False
                    converged = True
                    break

                # Secular Newton step: Nocedal & Wright (4.44)
                if w_norm > 0.0 and math.isfinite(w_norm):
                    delta_lambda = (
                        (p_norm / w_norm) ** 2 * (p_norm - tr_radius) / tr_radius
                    )
                    lambda_new = max(lambda_current + delta_lambda, 0.0)
                else:
                    lambda_new = _safeguarded_lambda(lambda_lb, lambda_ub)

                if p_norm < tr_radius:
                    # Inside boundary with lambda > 0: hard-case territory
                    s_min_a, z_min = _hard_case_min_vec(L)
                    s_min = float(s_min_a)
                    p_sq_a, p_dot_z_a, z_sq_a = _dot_pair(p_dev, z_min)
                    ta, tb = _boundaries_intersections(
                        float(p_sq_a), float(p_dot_z_a), float(z_sq_a), tr_radius
                    )
                    # Smallest-magnitude root minimizes q(p + tau z) (Moré-Sorensen p. 6)
                    step_len = ta if abs(ta) < abs(tb) else tb

                    denom = pHp + lambda_current * (tr_radius * tr_radius)
                    if (
                        math.isfinite(s_min)
                        and denom > 0.0
                        and (step_len * step_len * s_min * s_min) <= self.k_hard * denom
                    ):
                        p_hat, q_hat_a = _hard_case_candidate(
                            self.hess,
                            self.jac,
                            p_dev,
                            z_min,
                            jnp.asarray(step_len, dtype=jnp.float64),
                        )
                        q_hat = float(q_hat_a)
                        # Explicit model-decrease guard (protects against imprecise s_min)
                        if math.isfinite(q_hat) and q_hat <= q_val:
                            p_dev = p_hat
                            q_val = q_hat
                            hits_boundary = True
                            converged = True
                            break

                    lambda_ub = lambda_current
                    if math.isfinite(s_min):
                        lambda_lb = max(lambda_lb, lambda_current - s_min * s_min)

                    # Refactorize at the Newton iterate (matching SciPy / TF exact.py)
                    L_try, is_pd_try = _try_cholesky_factor(
                        self.hess,
                        self.hess_diag,
                        self.diag_idx,
                        jnp.asarray(lambda_new, dtype=jnp.float64),
                    )
                    if bool(is_pd_try):
                        L = L_try
                        factorized_ok = True
                        lambda_current = lambda_new
                        already_factorized = True
                    else:
                        lambda_lb = max(lambda_lb, lambda_new)
                        if lambda_ub < lambda_lb:
                            lambda_ub = max(2.0 * lambda_lb, lambda_lb + 1.0)
                        lambda_current = _safeguarded_lambda(lambda_lb, lambda_ub)
                else:
                    # Outside boundary (p_norm >= tr_radius)
                    relative_error = abs(p_norm - tr_radius) / tr_radius
                    if relative_error <= self.k_easy:
                        hits_boundary = True
                        converged = True
                        break

                    lambda_lb = max(lambda_lb, lambda_current)
                    if lambda_new <= lambda_lb or lambda_new >= lambda_ub:
                        if lambda_new > lambda_ub:
                            lambda_ub = max(lambda_ub, 2.0 * lambda_new)
                        lambda_current = _safeguarded_lambda(lambda_lb, lambda_ub)
                    else:
                        lambda_current = lambda_new

            elif factorized_ok:
                # Successful factorization with ||g|| ~ 0
                if lambda_current == 0.0:
                    p_dev = jnp.zeros((n,), dtype=jnp.float64)
                    q_val = 0.0
                    hits_boundary = False
                    converged = True
                    break

                s_min_a, z_min = _hard_case_min_vec(L)
                s_min = float(s_min_a)
                # Choose sign so g^T (sign * z_min) <= 0
                gz = float(jnp.dot(self.jac, z_min))
                step_len = -tr_radius if gz > 0.0 else tr_radius

                if (
                    math.isfinite(s_min)
                    and (step_len * step_len * s_min * s_min)
                    <= self.k_hard * lambda_current * (tr_radius * tr_radius)
                ):
                    p_hat = jnp.asarray(step_len, dtype=jnp.float64) * z_min
                    q_hat = float(_model_delta(self.hess, self.jac, p_hat))
                    if math.isfinite(q_hat) and q_hat <= 0.0:
                        p_dev = p_hat
                        q_val = q_hat
                        hits_boundary = True
                        converged = True
                        break

                lambda_ub = lambda_current
                if math.isfinite(s_min):
                    lambda_lb = max(lambda_lb, lambda_current - s_min * s_min)
                lambda_current = _safeguarded_lambda(lambda_lb, lambda_ub)

            else:
                # Unsuccessful factorization: lambda_current < -lambda_min(H)
                lambda_lb = max(lambda_lb, lambda_current)
                if lambda_ub - lambda_lb <= bracket_tol * max(1.0, lambda_ub):
                    lambda_ub = 2.0 * lambda_ub + 1.0
                lambda_current = _safeguarded_lambda(lambda_lb, lambda_ub)

        self.lambda_lb = lambda_lb
        self.lambda_current = lambda_current
        self.previous_tr_radius = tr_radius

        if converged and p_dev is not None and math.isfinite(q_val):
            # Guard against returning a non-descent step when gradient is nonzero
            if q_val < 0.0 or (self.jac_mag <= self.close_to_zero and not hits_boundary):
                return np.asarray(p_dev, dtype=np.float64), hits_boundary, float(-q_val)

        # Fallback: exact GPU eigendecomposition (or Cauchy step if eigh fails)
        logger.debug(
            "GPU trust-exact Moré-Sorensen did not converge in %d iters "
            "(tr_radius=%.3g); invoking exact GPU eigh fallback.",
            niter,
            tr_radius,
        )
        return self._solve_fallback(tr_radius)


def solve_trust_subproblem_jax(
    g: np.ndarray | jax.Array,
    H: np.ndarray | jax.Array,
    tr_radius: float,
    *,
    k_easy: float = 0.1,
    k_hard: float = 0.2,
    subproblem_tol: float = 1e-4,
    max_subproblem_iter: int = 20,
) -> tuple[np.ndarray, bool]:
    """Standalone GPU-native trust-region subproblem solver.

    Minimizes ``g^T p + 0.5 p^T H p`` subject to ``||p||_2 <= tr_radius``.
    Returns ``(p, hits_boundary)``.
    """
    sub = TrustExactSubproblemJAX(
        0.0,
        g,
        H,
        k_easy=k_easy,
        k_hard=k_hard,
        subproblem_tol=subproblem_tol,
        max_subproblem_iter=max_subproblem_iter,
    )
    p, hits_boundary, _ = sub.solve(float(tr_radius))
    return p, hits_boundary


# ---------------------------------------------------------------------------
# Outer trust-region minimizer
# ---------------------------------------------------------------------------


def minimize_trust_exact_jax(
    fun_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    x0: np.ndarray,
    hess: Callable[[np.ndarray], jax.Array | np.ndarray],
    *,
    gtol: float = 1e-8,
    initial_trust_radius: float = 1.0,
    max_trust_radius: float = 1000.0,
    eta: float = 0.15,
    maxiter: Optional[int] = None,
    callback: Optional[Callable[[np.ndarray], None]] = None,
    subproblem_tol: float = 1e-4,
    max_subproblem_iter: int = 20,
    k_easy: float = 0.1,
    k_hard: float = 0.2,
    max_hess_reuse: int = 3,
) -> SimpleNamespace:
    """Minimize a scalar objective using GPU-native Moré–Sorensen ``trust-exact``.

    Parameters
    ----------
    fun_and_grad : callable
        ``x (np.ndarray) -> (fun: float, grad: np.ndarray)``.
    x0 : np.ndarray
        Initial parameter vector (1D FP64).
    hess : callable
        ``x (np.ndarray) -> jax.Array | np.ndarray`` of shape ``(n, n)``.
        When an FP64 ``jax.Array`` is returned, it stays strictly on device
        with zero host transfers.
    gtol : float, default 1e-8
        Gradient L2-norm termination threshold (``||g||_2 < gtol``), matching
        SciPy ``trust-exact`` and TF ``tf-trust-exact``.
    initial_trust_radius : float, default 1.0
        Initial trust-region radius.
    max_trust_radius : float, default 1000.0
        Maximum trust-region radius.
    eta : float, default 0.15
        Step acceptance ratio threshold (``0 <= eta < 0.25``).
    maxiter : int, optional
        Maximum outer iterations (default ``max(200 * n, 200)``).
    callback : callable, optional
        Invoked after each outer iteration. Supports both ``callback(xk)`` and
        SciPy's ``callback(intermediate_result=...)`` (e.g. ``_FitterCallback``).
        Exceptions raised by ``callback`` propagate cleanly.
    subproblem_tol : float, default 1e-4
        Bracket collapse safeguard tolerance for the secular solver.
    max_subproblem_iter : int, default 20
        Maximum Moré–Sorensen Cholesky iterations before invoking the exact GPU
        ``eigh`` fallback.
    k_easy : float, default 0.1
        Conn–Gould–Toint easy-case stopping tolerance.
    k_hard : float, default 0.2
        Conn–Gould–Toint hard-case stopping tolerance.

    Returns
    -------
    SimpleNamespace
        SciPy-compatible result with ``x``, ``fun``, ``jac``, ``hess``,
        ``success``, ``status`` (0=gtol reached, 1=maxiter reached,
        2=trust radius underflow / numerical stall), ``nit``, ``nfev``,
        ``njev``, ``nhev``, ``tr_radius``, ``optimality`` (``||g||_inf``),
        and ``message``.
    """
    if not (0.0 <= eta < 0.25):
        raise ValueError(f"invalid acceptance stringency eta={eta}; expected 0 <= eta < 0.25")
    if max_trust_radius <= 0.0:
        raise ValueError("max_trust_radius must be positive")
    if initial_trust_radius <= 0.0:
        raise ValueError("initial_trust_radius must be positive")
    if initial_trust_radius > max_trust_radius:
        raise ValueError("initial_trust_radius must be <= max_trust_radius")

    x = np.asarray(x0, dtype=np.float64).reshape(-1).copy()
    n = x.size
    if maxiter is None:
        maxiter = max(200 * n, 200)
    else:
        maxiter = int(maxiter)

    cb = _wrap_callback(callback)

    fun_val_raw, grad_raw = fun_and_grad(x)
    fun_val = float(fun_val_raw)
    grad = np.asarray(grad_raw, dtype=np.float64).reshape(-1).copy()
    nfev = 1
    njev = 1
    nhev = 0

    def _make_result(
        *,
        status: int,
        message: str,
        nit: int,
        tr_radius: float,
        subproblem: Optional[TrustExactSubproblemJAX],
    ) -> SimpleNamespace:
        opt_inf = (
            float(np.max(np.abs(grad)))
            if (grad.size > 0 and np.all(np.isfinite(grad)))
            else (0.0 if grad.size == 0 else float("inf"))
        )
        # Never copy a device jax.Array Hessian to host; only expose host np.ndarray
        hess_out: Optional[np.ndarray] = None
        if subproblem is not None and subproblem._hess_from_host:
            hess_out = subproblem._hess_host_ref
        return SimpleNamespace(
            x=x.copy(),
            fun=float(fun_val),
            jac=grad.copy(),
            hess=hess_out,
            success=(status == 0),
            status=int(status),
            nit=int(nit),
            nfev=int(nfev),
            njev=int(njev),
            nhev=int(nhev),
            tr_radius=float(tr_radius),
            optimality=opt_inf,
            message=str(message),
        )

    if n == 0:
        return _make_result(
            status=0,
            message=_STATUS_MESSAGES[0],
            nit=0,
            tr_radius=float(initial_trust_radius),
            subproblem=None,
        )

    if (not math.isfinite(fun_val)) or (not np.all(np.isfinite(grad))):
        return _make_result(
            status=2,
            message="Initial objective or gradient is non-finite.",
            nit=0,
            tr_radius=float(initial_trust_radius),
            subproblem=None,
        )

    jac_mag = float(np.linalg.norm(grad))
    trust_radius = float(initial_trust_radius)

    if jac_mag < gtol:
        return _make_result(
            status=0,
            message=_STATUS_MESSAGES[0],
            nit=0,
            tr_radius=trust_radius,
            subproblem=None,
        )

    max_hess_reuse = max(0, int(max_hess_reuse))
    diag_idx = jnp.arange(n, dtype=jnp.int32)
    sub: Optional[TrustExactSubproblemJAX] = None
    sub_is_reused = False
    reuse_streak = 0
    k = 0
    model_shrinks = 0
    floor_polish_steps = 0
    status = 1
    message = _STATUS_MESSAGES[1]

    while k < maxiter:
        # Lazily construct subproblem only when x has changed
        if sub is None:
            H_raw = hess(x)
            nhev += 1
            sub = TrustExactSubproblemJAX(
                fun_val,
                grad,
                H_raw,
                diag_idx=diag_idx,
                k_easy=k_easy,
                k_hard=k_hard,
                subproblem_tol=subproblem_tol,
                max_subproblem_iter=max_subproblem_iter,
            )
            sub_is_reused = False
            reuse_streak = 0
            if not sub.hess_is_finite:
                status = 2
                message = "Hessian contains non-finite values."
                break

        # Check trust-radius underflow before solving
        min_radius = max(1e-15 * max(1.0, float(np.linalg.norm(x))), 1e-30)
        if trust_radius < min_radius:
            if sub_is_reused:
                sub = None
                sub_is_reused = False
                reuse_streak = 0
                continue
            status = 2
            message = (
                f"Trust radius underflow ({trust_radius:.3e} < {min_radius:.3e})."
            )
            break

        try:
            p, hits_boundary, predicted_reduction = sub.solve(trust_radius)
        except (np.linalg.LinAlgError, ValueError) as exc:
            if sub_is_reused:
                sub = None
                sub_is_reused = False
                reuse_streak = 0
                continue
            status = 2
            message = f"Trust-region subproblem failed: {exc}"
            break

        if not (np.all(np.isfinite(p)) and math.isfinite(predicted_reduction)):
            if sub_is_reused:
                sub = None
                sub_is_reused = False
                reuse_streak = 0
                continue
            status = 2
            message = "Trust-region subproblem produced non-finite step."
            break

        if predicted_reduction <= 0.0:
            if sub_is_reused:
                sub = None
                sub_is_reused = False
                reuse_streak = 0
                continue
            noise = _MODEL_FAILURE_RTOL * max(abs(fun_val), 1.0)
            if trust_radius * jac_mag <= noise or model_shrinks >= _MAX_MODEL_SHRINKS:
                status = 2
                message = "A bad approximation caused failure to predict improvement."
                break
            model_shrinks += 1
            trust_radius *= 0.25
            continue

        model_shrinks = 0
        p_norm = float(np.linalg.norm(p))
        x_proposed = x + p

        # Evaluate proposed point (objective + gradient only; Hessian is lazy)
        fun_prop_raw, grad_prop_raw = fun_and_grad(x_proposed)
        fun_prop = float(fun_prop_raw)
        grad_prop = np.asarray(grad_prop_raw, dtype=np.float64).reshape(-1)
        nfev += 1
        njev += 1

        prop_finite = math.isfinite(fun_prop) and bool(np.all(np.isfinite(grad_prop)))
        grad_prop_mag = float(np.linalg.norm(grad_prop)) if prop_finite else math.inf
        used_floor_polish = False
        if not prop_finite:
            actual_reduction = -math.inf
            rho = -math.inf
        else:
            actual_reduction = fun_val - fun_prop
            # Near the FP64 objective floor (predicted_reduction < 100 * eps * |fun|),
            # actual_reduction = fun(x) - fun(x + p) suffers complete rounding
            # cancellation even when a pure PD interior Newton step halves ||g||
            # without increasing fun. Only allow floor polish with an EXACT Hessian.
            fun_floor = 100.0 * _EPS * max(1.0, abs(fun_val))
            fun_ulp_tol = 10.0 * _EPS * max(1.0, abs(fun_val))
            if (
                (not sub_is_reused)
                and (not hits_boundary)
                and predicted_reduction <= fun_floor
                and fun_prop <= fun_val + fun_ulp_tol
                and grad_prop_mag < 0.5 * jac_mag
            ):
                rho = 1.0
                used_floor_polish = True
            else:
                rho = actual_reduction / predicted_reduction
                if not math.isfinite(rho):
                    rho = -math.inf

        # If a reused/approximate Hessian produced a rejected step, immediately
        # refresh the exact FP64 Hessian at the current x before shrinking Delta.
        accepted = prop_finite and (rho > eta)
        if (not accepted) and sub_is_reused:
            sub = None
            sub_is_reused = False
            reuse_streak = 0
            continue

        # Trust-radius update (Conn-Gould-Toint / SciPy / TF base.py)
        if rho < 0.25:
            if (not prop_finite) and (not hits_boundary) and p_norm > 0.0:
                trust_radius = 0.25 * min(trust_radius, p_norm)
            else:
                trust_radius *= 0.25
        elif rho > 0.75 and hits_boundary:
            trust_radius = min(2.0 * trust_radius, max_trust_radius)

        if accepted:
            prev_grad = grad
            prev_jac_mag = jac_mag
            x = x_proposed
            fun_val = fun_prop
            grad = grad_prop.copy()
            jac_mag = grad_prop_mag

            if used_floor_polish:
                floor_polish_steps += 1
            else:
                floor_polish_steps = 0

            # Safeguarded Shamanskii chord / SR1 Hessian reuse on well-behaved PD steps:
            # only reuse when model fidelity (rho in [0.75, 1.25]), strict gradient
            # contraction, PD Cholesky factor, and exact secant residual all pass.
            # Never reuse when already converged or on floor-polish steps.
            reused_next = False
            if (
                max_hess_reuse > 0
                and reuse_streak < max_hess_reuse
                and (not used_floor_polish)
                and jac_mag >= gtol
                and 0.75 <= rho <= 1.25
                and grad_prop_mag < 0.85 * prev_jac_mag
                and sub._chol_zero is not None
            ):
                y_diff = grad - prev_grad
                r_vec, r_norm_a, y_norm_a, s_norm_a, rs_a = _secant_residual_stats(
                    sub.hess,
                    jnp.asarray(p, dtype=jnp.float64),
                    jnp.asarray(y_diff, dtype=jnp.float64),
                )
                r_norm = float(r_norm_a)
                y_norm = float(y_norm_a)
                s_norm = float(s_norm_a)
                rs = float(rs_a)
                rel_sec = r_norm / max(y_norm, 1e-12)
                if math.isfinite(rel_sec):
                    if rel_sec <= 0.12 and ((not hits_boundary) or rel_sec <= 1e-3):
                        # Pure Shamanskii chord reuse: keeps H AND cached Cholesky L!
                        sub.update_gradient_chord(fun_val, grad)
                        sub_is_reused = True
                        reuse_streak += 1
                        reused_next = True
                    elif (
                        rel_sec <= 0.35
                        and (not hits_boundary)
                        and reuse_streak < min(2, max_hess_reuse)
                        and abs(rs) >= 1e-6 * r_norm * s_norm
                    ):
                        # Safeguarded SR1 rank-1 update on device
                        H_sr1 = _sr1_hess_update(
                            sub.hess, r_vec, jnp.asarray(rs, dtype=jnp.float64)
                        )
                        sub_sr1 = TrustExactSubproblemJAX(
                            fun_val,
                            grad,
                            H_sr1,
                            diag_idx=diag_idx,
                            k_easy=k_easy,
                            k_hard=k_hard,
                            subproblem_tol=subproblem_tol,
                            max_subproblem_iter=max_subproblem_iter,
                        )
                        if sub_sr1.hess_is_finite and sub_sr1.hess_diag_min > 0.0:
                            sub = sub_sr1
                            sub_is_reused = True
                            reuse_streak += 1
                            reused_next = True

            if not reused_next:
                sub = None  # refresh exact FP64 Hessian at new x
                sub_is_reused = False
                reuse_streak = 0

        k += 1

        if cb is not None:
            cb(x, fun_val, trust_radius)

        if jac_mag < gtol:
            status = 0
            message = _STATUS_MESSAGES[0]
            break

        # Interior PD Newton step at the FP64 objective floor (exact Hessian only).
        if (
            accepted
            and used_floor_polish
            and floor_polish_steps >= 2
            and predicted_reduction <= 1e-12
        ):
            status = 0
            message = "Optimization converged to the FP64 objective floor (EDM <= 1e-12)."
            break

        # Rejected interior PD exact-Hessian step at the FP64 objective floor.
        if (
            (not accepted)
            and (not sub_is_reused)
            and prop_finite
            and (not hits_boundary)
            and predicted_reduction <= min(1e-12, 100.0 * _EPS * max(1.0, abs(fun_val)))
            and abs(fun_prop - fun_val) <= 100.0 * _EPS * max(1.0, abs(fun_val))
        ):
            status = 0
            message = "Optimization converged to the FP64 objective floor (EDM <= 1e-12)."
            break

        if (not accepted) and np.array_equal(x_proposed, x):
            status = 2
            message = "Numerical stall: proposed step is indistinguishable from current iterate."
            break
    else:
        status = 1
        message = _STATUS_MESSAGES[1]

    return _make_result(
        status=status,
        message=message,
        nit=k,
        tr_radius=trust_radius,
        subproblem=None if sub_is_reused else sub,
    )


__all__ = [
    "TrustExactSubproblemJAX",
    "minimize_trust_exact_jax",
    "solve_trust_subproblem_jax",
]
