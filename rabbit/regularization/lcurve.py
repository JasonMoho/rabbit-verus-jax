"""Pure-JAX FP64 L-curve curvature, scan, and optimization (1:1 with upstream `rabbit/regularization/lcurve.py`)."""

from __future__ import annotations

import logging
from typing import Any, Optional

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from scipy import optimize as sp_optimize

logger = logging.getLogger(__name__)


def _compute_curvature_jax(fitter: Any, tau_val: Optional[float] = None) -> jax.Array:
    """Compute exact L-curve curvature Eq. (4.3) of JINST 7 (2012) T10003 in pure FP64 JAX."""
    if not getattr(fitter, "regularizers", None):
        raise RuntimeError(
            "L-curve curvature requires at least one regularizer (-r/--regularization)."
        )
    if not getattr(fitter, "_regularizers_armed", False):
        fitter.arm_regularizers()

    nobs_j, lognobs_j, varnobs_j, x0_j, beta0_j, mt = fitter._current_args()
    tau_j = jnp.asarray(fitter.tau if tau_val is None else float(tau_val), dtype=fitter.dtype)
    x_full_base = jnp.asarray(fitter.x, dtype=fitter.dtype)

    active_idx = np.where(~np.asarray(fitter.frozen_mask, dtype=bool))[0]
    if active_idx.size == 0:
        return jnp.asarray(0.0, dtype=fitter.dtype)
    active_idx_j = jnp.asarray(active_idx, dtype=jnp.int32)
    x_act0 = x_full_base[active_idx_j]

    needs_obs = fitter._regularizers_need_observables()

    def _expand_x(x_act: jax.Array) -> jax.Array:
        return x_full_base.at[active_idx_j].set(x_act)

    def _lx_and_ly_raw(x_act: jax.Array) -> tuple[jax.Array, jax.Array]:
        xv = _expand_x(x_act)
        x_phys = fitter._to_physical_x(xv)
        norm_full = fitter._expected_norm_jax(xv, mt, full=needs_obs)
        nexp_full = jnp.sum(norm_full, axis=-1)
        if fitter.bbstat.enabled:
            nexp_p, _, beta = fitter.bbstat.profile_and_apply(
                nexp_full,
                norm_full,
                nobs_j,
                varnobs_j,
                lognobs_j,
                profile=True,
                full=needs_obs,
                add_ubeta=False,
                beta0=beta0_j,
            )
            lbeta = (
                fitter.bbstat.lbeta(beta, full_nll=False, beta0=beta0_j)
                if beta is not None
                else jnp.asarray(0.0, dtype=fitter.dtype)
            )
            if lbeta is None:
                lbeta = jnp.asarray(0.0, dtype=fitter.dtype)
        else:
            nexp_p = nexp_full
            lbeta = jnp.asarray(0.0, dtype=fitter.dtype)

        ln = fitter._data_nll_scalar(nexp_p[: fitter.nbins], nobs_j, varnobs_j)
        from rabbit_jax import _verified_kernels as _vk

        lc = _vk.gaussian_constraint_nll(x_phys, x0_j, fitter.cw)
        lx_raw = ln + lc + lbeta

        pen_sum = jnp.asarray(0.0, dtype=fitter.dtype)
        for reg in fitter.regularizers:
            obs_arg = nexp_p if getattr(reg, "needs_observables", True) else None
            pen_sum = pen_sum + reg.compute_nll_penalty(x_phys, obs_arg)
        return lx_raw, pen_sum

    def _nll_fn(x_act: jax.Array, tv: jax.Array) -> jax.Array:
        lx_r, ly_r = _lx_and_ly_raw(x_act)
        return lx_r + jnp.exp(2.0 * tv) * ly_r

    def _lx_fn(x_act: jax.Array) -> jax.Array:
        lx_r, _ = _lx_and_ly_raw(x_act)
        return jnp.log(jnp.maximum(lx_r, jnp.asarray(1e-300, dtype=fitter.dtype)))

    def _ly_fn(x_act: jax.Array) -> jax.Array:
        _, ly_r = _lx_and_ly_raw(x_act)
        return jnp.log(jnp.maximum(ly_r, jnp.asarray(1e-300, dtype=fitter.dtype)))

    grad_nll_x = jax.grad(_nll_fn, argnums=0)
    hess_nll_xx = jax.jacfwd(grad_nll_x, argnums=0)
    grad_nll_xt = jax.jacfwd(grad_nll_x, argnums=1)

    def _dxdtau_fn(tv: jax.Array) -> jax.Array:
        h = hess_nll_xx(x_act0, tv)
        h_sym = 0.5 * (h + h.T)
        gt = grad_nll_xt(x_act0, tv)
        return jnp.linalg.solve(h_sym, -gt)

    dxdtau, d2xdtau2 = jax.jvp(
        _dxdtau_fn,
        (tau_j,),
        (jnp.asarray(1.0, dtype=fitter.dtype),),
    )

    pdLxpdx = jax.grad(_lx_fn)(x_act0)
    pdLypdx = jax.grad(_ly_fn)(x_act0)
    pd2Lxpdx2 = jax.jacfwd(jax.grad(_lx_fn))(x_act0)
    pd2Lypdx2 = jax.jacfwd(jax.grad(_ly_fn))(x_act0)

    dLxdtau = jnp.dot(pdLxpdx, dxdtau)
    dLydtau = jnp.dot(pdLypdx, dxdtau)

    d2Lxdtau2 = jnp.dot(dxdtau, pd2Lxpdx2 @ dxdtau) + jnp.dot(pdLxpdx, d2xdtau2)
    d2Lydtau2 = jnp.dot(dxdtau, pd2Lypdx2 @ dxdtau) + jnp.dot(pdLypdx, d2xdtau2)

    denom = jnp.power(jnp.square(dLxdtau) + jnp.square(dLydtau), 1.5)
    curvature = (d2Lydtau2 * dLxdtau - d2Lxdtau2 * dLydtau) / jnp.where(
        denom > 0.0, denom, jnp.asarray(1.0, dtype=fitter.dtype)
    )
    return curvature


def compute_curvature(fitter: Any, tau: Optional[float] = None) -> float:
    """Evaluate the L-curve curvature at the current fit minimum (returns Python float)."""
    return float(_compute_curvature_jax(fitter, tau_val=tau))


def l_curve_scan_tau(
    fitter: Any,
    min: float = 1.7,
    max: float = 2.1,
    step: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """Scan L-curve curvature over `np.arange(min, max, step)` and restore `fitter.tau`."""
    tau0 = float(fitter.tau)
    x_saved = fitter.x.copy()
    curvatures: list[float] = []
    tau_steps = np.arange(float(min), float(max), float(step), dtype=np.float64)

    try:
        for i, v in enumerate(tau_steps):
            logger.info(f"L-curve scan iteration {i} with tau = {v:.6g}")
            fitter.tau = float(v)
            fitter.minimize(no_hessian=True, no_edm=True)
            val = compute_curvature(fitter)
            curvatures.append(val)
            logger.info(f"  curvature = {val:.6g}")
    finally:
        fitter.tau = tau0
        fitter.x = x_saved

    return tau_steps, np.asarray(curvatures, dtype=np.float64)


def l_curve_optimize_tau(
    fitter: Any,
    *,
    tau_min: float = -4.0,
    tau_max: float = 4.0,
    n_grid: int = 9,
) -> tuple[float, float]:
    """Find `tau` maximizing L-curve curvature via coarse bracket + bounded Brent refinement.

    Leaves `fitter.tau` set to the optimal `tau` so the subsequent fit runs at that strength.
    """
    logger.info("Running L-curve tau optimization")
    x_init = fitter.x.copy()
    tau0 = float(fitter.tau)
    lo = min(float(tau_min), tau0 - 2.0)
    hi = max(float(tau_max), tau0 + 2.0)

    def _eval_curv(tv: float) -> float:
        fitter.tau = float(tv)
        fitter.minimize(no_hessian=True, no_edm=True)
        c = compute_curvature(fitter)
        return float(c) if np.isfinite(c) else -1e30

    # Coarse grid search to bracket the peak reliably (avoiding negative/flat tails)
    grid = np.linspace(lo, hi, int(max(5, n_grid)), dtype=np.float64)
    if not np.any(np.isclose(grid, tau0)):
        grid = np.sort(np.append(grid, tau0))

    vals = np.array([_eval_curv(float(t)) for t in grid], dtype=np.float64)
    best_idx = int(np.argmax(vals))
    b_lo = float(grid[max(0, best_idx - 1)])
    b_hi = float(grid[min(len(grid) - 1, best_idx + 1)])

    res = sp_optimize.minimize_scalar(
        lambda t: -_eval_curv(float(t)),
        bounds=(b_lo, b_hi),
        method="bounded",
        options={"xatol": 1e-3, "maxiter": 25},
    )
    cand_tau = float(res.x)
    cand_curv = float(-res.fun)
    if cand_curv >= float(vals[best_idx]) and np.isfinite(cand_curv):
        best_tau = cand_tau
        max_curvature = cand_curv
    else:
        best_tau = float(grid[best_idx])
        max_curvature = float(vals[best_idx])

    fitter.x = x_init
    fitter.tau = best_tau
    logger.info(
        f"L-curve optimization finished: best_tau = {best_tau:.6g}, max_curvature = {max_curvature:.6g}"
    )
    return best_tau, max_curvature


__all__ = [
    "compute_curvature",
    "l_curve_scan_tau",
    "l_curve_optimize_tau",
]
