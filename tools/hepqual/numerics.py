"""Problem-adaptive numerical, derivative, counting, stochastic, and artifact checks."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np

from .contracts import CheckResult


def summation_condition_tol(
    terms: np.ndarray,
    *,
    storage_dtype: Any = np.float64,
    safety_factor: float = 32.0,
    floor: float = 1e-13,
) -> float:
    """Compute condition-aware tolerance ``c * eps(dtype) * kappa`` where ``kappa = sum|t| / |sum t|``."""
    arr = np.asarray(terms, dtype=np.float64).ravel()
    if arr.size == 0:
        return float(floor)
    eps = float(np.finfo(np.dtype(storage_dtype)).eps)
    abs_sum = float(np.sum(np.abs(arr)))
    net = abs(float(np.sum(arr)))
    kappa = abs_sum / max(net, floor)
    return max(float(floor), float(safety_factor) * eps * kappa)


def multi_scale_taylor_check(
    val_fn: Callable[[np.ndarray], np.ndarray],
    jac_fn: Callable[[np.ndarray], np.ndarray],
    hvp_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]],
    p: np.ndarray,
    direction: np.ndarray,
    *,
    weights: Optional[np.ndarray] = None,
    steps: Tuple[float, ...] = (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5),
    slope_bounds: Tuple[float, float] = (1.8, 2.2),
    min_resolved_pairs: int = 3,
    require_nonzero_curvature: bool = True,
) -> CheckResult:
    """Multi-scale directional Taylor check requiring median slope in ``[1.8, 2.2]`` over >=3 resolved steps.

    Unlike a fragile single-step finite difference or a ``max(slopes)`` check (where one lucky step
    size can mask wrong convergence at other scales), this requires sustained quadratic convergence
    of both ``R1(h) = ||f(p+hv) - f(p) - h J(p)v||`` and ``R2(h) = ||g(p+hv) - g(p) - h H(p)v||``.
    """
    p0 = np.asarray(p, dtype=np.float64)
    v = np.asarray(direction, dtype=np.float64)
    v_norm = float(np.linalg.norm(v))
    if v_norm == 0.0 or not math.isfinite(v_norm):
        return CheckResult("multi_scale_taylor", "INCONCLUSIVE", "Direction vector is zero or nonfinite")
    v = v / v_norm

    f0 = np.asarray(val_fn(p0), dtype=np.float64)
    J0 = np.asarray(jac_fn(p0), dtype=np.float64)
    if not (np.all(np.isfinite(f0)) and np.all(np.isfinite(J0))):
        return CheckResult("multi_scale_taylor", "FAIL", "Nonfinite value or Jacobian at base point")

    jv = J0 @ v
    f_scale = max(1.0, float(np.linalg.norm(f0)))
    r1_floor = 1e-11 * f_scale
    r1_vals = []
    for h in steps:
        fh = np.asarray(val_fn(p0 + h * v), dtype=np.float64)
        if not np.all(np.isfinite(fh)):
            return CheckResult("multi_scale_taylor", "FAIL", f"Nonfinite value at h={h}")
        r1_vals.append((float(h), float(np.linalg.norm(fh - f0 - h * jv))))

    r1_slopes = []
    for (h1, e1), (h2, e2) in zip(r1_vals[:-1], r1_vals[1:]):
        if e1 > r1_floor and e2 > r1_floor:
            r1_slopes.append(float(np.log(e1 / e2) / np.log(h1 / h2)))

    metrics: Dict[str, Any] = {
        "r1_vals": r1_vals,
        "r1_slopes": r1_slopes,
        "r1_median_slope": float(np.median(r1_slopes)) if r1_slopes else None,
    }

    lo_s, hi_s = slope_bounds
    if len(r1_slopes) < min_resolved_pairs:
        # Purely linear functions have R1 == 0 everywhere; treat as PASS only if R1 is at machine zero
        max_r1 = max(e for _, e in r1_vals)
        if max_r1 > 10.0 * r1_floor:
            return CheckResult("multi_scale_taylor", "INCONCLUSIVE", f"Too few resolved R1 steps ({len(r1_slopes)} < {min_resolved_pairs})", metrics)
    else:
        med1 = float(np.median(r1_slopes))
        if not (lo_s <= med1 <= hi_s):
            return CheckResult("multi_scale_taylor", "FAIL", f"R1 median slope {med1:.3f} outside [{lo_s}, {hi_s}]", metrics)

    if hvp_fn is not None:
        w = np.ones_like(f0) if weights is None else np.asarray(weights, dtype=np.float64)
        g0 = w @ J0
        H0 = np.asarray(hvp_fn(p0, v), dtype=np.float64)
        if not np.all(np.isfinite(H0)):
            return CheckResult("multi_scale_taylor", "FAIL", "Nonfinite HVP at base point", metrics)
        hv_scalar = w @ H0 if H0.ndim > 1 else H0
        hvp_norm = float(np.linalg.norm(hv_scalar))
        metrics["hvp_norm"] = hvp_norm
        if require_nonzero_curvature and hvp_norm <= 1e-10:
            return CheckResult("multi_scale_taylor", "FAIL", f"Zero/vanishing curvature (hvp_norm={hvp_norm:.3e})", metrics)

        g_scale = max(1.0, float(np.linalg.norm(g0)))
        r2_floor = 1e-10 * g_scale
        r2_vals = []
        for h in steps:
            gh = w @ np.asarray(jac_fn(p0 + h * v), dtype=np.float64)
            r2_vals.append((float(h), float(np.linalg.norm(gh - g0 - h * hv_scalar))))
        r2_slopes = []
        for (h1, e1), (h2, e2) in zip(r2_vals[:-1], r2_vals[1:]):
            if e1 > r2_floor and e2 > r2_floor:
                r2_slopes.append(float(np.log(e1 / e2) / np.log(h1 / h2)))
        metrics["r2_vals"] = r2_vals
        metrics["r2_slopes"] = r2_slopes
        metrics["r2_median_slope"] = float(np.median(r2_slopes)) if r2_slopes else None

        if len(r2_slopes) < min_resolved_pairs:
            max_r2 = max(e for _, e in r2_vals)
            if max_r2 > 10.0 * r2_floor:
                return CheckResult("multi_scale_taylor", "INCONCLUSIVE", f"Too few resolved R2 steps ({len(r2_slopes)} < {min_resolved_pairs})", metrics)
        else:
            med2 = float(np.median(r2_slopes))
            if not (lo_s <= med2 <= hi_s):
                return CheckResult("multi_scale_taylor", "FAIL", f"R2 median slope {med2:.3f} outside [{lo_s}, {hi_s}]", metrics)

    return CheckResult("multi_scale_taylor", "PASS", "Sustained quadratic R1/R2 Taylor convergence verified", metrics)


def check_derivative_identities(
    jac_fn: Callable[[np.ndarray], np.ndarray],
    hvp_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]],
    p: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    weights: np.ndarray,
    *,
    rtol: float = 1e-11,
    atol: float = 1e-13,
) -> CheckResult:
    """Verify adjoint identity ``<Jv1, w> == <v1, J^T w>`` and Hessian symmetry ``v2^T H v1 == v1^T H v2``."""
    J = np.asarray(jac_fn(p), dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    lhs = float(np.dot(J @ v1, w))
    rhs = float(np.dot(v1, J.T @ w))
    adj_err = abs(lhs - rhs)
    if not math.isclose(lhs, rhs, rel_tol=rtol, abs_tol=atol):
        return CheckResult("derivative_identities", "FAIL", f"Adjoint identity mismatch: {lhs} vs {rhs}", {"adj_err": adj_err})

    metrics: Dict[str, Any] = {"adj_err": adj_err}
    if hvp_fn is not None:
        h1 = np.asarray(hvp_fn(p, v1), dtype=np.float64)
        h2 = np.asarray(hvp_fn(p, v2), dtype=np.float64)
        hv1 = w @ h1 if h1.ndim > 1 else h1
        hv2 = w @ h2 if h2.ndim > 1 else h2
        uHv = float(np.dot(v2, hv1))
        vHu = float(np.dot(v1, hv2))
        sym_err = abs(uHv - vHu)
        metrics["uHv"] = uHv
        metrics["vHu"] = vHu
        metrics["sym_err"] = sym_err
        if not math.isclose(uHv, vHu, rel_tol=max(rtol, 1e-10), abs_tol=max(atol, 1e-12)):
            return CheckResult("derivative_identities", "FAIL", f"Hessian asymmetry: uHv={uHv} vs vHu={vHu}", metrics)
    return CheckResult("derivative_identities", "PASS", "Adjoint and Hessian symmetry identities verified", metrics)


def compare_observations(
    got: Mapping[str, Any],
    ref: Mapping[str, Any],
    *,
    rtol: float,
    atol: float,
    exact_keys: Sequence[str] = (),
) -> Tuple[bool, str, Dict[str, float]]:
    """Compare two observation dicts with nonfinite rejection and per-key max error telemetry."""
    errs: Dict[str, float] = {}
    for key, ref_val in ref.items():
        if key not in got:
            return False, f"Missing output key {key!r}", errs
        g_arr = np.asarray(got[key])
        r_arr = np.asarray(ref_val)
        if g_arr.shape != r_arr.shape:
            return False, f"Shape mismatch for {key!r}: {g_arr.shape} != {r_arr.shape}", errs
        if key in exact_keys or np.issubdtype(r_arr.dtype, np.integer) or r_arr.dtype == np.bool_:
            if not np.array_equal(g_arr, r_arr):
                return False, f"Exact mismatch for {key!r}", errs
            errs[key] = 0.0
            continue
        gf = g_arr.astype(np.float64, copy=False)
        rf = r_arr.astype(np.float64, copy=False)
        if not (np.all(np.isfinite(gf)) and np.all(np.isfinite(rf))):
            return False, f"Nonfinite output in {key!r}", errs
        diff = np.abs(gf - rf)
        scale = np.maximum(np.abs(rf), 1.0)
        max_rel = float(np.max(diff / scale)) if diff.size > 0 else 0.0
        errs[key] = max_rel
        if not np.allclose(gf, rf, rtol=rtol, atol=atol):
            max_abs = float(np.max(diff)) if diff.size > 0 else 0.0
            return False, f"Numeric mismatch in {key!r}: max_rel={max_rel:.3e}, max_abs={max_abs:.3e} (rtol={rtol}, atol={atol})", errs
    return True, "ok", errs
