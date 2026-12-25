"""Post-fit chi2, fit-response projection, snapshot paths, limit diagnostics, and blinding in JAX.

Pure JAX / NumPy / SciPy 1:1 port of upstream ``WMass/rabbit@cc42af608d3``:
- ``rabbit/chi2.py`` + ``Fitter._fit_response_covariance``
- ``rabbit/snapshot.py`` (``sibling_snapshot_path`` / ``saturated_snapshot_path``)
- ``Fitter.check_limit_covariance`` + ``Fitter._curvature_error``
- ``rabbit/asymptotic_limits.py`` + external auxiliary Gaussian conditioning
- ``rabbit/blinding.py`` + ``rabbit/common.py`` (``match_regexp_params``)

Zero TensorFlow dependencies. All JAX transforms run in float64.
"""

from __future__ import annotations

import hashlib
import logging
import pathlib
import re
from functools import lru_cache
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import scipy.linalg
from scipy.optimize import brentq
from scipy.special import log_ndtr, ndtri

from . import _verified_kernels as _vk

logger = logging.getLogger(__name__)

#: Relative cutoff of :func:`chi2_pseudo_inverse`.
CHI2_RTOL = 1e-10

#: Standard deviation of the deterministic blinding draw (fit units * blind_additive_scale).
BLINDING_DRAW_STD = 5.0


# =============================================================================
# Post-fit chi2 & score-basis fit response (1:1 with rabbit/chi2.py)
# =============================================================================


def chi2_pseudo_inverse(
    res: np.ndarray | Sequence[float],
    res_cov: np.ndarray | Sequence[Sequence[float]],
    ndf_reduction: int = 0,
    rtol: float = CHI2_RTOL,
    reference_variance: np.ndarray | Sequence[float] | None = None,
) -> tuple[float, int]:
    """``chi2 = r^T C^+ r`` of residuals ``r`` with covariance ``C``, and ``ndf = rank(C)``.

    Exact 1:1 port of ``rabbit/chi2.py:chi2_pseudo_inverse``:
    - Rejects non-finite residuals, covariance, or reference_variance with ``ValueError``.
    - Symmetrizes ``C`` and scales to correlation units (or by ``reference_variance``)
      so the rank cutoff ``max(rtol, 100 * n * eps)`` is unit-invariant.
    - Accepts exactly singular positive semi-definite covariances (e.g. duplicated
      projections, normalized distributions, ABCD identities) and counts rank once.
    """
    r = np.asarray(res, dtype=np.float64).reshape(-1)
    n = r.size
    if n == 0:
        return 0.0, 0
    cov = np.asarray(res_cov, dtype=np.float64).reshape(n, n)
    inputs: list[tuple[str, np.ndarray]] = [
        ("residuals are", r),
        ("residual covariance is", cov),
    ]
    ref_var = None
    if reference_variance is not None:
        ref_var = np.asarray(reference_variance, dtype=np.float64).reshape(n)
        inputs.append(("unprojected residual variance is", ref_var))
    for what, value in inputs:
        if not np.all(np.isfinite(value)):
            raise ValueError(
                f"chi2: the {what} not finite "
                f"({np.count_nonzero(~np.isfinite(value))} of {value.size} entries); "
                "--noChi2 skips the chi2 of the mappings"
            )

    cov = 0.5 * (cov + cov.T)
    var = np.diag(cov) if ref_var is None else ref_var
    vmax = float(np.max(var))
    if vmax <= 0.0:
        if np.any(r != 0.0):
            logger.warning("chi2: residuals without any variance, left out.")
        return 0.0, 0

    eps = np.finfo(cov.dtype).eps
    if ref_var is None:
        var = np.maximum(var, eps * vmax)
    else:
        var = np.where(var > 0.0, var, eps * vmax)
    scale = np.asarray(_vk.cov_to_corr_scale(jnp.asarray(var, dtype=jnp.float64)), dtype=np.float64)
    scaled_cov = np.asarray(
        _vk.cov_scale_symmetric(
            jnp.asarray(cov, dtype=jnp.float64), jnp.asarray(scale, dtype=jnp.float64)
        ),
        dtype=np.float64,
    )
    lam, vecs = np.linalg.eigh(scaled_cov)
    z = vecs.T @ (scale * r)

    eigenvalue_scale = float(lam[-1]) if ref_var is None else max(1.0, float(lam[-1]))
    tol = max(float(rtol), 100.0 * n * eps) * eigenvalue_scale
    keep = lam > tol
    ndf = int(np.count_nonzero(keep))

    if lam[0] < -tol:
        logger.warning(
            "chi2: the residual covariance has an eigenvalue of "
            f"{lam[0] / eigenvalue_scale:.3g} relative to the cutoff scale, so it is not "
            "positive semi-definite to the precision of the rank cutoff, and the "
            "chi2 may not be stable."
        )
    if np.any(np.square(z[~keep]) > 1.0):
        logger.warning(
            "chi2: the residuals have a component of up to "
            f"{np.max(np.abs(z[~keep])):.3g} (in units of their own standard "
            "deviations) along directions without variance, which is left out: "
            "they violate an exact identity of their covariance."
        )
    if n - ndf < ndf_reduction:
        logger.debug(
            f"chi2: {ndf_reduction} identities declared, but the residual "
            f"covariance has rank {ndf} of {n}"
        )

    chi2_value = float(
        _vk.chi2_from_eigenmodes(
            jnp.asarray(z, dtype=jnp.float64),
            jnp.asarray(lam, dtype=jnp.float64),
            jnp.asarray(keep, dtype=jnp.float64),
        )
    )
    return chi2_value, ndf


def _score_basis(K: np.ndarray, score: np.ndarray | None) -> np.ndarray | None:
    """Orthonormal basis of the row space of ``K`` (rows normalized to unit norm)."""
    K_arr = np.atleast_2d(np.asarray(K, dtype=np.float64))
    if K_arr.size == 0:
        return None
    norms = np.linalg.norm(K_arr, axis=1)
    nz = norms > 0.0
    K_norm = K_arr[nz] / norms[nz, None]
    if K_norm.shape[0] == 0:
        return None
    u, s, vt = np.linalg.svd(K_norm.T, full_matrices=False)
    keep = s > max(K_norm.shape) * np.finfo(K_norm.dtype).eps * s[0]
    if score is not None:
        g = np.asarray(score, dtype=np.float64).reshape(-1)[nz] / norms[nz]
        distance = float(np.linalg.norm((vt[keep] @ g) / s[keep]))
        if not distance <= 0.01:
            raise ValueError(
                "The postfit mapping chi2 requires a minimum of this likelihood. "
                f"The Fisher-scaled score is {distance:.3g} sigma. "
                "Refit this dataset or use --noChi2 to skip mapping chi2."
            )
    return u[:, keep]


def covariance_outside_scores(
    B: np.ndarray,
    K: np.ndarray,
    score: np.ndarray | None = None,
    *,
    cache: dict[Any, Any] | None = None,
) -> np.ndarray:
    """``B (I - U U^T) B^T`` with ``U`` an orthonormal basis of ``row(K)``."""
    B_arr = np.atleast_2d(np.asarray(B, dtype=np.float64))
    K_arr = np.atleast_2d(np.asarray(K, dtype=np.float64))
    score_arr = None if score is None else np.asarray(score, dtype=np.float64).reshape(-1)

    if cache is None:
        basis = _score_basis(K_arr, score_arr)
    else:
        key = (
            K_arr.shape,
            K_arr.dtype,
            hashlib.sha256(np.ascontiguousarray(K_arr).ravel()).digest(),
            (
                None
                if score_arr is None
                else hashlib.sha256(np.ascontiguousarray(score_arr)).digest()
            ),
        )
        if key not in cache:
            cache.clear()
            cache[key] = _score_basis(K_arr, score_arr)
        basis = cache[key]

    if basis is not None:
        B_arr = B_arr - (B_arr @ basis) @ basis.T
    return B_arr @ B_arr.T


def chi2_fit_response(
    res: np.ndarray,
    res_n: np.ndarray,
    score_n: np.ndarray,
    *,
    var_n: np.ndarray | None = None,
    data_cov_inv: np.ndarray | None = None,
    score_x0: np.ndarray | None = None,
    var_x0: np.ndarray | None = None,
    score: np.ndarray | None = None,
    floating_mask: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
    score_beta_n: np.ndarray | None = None,
    curv_beta: np.ndarray | None = None,
    score_beta: np.ndarray | None = None,
    dense_beta: bool = False,
    poi_x: np.ndarray | None = None,
    npoi: int = 0,
    allow_negative_param: bool = True,
    ndf_reduction: int = 0,
    rtol: float = CHI2_RTOL,
    cache: dict[Any, Any] | None = None,
) -> dict[str, Any]:
    """Postfit mapping residual covariance and ``(chi2, ndf)`` from the score-basis fit response.

    Exact 1:1 port of ``Fitter._fit_response_covariance`` + ``chi2_pseudo_inverse``.
    Returns a dict with ``res``, ``cov``, ``reference_variance``, ``chi2``, ``ndf``.
    """
    r = np.asarray(res, dtype=np.float64).reshape(-1)
    rn = np.atleast_2d(np.asarray(res_n, dtype=np.float64))
    sn = np.atleast_2d(np.asarray(score_n, dtype=np.float64))
    npar = sn.shape[0]
    nbins = sn.shape[1]

    if floating_mask is None:
        fl = np.arange(npar, dtype=int)
    else:
        arr = np.asarray(floating_mask)
        fl = np.flatnonzero(arr) if arr.dtype == bool else arr.astype(int).reshape(-1)

    if var_x0 is not None and score_x0 is not None:
        vx0 = np.asarray(var_x0, dtype=np.float64).reshape(-1)
        cons = vx0 > 0.0
        k_x0 = np.atleast_2d(np.asarray(score_x0, dtype=np.float64))[fl][:, cons] * np.sqrt(vx0[cons])
    else:
        k_x0 = np.zeros((len(fl), 0), dtype=np.float64)

    k_n = sn[fl]
    use_cov = data_cov_inv is not None
    use_dense_beta = bool(dense_beta or use_cov)

    if use_cov:
        chol = np.linalg.cholesky(np.asarray(data_cov_inv, dtype=np.float64))

        def white(a: np.ndarray) -> np.ndarray:
            return scipy.linalg.solve_triangular(chol, a.T, lower=True).T

        sd = None
    else:
        if var_n is None:
            raise ValueError("chi2_fit_response requires var_n or data_cov_inv")
        sd = np.sqrt(np.maximum(np.asarray(var_n, dtype=np.float64).reshape(-1), 0.0))

        def white(a: np.ndarray) -> np.ndarray:
            return a * sd

    white_res_n = white(rn)
    reference_variance = np.einsum("ij,ij->i", white_res_n, white_res_n)
    blocks_b = [np.zeros((r.size, k_x0.shape[1]), dtype=np.float64), white_res_n]
    blocks_k = [k_x0, white(k_n)]
    score_fl = (
        None
        if score is None
        else np.asarray(score, dtype=np.float64).reshape(-1)[fl].copy()
    )

    scores_beta = None
    if score_beta_n is not None and curv_beta is not None:
        kb = np.asarray(score_beta_n, dtype=np.float64)
        curv = np.asarray(curv_beta, dtype=np.float64)
        if use_dense_beta:
            kb_2d = kb.reshape(-1, kb.shape[-1])
            curv_1d = curv.reshape(-1)
            seen = np.any(kb_2d != 0.0, axis=1)
            kb_2d, curv_1d = kb_2d[seen], curv_1d[seen]
            if score_fl is not None:
                sb = (
                    np.zeros(kb_2d.shape[0], dtype=np.float64)
                    if score_beta is None
                    else np.asarray(score_beta, dtype=np.float64).reshape(-1)[seen]
                )
                score_fl = np.concatenate([score_fl, sb])
            scores_beta = np.concatenate(
                [
                    np.zeros((kb_2d.shape[0], k_x0.shape[1]), dtype=np.float64),
                    white(kb_2d),
                    np.diag(np.sqrt(np.maximum(curv_1d, 0.0))),
                ],
                axis=1,
            )
            blocks_b.append(np.zeros((r.size, kb_2d.shape[0]), dtype=np.float64))
            blocks_k.append(np.zeros((k_x0.shape[0], kb_2d.shape[0]), dtype=np.float64))
        else:
            assert sd is not None
            kb_nb = kb[:nbins]
            kb2 = np.square(kb_nb * sd.reshape((nbins,) + (1,) * (kb_nb.ndim - 1)))
            curv_nb = curv[:nbins]
            if kb2.ndim == 1:
                share = np.asarray(
                    _vk.chi2_fit_response_bb_share(
                        jnp.asarray(kb2, dtype=jnp.float64),
                        jnp.asarray(curv_nb, dtype=jnp.float64),
                    ),
                    dtype=np.float64,
                )
            else:
                share = np.asarray(
                    _vk.chi2_fit_response_bb_share_full(
                        jnp.asarray(kb2, dtype=jnp.float64),
                        jnp.asarray(curv_nb, dtype=jnp.float64),
                    ),
                    dtype=np.float64,
                )
            blocks_b[1] = blocks_b[1] * np.sqrt(share)
            blocks_k[1] = blocks_k[1] * np.sqrt(share)

    b = np.concatenate(blocks_b, axis=1)
    k = np.concatenate(blocks_k, axis=1)

    # Boundary-pinned squared POI (mu = x^2 >= 0) guard matching Fitter._fit_response_covariance
    if (not allow_negative_param) and npoi > 0 and poi_x is not None and score_fl is not None:
        px = np.asarray(poi_x, dtype=np.float64).reshape(-1)
        tol_b = 0.01
        for pos, idx in enumerate(fl):
            if idx >= npoi:
                break
            x_eff = float(px[idx])
            norm_k = float(np.linalg.norm(k[pos]))
            if norm_k <= 0.0 or x_eff == 0.0:
                continue
            d_boundary = 0.5 * abs(x_eff) * norm_k
            x_score = x_eff * float(score_fl[pos])
            s_poi = x_score / (abs(x_eff) * norm_k)
            if s_poi > d_boundary and d_boundary <= tol_b and x_score <= tol_b * tol_b:
                k[pos] = 0.0
                score_fl[pos] = 0.0

    if scores_beta is not None:
        k = np.concatenate([k, scores_beta], axis=0)

    cov = covariance_outside_scores(b, k, score_fl, cache=cache)
    chi2_val, ndf = chi2_pseudo_inverse(
        r, cov, ndf_reduction=ndf_reduction, rtol=rtol, reference_variance=reference_variance
    )
    return {
        "res": r,
        "cov": cov,
        "reference_variance": reference_variance,
        "chi2": chi2_val,
        "ndf": ndf,
    }


def compute_fit_response_terms_jax(
    residual_fn: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray],
    nll_fn: Callable[[jnp.ndarray, jnp.ndarray, jnp.ndarray], jnp.ndarray],
    x: np.ndarray | jnp.ndarray,
    nobs: np.ndarray | jnp.ndarray,
    x0: np.ndarray | jnp.ndarray,
) -> dict[str, np.ndarray]:
    """Compute ``(res, res_n, score, score_n, score_x0)`` via exact JAX autodiff.

    - ``residual_fn(x, nobs) -> res [m]`` (prediction - data mapping residuals)
    - ``nll_fn(x, nobs, x0) -> scalar`` (NLL at fixed beta)
    """
    xj = jnp.asarray(x, dtype=jnp.float64).reshape(-1)
    nj = jnp.asarray(nobs, dtype=jnp.float64).reshape(-1)
    x0j = jnp.asarray(x0, dtype=jnp.float64).reshape(-1)

    res = np.asarray(residual_fn(xj, nj), dtype=np.float64).reshape(-1)
    res_n = np.asarray(jax.jacrev(residual_fn, argnums=1)(xj, nj), dtype=np.float64)
    grad_x = jax.grad(nll_fn, argnums=0)
    score = np.asarray(grad_x(xj, nj, x0j), dtype=np.float64).reshape(-1)
    score_n = np.asarray(jax.jacrev(grad_x, argnums=1)(xj, nj, x0j), dtype=np.float64)
    score_x0 = np.asarray(jax.jacrev(grad_x, argnums=2)(xj, nj, x0j), dtype=np.float64)
    return {
        "res": res,
        "res_n": res_n,
        "score": score,
        "score_n": score_n,
        "score_x0": score_x0,
    }


# =============================================================================
# Saturated snapshot path (1:1 with rabbit/snapshot.py:sibling_snapshot_path)
# =============================================================================


def saturated_snapshot_path(
    parent_path: str | pathlib.Path | None, mapping_tag: str
) -> str | None:
    """Derive a distinct sibling snapshot path for a saturated sub-fit, or ``None``.

    Exact 1:1 port of ``rabbit/snapshot.py:sibling_snapshot_path``:
    - ``None -> None``
    - Preserves parent directory and file suffix
    - Sanitizes ``mapping_tag`` (spaces and unsafe chars -> ``_``)
    - Produces distinct paths per mapping and never overwrites ``parent_path``
    """
    if parent_path is None:
        return None
    safe = re.sub(r"[^0-9A-Za-z._-]+", "_", str(mapping_tag)).strip("_")
    path = pathlib.Path(parent_path)
    return str(path.with_name(f"{path.stem}_{safe}{path.suffix}"))


sibling_snapshot_path = saturated_snapshot_path


# =============================================================================
# Limit covariance / curvature identifiability check (1:1 with Fitter)
# =============================================================================


def curvature_error(
    floating_hess: np.ndarray,
    floating_names: Sequence[str],
    *,
    rtol: float | None = None,
) -> ValueError:
    """Build the diagnostic ``ValueError`` naming the unidentified floating parameter direction."""
    names = np.asarray(
        [p.decode() if isinstance(p, bytes) else str(p) for p in floating_names],
        dtype=str,
    )
    hess = np.asarray(floating_hess, dtype=np.float64)
    finite = np.all(np.isfinite(hess), axis=1)
    if not np.all(finite):
        return ValueError(
            f"Non-finite Hessian entries for {', '.join(names[~finite])}"
        )

    diagonal = np.diag(hess)
    if np.any(diagonal <= 0.0):
        affected = names[diagonal <= 0.0]
        return ValueError(
            "Non-positive Hessian curvature along floating parameter(s): "
            + ", ".join(affected)
        )

    inv_scale = np.asarray(
        _vk.cov_to_corr_scale(jnp.asarray(diagonal, dtype=jnp.float64)), dtype=np.float64
    )
    normalized = np.asarray(
        _vk.cov_scale_symmetric(
            jnp.asarray(hess, dtype=jnp.float64), jnp.asarray(inv_scale, dtype=jnp.float64)
        ),
        dtype=np.float64,
    )
    values, vectors = np.linalg.eigh(normalized)
    eps_tol = len(values) * np.finfo(hess.dtype).eps * float(np.max(np.abs(values)))
    tolerance = (
        eps_tol
        if rtol is None
        else max(eps_tol, float(rtol) * float(np.max(np.abs(values))))
    )
    modes = np.abs(vectors[:, values <= max(tolerance, float(values[0]))])
    affected = np.any(modes >= 0.1 * np.max(modes, axis=0), axis=1)
    return ValueError(
        "Non-positive or numerically singular Hessian curvature in a combination "
        "of floating parameters: " + ", ".join(names[affected])
    )


def check_limit_covariance(
    hess: np.ndarray,
    cov: np.ndarray,
    param_names: Sequence[Any],
    floating_mask: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
    rtol: float | None = None,
) -> None:
    """Scale-invariant identifiability check matching ``Fitter.check_limit_covariance`` 1:1.

    Checks ``H_ii > 0``, ``C_ii > 0``, and ``H_ii * C_ii < 1 / tolerance`` on
    floating parameters (where ``tolerance = len(idx) * eps`` by default, or
    ``rtol`` if given). On failure, decomposes the unit-scaled correlation
    Hessian on floating parameters and raises ``ValueError`` naming the flat
    combination of floating parameters (excluding frozen parameters).
    """
    H = np.asarray(hess, dtype=np.float64)
    C = np.asarray(cov, dtype=np.float64)
    n = H.shape[0]
    names = np.asarray(
        [p.decode() if isinstance(p, bytes) else str(p) for p in param_names],
        dtype=str,
    )
    if floating_mask is None:
        idx = np.arange(n, dtype=int)
    else:
        arr = np.asarray(floating_mask)
        idx = np.flatnonzero(arr) if arr.dtype == bool else arr.astype(int).reshape(-1)
    if not len(idx):
        return

    curvature = np.diagonal(H)[idx]
    variance = np.diagonal(C)[idx]
    tolerance = (
        len(idx) * np.finfo(curvature.dtype).eps
        if rtol is None
        else max(float(rtol), len(idx) * np.finfo(curvature.dtype).eps)
    )
    with np.errstate(over="ignore", invalid="ignore"):
        inflation = curvature * variance
    if not np.all(
        (curvature > 0.0) & (variance > 0.0) & (inflation < 1.0 / tolerance)
    ):
        raise curvature_error(H[np.ix_(idx, idx)], names[idx], rtol=rtol)


# =============================================================================
# Asymptotic CLs limits & auxiliary Gaussian conditioning
# (1:1 with rabbit/asymptotic_limits.py + test_limit_auxiliaries.py)
# =============================================================================


def _log_cls(qmu: float, q_asimov: float) -> float:
    """Log CLs for the bounded one-sided profile statistic (CCGV, Eq. 16; Verus-verified z)."""
    sqrt_qa = float(np.sqrt(max(q_asimov, 0.0)))
    if qmu > q_asimov and sqrt_qa == 0.0:
        raise ValueError("Background Asimov profile has zero sensitivity")
    z = float(_vk.asymptotic_cls_z(jnp.asarray(qmu, dtype=jnp.float64), jnp.asarray(q_asimov, dtype=jnp.float64)))
    return float(log_ndtr(-z) - log_ndtr(sqrt_qa - z))


def _upper_crossing(
    residual: Callable[[float], float],
    lower: float,
    sigma: float,
    r_init: float | None = None,
) -> float:
    """Bracket and solve the upper crossing, scaling steps by ``sigma``."""
    if not np.all(np.isfinite([lower, sigma])) or sigma <= 0.0:
        raise ValueError("Expected finite best fits and a positive uncertainty")

    @lru_cache(maxsize=None)
    def scaled_residual(step: float) -> float:
        value = float(residual(lower + step * sigma))
        if not np.isfinite(value):
            raise ValueError("Non-finite profile test statistic during CLs inversion")
        return value

    if scaled_residual(0.0) <= 0.0:
        return float(lower)
    upper = 2.0
    if r_init is not None and np.isfinite(r_init) and r_init > lower:
        upper = float((r_init - lower) / sigma)
    for _ in range(50):
        if scaled_residual(upper) <= 0.0:
            return float(lower + sigma * brentq(scaled_residual, 0.0, upper, xtol=1e-7))
        upper *= 2.0
    raise RuntimeError("Could not bracket the upper CLs limit")


def _validate_threshold(cl_s: float) -> None:
    if not 0.0 < cl_s < 1.0:
        raise ValueError("CLs threshold must be between zero and one")


def _validate_factors(*factors: float) -> None:
    if not np.all(np.isfinite(factors)) or min(factors) <= 0.0:
        raise ValueError("Profile calibration factors must be finite and positive")


def _profile_q(
    fitter_or_fn: Any,
    nll_min: float,
    param: str,
    mu: float,
    mapping: Any,
    factor: float,
) -> float:
    if callable(fitter_or_fn):
        nll = float(fitter_or_fn(mu))
    else:
        nll = float(fitter_or_fn.profiled_nll_at_poi(param, mu, mapping=mapping))
    difference = nll - nll_min
    if difference < -1e-4:
        raise ValueError(
            f"Conditional NLL below the reference minimum for {param} at {mu}"
        )
    return float(_vk.profile_q_stat(jnp.asarray(nll, dtype=jnp.float64), jnp.asarray(nll_min, dtype=jnp.float64), jnp.asarray(factor, dtype=jnp.float64)))


def compute_expected_likelihood_limit(
    fitter: Any,
    nll_min: float,
    param: str,
    cl_s: float,
    cl_b: float,
    *,
    mu0: float,
    sigma: float,
    mapping: Any = None,
    contour_factor: float = 1.0,
) -> float:
    """Find the upper Asimov profile crossing for background quantile ``cl_b``."""
    _validate_threshold(cl_s)
    _validate_factors(contour_factor)
    if not 0.0 < cl_b < 1.0:
        raise ValueError("Expected quantile must be between zero and one")
    sqrt_target = float(ndtri(cl_b) - ndtri(cl_s * cl_b))

    def residual(mu: float) -> float:
        if mu == mu0:
            return sqrt_target**2
        q = _profile_q(fitter, nll_min, param, mu, mapping, contour_factor)
        return sqrt_target**2 - q

    return _upper_crossing(residual, mu0, sigma, r_init=mu0 + sigma * sqrt_target)


def compute_likelihood_limit(
    fitter: Any,
    fitter_asimov: Any,
    nllvalreduced: float,
    nllvalreduced_asimov: float,
    param: str,
    cl_s: float,
    *,
    muhat: float,
    sigma: float,
    mu0: float = 0.0,
    mapping: Any = None,
    r_init: float | None = None,
    contour_factor: float = 1.0,
    contour_factor_asimov: float = 1.0,
) -> float:
    """Invert observed and background-Asimov profiles in reported units (CCGV Eq. 16)."""
    _validate_threshold(cl_s)
    _validate_factors(contour_factor, contour_factor_asimov)
    if not np.all(np.isfinite([muhat, mu0])):
        raise ValueError("Expected finite best fits for data and Asimov")
    log_alpha = float(np.log(cl_s))
    lower = max(float(mu0), float(muhat))
    ref = float(nllvalreduced)
    if muhat < mu0:
        if callable(fitter):
            ref = float(fitter(mu0))
        else:
            ref = float(fitter.profiled_nll_at_poi(param, mu0, mapping=mapping))

    def residual(mu: float) -> float:
        qmu = 0.0
        qa = 0.0
        if mu > lower:
            qmu = _profile_q(fitter, ref, param, mu, mapping, contour_factor)
        if mu > mu0:
            qa = _profile_q(
                fitter_asimov,
                nllvalreduced_asimov,
                param,
                mu,
                mapping,
                contour_factor_asimov,
            )
        return _log_cls(qmu, qa) - log_alpha

    limit = _upper_crossing(residual, lower, sigma, r_init)
    logger.info(f"Observed (Likelihood): {param} < {limit}")
    return limit


def compute_gaussian_limit(
    param: str,
    xobs: float,
    xobs_err: float,
    xerr: float,
    cl_s: float,
    mu0: float = 0.0,
) -> float:
    """Observed CLs limit with quadratic data and background-Asimov profiles."""
    _validate_threshold(cl_s)
    log_alpha = float(np.log(cl_s))
    if not np.all(np.isfinite([mu0, xobs])):
        raise ValueError("Expected finite best fits for data and Asimov")
    if not np.isfinite(xobs_err) or xobs_err <= 0.0:
        raise ValueError("Observed Gaussian uncertainty must be finite and positive")

    def residual(mu: float) -> float:
        qmu = float(_vk.gaussian_profile_qmu(jnp.asarray(mu, dtype=jnp.float64), jnp.asarray(mu0, dtype=jnp.float64), jnp.asarray(xobs, dtype=jnp.float64), jnp.asarray(xobs_err, dtype=jnp.float64)))
        qa = float(
            _vk.gaussian_asimov_q(
                jnp.asarray(mu, dtype=jnp.float64),
                jnp.asarray(mu0, dtype=jnp.float64),
                jnp.asarray(xerr, dtype=jnp.float64),
            )
        )
        return _log_cls(qmu, qa) - log_alpha

    limit = _upper_crossing(residual, max(float(xobs), float(mu0)), float(xerr))
    logger.info(f"Observed (Gaussian): {param} < {limit}")
    return limit


def condition_external_gaussian(
    prior_precision: np.ndarray | float,
    prior_mean: np.ndarray | float,
    ext_precision: np.ndarray | float,
    ext_mean: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine a native Gaussian prior with an independent external Gaussian measurement.

    Returns ``(combined_precision, combined_mean)`` where:
    ``H_comb = H_prior + H_ext``, ``mu_comb = H_comb^-1 (H_prior mu_prior + H_ext mu_ext)``.
    """
    Hp = np.atleast_2d(np.asarray(prior_precision, dtype=np.float64))
    He = np.atleast_2d(np.asarray(ext_precision, dtype=np.float64))
    mp = np.atleast_1d(np.asarray(prior_mean, dtype=np.float64))
    me = np.atleast_1d(np.asarray(ext_mean, dtype=np.float64))
    Hp_j = jnp.asarray(Hp, dtype=jnp.float64)
    He_j = jnp.asarray(He, dtype=jnp.float64)
    H_comb = np.asarray(_vk.external_gaussian_combine_prec(Hp_j, He_j), dtype=np.float64)
    rhs = np.asarray(
        _vk.external_gaussian_combine_rhs(
            Hp_j,
            jnp.asarray(mp, dtype=jnp.float64),
            He_j,
            jnp.asarray(me, dtype=jnp.float64),
        ),
        dtype=np.float64,
    )
    mean_comb = np.linalg.solve(H_comb, rhs)
    return H_comb, mean_comb


def external_gaussian_nll(
    x: jnp.ndarray,
    terms: Sequence[Mapping[str, Any]],
) -> jnp.ndarray:
    """Pure-JAX sum of external quadratic/Gaussian auxiliary likelihood terms."""
    x_arr = jnp.asarray(x, dtype=jnp.float64).reshape(-1)
    total = jnp.asarray(0.0, dtype=jnp.float64)
    for t in terms:
        idx = jnp.asarray(t["indices"], dtype=jnp.int32)
        x_sub = jnp.take(x_arr, idx)
        H = jnp.asarray(t["hess"], dtype=jnp.float64)
        center = t.get("center")
        dx = x_sub - jnp.asarray(center, dtype=jnp.float64) if center is not None else x_sub
        grad = t.get("grad")
        g_vec = jnp.asarray(grad, dtype=jnp.float64) if grad is not None else jnp.zeros_like(dx)
        total = total + _vk.external_quad_nll(dx, H, g_vec)
        if grad is not None and center is not None:
            total = total + jnp.dot(g_vec, jnp.asarray(center, dtype=jnp.float64))
        const = t.get("const", 0.0)
        if const:
            total = total + jnp.asarray(const, dtype=jnp.float64)
    return total


def center_asimov_external_terms(
    terms: Sequence[Mapping[str, Any]],
    x_gen: np.ndarray | Sequence[float],
) -> list[dict[str, Any]]:
    """Re-centre external auxiliary likelihoods at the Asimov generating point ``x_gen``.

    Exact 1:1 port of ``Fitter.center_asimov_external_terms``.
    """
    xg = np.asarray(x_gen, dtype=np.float64).reshape(-1)
    return [
        dict(t, center=xg[np.asarray(t["indices"], dtype=int)].copy(), grad=None, const=0.0)
        for t in terms
    ]


def check_profile_unblinded(
    blinding: "JaxBlinding",
    param_index: int | None = None,
    *,
    mapping: Any = None,
) -> None:
    """Enforce that physical parameter profiling runs only on unblinded targets.

    Matches ``test_physical_profile_requires_an_unblinded_target``:
    - If ``mapping is not None``, refuses if ANY parameter has an armed blinding offset.
    - Otherwise, refuses if ``param_index`` has an armed blinding offset.
    """
    mask = blinding.blinded_parameter_mask(armed=True)
    if mapping is not None:
        if np.any(mask):
            raise ValueError(
                "Physical profile of a mapping requires an unblinded fit "
                "(one or more parameters are currently blinded)."
            )
    elif param_index is not None:
        if int(param_index) < len(mask) and bool(mask[int(param_index)]):
            raise ValueError(
                f"Physical profile requires an unblinded target "
                f"(parameter index {param_index} is currently blinded)."
            )


# =============================================================================
# Blinding (1:1 with rabbit/blinding.py + rabbit/common.py, ZERO TensorFlow)
# =============================================================================


def match_regexp_params(
    regular_expressions: str | Sequence[str],
    parameter_names: Sequence[Any],
) -> list[Any]:
    """Match parameter names by exact match or full-anchored regex ``re.fullmatch``.

    Exact 1:1 port of ``rabbit/common.py:match_regexp_params``.
    """
    if isinstance(regular_expressions, str):
        regular_expressions = [regular_expressions]
    exact_lookup = set(regular_expressions)
    compiled = [re.compile(expr) for expr in regular_expressions]
    matched: list[Any] = []
    seen: set[str] = set()
    for s in parameter_names:
        decoded = s.decode() if isinstance(s, bytes) else str(s)
        if decoded in exact_lookup or any(r.fullmatch(decoded) for r in compiled):
            if decoded not in seen:
                seen.add(decoded)
                matched.append(s)
    return matched


def _per_parameter_broadcast(offsets: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    """Broadcast a 1-D ``[n]`` offset vector to ``x`` (either ``[n]`` or ``[n, B]``)."""
    off = jnp.asarray(offsets, dtype=x.dtype)
    if x.ndim == 1:
        return off
    return off.reshape((-1,) + (1,) * (x.ndim - 1))


class _JaxOffsetApplication:
    """Shared hot-path offset application for :class:`JaxBlinding` and :class:`JaxBlindingView`."""

    enabled: bool
    offsets_poi_add: jnp.ndarray | None
    offsets_theta: jnp.ndarray | None

    def apply_poi(self, xpoi: jnp.ndarray) -> jnp.ndarray:
        """Offset the POI coordinate additively in the POI's own fit units."""
        if not self.enabled:
            return xpoi
        assert self.offsets_poi_add is not None
        x_arr = jnp.asarray(xpoi, dtype=jnp.float64)
        return x_arr + _per_parameter_broadcast(self.offsets_poi_add, x_arr)

    def apply_theta(self, theta: jnp.ndarray) -> jnp.ndarray:
        """Offset the nuisance coordinate; only NOIs carry non-zero entries."""
        if not self.enabled:
            return theta
        assert self.offsets_theta is not None
        t_arr = jnp.asarray(theta, dtype=jnp.float64)
        return t_arr + _per_parameter_broadcast(self.offsets_theta, t_arr)

    def apply_x(self, x: jnp.ndarray, npoi: int | None = None, nparams: int | None = None) -> jnp.ndarray:
        """Offset the full fit vector ``[POIs | POUs | systematics]``."""
        if not self.enabled:
            return x
        x_arr = jnp.asarray(x, dtype=jnp.float64)
        np_i = int(self.offsets_poi_add.shape[0]) if npoi is None and self.offsets_poi_add is not None else int(npoi or 0)
        ns = int(self.offsets_theta.shape[0]) if self.offsets_theta is not None else 0
        np_all = int(x_arr.shape[0] - ns) if nparams is None else int(nparams)
        return jnp.concatenate(
            [self.apply_poi(x_arr[:np_i]), x_arr[np_i:np_all], self.apply_theta(x_arr[np_all:])],
            axis=0,
        )


class JaxBlindingView(_JaxOffsetApplication):
    """Lightweight offset holder (pure JAX analog of ``rabbit.blinding.BlindingView``)."""

    def __init__(self, enabled: bool):
        self.enabled = bool(enabled)
        self.offsets_poi_add: jnp.ndarray | None = None
        self.offsets_theta: jnp.ndarray | None = None


class JaxBlinding(_JaxOffsetApplication):
    """Deterministic blinding offsets for POIs and NOIs in pure JAX/NumPy.

    Exact 1:1 port of ``rabbit/blinding.py:Blinding``:
    - Deterministic SHA-256 -> ``SeedSequence`` -> ``N(0, BLINDING_DRAW_STD)`` draw
      by parameter name (or group regex string).
    - Separates real-data cards (all ``data_obs`` integral) from MC/Asimov cards
      (even when empty ``0.0`` bins are present alongside fractional bins).
    - Supports ``frame`` in ``("auto", "data", "mc")`` and flags ``frame_overrides_card``.
    - Supports selective named unblinding (``unblind``), model exemptions
      (``blind_exempt`` / ``blind_exempt_params``), shared ``blinding_group`` offsets,
      overlap refusal, ``npoi == 0``, and ``blind_additive_scale``.
    - Created DISARMED; call :meth:`arm` / :meth:`_arm` to activate or clear offsets.
    """

    def __init__(
        self,
        indata: Any,
        param_model: Any,
        *,
        enabled: bool = False,
        unblind: Sequence[str] = (),
        blinding_group: Sequence[str] | str = (),
        frame: str = "auto",
    ):
        if frame not in ("auto", "data", "mc"):
            raise ValueError(
                f"blinding frame must be 'auto', 'data' or 'mc', got {frame!r}"
            )
        self.frame = frame
        self.indata = indata
        self.param_model = param_model
        self.enabled = bool(enabled)
        self.frame_overrides_card = False

        self.offsets_poi_add: jnp.ndarray | None = None
        self.offsets_theta: jnp.ndarray | None = None
        self.values_poi_add: np.ndarray | None = None
        self.values_theta: np.ndarray | None = None

        if not self.enabled:
            return

        self.offsets_theta = jnp.zeros((int(self.indata.nsyst),), dtype=jnp.float64)
        self.offsets_poi_add = jnp.zeros((int(self.param_model.npoi),), dtype=jnp.float64)
        self._init_values(list(unblind), blinding_group)

    @classmethod
    def from_names(
        cls,
        *,
        poi_names: Sequence[str] = (),
        syst_names: Sequence[str] = (),
        noi_indices: Sequence[int] = (),
        data_obs: np.ndarray | Sequence[float] = (1.0,),
        npou: int = 0,
        allow_negative_param: bool = True,
        blind_additive_scale: float | Sequence[float] = 1.0,
        blind_exempt: bool = False,
        blind_exempt_params: Sequence[str] | None = None,
        enabled: bool = True,
        unblind: Sequence[str] = (),
        blinding_group: Sequence[str] | str = (),
        frame: str = "auto",
    ) -> "JaxBlinding":
        """Convenience constructor directly from parameter names and ``data_obs``."""
        indata = SimpleNamespace(
            systs=np.array(list(syst_names)),
            nsyst=len(syst_names),
            noiidxs=np.array(list(noi_indices), dtype=np.int64),
            data_obs=np.asarray(data_obs, dtype=np.float64),
        )
        pm = SimpleNamespace(
            params=np.array(list(poi_names)),
            npoi=len(poi_names),
            npou=int(npou),
            nparams=len(poi_names) + int(npou),
            allowNegativeParam=bool(allow_negative_param),
            blind_additive_scale=blind_additive_scale,
            blind_exempt=bool(blind_exempt),
            blind_exempt_params=blind_exempt_params,
        )
        return cls(
            indata,
            pm,
            enabled=enabled,
            unblind=unblind,
            blinding_group=blinding_group,
            frame=frame,
        )

    def blinded_parameter_mask(self, *, armed: bool = True) -> np.ndarray:
        """Boolean mask over ``[POIs | POUs | systematics]`` indicating non-zero offsets."""
        npoi = int(self.param_model.npoi)
        npou = int(getattr(self.param_model, "npou", 0))
        nsyst = int(self.indata.nsyst)
        if not self.enabled:
            return np.zeros(npoi + npou + nsyst, dtype=bool)
        poi = self.offsets_poi_add if armed else self.values_poi_add
        theta = self.offsets_theta if armed else self.values_theta
        return np.concatenate(
            [
                np.asarray(poi, dtype=np.float64) != 0.0,
                np.zeros(npou, dtype=bool),
                np.asarray(theta, dtype=np.float64) != 0.0,
            ]
        )

    def _arm(self, blind: bool = True) -> None:
        """Arm or disarm the offsets without touching the fit coordinate ``x``."""
        if not self.enabled:
            return
        assert self.values_poi_add is not None and self.values_theta is not None
        if blind:
            self.offsets_poi_add = jnp.asarray(self.values_poi_add, dtype=jnp.float64)
            self.offsets_theta = jnp.asarray(self.values_theta, dtype=jnp.float64)
        else:
            self.offsets_poi_add = jnp.zeros_like(
                jnp.asarray(self.values_poi_add, dtype=jnp.float64)
            )
            self.offsets_theta = jnp.zeros_like(
                jnp.asarray(self.values_theta, dtype=jnp.float64)
            )

    arm = _arm

    def warn_if_weak(self, variances: np.ndarray | Sequence[float]) -> list[str]:
        """Warn when ``BLINDING_DRAW_STD * scale < 5 * sigma`` for any blinded POI.

        Returns the list of affected POI names (without printing any offset values).
        """
        if not self.enabled or not int(self.param_model.npoi):
            return []
        npoi = int(self.param_model.npoi)
        sigma = np.sqrt(np.asarray(variances, dtype=np.float64)[:npoi])
        offsets = np.asarray(self.offsets_poi_add, dtype=np.float64)[:npoi]
        scales = np.broadcast_to(
            np.asarray(
                getattr(self.param_model, "blind_additive_scale", 1.0),
                dtype=np.float64,
            ),
            (npoi,),
        )

        weak: list[str] = []
        for i in range(npoi):
            if offsets[i] == 0.0:
                continue
            if not np.isfinite(sigma[i]) or sigma[i] <= 0.0:
                continue
            if BLINDING_DRAW_STD * scales[i] < 5.0 * sigma[i]:
                param = self.param_model.params[i]
                weak.append(param.decode() if isinstance(param, bytes) else str(param))

        if weak:
            logger.warning(
                "Blinding was too narrow to hide "
                f"{len(weak)} of {npoi} POIs: the smearing is less than 5 sigma "
                "of the uncertainty this fit measured, so the true value stays "
                "recoverable to within a few sigma of the blinded one. "
                f"Affected: {', '.join(weak)}. Raise "
                "param_model.blind_additive_scale for these and refit; the "
                "result already written is not safely blinded."
            )
        return weak

    def _init_values(
        self,
        unblind_parameter_expressions: Sequence[str] = (),
        blinding_group_expressions: Sequence[str] | str = (),
    ) -> None:
        npoi = int(self.param_model.npoi)
        all_param_names = [
            *list(self.param_model.params[:npoi]),
            *[self.indata.systs[int(i)] for i in self.indata.noiidxs],
        ]
        unblind_parameters = match_regexp_params(
            unblind_parameter_expressions, all_param_names
        )

        exempt = getattr(self.param_model, "blind_exempt_params", None)
        if exempt is None and getattr(self.param_model, "blind_exempt", False):
            exempt = self.param_model.params[:npoi]
        if exempt is not None and len(exempt):
            unblind_parameters = list(unblind_parameters) + [
                q for q in exempt if q not in unblind_parameters
            ]

        data_obs = np.asarray(self.indata.data_obs, dtype=np.float64)
        auto_is_int = bool(np.all(np.equal(data_obs, np.floor(data_obs))))
        is_dataobs_int = auto_is_int if self.frame == "auto" else self.frame == "data"
        if self.frame != "auto":
            if is_dataobs_int == auto_is_int:
                logger.info(
                    f"Blinding frame forced to '{self.frame}' (--blindingFrame), "
                    "same as the card's own verdict"
                )
            elif is_dataobs_int:
                logger.warning(
                    "Blinding frame forced to 'data' on a card whose data_obs is "
                    "not integral: a fit to known truth in this frame reveals the "
                    "real-data offsets."
                )
            else:
                logger.warning(
                    "Blinding frame forced to 'mc' on a card whose data_obs is "
                    "integral: the blinded values use the MC-frame offsets, which "
                    "any MC closure fit reveals."
                )
        self.frame_overrides_card = is_dataobs_int != auto_is_int

        def deterministic_random_from_string(
            s: str | bytes, mean: float = 0.0, std: float = BLINDING_DRAW_STD
        ) -> float:
            sb = s.encode("utf-8") if isinstance(s, str) else bytes(s)
            if is_dataobs_int:
                sb += b"_data"
            digest = hashlib.sha256(sb).hexdigest()
            seed_seq = np.random.SeedSequence(int(digest, 16))
            rng = np.random.default_rng(seed_seq)
            return float(rng.normal(loc=mean, scale=std))

        if isinstance(blinding_group_expressions, str):
            blinding_group_expressions = [blinding_group_expressions]
        param_to_seed: dict[Any, str] = {}
        param_to_group: dict[Any, str] = {}
        for expr in blinding_group_expressions:
            matched = match_regexp_params(expr, all_param_names)
            for p in matched:
                if p in param_to_seed:
                    continue
                param_to_seed[p] = expr
                param_to_group[p] = expr

        overlap = [p for p in unblind_parameters if p in param_to_group]
        if overlap:
            details = ", ".join(
                f"{p.decode() if isinstance(p, bytes) else p}"
                f" (group '{param_to_group[p]}')"
                for p in overlap
            )
            raise RuntimeError(
                "The following parameters match both --unblind and --blindingGroup; "
                "refusing to proceed to avoid an ambiguous (un)blinding. "
                f"Tighten the regexes to make the intent explicit: {details}"
            )

        self.values_theta = np.zeros(int(self.indata.nsyst), dtype=np.float64)
        for i in self.indata.noiidxs:
            ii = int(i)
            param = self.indata.systs[ii]
            if param in unblind_parameters:
                continue
            seed = param_to_seed.get(param, param)
            self.values_theta[ii] = deterministic_random_from_string(seed)

        self.values_poi_add = np.zeros(npoi, dtype=np.float64)
        additive_scale = np.broadcast_to(
            np.asarray(
                getattr(self.param_model, "blind_additive_scale", 1.0),
                dtype=np.float64,
            ),
            (npoi,),
        )
        for i in range(npoi):
            param = self.param_model.params[i]
            if param in unblind_parameters:
                continue
            seed = param_to_seed.get(param, param)
            self.values_poi_add[i] = float(
                additive_scale[i] * deterministic_random_from_string(seed)
            )

        self._warn_if_squared_storage_leaks()

    def _warn_if_squared_storage_leaks(self) -> None:
        if getattr(self.param_model, "allowNegativeParam", True):
            return
        npoi = int(self.param_model.npoi)
        if not npoi:
            return
        assert self.values_poi_add is not None
        if not np.any(self.values_poi_add[:npoi]):
            return
        logger.warning(
            "Blinding a POI stored as sqrt(poi) (allowNegativeParam=False): the "
            "reported uncertainty is sigma_poi / (2*sqrt(poi)), which depends on "
            "the true value, so an expected sigma recovers the blinded value and "
            "hence the offset. Pass --allowNegativeParam for a linearly stored POI."
        )


__all__ = [
    "CHI2_RTOL",
    "BLINDING_DRAW_STD",
    "chi2_pseudo_inverse",
    "covariance_outside_scores",
    "chi2_fit_response",
    "compute_fit_response_terms_jax",
    "saturated_snapshot_path",
    "sibling_snapshot_path",
    "curvature_error",
    "check_limit_covariance",
    "compute_gaussian_limit",
    "compute_expected_likelihood_limit",
    "compute_likelihood_limit",
    "condition_external_gaussian",
    "external_gaussian_nll",
    "center_asimov_external_terms",
    "check_profile_unblinded",
    "match_regexp_params",
    "JaxBlindingView",
    "JaxBlinding",
]
