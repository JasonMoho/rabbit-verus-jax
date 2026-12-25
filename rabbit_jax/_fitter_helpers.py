"""Hessian cache tagging/seeding and post-fit diagnostic helpers for ``JaxFitter``.

Extracted from ``fitter.py`` to keep ``JaxFitter`` focused on likelihood evaluation
and minimization while preserving 100% of its public and internal method APIs.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp
import numpy as np

from . import _verified_kernels as _vk
from .diagnostics import chi2_fit_response, compute_fit_response_terms_jax

logger = logging.getLogger("rabbit_jax.fitter")


def blinding_state_snapshot(
    fitter: Any,
) -> tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
    if not fitter.blinding.enabled:
        return False, None, None
    b_poi = (
        np.asarray(fitter.blinding.offsets_poi_add, dtype=np.float64).copy()
        if fitter.blinding.offsets_poi_add is not None
        else None
    )
    b_th = (
        np.asarray(fitter.blinding.offsets_theta, dtype=np.float64).copy()
        if fitter.blinding.offsets_theta is not None
        else None
    )
    return True, b_poi, b_th


def opt_array_equal(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return bool(np.array_equal(a, b))


def make_hess_cache_tag(fitter: Any, x_np: np.ndarray) -> dict[str, Any]:
    b_en, b_poi, b_th = fitter._blinding_state_snapshot()
    return {
        "x": np.asarray(x_np, dtype=np.float64).ravel().copy(),
        "x0": np.asarray(fitter.x0, dtype=np.float64).ravel().copy(),
        "frozen_mask": np.asarray(fitter.frozen_mask, dtype=bool).copy(),
        "nobs": np.asarray(fitter.nobs_np, dtype=np.float64).ravel().copy(),
        "varnobs": (
            None
            if fitter.varnobs_np is None
            else np.asarray(fitter.varnobs_np, dtype=np.float64).ravel().copy()
        ),
        "beta0": (
            None
            if not fitter.bbstat.enabled
            else np.asarray(fitter.bbstat.beta0, dtype=np.float64).copy()
        ),
        "ubeta": (
            None
            if not fitter.bbstat.enabled
            else np.asarray(fitter.bbstat.ubeta, dtype=np.float64).copy()
        ),
        "blinding_enabled": b_en,
        "blinding_poi": b_poi,
        "blinding_theta": b_th,
        "cw": np.asarray(fitter.cw_np, dtype=np.float64).copy(),
        "allow_negative_param": bool(fitter.allowNegativeParam),
    }


def cache_tag_matches(
    fitter: Any, cache: Optional[dict[str, Any]], x_np: np.ndarray
) -> bool:
    if cache is None:
        return False
    tag = cache.get("tag")
    if tag is None:
        return False
    b_en, b_poi, b_th = fitter._blinding_state_snapshot()
    cur_var = (
        None
        if fitter.varnobs_np is None
        else np.asarray(fitter.varnobs_np, dtype=np.float64).ravel()
    )
    cur_b0 = (
        None
        if not fitter.bbstat.enabled
        else np.asarray(fitter.bbstat.beta0, dtype=np.float64)
    )
    cur_ub = (
        None
        if not fitter.bbstat.enabled
        else np.asarray(fitter.bbstat.ubeta, dtype=np.float64)
    )
    return (
        bool(np.array_equal(tag["x"], np.asarray(x_np, dtype=np.float64).ravel()))
        and bool(np.array_equal(tag["x0"], np.asarray(fitter.x0, dtype=np.float64).ravel()))
        and bool(np.array_equal(tag["frozen_mask"], fitter.frozen_mask))
        and bool(np.array_equal(tag["nobs"], fitter.nobs_np))
        and opt_array_equal(tag["varnobs"], cur_var)
        and opt_array_equal(tag["beta0"], cur_b0)
        and opt_array_equal(tag["ubeta"], cur_ub)
        and bool(tag["blinding_enabled"]) == b_en
        and opt_array_equal(tag["blinding_poi"], b_poi)
        and opt_array_equal(tag["blinding_theta"], b_th)
        and bool(np.array_equal(tag["cw"], fitter.cw_np))
        and bool(tag["allow_negative_param"]) == bool(fitter.allowNegativeParam)
    )


def store_fit_hess_cache(
    fitter: Any, x_np: np.ndarray, val: float, grad: np.ndarray, hess: np.ndarray
) -> None:
    fitter._cached_fit_hess = {
        "tag": fitter._make_hess_cache_tag(x_np),
        "val": float(val),
        "grad": np.asarray(grad, dtype=np.float64).copy(),
        "hess": np.asarray(hess, dtype=np.float64).copy(),
    }


def seed_fit_hess_from(
    fitter: Any, main_fitter: Any, *, tol: float = 1e-9
) -> bool:
    """Seed ``fitter``'s initial Hessian from ``main_fitter`` (PR #251).

    Copies the exact shared-parameter block from ``main_fitter._cached_fit_hess``
    and computes ONLY the extra (active) parameter rows/columns via chunked
    forward-over-reverse HVPs. Fails closed (clears cache and returns ``False``)
    if ANY state, data, blinding, BB-stat, or loss/gradient agreement check fails.
    """
    fitter._cached_fit_hess = None

    # 1. Main fitter must hold a valid cached Hessian matching its current state
    main_cache = getattr(main_fitter, "_cached_fit_hess", None)
    if main_cache is None or not main_fitter._cache_tag_matches(main_cache, main_fitter.x):
        logger.debug("seed_fit_hess_from refused: main_fitter has no valid cached Hessian")
        return False

    # 2. Structural likelihood, data, BB-stat, and blinding compatibility
    if (
        fitter.nbins != main_fitter.nbins
        or fitter.nproc != main_fitter.nproc
        or fitter.nsyst != main_fitter.nsyst
        or fitter.chisqFit != main_fitter.chisqFit
        or fitter.covarianceFit != main_fitter.covarianceFit
        or fitter.chisqVariance != main_fitter.chisqVariance
        or fitter.allowNegativeParam != main_fitter.allowNegativeParam
        or fitter.mcStatDebias != main_fitter.mcStatDebias
        or fitter.bbstat.enabled != main_fitter.bbstat.enabled
        or fitter.regularizer is not main_fitter.regularizer
        or len(fitter.external_terms) != len(main_fitter.external_terms)
    ):
        logger.debug("seed_fit_hess_from refused: incompatible likelihood/model configuration")
        return False

    if fitter.bbstat.enabled:
        if (
            fitter.bbstat.binByBinStatMode != main_fitter.bbstat.binByBinStatMode
            or fitter.bbstat.binByBinStatType != main_fitter.bbstat.binByBinStatType
            or fitter.bbstat.dynamic != main_fitter.bbstat.dynamic
            or not np.array_equal(
                np.asarray(fitter.bbstat.beta0, dtype=np.float64),
                np.asarray(main_fitter.bbstat.beta0, dtype=np.float64),
            )
            or not np.array_equal(
                np.asarray(fitter.bbstat.ubeta, dtype=np.float64),
                np.asarray(main_fitter.bbstat.ubeta, dtype=np.float64),
            )
        ):
            logger.debug("seed_fit_hess_from refused: BB-stat configuration or beta0 mismatch")
            return False

    if not np.array_equal(fitter.nobs_np, main_fitter.nobs_np):
        logger.debug("seed_fit_hess_from refused: nobs mismatch")
        return False
    if not opt_array_equal(fitter.varnobs_np, main_fitter.varnobs_np):
        logger.debug("seed_fit_hess_from refused: varnobs mismatch")
        return False

    sb_en, sb_poi, sb_th = fitter._blinding_state_snapshot()
    mb_en, mb_poi, mb_th = main_fitter._blinding_state_snapshot()
    if sb_en != mb_en or not opt_array_equal(sb_poi, mb_poi) or not opt_array_equal(sb_th, mb_th):
        logger.debug("seed_fit_hess_from refused: blinding state or offset mismatch")
        return False

    # 3. Exact shared parameter mapping & values/centres/weights/frozen match
    shared_list: list[int] = []
    seen_shared: set[int] = set()
    for nm in main_fitter.parms:
        key = nm.decode("utf-8") if isinstance(nm, bytes) else str(nm)
        if key not in fitter._parm_to_idx:
            logger.debug("seed_fit_hess_from refused: missing shared parameter %r", key)
            return False
        idx = int(fitter._parm_to_idx[key])
        if idx in seen_shared:
            logger.debug("seed_fit_hess_from refused: duplicate shared parameter %r", key)
            return False
        seen_shared.add(idx)
        shared_list.append(idx)

    shared_idx = np.asarray(shared_list, dtype=np.int64)
    extra_idx = np.asarray(
        [i for i in range(fitter.npar) if i not in seen_shared], dtype=np.int64
    )

    if shared_idx.size > 0:
        if not np.array_equal(fitter.x[shared_idx], main_fitter.x):
            logger.debug("seed_fit_hess_from refused: shared parameter value mismatch")
            return False
        if not np.array_equal(fitter.x0[shared_idx], main_fitter.x0):
            logger.debug("seed_fit_hess_from refused: shared constraint centre x0 mismatch")
            return False
        if not np.array_equal(fitter.cw_np[shared_idx], main_fitter.cw_np):
            logger.debug("seed_fit_hess_from refused: shared constraint weight cw mismatch")
            return False
        if not np.array_equal(fitter.frozen_mask[shared_idx], main_fitter.frozen_mask):
            logger.debug("seed_fit_hess_from refused: shared frozen_mask mismatch")
            return False

    # 4. Strict numerical agreement of loss and gradient on shared params (<= tol)
    val_sat, grad_sat = fitter.loss_val_grad(fitter.x)
    val_main = float(main_cache["val"])
    grad_main = np.asarray(main_cache["grad"], dtype=np.float64)
    if not (np.isfinite(val_sat) and np.all(np.isfinite(grad_sat))):
        logger.debug("seed_fit_hess_from refused: non-finite loss or gradient")
        return False
    if abs(val_sat - val_main) > float(tol):
        logger.debug(
            "seed_fit_hess_from refused: loss mismatch %.3e > %.3e",
            abs(val_sat - val_main),
            tol,
        )
        return False
    if shared_idx.size > 0:
        grad_diff = float(np.max(np.abs(grad_sat[shared_idx] - grad_main)))
        if grad_diff > float(tol):
            logger.debug(
                "seed_fit_hess_from refused: shared grad mismatch %.3e > %.3e",
                grad_diff,
                tol,
            )
            return False

    # 5. Assemble full Hessian: copy shared block + HVP ONLY for active extra columns
    h_sat = np.zeros((fitter.npar, fitter.npar), dtype=np.float64)
    if shared_idx.size > 0:
        h_sat[np.ix_(shared_idx, shared_idx)] = np.asarray(
            main_cache["hess"], dtype=np.float64
        )

    active_extra = extra_idx[~fitter.frozen_mask[extra_idx]]
    if active_extra.size > 0:
        xv = jnp.asarray(fitter.x, dtype=fitter.dtype)
        args = fitter._current_args()
        chunk = 16
        eye_buf = np.zeros((chunk, fitter.npar), dtype=np.float64)
        for start in range(0, active_extra.size, chunk):
            sl = active_extra[start : start + chunk]
            eye_buf.fill(0.0)
            for row_i, col_i in enumerate(sl):
                eye_buf[row_i, col_i] = 1.0
            hv_block = np.asarray(
                fitter._jit_hessp_chunk(xv, jnp.asarray(eye_buf, dtype=fitter.dtype), *args),
                dtype=np.float64,
            )
            for row_i, col_i in enumerate(sl):
                row_v = hv_block[row_i]
                h_sat[col_i, :] = row_v
                h_sat[:, col_i] = row_v

    h_sat = np.array(
        _vk.direct_hessian_symmetrize(jnp.asarray(h_sat, dtype=fitter.dtype)),
        dtype=np.float64,
        copy=True,
    )
    h_sat[fitter.frozen_mask, :] = 0.0
    h_sat[:, fitter.frozen_mask] = 0.0
    if not np.all(np.isfinite(h_sat)):
        logger.debug("seed_fit_hess_from refused: non-finite assembled Hessian")
        return False

    fitter._store_fit_hess_cache(fitter.x, val_sat, grad_sat, h_sat)
    return True


def global_impacts_parms(fitter: Any) -> tuple[np.ndarray, np.ndarray]:
    """Exact likelihood-based global impacts (JVP/AD wrt x0 and beta0 + data-stat remainder clamping)."""
    noi_global = [fitter.nparams + int(i) for i in getattr(fitter.indata, "noiidxs", [])]
    targets = list(range(fitter.npoi)) + noi_global
    n_t = len(targets)
    n_groups = len(getattr(fitter.indata, "systgroups", []))
    if n_t == 0:
        return np.zeros((0, fitter.nsyst), dtype=np.float64), np.zeros((0, n_groups + 2), dtype=np.float64)

    x_j = jnp.asarray(fitter.x, dtype=fitter.dtype)
    nobs_j, lognobs_j, varnobs_j, x0_j, beta0_j = fitter._current_args()

    # d^2 L / (dx dx0) = -diag(cw)
    cov_t = fitter.cov[targets, :]  # (n_t, npar)
    # Per-syst x0 impact: C[t, nparams + s] * sqrt(max(cw[nparams + s], 0)) (Verus-verified kernel)
    cw_s = fitter.cw_np[fitter.nparams :]
    imp_syst = np.asarray(
        _vk.global_impacts_x0(
            jnp.asarray(cov_t[:, fitter.nparams :], dtype=fitter.dtype),
            jnp.asarray(cw_s, dtype=fitter.dtype),
        ),
        dtype=np.float64,
    )

    # Grouped impacts: [syst groups | stat | binByBinStat]
    grouped = np.zeros((n_t, n_groups + 2), dtype=np.float64)
    sgroup_idxs = getattr(fitter.indata, "systgroupidxs", [])
    for g_idx, members in enumerate(sgroup_idxs):
        if len(members) > 0:
            grouped[:, g_idx] = np.asarray(
                _vk.grouped_quadrature_impact(
                    jnp.asarray(imp_syst[:, members], dtype=fitter.dtype)
                ),
                dtype=np.float64,
            )

    # Bin-by-bin stat global impact via exact JAX Jacobian d(grad_x)/d(beta0)
    var_bb = np.zeros(n_t, dtype=np.float64)
    if fitter.bbstat.enabled and beta0_j is not None:
        def _grad_wrt_x(b0):
            return jax.grad(
                lambda xv: fitter._compute_nll_jax(xv, nobs_j, lognobs_j, varnobs_j, x0_j, b0, True, False)
            )(x_j)

        jac_b0 = np.asarray(jax.jacrev(_grad_wrt_x)(beta0_j), dtype=np.float64)
        jac_b0 = jac_b0.reshape((fitter.npar, -1))
        var_b0 = np.asarray(fitter.bbstat.residuals_beta0_variance(beta0_j), dtype=np.float64).ravel()
        dx_db0 = -cov_t @ jac_b0  # (n_t, n_beta)
        var_bb = np.asarray(
            _vk.global_impacts_bb_var(
                jnp.asarray(dx_db0, dtype=fitter.dtype),
                jnp.asarray(var_b0[None, :], dtype=fitter.dtype),
            ),
            dtype=np.float64,
        )
    grouped[:, n_groups + 1] = np.asarray(
        _vk.positivity_sqrt_init(jnp.asarray(var_bb, dtype=fitter.dtype)),
        dtype=np.float64,
    )

    # Data stat remainder (clamped >= 0, Verus-verified kernel)
    var_tot = np.array([fitter.cov[t, t] for t in targets], dtype=np.float64)
    grouped[:, n_groups] = np.asarray(
        _vk.global_impacts_data_stat_rem(
            jnp.asarray(var_tot, dtype=fitter.dtype),
            jnp.asarray(cov_t, dtype=fitter.dtype),
            jnp.asarray(fitter.cw_np, dtype=fitter.dtype),
            jnp.asarray(var_bb, dtype=fitter.dtype),
        ),
        dtype=np.float64,
    )
    return imp_syst, grouped


def chi2_mapping_response(
    fitter: Any,
    mapping_fn: Optional[Callable[[jax.Array], jax.Array]] = None,
    *,
    ndf_reduction: int = 0,
    rtol: float = 1e-10,
) -> dict[str, Any]:
    """Compute postfit mapping chi2 via exact JAX fit-response scores & rank-reduced pseudo-inverse."""
    if mapping_fn is None:
        mapping_fn = lambda xv: fitter.expected_yield(xv, profile=True, full=False)

    x_j = jnp.asarray(fitter.x, dtype=fitter.dtype)
    nobs_j, lognobs_j, varnobs_j, x0_j, beta0_j = fitter._current_args()

    def _res_fn(xv, nobs_v):
        return mapping_fn(xv) - nobs_v

    def _nll_fn(xv, nobs_v, x0_v):
        ln_v = jnp.log(jnp.where(nobs_v > 0.0, nobs_v, 1.0))
        return fitter._compute_nll_jax(xv, nobs_v, ln_v, varnobs_j, x0_v, beta0_j, True, False)

    terms = compute_fit_response_terms_jax(_res_fn, _nll_fn, x_j, nobs_j, x0_j)
    var_n = (
        np.asarray(varnobs_j, dtype=np.float64)
        if varnobs_j is not None
        else np.maximum(fitter.nobs_np, 0.0)
    )
    var_x0 = np.asarray(
        _vk.inv_precision_to_var(jnp.asarray(fitter.cw_np, dtype=fitter.dtype)),
        dtype=np.float64,
    )
    return chi2_fit_response(
        res=terms["res"],
        res_n=terms["res_n"],
        score_n=terms["score_n"],
        var_n=None if fitter.covarianceFit else var_n,
        data_cov_inv=np.asarray(fitter.data_cov_inv_j, dtype=np.float64) if fitter.covarianceFit else None,
        score_x0=terms["score_x0"],
        var_x0=var_x0,
        floating_mask=~fitter.frozen_mask,
        ndf_reduction=ndf_reduction,
        rtol=rtol,
    )


def toyassign(
    fitter: Any,
    rng: Optional[np.random.Generator] = None,
    *,
    randomize_parameters: bool = False,
    bayesian: bool = False,
) -> None:
    """Draw independent pseudodata + constraint centres (matching ``test_toy_randomization.py``)."""
    fitter._cached_fit_hess = None
    gen = np.random.default_rng() if rng is None else rng
    nexp = np.asarray(fitter.expected_yield(profile=False, full=False), dtype=np.float64)
    if fitter.chisqFit:
        var = fitter.mc_variance_np if fitter.chisqVariance == "mc" else (
            fitter.varnobs_np if fitter.varnobs_np is not None else np.maximum(nexp, 0.0)
        )
        toy_obs = gen.normal(loc=nexp, scale=np.sqrt(np.maximum(var, 0.0)))
        fitter.set_nobs(toy_obs, var)
    else:
        toy_obs = gen.poisson(np.maximum(nexp, 0.0)).astype(np.float64)
        fitter.set_nobs(toy_obs)

    # Independent normal draws per constrained nuisance centre x0
    x0_new = fitter.x.copy()
    con = fitter.cw_np > 0.0
    std_x0 = np.asarray(
        _vk.cov_to_corr_scale(jnp.asarray(fitter.cw_np, dtype=fitter.dtype)),
        dtype=np.float64,
    )
    x0_new = x0_new + gen.normal(0.0, 1.0, size=fitter.npar) * std_x0
    fitter.x0 = x0_new

    if randomize_parameters:
        x_start = fitter.x.copy()
        x_start[con] = x_start[con] + gen.normal(0.0, 1.0, size=int(np.count_nonzero(con))) * std_x0[con]
        fitter.x = x_start
        fitter.bbstat.randomize_postfit(gen)
    elif bayesian:
        fitter.bbstat.randomize_bayes(gen)
    else:
        fitter.bbstat.randomize_frequentist(gen)
