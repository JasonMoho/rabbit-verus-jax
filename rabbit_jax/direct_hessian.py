"""Analytical exact dense Hessian and Gauss-Newton Fisher matrix in pure JAX/XLA.

Ports the analytical BLAS DGEMM Hessian and Fisher formulation from upstream
``WMass/rabbit`` (PR #244 ``direct_hessian.py`` + PR #250 param-model curvature)
to pure JAX FP64, eliminating O(npar) autodiff HVP passes for dense binned
likelihoods.

Exact decomposition
-------------------
For per-bin profiled loss ``L_b(mu_b)`` (or ``L_b(n_active_b, n_zero_var_b)``
when zero-variance processes are present in static BB-stat lite mode):

    H_phys = J^T W J
             + sum_p E_p^T diag(g_p * c_p) E_p
             + diag(f''(theta) * sum_{b,p} g_{b,p} * s_{b,p} * L1_{b,p})
             + H_pm_curv
             + H_prior

where:
  - ``(g, w)`` are the exact 1st and 2nd derivatives of the Verus-verified
    per-bin profiled loss ``L_b`` (via 1 reverse + 1 forward pass in O(nbins),
    exact by the envelope theorem for all static BB-stat lite variants:
    gamma, normal-multiplicative, normal-additive, Poisson, and Chi2).
  - ``E_p`` is the effective systematic design matrix for process ``p``
    (``L_p`` if symmetric, ``L0_p + f'(theta) * L1_p`` if asymmetric).
  - ``H_pm_curv`` captures exact 2nd-order param-model curvature ``H_{pm,pm}``
    and cross curvature ``H_{pm,theta}`` (zero for ``Ones``; exact linear/cross
    for ``Mu``; block-decoupled O(nbins) for ``ABCD``, ``ExtendedABCD``,
    ``SmoothABCD``, ``SmoothExtendedABCD`` and their ``IsoMT`` subclasses;
    exact small-dim JAX autodiff for any model with ``nparams <= 64``).
  - Blinding (additive) and ``allowNegativeParam=False`` (``x_phys = u^2``)
    are folded via the exact elementwise chain rule:
        grad_x = phi' * grad_phys
        H_x    = diag(phi') H_phys diag(phi') + diag(phi'' * grad_phys)

Strict fail-closed gate
-----------------------
``can_use_direct_hessian(fitter)`` returns ``False`` (falling back to exact
chunked HVP) for any unsupported mode: sparse tensors, covariance fits,
regularizers, external likelihood terms, full or dynamic BB-stat, k-fold
MC-stat debiasing, or unsupported large parameter models.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from . import _verified_kernels as _vk
from .bin_dgemm import (
    _mirror_upper_tiles,
    _sym_upper_matmul_update,
    _sym_upper_tiles,
)
from .param_models import (
    ABCD,
    CompositeParamModel,
    ExtendedABCD,
    Mu,
    Ones,
    SmoothABCD,
    SmoothExtendedABCD,
)

#: Maximum param-model dimension handled by the generic small-dim autodiff path.
MAX_GENERIC_PARAM_MODEL_DIM = 64


# =============================================================================
# Strict Fail-Closed Eligibility Gate
# =============================================================================


def _abcd_active_bins_unique(pm: Any, nbins: int) -> bool:
    """Verify that active ABCD/SmoothABCD regions map to disjoint global bins."""
    seen: set[int] = set()
    for region, pairs in getattr(pm, "_idx", {}).items():
        if not pm._active_nonfull.get(region, False):
            continue
        for bin_i, _ in pairs:
            bi = int(bin_i)
            if bi < 0 or bi >= nbins or bi in seen:
                return False
            seen.add(bi)
    return True


def _is_fast_abcd_model(pm: Any) -> bool:
    return isinstance(pm, (ABCD, ExtendedABCD, SmoothABCD, SmoothExtendedABCD))


def _classify_param_model(pm: Any, nbins: int) -> tuple[Optional[str], Optional[str]]:
    """Return ``(strategy, ineligibility_reason)`` for ``pm``."""
    nparams = int(getattr(pm, "nparams", 0))
    if isinstance(pm, Ones) or nparams == 0:
        return "ones", None
    if isinstance(pm, Mu):
        return "mu", None
    if isinstance(pm, (ABCD, ExtendedABCD)):
        if not _abcd_active_bins_unique(pm, nbins):
            return None, "abcd_overlapping_bins"
        return "abcd", None
    if isinstance(pm, (SmoothABCD, SmoothExtendedABCD)):
        if not _abcd_active_bins_unique(pm, nbins):
            return None, "smooth_abcd_overlapping_bins"
        return "smooth_abcd", None
    if isinstance(pm, CompositeParamModel):
        if nparams <= MAX_GENERIC_PARAM_MODEL_DIM:
            return "generic_small", None
        # Allow disjoint-process composition of Mu + fast ABCD* (and Ones)
        active_subs = [m for m in pm.param_models if int(m.nparams) > 0]
        if len(active_subs) == 1:
            sub_strat, sub_reason = _classify_param_model(active_subs[0], nbins)
            if sub_strat is not None:
                return "composite_disjoint", None
            return None, sub_reason
        if len(active_subs) == 2:
            used_procs: set[int] = set()
            for m in active_subs:
                if isinstance(m, Mu):
                    procs_m = set(range(int(m.npoi)))
                elif _is_fast_abcd_model(m):
                    if not _abcd_active_bins_unique(m, nbins):
                        return None, "composite_abcd_overlapping_bins"
                    procs_m = {int(m._proc_idx)}
                else:
                    return None, "unsupported_composite_param_model"
                if used_procs & procs_m:
                    return None, "composite_overlapping_processes"
                used_procs |= procs_m
            return "composite_disjoint", None
        return None, "unsupported_composite_param_model"
    if nparams <= MAX_GENERIC_PARAM_MODEL_DIM:
        return "generic_small", None
    return None, f"unsupported_large_param_model:{type(pm).__name__}(nparams={nparams})"


def direct_hessian_ineligibility_reason(fitter: Any) -> Optional[str]:
    """Return a short reason string if direct Hessian is unsupported, else ``None``."""
    if getattr(fitter, "sparse", False) or getattr(fitter, "_logk_is_sparse", False):
        return "sparse_tensor"
    if getattr(fitter, "covarianceFit", False):
        return "covariance_fit"
    if getattr(fitter, "regularizer", None) is not None or bool(getattr(fitter, "regularizers", None)):
        return "regularizer"
    if getattr(fitter, "external_terms", None):
        return "external_terms"
    if str(getattr(fitter, "mcStatDebias", "none")) == "kfold":
        return "kfold_mcstat"

    bb = getattr(fitter, "bbstat", None)
    if bb is not None and getattr(bb, "enabled", False):
        if getattr(bb, "dynamic", False):
            return "bbstat_dynamic"
        if str(getattr(bb, "binByBinStatMode", "lite")) != "lite":
            return "bbstat_full"
        if str(getattr(bb, "binByBinStatType", "gamma")) not in (
            "gamma",
            "normal-multiplicative",
            "normal-additive",
        ):
            return f"bbstat_unsupported_type:{bb.binByBinStatType}"

    if getattr(fitter, "_has_logk", False):
        if getattr(fitter, "_logk_dense_j", None) is None:
            return "missing_dense_logk"
        if str(getattr(fitter, "systematic_type", "log_normal")) not in (
            "log_normal",
            "normal",
        ):
            return f"unsupported_systematic_type:{fitter.systematic_type}"

    nbins = int(getattr(fitter, "nbins", 0))
    if nbins <= 0:
        return "zero_bins"

    _, pm_reason = _classify_param_model(fitter.param_model, nbins)
    if pm_reason is not None:
        return pm_reason
    return None


def can_use_direct_hessian(fitter: Any) -> bool:
    """Strict fail-closed gate for analytical dense Hessian and Fisher matrix."""
    return direct_hessian_ineligibility_reason(fitter) is None


# =============================================================================
# C^2 RabbitHalf Hinge Derivatives
# =============================================================================


def _hinge_d1_d2(theta: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Exact 1st and 2nd derivatives of the asymmetric ``RabbitHalf`` hinge (Verus-verified kernels)."""
    return _vk.rabbit_half_hinge_d1(theta), _vk.rabbit_half_hinge_d2(theta)


# =============================================================================
# Per-Bin Profiled Loss Derivatives (Verus-Verified Kernels)
# =============================================================================


def _make_per_bin_loss_fn(fitter: Any, has_zero_var_procs: bool) -> Callable[..., jax.Array]:
    """Build scalar sum-of-per-bin profiled loss using Verus-verified kernels."""
    bb = fitter.bbstat
    nb = int(fitter.nbins)
    chisq_fit = bool(fitter.chisqFit)
    bb_enabled = bool(bb.enabled)
    bb_type = str(bb.binByBinStatType) if bb_enabled else "none"
    kstat = bb.kstat[:nb] if bb_enabled else None
    betamask = bb.betamask[:nb] if bb_enabled else None
    sbeta = bb.sbeta[:nb] if bb_enabled else None
    varbeta = bb.varbeta[:nb] if bb_enabled else None
    nbinsmasked = int(getattr(fitter.indata, "nbinsmasked", 0))

    def _total_bin_loss(
        a: jax.Array,
        z: jax.Array,
        nobs: jax.Array,
        varnobs: Optional[jax.Array],
        beta0: Optional[jax.Array],
        ubeta: Optional[jax.Array],
    ) -> jax.Array:
        if not bb_enabled:
            nexp_post = a
            lbeta_val = jnp.asarray(0.0, dtype=a.dtype)
        else:
            assert beta0 is not None
            assert kstat is not None and betamask is not None
            assert sbeta is not None and varbeta is not None
            b0 = beta0[:nb]
            lb0 = jnp.log(jnp.where(b0 == 0.0, jnp.ones_like(b0), b0))
            n_active_safe = jnp.where(a > 0.0, a, jnp.ones_like(a))
            nexp_profile = a + z if has_zero_var_procs else a
            z_eff = z if has_zero_var_procs else jnp.zeros_like(a)

            if chisq_fit:
                assert varnobs is not None
                if bb_type == "gamma":
                    beta = _vk.bb_profile_chisq_gamma_lite(
                        n_active_safe, z_eff, nobs, varnobs, kstat, b0, betamask
                    )
                    beta = jnp.where(betamask, b0, beta)
                elif bb_type == "normal-multiplicative":
                    beta = _vk.bb_profile_chisq_normal_mult_lite(
                        n_active_safe, z_eff, nobs, varnobs, kstat, b0, betamask
                    )
                else:
                    beta = _vk.bb_profile_chisq_normal_add_lite(
                        nexp_profile, nobs, varnobs, sbeta, varbeta, b0
                    )
            else:
                if bb_type == "gamma":
                    beta = _vk.bb_profile_poisson_gamma_lite(
                        n_active_safe, z_eff, nobs, kstat, b0, betamask
                    )
                    beta = jnp.where(betamask, b0, beta)
                elif bb_type == "normal-multiplicative":
                    beta = _vk.bb_profile_poisson_normal_mult_lite(
                        n_active_safe, z_eff, nobs, kstat, b0, betamask
                    )
                else:
                    beta = _vk.bb_profile_poisson_normal_add_lite(
                        nexp_profile, nobs, sbeta, varbeta, b0
                    )

            if ubeta is not None:
                beta_obs = beta + ubeta[:nb]
            else:
                beta_obs = beta

            if bb_type in ("gamma", "normal-multiplicative"):
                scaled_a = jnp.where(betamask, a, a * beta_obs)
                nexp_post = (z + scaled_a) if has_zero_var_procs else scaled_a
            else:
                if has_zero_var_procs:
                    a_safe = jnp.where(a > 0.0, a, jnp.ones_like(a))
                    nexp_post = a + z + sbeta * beta_obs * (a / a_safe)
                else:
                    nexp_post = a + sbeta * beta_obs

            if nbinsmasked > 0:
                b_tail = beta0[nb:]
                if ubeta is not None:
                    b_tail = b_tail + ubeta[nb:]
                beta_full = jnp.concatenate([beta_obs, b_tail], axis=0)
                lb0_full = jnp.log(jnp.where(beta0 == 0.0, jnp.ones_like(beta0), beta0))
                if bb_type == "gamma":
                    lbeta_val = _vk.bb_lbeta_gamma_reduced(beta_full, beta0, lb0_full, bb.kstat)
                elif bb_type == "normal-multiplicative":
                    lbeta_val = _vk.bb_lbeta_normal_mult(beta_full, beta0, bb.kstat, bb.betamask)
                else:
                    lbeta_val = _vk.bb_lbeta_normal_add_reduced(beta_full, beta0)
            else:
                if bb_type == "gamma":
                    lbeta_val = _vk.bb_lbeta_gamma_reduced(beta_obs, b0, lb0, kstat)
                elif bb_type == "normal-multiplicative":
                    lbeta_val = _vk.bb_lbeta_normal_mult(beta_obs, b0, kstat, betamask)
                else:
                    lbeta_val = _vk.bb_lbeta_normal_add_reduced(beta_obs, b0)

        if chisq_fit:
            assert varnobs is not None
            data_nll = _vk.chisq_nll(nexp_post, nobs, varnobs)
        else:
            data_nll = _vk.poisson_saturated_nll(nexp_post, nobs)
        return data_nll + lbeta_val

    return _total_bin_loss


# =============================================================================
# Param-Model Block Builders (Mu, ABCD, ExtendedABCD, SmoothABCD,
# SmoothExtendedABCD, generic small nparams <= 64, disjoint Composite)
# =============================================================================


def _abcd_region_spec(pm: Any) -> dict[str, Any]:
    """Precompute static index arrays for ``ABCD`` or ``ExtendedABCD``."""
    is_ext = isinstance(pm, ExtendedABCD)
    free_regions = ("A", "B", "C", "Ax", "Bx") if is_ext else ("A", "B", "C")
    all_regions = free_regions + ("D",)
    active_regions = [r for r in all_regions if pm._active_nonfull.get(r, False)]
    bin_idx_np = np.stack(
        [np.array([int(pair[0]) for pair in pm._idx[r]], dtype=np.int32) for r in active_regions],
        axis=1,
    )  # (n, n_act_R)
    return {
        "is_ext": is_ext,
        "K": len(free_regions),
        "n": int(pm.n_bins),
        "proc_idx": int(pm._proc_idx),
        "active_regions": tuple(active_regions),
        "bin_idx": jnp.asarray(bin_idx_np, dtype=jnp.int32),
        "yield_correction": bool(pm.yield_correction),
        "mc_factor_D": jnp.asarray(pm.mc_factor_D, dtype=pm.indata.dtype),
    }


def _abcd_eval_active_one(
    u: jax.Array,
    mc_fac: jax.Array,
    *,
    is_ext: bool,
    active_regions: tuple[str, ...],
    yield_correction: bool,
) -> jax.Array:
    """Evaluate active region values for a single ABCD / ExtendedABCD tuple."""
    sq = _vk.positivity_square_map(u)
    if is_ext:
        a, b, c, ax, bx = sq[0], sq[1], sq[2], sq[3], sq[4]
        d = _vk.extended_abcd_predict_d(a, b, c, ax, bx)
        if yield_correction:
            d = _vk.abcd_apply_yield_corr(d, mc_fac)
        vals = {"A": a, "B": b, "C": c, "Ax": ax, "Bx": bx, "D": d}
    else:
        a, b, c = sq[0], sq[1], sq[2]
        d = _vk.abcd_predict_d(a, b, c)
        if yield_correction:
            d = _vk.abcd_apply_yield_corr(d, mc_fac)
        vals = {"A": a, "B": b, "C": c, "D": d}
    return jnp.stack([vals[r] for r in active_regions], axis=0)


def _smooth_abcd_eval_regions(
    c: jax.Array, B: jax.Array, *, is_ext: bool, yield_correction: bool, mc_fac: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Evaluate SmoothABCD / SmoothExtendedABCD free regions, predicted D, and log-exponents."""
    R_free = _vk.axis_exp_poly_rate(jnp.einsum("kmp,ps->kms", c, B))
    if is_ext:
        a, b, c_, ax, bx = R_free[0], R_free[1], R_free[2], R_free[3], R_free[4]
        R_D = _vk.extended_abcd_predict_d(a, b, c_, ax, bx)
        alpha_D = jnp.stack(
            [
                _vk.direct_hessian_smooth_abcd_alpha_inv(a, -2.0),
                jnp.full_like(a, 2.0),
                jnp.ones_like(a),
                jnp.ones_like(a),
                _vk.direct_hessian_smooth_abcd_alpha_inv(bx, -1.0),
            ],
            axis=0,
        )
    else:
        a, b, c_ = R_free[0], R_free[1], R_free[2]
        R_D = _vk.abcd_predict_d(a, b, c_)
        alpha_D = jnp.stack(
            [
                jnp.ones_like(a),
                _vk.direct_hessian_smooth_abcd_alpha_inv(b, -1.0),
                jnp.ones_like(a),
            ],
            axis=0,
        )
    if yield_correction:
        R_D = _vk.abcd_apply_yield_corr(R_D, mc_fac)
    return R_free, R_D, alpha_D


def _smooth_abcd_region_spec(pm: Any) -> dict[str, Any]:
    """Precompute static index arrays for ``SmoothABCD`` or ``SmoothExtendedABCD``."""
    is_ext = isinstance(pm, SmoothExtendedABCD)
    free_regions = ("A", "B", "C", "Ax", "Bx") if is_ext else ("A", "B", "C")
    n_outer = int(pm.n_outer)
    n_smooth = int(pm.n_smooth)
    idx_by_region = {}
    for r in free_regions + ("D",):
        if pm._active_nonfull.get(r, False):
            arr = np.array([int(pair[0]) for pair in pm._idx[r]], dtype=np.int32).reshape(
                (n_outer, n_smooth)
            )
            idx_by_region[r] = jnp.asarray(arr, dtype=jnp.int32)
    return {
        "is_ext": is_ext,
        "K": len(free_regions),
        "free_regions": free_regions,
        "n_outer": n_outer,
        "n_smooth": n_smooth,
        "P": int(pm.order) + 1,
        "proc_idx": int(pm._proc_idx),
        "basis": jnp.asarray(pm.basis, dtype=pm.indata.dtype),  # (P, n_smooth)
        "idx_by_region": idx_by_region,
        "yield_correction": bool(pm.yield_correction),
        "mc_factor_D": jnp.asarray(pm.mc_factor_D, dtype=pm.indata.dtype).reshape(
            (n_outer, n_smooth)
        ),
    }


def _compute_abcd_blocks(
    spec: dict[str, Any],
    x_pm: jax.Array,
    q: jax.Array,
    dq: jax.Array,
    g_bp: jax.Array,
    w_pstar: jax.Array,
    W_pstar_theta: Optional[jax.Array],
    logk_obs: Optional[jax.Array],
    fp: Optional[jax.Array],
    symmetric: bool,
    *,
    is_fisher: bool,
) -> tuple[jax.Array, jax.Array, Optional[jax.Array]]:
    """Exact block-decoupled `(grad_pm, H_pp, H_pt)` for ``ABCD`` / ``ExtendedABCD``."""
    K = spec["K"]
    n = spec["n"]
    pstar = spec["proc_idx"]
    bin_idx = spec["bin_idx"]  # (n, n_act)
    is_ext = spec["is_ext"]
    active_regions = spec["active_regions"]
    yield_correction = spec["yield_correction"]
    mc_fac = spec["mc_factor_D"]

    # Reshape parameters [A(n) | B(n) | C(n) | ...] -> U of shape (n, K)
    U = x_pm.reshape((K, n)).T  # (n, K)

    def _eval_one(u_m, mc_m):
        return _abcd_eval_active_one(
            u_m,
            mc_m,
            is_ext=is_ext,
            active_regions=active_regions,
            yield_correction=yield_correction,
        )

    dR_du = jax.vmap(jax.jacfwd(_eval_one, argnums=0))(U, mc_fac)  # (n, n_act, K)

    q_act = q[bin_idx, pstar]  # (n, n_act)
    g_act = g_bp[bin_idx, pstar]  # (n, n_act)
    dq_act = dq[bin_idx, pstar]  # (n, n_act)
    w_act = w_pstar[bin_idx]  # (n, n_act)

    J_loc = q_act[..., None] * dR_du  # (n, n_act, K)
    grad_loc = jnp.einsum("mr,mrk->mk", g_act, J_loc)  # (n, K)
    grad_pm = grad_loc.T.reshape((K * n,))

    blocks = jnp.einsum("mr,mrk,mrl->mkl", w_act, J_loc, J_loc)  # (n, K, K)
    if not is_fisher:
        wt_m = g_act * q_act  # (n, n_act)

        def _hess_one(u_m, mc_m, w_m):
            return jax.hessian(lambda u_: jnp.sum(w_m * _eval_one(u_, mc_m)))(u_m)

        blocks = blocks + jax.vmap(_hess_one)(U, mc_fac, wt_m)

    # Scatter (n, K, K) into (K, n, K, n) along m1 == m2.
    # Separated advanced indices (m_idx, m_idx) place axis n first -> shape (n, K, K).
    H_pp = jnp.zeros((K, n, K, n), dtype=x_pm.dtype)
    m_idx = jnp.arange(n, dtype=jnp.int32)
    H_pp = H_pp.at[:, m_idx, :, m_idx].set(blocks)
    H_pp = H_pp.reshape((K * n, K * n))

    H_pt: Optional[jax.Array] = None
    if W_pstar_theta is not None:
        W_act = W_pstar_theta[bin_idx]  # (n, n_act, nsyst)
        H_pt_loc = jnp.einsum("mrk,mrs->mks", J_loc, W_act)  # (n, K, nsyst)
        if (not is_fisher) and logk_obs is not None:
            lk_act = logk_obs[bin_idx, pstar, :]  # (n, n_act, k_dim)
            V_loc = (g_act * dq_act)[..., None] * dR_du  # (n, n_act, K)
            if symmetric:
                H_pt_loc = H_pt_loc + jnp.einsum("mrk,mrs->mks", V_loc, lk_act)
            else:
                assert fp is not None
                nsyst = int(fp.shape[0])
                C0 = jnp.einsum("mrk,mrs->mks", V_loc, lk_act[..., :nsyst])
                C1 = jnp.einsum("mrk,mrs->mks", V_loc, lk_act[..., nsyst:])
                H_pt_loc = H_pt_loc + _vk.direct_hessian_asym_combine(C0, C1, fp[None, None, :])
        H_pt = jnp.transpose(H_pt_loc, (1, 0, 2)).reshape((K * n, -1))

    return grad_pm, H_pp, H_pt


def _compute_smooth_abcd_blocks(
    spec: dict[str, Any],
    x_pm: jax.Array,
    q: jax.Array,
    dq: jax.Array,
    g_bp: jax.Array,
    w_pstar: jax.Array,
    W_pstar_theta: Optional[jax.Array],
    logk_obs: Optional[jax.Array],
    fp: Optional[jax.Array],
    symmetric: bool,
    *,
    is_fisher: bool,
) -> tuple[jax.Array, jax.Array, Optional[jax.Array]]:
    """Exact block-decoupled `(grad_pm, H_pp, H_pt)` for ``SmoothABCD`` / ``SmoothExtendedABCD``."""
    K = spec["K"]
    free_regions = spec["free_regions"]
    n_outer = spec["n_outer"]
    n_smooth = spec["n_smooth"]
    P = spec["P"]
    pstar = spec["proc_idx"]
    B = spec["basis"]  # (P, n_smooth)
    idx_by_region = spec["idx_by_region"]
    is_ext = spec["is_ext"]
    yield_correction = spec["yield_correction"]
    mc_fac = spec["mc_factor_D"]
    dtype = x_pm.dtype

    c = x_pm.reshape((K, n_outer, P))
    R_free, R_D, alpha_D = _smooth_abcd_eval_regions(
        c, B, is_ext=is_ext, yield_correction=yield_correction, mc_fac=mc_fac
    )

    grad_kmp = jnp.zeros((K, n_outer, P), dtype=dtype)
    H_blocks = jnp.zeros((K, K, n_outer, P, P), dtype=dtype)
    nsyst = int(W_pstar_theta.shape[1]) if W_pstar_theta is not None else 0
    H_pt_kmp = jnp.zeros((K, n_outer, P, nsyst), dtype=dtype) if W_pstar_theta is not None else None

    # Free regions: each free region r only touches block (r, r) with alpha = e_r
    for r_idx, r_name in enumerate(free_regions):
        if r_name not in idx_by_region:
            continue
        idx_R = idx_by_region[r_name]  # (n_outer, n_smooth)
        val_R = R_free[r_idx]  # (n_outer, n_smooth)
        q_R = q[idx_R, pstar]
        g_R = g_bp[idx_R, pstar]
        w_R = w_pstar[idx_R]

        qR = q_R * val_R
        grad_kmp = grad_kmp.at[r_idx].add(jnp.einsum("ms,ps->mp", g_R * qR, B))

        omega_R = (
            _vk.direct_hessian_fisher_omega(w_R, qR)
            if is_fisher
            else _vk.direct_hessian_smooth_abcd_omega(w_R, qR, g_R)
        )
        G_r = jnp.einsum("ms,ps,qs->mpq", omega_R, B, B)  # (n_outer, P, P)
        H_blocks = H_blocks.at[r_idx, r_idx].add(G_r)

        if H_pt_kmp is not None and W_pstar_theta is not None:
            W_R = W_pstar_theta[idx_R]  # (n_outer, n_smooth, nsyst)
            H_pt_kmp = H_pt_kmp.at[r_idx].add(jnp.einsum("ps,ms,mst->mpt", B, qR, W_R))
            if (not is_fisher) and logk_obs is not None:
                dq_R = dq[idx_R, pstar]
                V_R = g_R * dq_R * val_R
                lk_R = logk_obs[idx_R, pstar, :]
                if symmetric:
                    H_pt_kmp = H_pt_kmp.at[r_idx].add(
                        jnp.einsum("ps,ms,mst->mpt", B, V_R, lk_R)
                    )
                else:
                    assert fp is not None
                    C0 = jnp.einsum("ps,ms,mst->mpt", B, V_R, lk_R[..., :nsyst])
                    C1 = jnp.einsum("ps,ms,mst->mpt", B, V_R, lk_R[..., nsyst:])
                    H_pt_kmp = H_pt_kmp.at[r_idx].add(
                        _vk.direct_hessian_asym_combine(C0, C1, fp[None, None, :])
                    )

    # Predicted region D: couples all K free regions within each outer bin m
    if "D" in idx_by_region:
        idx_D = idx_by_region["D"]
        q_D = q[idx_D, pstar]
        g_D = g_bp[idx_D, pstar]
        w_D = w_pstar[idx_D]

        qD = q_D * R_D
        grad_kmp = grad_kmp + jnp.einsum("kms,ms,ps->kmp", alpha_D, g_D * qD, B)

        omega_D = (
            _vk.direct_hessian_fisher_omega(w_D, qD)
            if is_fisher
            else _vk.direct_hessian_smooth_abcd_omega(w_D, qD, g_D)
        )
        G_D = jnp.einsum("ims,jms,ms,ps,qs->ijmpq", alpha_D, alpha_D, omega_D, B, B)
        H_blocks = H_blocks + G_D

        if H_pt_kmp is not None and W_pstar_theta is not None:
            W_D = W_pstar_theta[idx_D]  # (n_outer, n_smooth, nsyst)
            H_pt_kmp = H_pt_kmp + jnp.einsum("kms,ps,ms,mst->kmpt", alpha_D, B, qD, W_D)
            if (not is_fisher) and logk_obs is not None:
                dq_D = dq[idx_D, pstar]
                V_D = g_D * dq_D * R_D
                lk_D = logk_obs[idx_D, pstar, :]
                if symmetric:
                    H_pt_kmp = H_pt_kmp + jnp.einsum(
                        "kms,ps,ms,mst->kmpt", alpha_D, B, V_D, lk_D
                    )
                else:
                    assert fp is not None
                    C0 = jnp.einsum("kms,ps,ms,mst->kmpt", alpha_D, B, V_D, lk_D[..., :nsyst])
                    C1 = jnp.einsum("kms,ps,ms,mst->kmpt", alpha_D, B, V_D, lk_D[..., nsyst:])
                    H_pt_kmp = H_pt_kmp + _vk.direct_hessian_asym_combine(
                        C0, C1, fp[None, None, None, :]
                    )

    # Scatter H_blocks (K, K, n_outer, P, P) into (K, n_outer, P, K, n_outer, P) on m1 == m2
    n_pm = K * n_outer * P
    H_pp = jnp.zeros((K, n_outer, P, K, n_outer, P), dtype=dtype)
    m_idx = jnp.arange(n_outer, dtype=jnp.int32)
    # Transpose H_blocks from (K, K, n_outer, P, P) -> (n_outer, K, P, K, P)
    H_pp = H_pp.at[:, m_idx, :, :, m_idx, :].set(jnp.transpose(H_blocks, (2, 0, 3, 1, 4)))
    H_pp = H_pp.reshape((n_pm, n_pm))

    grad_pm = grad_kmp.reshape((n_pm,))
    H_pt = H_pt_kmp.reshape((n_pm, nsyst)) if H_pt_kmp is not None else None
    return grad_pm, H_pp, H_pt


def _abcd_cross_gn_with_matrix(
    spec: dict[str, Any],
    is_smooth: bool,
    x_pm: jax.Array,
    q: jax.Array,
    W_pstar_other: jax.Array,
) -> jax.Array:
    """Compute ``J_abcd^T @ W_pstar_other`` (shape ``(n_abcd, n_other)``) without dense ``J_abcd``."""
    pstar = spec["proc_idx"]
    if not is_smooth:
        K = spec["K"]
        n = spec["n"]
        bin_idx = spec["bin_idx"]
        U = x_pm.reshape((K, n)).T
        mc_fac = spec["mc_factor_D"]

        def _eval_one(u_m, mc_m):
            return _abcd_eval_active_one(
                u_m,
                mc_m,
                is_ext=spec["is_ext"],
                active_regions=spec["active_regions"],
                yield_correction=spec["yield_correction"],
            )

        dR_du = jax.vmap(jax.jacfwd(_eval_one, argnums=0))(U, mc_fac)
        J_loc = q[bin_idx, pstar][..., None] * dR_du
        W_act = W_pstar_other[bin_idx]
        cross = jnp.einsum("mrk,mro->mko", J_loc, W_act)
        return jnp.transpose(cross, (1, 0, 2)).reshape((K * n, -1))

    # SmoothABCD / SmoothExtendedABCD
    K = spec["K"]
    free_regions = spec["free_regions"]
    n_outer = spec["n_outer"]
    P = spec["P"]
    B = spec["basis"]
    idx_by_region = spec["idx_by_region"]
    is_ext = spec["is_ext"]
    yield_correction = spec["yield_correction"]
    mc_fac = spec["mc_factor_D"]
    n_other = int(W_pstar_other.shape[1])

    c = x_pm.reshape((K, n_outer, P))
    R_free, R_D, alpha_D = _smooth_abcd_eval_regions(
        c, B, is_ext=is_ext, yield_correction=yield_correction, mc_fac=mc_fac
    )

    out = jnp.zeros((K, n_outer, P, n_other), dtype=x_pm.dtype)
    for r_idx, r_name in enumerate(free_regions):
        if r_name not in idx_by_region:
            continue
        idx_R = idx_by_region[r_name]
        qR = q[idx_R, pstar] * R_free[r_idx]
        W_R = W_pstar_other[idx_R]
        out = out.at[r_idx].add(jnp.einsum("ps,ms,mso->mpo", B, qR, W_R))
    if "D" in idx_by_region:
        idx_D = idx_by_region["D"]
        qD = q[idx_D, pstar] * R_D
        W_D = W_pstar_other[idx_D]
        out = out + jnp.einsum("kms,ps,ms,mso->kmpo", alpha_D, B, qD, W_D)
    return out.reshape((K * n_outer * P, n_other))


# =============================================================================
# Core Analytical Kernel Builder
# =============================================================================


def build_direct_hessian_kernels(
    fitter: Any,
) -> tuple[Callable[..., tuple[jax.Array, jax.Array, jax.Array]], Callable[..., jax.Array]]:
    """Build JIT-compiled ``(val_grad_hess_fn, fisher_fn)`` for an eligible ``JaxFitter``.

    Both kernels accept ``(x, nobs, lognobs, varnobs, x0, beta0)`` matching
    ``fitter._current_args()`` so they drop directly into ``JaxFitter``.
    """
    reason = direct_hessian_ineligibility_reason(fitter)
    if reason is not None:
        raise ValueError(f"Direct Hessian is not eligible for this fitter: {reason}")

    nb = int(fitter.nbins)
    nproc = int(fitter.nproc)
    npoi = int(fitter.npoi)
    nparams = int(fitter.nparams)
    nsyst = int(fitter.nsyst)
    npar = int(fitter.npar)
    dtype = fitter.dtype
    allow_neg = bool(fitter.allowNegativeParam)
    has_logk = bool(fitter._has_logk)
    symmetric = bool(fitter.symmetric_tensor)
    sys_type = str(fitter.systematic_type)
    pm = fitter.param_model
    cw = fitter.cw
    norm_obs_host = fitter._norm_dense_j[:nb]
    logk_obs_host = fitter._logk_dense_j[:nb] if has_logk else None

    bb = fitter.bbstat
    bb_enabled = bool(bb.enabled)
    zv_mask: Optional[jax.Array] = None
    has_zero_var_procs = False
    if bb_enabled and bb.proc_zero_var_mask is not None:
        zv_np = np.asarray(bb.proc_zero_var_mask[:nb], dtype=bool)
        if np.any(zv_np):
            has_zero_var_procs = True
            zv_mask = jnp.asarray(zv_np)

    total_bin_loss = _make_per_bin_loss_fn(fitter, has_zero_var_procs)
    strategy, _ = _classify_param_model(pm, nb)
    assert strategy is not None

    # Precompute static param-model specs
    abcd_spec: Optional[dict[str, Any]] = None
    smooth_spec: Optional[dict[str, Any]] = None
    comp_specs: Optional[list[dict[str, Any]]] = None

    if strategy == "abcd":
        abcd_spec = _abcd_region_spec(pm)
    elif strategy == "smooth_abcd":
        smooth_spec = _smooth_abcd_region_spec(pm)
    elif strategy == "composite_disjoint":
        comp_specs = []
        poi_off = 0
        pou_off = npoi
        for sub in pm.param_models:
            s_npoi = int(sub.npoi)
            s_npou = int(sub.npou)
            if s_npoi + s_npou == 0:
                continue
            if isinstance(sub, Mu):
                idxs = list(range(poi_off, poi_off + s_npoi))
                comp_specs.append({"kind": "mu", "model": sub, "idxs": idxs, "npoi": s_npoi})
            elif isinstance(sub, (ABCD, ExtendedABCD)):
                idxs = list(range(pou_off, pou_off + s_npou))
                comp_specs.append(
                    {"kind": "abcd", "model": sub, "idxs": idxs, "spec": _abcd_region_spec(sub)}
                )
            elif isinstance(sub, (SmoothABCD, SmoothExtendedABCD)):
                idxs = list(range(pou_off, pou_off + s_npou))
                comp_specs.append(
                    {
                        "kind": "smooth_abcd",
                        "model": sub,
                        "idxs": idxs,
                        "spec": _smooth_abcd_region_spec(sub),
                    }
                )
            poi_off += s_npoi
            pou_off += s_npou

    def _eval_rnorm(x_pm: jax.Array) -> jax.Array:
        rn = pm.compute(x_pm, full=False)
        if rn.shape[0] == 1 and nb > 1:
            return jnp.broadcast_to(rn, (nb, nproc))
        return rn[:nb]

    def _core(
        x: jax.Array,
        nobs: jax.Array,
        lognobs: jax.Array,
        varnobs: Optional[jax.Array],
        x0: jax.Array,
        beta0: Optional[jax.Array],
        blinding_poi: Optional[jax.Array],
        blinding_theta: Optional[jax.Array],
        norm_obs: jax.Array,
        logk_obs: Optional[jax.Array],
        *,
        is_fisher: bool,
        include_prior: bool = True,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        del lognobs
        logk_obs_2d = logk_obs.reshape((nb * nproc, -1)) if (has_logk and logk_obs is not None) else None
        # 1. Physical coordinates and elementwise coordinate-map derivatives
        if blinding_poi is not None or blinding_theta is not None:
            u_poi = x[:npoi] + blinding_poi if blinding_poi is not None else x[:npoi]
            u_mid = x[npoi:nparams]
            u_th = x[nparams:] + blinding_theta if blinding_theta is not None else x[nparams:]
            u_all = jnp.concatenate([u_poi, u_mid, u_th], axis=0)
        else:
            u_all = x

        if (not allow_neg) and npoi > 0:
            x_phys = jnp.concatenate(
                [_vk.positivity_square_map(u_all[:npoi]), u_all[npoi:]], axis=0
            )
            phi_d1 = jnp.concatenate(
                [_vk.positivity_square_d1(u_all[:npoi]), jnp.ones((npar - npoi,), dtype=dtype)],
                axis=0,
            )
            phi_d2 = jnp.concatenate(
                [jnp.full((npoi,), 2.0, dtype=dtype), jnp.zeros((npar - npoi,), dtype=dtype)],
                axis=0,
            )
        else:
            x_phys = u_all
            phi_d1 = None
            phi_d2 = None

        x_pm = x_phys[:nparams]
        theta = x_phys[nparams:]

        # 2. Forward yields: mu = q(theta) * r(x_pm)
        rnorm = _eval_rnorm(x_pm)  # (nb, nproc)
        fp: Optional[jax.Array] = None
        fpp: Optional[jax.Array] = None

        if has_logk:
            assert logk_obs_2d is not None and logk_obs is not None
            if symmetric:
                mta = theta
            else:
                mta = _vk.rabbit_half_mthetaalpha(theta)
                fp, fpp = _hinge_d1_d2(theta)
            eta = jnp.matmul(logk_obs_2d, mta).reshape((nb, nproc))
            if sys_type == "log_normal":
                q = _vk.direct_hessian_log_normal_q(norm_obs, eta)
                dq = _vk.direct_hessian_log_normal_dq(q, eta)
                mu = q * rnorm
                s_fac = _vk.direct_hessian_log_normal_dq(mu, eta)
                c_fac = s_fac
            else:  # normal
                q = _vk.direct_hessian_normal_q(norm_obs, eta)
                dq = jnp.ones_like(q)
                mu = q * rnorm
                s_fac = rnorm
                c_fac = jnp.zeros_like(mu)
        else:
            q = norm_obs
            dq = jnp.zeros_like(norm_obs)
            mu = q * rnorm
            s_fac = jnp.zeros_like(mu)
            c_fac = jnp.zeros_like(mu)

        # 3. Exact per-bin profiled loss value, 1st derivative, and 2nd derivative
        if has_zero_var_procs:
            assert zv_mask is not None
            a_bin = jnp.sum(jnp.where(zv_mask, 0.0, mu), axis=-1)
            z_bin = jnp.sum(jnp.where(zv_mask, mu, 0.0), axis=-1)
        else:
            a_bin = jnp.sum(mu, axis=-1)
            z_bin = jnp.zeros_like(a_bin)

        if is_fisher:
            nobs_eval = jax.lax.stop_gradient(a_bin + z_bin)
            beta0_eval = bb.default_beta0() if bb_enabled else None
            ubeta_eval = None
        else:
            nobs_eval = nobs
            beta0_eval = beta0
            ubeta_eval = bb.ubeta if bb_enabled else None

        ones_b = jnp.ones_like(a_bin)
        if not has_zero_var_procs:
            if not bb_enabled:
                if bool(fitter.chisqFit):
                    assert varnobs is not None
                    val_data = _vk.chisq_nll(a_bin, nobs_eval, varnobs)
                    g_a = _vk.chisq_nll_d1(a_bin, nobs_eval, varnobs)
                    w_aa = _vk.chisq_nll_d2(varnobs)
                else:
                    val_data = _vk.poisson_saturated_nll(a_bin, nobs_eval)
                    g_a = _vk.poisson_nll_d1(a_bin, nobs_eval)
                    w_aa = _vk.poisson_nll_d2(a_bin, nobs_eval)
            else:
                def _loss_1d(a_v: jax.Array) -> jax.Array:
                    return total_bin_loss(a_v, z_bin, nobs_eval, varnobs, beta0_eval, ubeta_eval)

                val_data, g_a = jax.value_and_grad(_loss_1d)(a_bin)
                _, w_aa = jax.jvp(jax.grad(_loss_1d), (a_bin,), (ones_b,))
            g_z = jnp.zeros_like(g_a)
            w_az = jnp.zeros_like(w_aa)
            w_zz = jnp.zeros_like(w_aa)
            g_bp = jnp.broadcast_to(g_a[:, None], (nb, nproc))
        else:
            zeros_b = jnp.zeros_like(a_bin)

            def _loss_2d(a_v: jax.Array, z_v: jax.Array) -> jax.Array:
                return total_bin_loss(a_v, z_v, nobs_eval, varnobs, beta0_eval, ubeta_eval)

            val_data, (g_a, g_z) = jax.value_and_grad(_loss_2d, argnums=(0, 1))(a_bin, z_bin)
            grad_2d = jax.grad(_loss_2d, argnums=(0, 1))
            _, (w_aa, w_az) = jax.jvp(grad_2d, (a_bin, z_bin), (ones_b, zeros_b))
            _, (_, w_zz) = jax.jvp(grad_2d, (a_bin, z_bin), (zeros_b, ones_b))
            assert zv_mask is not None
            g_bp = jnp.where(zv_mask, g_z[:, None], g_a[:, None])

        # 4. Systematic Jacobian, gradient, Gauss-Newton block, and 2nd-order curvature
        J_a_theta: Optional[jax.Array] = None
        J_z_theta: Optional[jax.Array] = None
        W_a_theta: Optional[jax.Array] = None
        W_z_theta: Optional[jax.Array] = None

        if nsyst > 0 and has_logk:
            assert logk_obs is not None

            def _contract_theta(weight_bp: jax.Array) -> jax.Array:
                if symmetric:
                    return jnp.einsum("bp,bps->bs", weight_bp, logk_obs)
                assert fp is not None
                M = jnp.einsum("bp,bpk->bk", weight_bp, logk_obs)
                return _vk.direct_hessian_asym_combine(M[:, :nsyst], M[:, nsyst:], fp[None, :])

            tiles_tt = _sym_upper_tiles(nsyst)
            if not has_zero_var_procs:
                J_a_theta = _contract_theta(s_fac)  # (nb, nsyst)
                grad_theta = jnp.matmul(g_a, J_a_theta)  # (nsyst,)
                W_a_theta = w_aa[:, None] * J_a_theta
                if tiles_tt:
                    H_tt = _sym_upper_matmul_update(
                        jnp.zeros((nsyst, nsyst), dtype=dtype), J_a_theta, W_a_theta, tiles_tt
                    )
                else:
                    H_tt = jnp.matmul(J_a_theta.T, W_a_theta)
            else:
                assert zv_mask is not None
                J_a_theta = _contract_theta(jnp.where(zv_mask, 0.0, s_fac))
                J_z_theta = _contract_theta(jnp.where(zv_mask, s_fac, 0.0))
                grad_theta = jnp.matmul(g_a, J_a_theta) + jnp.matmul(g_z, J_z_theta)
                W_a_theta = _vk.direct_hessian_weighted_jac_2ch(
                    w_aa[:, None], J_a_theta, w_az[:, None], J_z_theta
                )
                W_z_theta = _vk.direct_hessian_weighted_jac_2ch(
                    w_az[:, None], J_a_theta, w_zz[:, None], J_z_theta
                )
                if tiles_tt:
                    H_tt = _sym_upper_matmul_update(
                        jnp.zeros((nsyst, nsyst), dtype=dtype), J_a_theta, W_a_theta, tiles_tt
                    )
                    H_tt = _sym_upper_matmul_update(H_tt, J_z_theta, W_z_theta, tiles_tt)
                else:
                    H_tt = jnp.matmul(J_a_theta.T, W_a_theta) + jnp.matmul(J_z_theta.T, W_z_theta)

            if not is_fisher:
                # 2nd-order log-normal process loop: sum_p E_p^T diag(g_p * c_p) E_p
                if sys_type == "log_normal":
                    u_bp = g_bp * c_fac  # (nb, nproc)

                    def _accum_proc(p: Any, H_acc: jax.Array) -> jax.Array:
                        u_p = u_bp[:, p]
                        lk_p = jax.lax.dynamic_index_in_dim(
                            logk_obs, p, axis=1, keepdims=False
                        )
                        if symmetric:
                            E_p = lk_p
                        else:
                            assert fp is not None
                            E_p = _vk.direct_hessian_asym_combine(
                                lk_p[:, :nsyst], lk_p[:, nsyst:], fp[None, :]
                            )
                        return _sym_upper_matmul_update(H_acc, u_p[:, None] * E_p, E_p, tiles_tt)

                    H_tt = jax.lax.fori_loop(0, nproc, _accum_proc, H_tt)

                if tiles_tt:
                    H_tt = _mirror_upper_tiles(H_tt, tiles_tt)

                # 2nd-order diagonal RabbitHalf hinge curvature
                if not symmetric:
                    assert fpp is not None
                    gs_bp = g_bp * s_fac  # (nb, nproc)
                    diag_m2 = fpp * jnp.einsum("bp,bps->s", gs_bp, logk_obs[:, :, nsyst:])
                    s_idx = jnp.arange(nsyst, dtype=jnp.int32)
                    H_tt = H_tt.at[s_idx, s_idx].add(diag_m2)
            elif tiles_tt:
                H_tt = _mirror_upper_tiles(H_tt, tiles_tt)
        elif nsyst > 0:
            grad_theta = jnp.zeros((nsyst,), dtype=dtype)
            H_tt = jnp.zeros((nsyst, nsyst), dtype=dtype)
            W_a_theta = jnp.zeros((nb, nsyst), dtype=dtype)
            W_z_theta = jnp.zeros((nb, nsyst), dtype=dtype) if has_zero_var_procs else None
        else:
            grad_theta = jnp.zeros((0,), dtype=dtype)
            H_tt = jnp.zeros((0, 0), dtype=dtype)

        def _pstar_weights(pstar: int) -> tuple[jax.Array, Optional[jax.Array]]:
            if not has_zero_var_procs:
                return w_aa, W_a_theta
            assert zv_mask is not None
            z_p = zv_mask[:, pstar]
            w_p = jnp.where(z_p, w_zz, w_aa)
            if W_a_theta is None:
                return w_p, None
            assert W_z_theta is not None
            W_pt = jnp.where(z_p[:, None], W_z_theta, W_a_theta)
            return w_p, W_pt

        # 5. Param-model blocks: grad_pm, H_pp, H_pt
        if strategy == "ones":
            grad_pm = jnp.zeros((0,), dtype=dtype)
            H_pp = jnp.zeros((0, 0), dtype=dtype)
            H_pt = jnp.zeros((0, nsyst), dtype=dtype)

        elif strategy == "mu":
            J_pm = q[:, :npoi]  # (nb, npoi)
            if not has_zero_var_procs:
                grad_pm = jnp.matmul(g_a, J_pm)
                H_pp = jnp.matmul((w_aa[:, None] * J_pm).T, J_pm)
                H_pt = (
                    jnp.matmul(J_pm.T, W_a_theta)
                    if (nsyst > 0 and W_a_theta is not None)
                    else jnp.zeros((npoi, nsyst), dtype=dtype)
                )
            else:
                assert zv_mask is not None
                zv_poi = zv_mask[:, :npoi]
                J_a_pm = jnp.where(zv_poi, 0.0, J_pm)
                J_z_pm = jnp.where(zv_poi, J_pm, 0.0)
                grad_pm = jnp.matmul(g_a, J_a_pm) + jnp.matmul(g_z, J_z_pm)
                W_a_pm = _vk.direct_hessian_weighted_jac_2ch(
                    w_aa[:, None], J_a_pm, w_az[:, None], J_z_pm
                )
                W_z_pm = _vk.direct_hessian_weighted_jac_2ch(
                    w_az[:, None], J_a_pm, w_zz[:, None], J_z_pm
                )
                H_pp = jnp.matmul(J_a_pm.T, W_a_pm) + jnp.matmul(J_z_pm.T, W_z_pm)
                if nsyst > 0 and W_a_theta is not None:
                    assert W_z_theta is not None
                    H_pt = jnp.matmul(J_a_pm.T, W_a_theta) + jnp.matmul(J_z_pm.T, W_z_theta)
                else:
                    H_pt = jnp.zeros((npoi, nsyst), dtype=dtype)

            if (not is_fisher) and nsyst > 0 and has_logk:
                assert logk_obs is not None
                v_poi = g_bp[:, :npoi] * dq[:, :npoi]  # (nb, npoi)
                if symmetric:
                    H_pt = H_pt + jnp.einsum("ba,bas->as", v_poi, logk_obs[:, :npoi, :])
                else:
                    assert fp is not None
                    C0 = jnp.einsum("ba,bas->as", v_poi, logk_obs[:, :npoi, :nsyst])
                    C1 = jnp.einsum("ba,bas->as", v_poi, logk_obs[:, :npoi, nsyst:])
                    H_pt = H_pt + _vk.direct_hessian_asym_combine(C0, C1, fp[None, :])

        elif strategy == "abcd":
            assert abcd_spec is not None
            w_p, W_pt = _pstar_weights(abcd_spec["proc_idx"])
            grad_pm, H_pp, H_pt_opt = _compute_abcd_blocks(
                abcd_spec,
                x_pm,
                q,
                dq,
                g_bp,
                w_p,
                W_pt if nsyst > 0 else None,
                logk_obs if has_logk else None,
                fp,
                symmetric,
                is_fisher=is_fisher,
            )
            H_pt = (
                H_pt_opt if H_pt_opt is not None else jnp.zeros((nparams, nsyst), dtype=dtype)
            )

        elif strategy == "smooth_abcd":
            assert smooth_spec is not None
            w_p, W_pt = _pstar_weights(smooth_spec["proc_idx"])
            grad_pm, H_pp, H_pt_opt = _compute_smooth_abcd_blocks(
                smooth_spec,
                x_pm,
                q,
                dq,
                g_bp,
                w_p,
                W_pt if nsyst > 0 else None,
                logk_obs if has_logk else None,
                fp,
                symmetric,
                is_fisher=is_fisher,
            )
            H_pt = (
                H_pt_opt if H_pt_opt is not None else jnp.zeros((nparams, nsyst), dtype=dtype)
            )

        elif strategy == "composite_disjoint":
            assert comp_specs is not None
            grad_pm = jnp.zeros((nparams,), dtype=dtype)
            H_pp = jnp.zeros((nparams, nparams), dtype=dtype)
            H_pt = jnp.zeros((nparams, nsyst), dtype=dtype)

            # Compute each disjoint-process submodel's self-blocks & theta cross-block
            mu_info: Optional[tuple[np.ndarray, jax.Array, Optional[jax.Array]]] = None
            abcd_entries: list[tuple[dict[str, Any], np.ndarray, jax.Array]] = []

            for cs in comp_specs:
                idx_arr = np.asarray(cs["idxs"], dtype=np.int32)
                idx_j = jnp.asarray(idx_arr, dtype=jnp.int32)
                x_sub = x_pm[idx_j]
                if cs["kind"] == "mu":
                    s_npoi = cs["npoi"]
                    J_mu = q[:, :s_npoi]
                    if not has_zero_var_procs:
                        g_sub = jnp.matmul(g_a, J_mu)
                        W_a_mu = w_aa[:, None] * J_mu
                        W_z_mu = None
                        H_sub = jnp.matmul(J_mu.T, W_a_mu)
                        H_st = (
                            jnp.matmul(J_mu.T, W_a_theta)
                            if (nsyst > 0 and W_a_theta is not None)
                            else jnp.zeros((s_npoi, nsyst), dtype=dtype)
                        )
                    else:
                        assert zv_mask is not None
                        zv_poi = zv_mask[:, :s_npoi]
                        J_a_mu = jnp.where(zv_poi, 0.0, J_mu)
                        J_z_mu = jnp.where(zv_poi, J_mu, 0.0)
                        g_sub = jnp.matmul(g_a, J_a_mu) + jnp.matmul(g_z, J_z_mu)
                        W_a_mu = _vk.direct_hessian_weighted_jac_2ch(
                            w_aa[:, None], J_a_mu, w_az[:, None], J_z_mu
                        )
                        W_z_mu = _vk.direct_hessian_weighted_jac_2ch(
                            w_az[:, None], J_a_mu, w_zz[:, None], J_z_mu
                        )
                        H_sub = jnp.matmul(J_a_mu.T, W_a_mu) + jnp.matmul(J_z_mu.T, W_z_mu)
                        if nsyst > 0 and W_a_theta is not None:
                            assert W_z_theta is not None
                            H_st = jnp.matmul(J_a_mu.T, W_a_theta) + jnp.matmul(
                                J_z_mu.T, W_z_theta
                            )
                        else:
                            H_st = jnp.zeros((s_npoi, nsyst), dtype=dtype)
                    if (not is_fisher) and nsyst > 0 and has_logk:
                        assert logk_obs is not None
                        v_poi = g_bp[:, :s_npoi] * dq[:, :s_npoi]
                        if symmetric:
                            H_st = H_st + jnp.einsum(
                                "ba,bas->as", v_poi, logk_obs[:, :s_npoi, :]
                            )
                        else:
                            assert fp is not None
                            C0 = jnp.einsum(
                                "ba,bas->as", v_poi, logk_obs[:, :s_npoi, :nsyst]
                            )
                            C1 = jnp.einsum(
                                "ba,bas->as", v_poi, logk_obs[:, :s_npoi, nsyst:]
                            )
                            H_st = H_st + _vk.direct_hessian_asym_combine(C0, C1, fp[None, :])
                    mu_info = (idx_arr, W_a_mu, W_z_mu)
                else:
                    sub_spec = cs["spec"]
                    w_p, W_pt = _pstar_weights(sub_spec["proc_idx"])
                    fn = (
                        _compute_smooth_abcd_blocks
                        if cs["kind"] == "smooth_abcd"
                        else _compute_abcd_blocks
                    )
                    g_sub, H_sub, H_st_opt = fn(
                        sub_spec,
                        x_sub,
                        q,
                        dq,
                        g_bp,
                        w_p,
                        W_pt if nsyst > 0 else None,
                        logk_obs if has_logk else None,
                        fp,
                        symmetric,
                        is_fisher=is_fisher,
                    )
                    H_st = (
                        H_st_opt
                        if H_st_opt is not None
                        else jnp.zeros((idx_arr.size, nsyst), dtype=dtype)
                    )
                    abcd_entries.append((cs, idx_arr, x_sub))

                grad_pm = grad_pm.at[idx_j].set(g_sub)
                H_pp = H_pp.at[jnp.ix_(idx_j, idx_j)].set(H_sub)
                if nsyst > 0:
                    H_pt = H_pt.at[idx_j, :].set(H_st)

            # Exact Gauss-Newton cross-block between Mu and ABCD* (shared bins, disjoint procs)
            if mu_info is not None and abcd_entries:
                mu_idx_arr, W_a_mu, W_z_mu = mu_info
                mu_idx_j = jnp.asarray(mu_idx_arr, dtype=jnp.int32)
                for cs, ab_idx_arr, x_sub in abcd_entries:
                    sub_spec = cs["spec"]
                    pstar = sub_spec["proc_idx"]
                    if not has_zero_var_procs:
                        W_p_mu = W_a_mu
                    else:
                        assert zv_mask is not None and W_z_mu is not None
                        W_p_mu = jnp.where(zv_mask[:, pstar : pstar + 1], W_z_mu, W_a_mu)
                    cross_ab_mu = _abcd_cross_gn_with_matrix(
                        sub_spec,
                        cs["kind"] == "smooth_abcd",
                        x_sub,
                        q,
                        W_p_mu,
                    )
                    ab_idx_j = jnp.asarray(ab_idx_arr, dtype=jnp.int32)
                    H_pp = H_pp.at[jnp.ix_(ab_idx_j, mu_idx_j)].set(cross_ab_mu)
                    H_pp = H_pp.at[jnp.ix_(mu_idx_j, ab_idx_j)].set(cross_ab_mu.T)

        else:  # strategy == "generic_small" (nparams <= 64)
            dr_dx = jax.jacfwd(_eval_rnorm)(x_pm)  # (nb, nproc, nparams)
            if not has_zero_var_procs:
                J_pm = jnp.einsum("bp,bpa->ba", q, dr_dx)  # (nb, nparams)
                grad_pm = jnp.matmul(g_a, J_pm)
                H_pp = jnp.matmul((w_aa[:, None] * J_pm).T, J_pm)
                H_pt = (
                    jnp.matmul(J_pm.T, W_a_theta)
                    if (nsyst > 0 and W_a_theta is not None)
                    else jnp.zeros((nparams, nsyst), dtype=dtype)
                )
            else:
                assert zv_mask is not None
                q_a = jnp.where(zv_mask, 0.0, q)
                q_z = jnp.where(zv_mask, q, 0.0)
                J_a_pm = jnp.einsum("bp,bpa->ba", q_a, dr_dx)
                J_z_pm = jnp.einsum("bp,bpa->ba", q_z, dr_dx)
                grad_pm = jnp.matmul(g_a, J_a_pm) + jnp.matmul(g_z, J_z_pm)
                W_a_pm = _vk.direct_hessian_weighted_jac_2ch(
                    w_aa[:, None], J_a_pm, w_az[:, None], J_z_pm
                )
                W_z_pm = _vk.direct_hessian_weighted_jac_2ch(
                    w_az[:, None], J_a_pm, w_zz[:, None], J_z_pm
                )
                H_pp = jnp.matmul(J_a_pm.T, W_a_pm) + jnp.matmul(J_z_pm.T, W_z_pm)
                if nsyst > 0 and W_a_theta is not None:
                    assert W_z_theta is not None
                    H_pt = jnp.matmul(J_a_pm.T, W_a_theta) + jnp.matmul(J_z_pm.T, W_z_theta)
                else:
                    H_pt = jnp.zeros((nparams, nsyst), dtype=dtype)

            if not is_fisher:
                gq = jax.lax.stop_gradient(g_bp * q)
                H_pp_curv = jax.hessian(lambda xpm_: jnp.sum(gq * _eval_rnorm(xpm_)))(x_pm)
                H_pp = H_pp + H_pp_curv
                if nsyst > 0 and has_logk:
                    assert logk_obs is not None
                    V_pm = (g_bp * dq)[..., None] * dr_dx  # (nb, nproc, nparams)

                    def _accum_pm_theta(p: Any, H_acc: jax.Array) -> jax.Array:
                        V_p = V_pm[:, p, :]  # (nb, nparams)
                        lk_p = jax.lax.dynamic_index_in_dim(
                            logk_obs, p, axis=1, keepdims=False
                        )
                        if symmetric:
                            E_p = lk_p
                        else:
                            assert fp is not None
                            E_p = _vk.direct_hessian_asym_combine(
                                lk_p[:, :nsyst], lk_p[:, nsyst:], fp[None, :]
                            )
                        return H_acc + jnp.matmul(V_p.T, E_p)

                    H_pt = jax.lax.fori_loop(0, nproc, _accum_pm_theta, H_pt)

        # 6. Assemble full [param_model | systs] gradient and Hessian in x_phys
        if nparams == 0:
            grad_phys = grad_theta
            H_phys = H_tt
        elif nsyst == 0:
            grad_phys = grad_pm
            H_phys = H_pp
        else:
            grad_phys = jnp.concatenate([grad_pm, grad_theta], axis=0)
            top = jnp.concatenate([H_pp, H_pt], axis=1)
            bot = jnp.concatenate([H_pt.T, H_tt], axis=1)
            H_phys = jnp.concatenate([top, bot], axis=0)

        # 7. Gaussian constraint prior
        if is_fisher:
            val_total = val_data
            if include_prior:
                H_phys = _vk.direct_hessian_add_diag_prior(H_phys, cw)
        else:
            val_prior = _vk.gaussian_constraint_nll(x_phys, x0, cw)
            val_total = val_data + val_prior
            grad_phys = _vk.direct_hessian_prior_grad(grad_phys, x_phys, x0, cw)
            H_phys = _vk.direct_hessian_add_diag_prior(H_phys, cw)

        # 8. Coordinate chain rule for allowNegativeParam=False (x_phys = u^2)
        if phi_d1 is not None:
            grad_out = _vk.direct_hessian_chain_grad(phi_d1, grad_phys)
            if not is_fisher:
                assert phi_d2 is not None
                H_out = _vk.direct_hessian_chain_hess_full(phi_d1, phi_d2, grad_phys, H_phys)
            else:
                H_out = _vk.direct_hessian_chain_hess(phi_d1, H_phys)
        else:
            grad_out = grad_phys
            H_out = H_phys

        H_out = _vk.direct_hessian_symmetrize(H_out)
        return val_total, grad_out, H_out

    def _val_grad_hess(
        x: jax.Array,
        nobs: jax.Array,
        lognobs: jax.Array,
        varnobs: Optional[jax.Array],
        x0: jax.Array,
        beta0: Optional[jax.Array],
        blinding_poi: Optional[jax.Array],
        blinding_theta: Optional[jax.Array],
        norm_obs: jax.Array,
        logk_obs: Optional[jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return _core(
            x,
            nobs,
            lognobs,
            varnobs,
            x0,
            beta0,
            blinding_poi,
            blinding_theta,
            norm_obs,
            logk_obs,
            is_fisher=False,
            include_prior=True,
        )

    def _fisher_with_prior(
        x: jax.Array,
        nobs: jax.Array,
        lognobs: jax.Array,
        varnobs: Optional[jax.Array],
        x0: jax.Array,
        beta0: Optional[jax.Array],
        blinding_poi: Optional[jax.Array],
        blinding_theta: Optional[jax.Array],
        norm_obs: jax.Array,
        logk_obs: Optional[jax.Array],
    ) -> jax.Array:
        _, _, F = _core(
            x,
            nobs,
            lognobs,
            varnobs,
            x0,
            beta0,
            blinding_poi,
            blinding_theta,
            norm_obs,
            logk_obs,
            is_fisher=True,
            include_prior=True,
        )
        return F

    def _fisher_no_prior(
        x: jax.Array,
        nobs: jax.Array,
        lognobs: jax.Array,
        varnobs: Optional[jax.Array],
        x0: jax.Array,
        beta0: Optional[jax.Array],
        blinding_poi: Optional[jax.Array],
        blinding_theta: Optional[jax.Array],
        norm_obs: jax.Array,
        logk_obs: Optional[jax.Array],
    ) -> jax.Array:
        _, _, F = _core(
            x,
            nobs,
            lognobs,
            varnobs,
            x0,
            beta0,
            blinding_poi,
            blinding_theta,
            norm_obs,
            logk_obs,
            is_fisher=True,
            include_prior=False,
        )
        return F

    use_jit = bool(getattr(fitter.options, "jitCompile", True))
    wrap = jax.jit if use_jit else (lambda fn: fn)
    jit_vgh = wrap(_val_grad_hess)
    jit_f_prior = wrap(_fisher_with_prior)
    jit_f_noprior = wrap(_fisher_no_prior)

    def _vgh_dispatch(
        x: jax.Array,
        nobs: jax.Array,
        lognobs: jax.Array,
        varnobs: Optional[jax.Array],
        x0: jax.Array,
        beta0: Optional[jax.Array],
        blinding_poi: Optional[jax.Array] = None,
        blinding_theta: Optional[jax.Array] = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return jit_vgh(
            x,
            nobs,
            lognobs,
            varnobs,
            x0,
            beta0,
            blinding_poi,
            blinding_theta,
            norm_obs_host,
            logk_obs_host,
        )

    def _fisher_dispatch(
        x: jax.Array,
        nobs: jax.Array,
        lognobs: jax.Array,
        varnobs: Optional[jax.Array],
        x0: jax.Array,
        beta0: Optional[jax.Array],
        blinding_poi: Optional[jax.Array] = None,
        blinding_theta: Optional[jax.Array] = None,
        *,
        include_prior: bool = True,
    ) -> jax.Array:
        if include_prior:
            return jit_f_prior(
                x,
                nobs,
                lognobs,
                varnobs,
                x0,
                beta0,
                blinding_poi,
                blinding_theta,
                norm_obs_host,
                logk_obs_host,
            )
        return jit_f_noprior(
            x,
            nobs,
            lognobs,
            varnobs,
            x0,
            beta0,
            blinding_poi,
            blinding_theta,
            norm_obs_host,
            logk_obs_host,
        )

    return _vgh_dispatch, _fisher_dispatch


def _blinding_args(fitter: Any) -> tuple[Optional[jax.Array], Optional[jax.Array]]:
    if not fitter.blinding.enabled:
        return None, None
    b_poi = (
        jnp.asarray(fitter.blinding.offsets_poi_add, dtype=fitter.dtype)
        if fitter.blinding.offsets_poi_add is not None
        else None
    )
    b_th = (
        jnp.asarray(fitter.blinding.offsets_theta, dtype=fitter.dtype)
        if fitter.blinding.offsets_theta is not None
        else None
    )
    return b_poi, b_th


# =============================================================================
# Public Functional API
# =============================================================================


def direct_hessian(
    fitter: Any, x: Optional[Any] = None
) -> tuple[float, np.ndarray, np.ndarray]:
    """Evaluate exact analytical ``(val, grad, hess)`` via BLAS DGEMM for an eligible ``JaxFitter``."""
    vgh_fn = getattr(fitter, "_jit_direct_val_grad_hess", None)
    if vgh_fn is None:
        vgh_fn, _ = build_direct_hessian_kernels(fitter)
    xv = jnp.asarray(fitter.x if x is None else x, dtype=fitter.dtype)
    b_poi, b_th = _blinding_args(fitter)
    v, g, h = vgh_fn(xv, *fitter._current_args(), b_poi, b_th)
    g_np = np.asarray(g, dtype=np.float64).copy()
    h_np = np.asarray(h, dtype=np.float64).copy()
    g_np[fitter.frozen_mask] = 0.0
    h_np[fitter.frozen_mask, :] = 0.0
    h_np[:, fitter.frozen_mask] = 0.0
    return float(v), g_np, h_np


def direct_fisher(
    fitter: Any, x: Optional[Any] = None, *, include_prior: bool = True
) -> np.ndarray:
    """Evaluate exact analytical Gauss-Newton Fisher matrix ``J^T W_F J (+ H_prior)``."""
    fisher_fn = getattr(fitter, "_jit_direct_fisher", None)
    if fisher_fn is None:
        _, fisher_fn = build_direct_hessian_kernels(fitter)
    xv = jnp.asarray(fitter.x if x is None else x, dtype=fitter.dtype)
    b_poi, b_th = _blinding_args(fitter)
    F = fisher_fn(xv, *fitter._current_args(), b_poi, b_th, include_prior=bool(include_prior))
    F_np = np.asarray(F, dtype=np.float64).copy()
    F_np[fitter.frozen_mask, :] = 0.0
    F_np[:, fitter.frozen_mask] = 0.0
    return F_np


__all__ = [
    "MAX_GENERIC_PARAM_MODEL_DIM",
    "can_use_direct_hessian",
    "direct_hessian_ineligibility_reason",
    "build_direct_hessian_kernels",
    "direct_hessian",
    "direct_fisher",
]
