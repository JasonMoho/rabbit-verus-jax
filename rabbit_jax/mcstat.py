"""MC-statistical de-biasing (continuous-M, k-fold cross-fit, and de-biased outputs) in JAX.

Pure JAX / NumPy / SciPy 1:1 port of upstream ``WMass/rabbit@cc42af608d3``:
- Continuous-M moment penalty (``add_mc_stat_moment``, ``-0.5 x^T M x``)
- Bin-by-bin stat compensator (``_compute_mcstat_bb_compensator``)
- K-fold cross-fit jackknife objective and complete k-fold U-statistic Fisher
- Fold protections (``_bound_fold_deviation``, low-kstat opt-out, noisy-template sharing)
- Ordinary-likelihood warm start and non-finite trial-step recovery
- Dense and matrix-free HVP/CG sandwich covariance ``H^{-1} J H^{-1}``
- Adjusted profile-likelihood scans (Pace-Salvan-Sartori)
- Exact Imhof (1961) ``weighted_chi2_sf``, Kent (1982) projection test, Satterthwaite GoF
- Sandwich impact decomposition (``mcStatDebias``, ``mcStat``)

Zero TensorFlow dependencies. All objective, fold-yield, BB-lite profile, and
surrogate functions are pure JAX in float64 and compose with ``jax.jit``,
``jax.grad``, ``jax.jvp``, and ``jax.hessian``.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Mapping, Sequence

os.environ.setdefault("JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS", "1")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import scipy.integrate
import scipy.linalg
import scipy.optimize
import scipy.sparse.linalg
import scipy.stats

logger = logging.getLogger(__name__)

VALID_MCSTAT_VARIANCE_CONVENTIONS = ("bare", "bb_inflated")
VALID_FOLD_BOUND_MODES = ("taper", "tanh")


# =============================================================================
# Continuous-M moment term & variance convention checks
# =============================================================================


def add_mc_stat_moment(
    M: np.ndarray,
    param_names: Sequence[str],
    *,
    variance: str,
    name: str = "mcstat_M",
    all_param_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Construct a continuous-M MC-stat moment specification matching ``TensorWriter.add_mc_stat_moment``.

    The objective contribution is ``0.5 * x_sub^T (-M) x_sub = -0.5 * x_sub^T M x_sub``.
    """
    var_norm = "bb_inflated" if variance == "bblite_inflated" else str(variance)
    if var_norm not in VALID_MCSTAT_VARIANCE_CONVENTIONS:
        raise ValueError(
            f"add_mc_stat_moment: variance must be one of "
            f"{VALID_MCSTAT_VARIANCE_CONVENTIONS}, got {variance!r}"
        )
    if not str(name).startswith("mcstat"):
        raise ValueError(
            f"add_mc_stat_moment: name must start with 'mcstat', got {name!r}"
        )
    M_arr = np.asarray(M, dtype=np.float64)
    pnames = [p.decode() if isinstance(p, bytes) else str(p) for p in param_names]
    k = len(pnames)
    if M_arr.shape != (k, k):
        raise ValueError(
            f"add_mc_stat_moment: M shape {M_arr.shape} incompatible with {k} parameters"
        )
    M_sym = 0.5 * (M_arr + M_arr.T)
    term: dict[str, Any] = {
        "name": str(name),
        "params": pnames,
        "M": M_sym,
        "hess_dense": -M_sym,
        "variance": var_norm,
    }
    if all_param_names is not None:
        decoded = [
            p.decode() if isinstance(p, bytes) else str(p) for p in all_param_names
        ]
        idx_map = {nm: i for i, nm in enumerate(decoded)}
        missing = [nm for nm in pnames if nm not in idx_map]
        if missing:
            raise ValueError(f"add_mc_stat_moment: unknown parameters {missing}")
        term["indices"] = np.asarray([idx_map[nm] for nm in pnames], dtype=np.int64)
    return term


def build_mcstat_M(
    mcstat_terms: Sequence[Mapping[str, Any]],
    nparams: int,
) -> np.ndarray | None:
    """Scatter dense ``-hess_dense`` blocks of continuous-M terms into ``[nparams, nparams]``."""
    if not mcstat_terms:
        return None
    M = np.zeros((int(nparams), int(nparams)), dtype=np.float64)
    for t in mcstat_terms:
        idx = np.asarray(t["indices"], dtype=np.int64)
        if "M" in t and t["M"] is not None:
            block = np.asarray(t["M"], dtype=np.float64)
        elif t.get("hess_dense") is not None:
            block = -np.asarray(t["hess_dense"], dtype=np.float64)
        else:
            raise NotImplementedError(
                "mcstat moment term must use a dense Hessian (sparse M not "
                "yet supported for the sandwich covariance)."
            )
        M[np.ix_(idx, idx)] += block
    return 0.5 * (M + M.T)


def check_mcstat_moment_variance(
    mcstat_terms: Sequence[Mapping[str, Any]],
    bbstat_enabled: bool,
) -> None:
    """Refuse a continuous-M matrix whose per-bin variance convention mismatches the fit."""
    if not mcstat_terms:
        return
    expected = "bb_inflated" if bbstat_enabled else "bare"
    for t in mcstat_terms:
        got = t.get("variance")
        got = "bb_inflated" if got == "bblite_inflated" else got
        if got is None:
            raise RuntimeError(
                f"MC-stat moment term '{t['name']}' does not record the "
                "variance used in its denominator; rewrite the input with "
                "add_mc_stat_moment(..., variance=...)."
            )
        if got != expected:
            raise RuntimeError(
                f"MC-stat moment term '{t['name']}' was computed with the "
                f"'{got}' per-bin variance in its denominator, but this fit "
                f"uses the '{expected}' one (bin-by-bin stat "
                f"{'on' if bbstat_enabled else 'off'}). Recompute M with "
                f"variance='{expected}', or "
                f"{'disable' if bbstat_enabled else 'enable'} "
                "bin-by-bin stat to match it."
            )


def continuous_m_penalty(
    x: jnp.ndarray,
    M: jnp.ndarray,
    *,
    floating_mask: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Continuous-M quadratic bias correction ``-0.5 * x^T M x`` (pure JAX)."""
    x_arr = jnp.asarray(x, dtype=jnp.float64).reshape(-1)
    if floating_mask is not None:
        fmask = jnp.asarray(floating_mask, dtype=bool).reshape(-1)
        x_arr = jnp.where(fmask, x_arr, jax.lax.stop_gradient(x_arr))
    M_arr = jnp.asarray(M, dtype=jnp.float64)
    return -0.5 * jnp.dot(x_arr, M_arr @ x_arr)


def check_pd_convergence(
    grad: np.ndarray,
    hess: np.ndarray,
    *,
    floating_mask: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
    grad_tol: float = 1e-3,
    min_eig_tol: float = 0.0,
) -> dict[str, Any]:
    """Verify positive-definite Hessian and small gradient on floating parameters."""
    g = np.asarray(grad, dtype=np.float64).reshape(-1)
    H = np.asarray(hess, dtype=np.float64)
    n = g.shape[0]
    if floating_mask is None:
        idx = np.arange(n, dtype=int)
    else:
        arr = np.asarray(floating_mask)
        idx = np.flatnonzero(arr) if arr.dtype == bool else arr.astype(int).reshape(-1)
    gF = g[idx]
    HF = 0.5 * (H[np.ix_(idx, idx)] + H[np.ix_(idx, idx)].T)
    eigs = np.linalg.eigvalsh(HF) if len(idx) else np.zeros(0, dtype=np.float64)
    min_eig = float(eigs[0]) if len(eigs) else np.inf
    max_grad = float(np.max(np.abs(gF))) if len(gF) else 0.0
    pd = bool(np.all(np.isfinite(eigs)) and min_eig > min_eig_tol)
    converged = bool(pd and np.isfinite(max_grad) and max_grad < grad_tol)
    return {
        "converged": converged,
        "positive_definite": pd,
        "min_eigenvalue": min_eig,
        "max_abs_grad": max_grad,
        "eigenvalues": eigs,
    }


# =============================================================================
# Bin-by-bin stat noise scales and compensator (1:1 with Fitter)
# =============================================================================


def mcstat_bb_noise_scales(
    norm: jnp.ndarray,
    sumw: jnp.ndarray,
    sumw2: jnp.ndarray,
    *,
    mode: str = "lite",
    stat_type: str = "gamma",
    dynamic: bool = False,
    betamask: jnp.ndarray | None = None,
    proc_zero_var_mask: jnp.ndarray | None = None,
) -> jnp.ndarray | None:
    """``[nbins, ncomp]`` standard deviations ``u_bc(x)`` of template noise modeled by BB-stat.

    Returns ``None`` for static ``normal-additive`` (where variance does not move with ``x``).
    """
    norm_arr = jnp.asarray(norm, dtype=jnp.float64)
    nb = norm_arr.shape[0]
    sumw_arr = jnp.asarray(sumw, dtype=jnp.float64)[:nb]
    sumw2_arr = jnp.asarray(sumw2, dtype=jnp.float64)[:nb]

    if stat_type == "normal-additive" and not dynamic:
        return None

    if dynamic or mode == "full":
        if betamask is None:
            bmask = jnp.zeros_like(sumw_arr, dtype=bool)
        else:
            bmask_in = jnp.asarray(betamask, dtype=bool)[:nb]
            bmask = bmask_in if mode == "full" else bmask_in[:, None]
        ok = (sumw_arr != 0.0) & (sumw2_arr > 0.0) & (~bmask)
        scale = jnp.sqrt(jnp.where(ok, sumw2_arr, 0.0)) / jnp.where(ok, sumw_arr, 1.0)
        return jnp.where(ok, scale * norm_arr, 0.0)

    # Lite multiplicative
    if proc_zero_var_mask is None and sumw2_arr.ndim > 1:
        proc_zero_var_mask = sumw2_arr == 0.0
    if proc_zero_var_mask is not None:
        zv = jnp.asarray(proc_zero_var_mask, dtype=bool)[:nb]
        n_active = jnp.sum(jnp.where(zv, 0.0, norm_arr), axis=-1)
        sumw_active = jnp.where(zv, 0.0, sumw_arr) if sumw_arr.ndim > 1 else sumw_arr
    else:
        n_active = jnp.sum(norm_arr, axis=-1)
        sumw_active = sumw_arr

    sumw_bin = jnp.sum(sumw_active, axis=-1) if sumw_active.ndim > 1 else sumw_active
    varbeta = jnp.sum(sumw2_arr, axis=-1) if sumw2_arr.ndim > 1 else sumw2_arr
    if betamask is None:
        ok = (sumw_bin != 0.0) & (varbeta > 0.0)
    else:
        ok = ~jnp.asarray(betamask, dtype=bool)[:nb]
    scale = jnp.sqrt(jnp.where(ok, varbeta, 0.0)) / jnp.where(ok, sumw_bin, 1.0)
    return jnp.where(ok, scale * n_active, 0.0)[:, None]


def _compute_mcstat_bb_compensator(
    u: jnp.ndarray | None,
    dref: jnp.ndarray,
    vref: jnp.ndarray,
    *,
    fold_debias: bool = False,
    meat: bool = False,
) -> jnp.ndarray:
    """Bin-by-bin stat compensator matching ``Fitter._compute_mcstat_bb_compensator``.

    With ``V_b(x) = D_b + sum_c u_bc(x)^2``:
    - Continuous-M, or meat: ``0.5 * sum_b log(V_b(x) / V_ref,b)``
    - Fold objective (``fold_debias=True, meat=False``):
      ``0.5 * sum_b D_b * (1 / V_ref,b - 1 / V_b(x))``
    """
    if u is None:
        return jnp.asarray(0.0, dtype=jnp.float64)
    u_arr = jnp.asarray(u, dtype=jnp.float64)
    dref_arr = jnp.asarray(dref, dtype=jnp.float64)
    vref_arr = jnp.asarray(vref, dtype=jnp.float64)
    ok = vref_arr > 0.0
    vref_safe = jnp.where(ok, vref_arr, 1.0)
    V = jnp.where(ok, dref_arr + jnp.sum(jnp.square(u_arr), axis=-1), vref_safe)
    if fold_debias and not meat:
        terms = dref_arr * (1.0 / vref_safe - 1.0 / V)
    else:
        terms = jnp.log(V / vref_safe)
    return 0.5 * jnp.sum(jnp.where(ok, terms, 0.0))


compute_mcstat_bb_compensator = _compute_mcstat_bb_compensator


# =============================================================================
# K-fold cross-fit: fold protections, yields, BB-lite profile, jackknife & Fisher
# =============================================================================


def jackknife_weights(k: int) -> tuple[float, float, float]:
    """Unique jackknife weights ``(w_full, w_A, w_B)`` for ``k >= 2`` folds.

    With ``a = k // 2`` and ``b = k - a``:
    ``w_full = k^2 / (2 a b)``, ``w_A = a / (2 b)``, ``w_B = b / (2 a)``.
    For any even ``k``, reduces to ``(2.0, 0.5, 0.5)``.
    """
    k_int = int(k)
    if k_int < 2:
        raise ValueError(f"k-fold de-biasing requires k >= 2, got {k_int}")
    a = k_int // 2
    b = k_int - a
    return (k_int * k_int / (2.0 * a * b), a / (2.0 * b), b / (2.0 * a))


def split_halves(norm_folds: jnp.ndarray) -> jnp.ndarray:
    """Build the two rescaled half templates ``[2, ...]`` from ``k`` raw folds."""
    F = jnp.asarray(norm_folds, dtype=jnp.float64)
    k = int(F.shape[0])
    if k < 2:
        raise ValueError(f"split_halves requires k >= 2, got {k}")
    a = k // 2
    b = k - a
    return jnp.stack(
        [
            (k / a) * jnp.sum(F[:a], axis=0),
            (k / b) * jnp.sum(F[a:], axis=0),
        ],
        axis=0,
    )


def _bound_fold_deviation(
    x: jnp.ndarray, kappa: float, mode: str = "taper"
) -> jnp.ndarray:
    """Bounded fold exponent deviation ``d(x)`` (pure JAX, twice differentiable).

    - ``kappa <= 0``: unbounded identity ``x``.
    - ``mode="taper"``: ``x / (1 + x^2 / kappa^2)`` (slope 1, curvature 0 at 0;
      ``|d| <= kappa / 2``; returns to 0 for ``|x| >> kappa``).
    - ``mode="tanh"``: ``kappa * tanh(x / kappa)`` (slope 1, curvature 0 at 0;
      ``|d| <= kappa``).
    """
    x_arr = jnp.asarray(x, dtype=jnp.float64)
    k = float(kappa)
    if k <= 0.0:
        return x_arr
    if mode == "tanh":
        return k * jnp.tanh(x_arr / k)
    if mode == "taper":
        return x_arr / (1.0 + jnp.square(x_arr / k))
    raise ValueError(
        f"fold bound mode must be one of {VALID_FOLD_BOUND_MODES}, got {mode!r}"
    )


bound_fold_deviation = _bound_fold_deviation


def fold_bound_stability_limit(k: int, mode: str = "taper") -> float:
    """Maximum ``kappa`` guaranteeing the split-logk Poisson expectation term is bounded below."""
    k_int = int(k)
    b = k_int - k_int // 2
    factor = 2.0 if mode == "taper" else 1.0
    return float(np.log(k_int / b) * factor)


def opt_out_low_kstat_fold_templates(
    norm: np.ndarray,
    sumw: np.ndarray,
    sumw2: np.ndarray,
    norm_folds: np.ndarray,
    sumw2_folds: np.ndarray,
    *,
    logk: np.ndarray | None = None,
    logk_folds: np.ndarray | None = None,
    min_kstat: float = 0.0,
    systematic_type: str = "log_normal",
    in_place: bool = False,
    chunk_bins: int = 1024,
) -> dict[str, Any]:
    """Take ``(bin, process)`` templates with ``kstat < min_kstat`` out of the fold structure.

    Matches ``Fitter._opt_out_low_kstat_fold_templates`` 1:1. Runs in bounded
    bin chunks on host memory so multi-GB ``logk_folds`` arrays never spike RAM/VRAM.
    """
    norm_arr = np.asarray(norm, dtype=np.float64)
    sumw_arr = np.asarray(sumw, dtype=np.float64)
    sumw2_arr = np.asarray(sumw2, dtype=np.float64)
    nf = np.asarray(norm_folds, dtype=np.float64)
    sw2f = np.asarray(sumw2_folds, dtype=np.float64)
    k = nf.shape[0]
    nbf = nf.shape[1]

    with np.errstate(divide="ignore", invalid="ignore"):
        kstat = np.where(
            sumw2_arr > 0.0,
            np.where(sumw2_arr > 0.0, np.square(sumw_arr) / np.where(sumw2_arr > 0.0, sumw2_arr, 1.0), 0.0),
            np.inf,
        )
    has_folds = np.any(sw2f > 0.0, axis=0)
    flag = (kstat[:nbf] < float(min_kstat)) & has_folds

    if in_place and nf.flags.writeable:
        nf_out = nf
        sw2f_out = sw2f if sw2f.flags.writeable else sw2f.copy()
        if np.any(flag):
            for fi in range(k):
                nf_out[fi][flag] = norm_arr[:nbf][flag] / k
                sw2f_out[fi][flag] = 0.0
    else:
        nf_out = np.where(flag[None], np.broadcast_to(norm_arr[None, :nbf] / k, nf.shape), nf)
        sw2f_out = np.where(flag[None], 0.0, sw2f)

    lf_out = None
    if logk_folds is not None:
        if logk is None:
            raise ValueError(
                "opt_out_low_kstat_fold_templates: `logk` must be provided when "
                "`logk_folds` is not None (passing logk=None would inject NaNs)."
            )
        lf = np.asarray(logk_folds, dtype=np.float64)
        lk = np.asarray(logk, dtype=np.float64)[:nbf]
        if in_place and lf.flags.writeable:
            lf_out = lf
        else:
            lf_out = lf.copy()
        if np.any(flag):
            normal_mode = systematic_type == "normal"
            inv_k = 1.0 / k
            step = max(1, int(chunk_bins))
            for b0 in range(0, nbf, step):
                b1 = min(nbf, b0 + step)
                fl_c = flag[b0:b1]
                if not np.any(fl_c):
                    continue
                b_idx, p_idx = np.nonzero(fl_c)
                src = lk[b0 + b_idx, p_idx]
                if normal_mode:
                    src = src * inv_k
                for fi in range(k):
                    lf_out[fi, b0 + b_idx, p_idx] = src

    return {
        "norm_folds": nf_out,
        "sumw2_folds": sw2f_out,
        "logk_folds": lf_out,
        "optout_mask": flag,
    }


def share_noisy_fold_templates(
    norm: np.ndarray,
    norm_folds: np.ndarray,
    logk: np.ndarray,
    logk_folds: np.ndarray,
    *,
    max_dev: float = 0.0,
    systematic_type: str = "log_normal",
    in_place: bool = False,
    chunk_bins: int = 1024,
) -> dict[str, Any]:
    """Replace ``logk_folds`` with the shared ``logk`` for templates whose fold deviation norm > ``max_dev``.

    Matches ``Fitter._share_noisy_fold_templates`` 1:1 (symmetric & asymmetric,
    ``log_normal`` & ``normal``). Processes in bounded bin chunks to keep host
    memory low on multi-GB tensors.
    """
    tau = float(max_dev)
    lf = np.asarray(logk_folds, dtype=np.float64)
    lk = np.asarray(logk, dtype=np.float64)
    norm_arr = np.asarray(norm, dtype=np.float64)
    nf = np.asarray(norm_folds, dtype=np.float64)
    k, nbf, nproc = lf.shape[:3]
    lk_nbf = lk[:nbf]
    asym = lf.ndim == 5
    normal = systematic_type == "normal"
    inv_k = 1.0 / k

    dev = np.zeros((nbf, nproc), dtype=np.float64)
    step = max(1, int(chunk_bins))
    for b0 in range(0, nbf, step):
        b1 = min(nbf, b0 + step)
        shared_c = lk_nbf[b0:b1] * inv_k if normal else lk_nbf[b0:b1]
        dev_c = np.zeros((b1 - b0, nproc), dtype=np.float64)
        for fi in range(k):
            d = lf[fi, b0:b1] - shared_c
            if asym:
                d = np.sum(np.abs(d), axis=2)
            df = np.sqrt(np.einsum("...i,...i->...", d, d))
            if normal:
                denom = np.abs(norm_arr[b0:b1]) * inv_k
                df = np.where(denom > 0.0, df / np.where(denom > 0.0, denom, 1.0), 0.0)
            else:
                df = np.where(nf[fi, b0:b1] == 0.0, 0.0, df)
            np.maximum(dev_c, df, out=dev_c)
        dev[b0:b1] = dev_c

    if tau <= 0.0:
        return {
            "logk_folds": lf if (in_place and lf.flags.writeable) else lf.copy(),
            "shared_mask": np.zeros((nbf, nproc), dtype=bool),
            "dev_norms": dev,
            "max_dev_norm": float(np.max(dev)) if dev.size else 0.0,
        }

    flag = dev > tau
    lf_out = lf if (in_place and lf.flags.writeable) else lf.copy()
    n_flagged = int(np.sum(flag))
    max_norm = float(np.max(dev)) if dev.size else 0.0
    if n_flagged > 0:
        for b0 in range(0, nbf, step):
            b1 = min(nbf, b0 + step)
            fl_c = flag[b0:b1]
            if not np.any(fl_c):
                continue
            b_idx, p_idx = np.nonzero(fl_c)
            src = lk_nbf[b0 + b_idx, p_idx]
            if normal:
                src = src * inv_k
            for fi in range(k):
                lf_out[fi, b0 + b_idx, p_idx] = src
        share = float(norm_arr[:nbf][flag].sum()) / max(float(norm_arr[:nbf].sum()), 1e-300)
        logger.warning(
            f"k-fold de-biasing: {n_flagged} (bin, process) templates exceeded "
            f"fold deviation norm {tau} (largest {max_norm:.3g}, yield share {share:.2e}); "
            "using shared logk."
        )
    return {
        "logk_folds": lf_out,
        "shared_mask": flag,
        "dev_norms": dev,
        "max_dev_norm": max_norm,
    }


def _mthetaalpha_jax(theta: jnp.ndarray, symmetric: bool = True) -> jnp.ndarray:
    """Systematic coefficient vector ``theta`` or ``[theta, theta*alpha(theta)]`` (pure JAX)."""
    theta_arr = jnp.asarray(theta, dtype=jnp.float64).reshape(-1)
    if symmetric:
        return theta_arr
    twox = 2.0 * theta_arr
    twox2 = twox * twox
    alpha = 0.125 * twox * (twox2 * (3.0 * twox2 - 10.0) + 15.0)
    alpha = jnp.clip(alpha, -1.0, 1.0)
    return jnp.concatenate([theta_arr, theta_arr * alpha], axis=0)


def compute_fold_yields(
    rnorm: jnp.ndarray,
    theta: jnp.ndarray,
    norm_folds: jnp.ndarray,
    logk: jnp.ndarray,
    *,
    logk_folds: jnp.ndarray | None = None,
    halves: bool = False,
    symmetric: bool = True,
    systematic_type: str = "log_normal",
    fold_bound: float = 0.0,
    fold_bound_form: str = "taper",
    rnorm_init: jnp.ndarray | None = None,
    return_norm: bool = False,
) -> jnp.ndarray | tuple[jnp.ndarray, jnp.ndarray]:
    """Pure-JAX predicted yields for MC-stat folds (``halves=False``) or rescaled halves (``halves=True``).

    Matches ``Fitter._compute_fold_yields`` 1:1 and supports ``jax.jit``, ``jax.grad``,
    ``jax.jvp``, and ``jax.hessian``.
    """
    nf = jnp.asarray(norm_folds, dtype=jnp.float64)  # [k, nbins, nproc]
    k = int(nf.shape[0])
    nbins = int(nf.shape[1])
    nproc = int(nf.shape[2])
    split = logk_folds is not None

    if halves and split:
        out = compute_fold_yields(
            rnorm,
            theta,
            nf,
            logk,
            logk_folds=logk_folds,
            halves=False,
            symmetric=symmetric,
            systematic_type=systematic_type,
            fold_bound=fold_bound,
            fold_bound_form=fold_bound_form,
            rnorm_init=rnorm_init,
            return_norm=return_norm,
        )
        if return_norm:
            n_f, norm_f = out  # type: ignore[misc]
            return split_halves(n_f), split_halves(norm_f)
        return split_halves(out)  # type: ignore[arg-type]

    norm = split_halves(nf) if halves else nf
    add_scale = 1.0 if halves else 1.0 / k

    rnorm_arr = jnp.asarray(rnorm, dtype=jnp.float64)
    if rnorm_arr.ndim == 1:
        rnorm_arr = rnorm_arr[None, :]
    mta = _mthetaalpha_jax(theta, symmetric=symmetric)
    lk = jnp.asarray(logk, dtype=jnp.float64)[:nbins]
    log_normal = systematic_type == "log_normal"

    def _contract_logk(lk_tensor: jnp.ndarray, leading_shape: tuple[int, ...]) -> jnp.ndarray:
        if mta.shape[0] == 0:
            return jnp.zeros(leading_shape, dtype=jnp.float64)
        flat = lk_tensor.reshape((-1, mta.shape[0]))
        return (flat @ mta).reshape(leading_shape)

    if split and not halves:
        lf = jnp.asarray(logk_folds, dtype=jnp.float64)[:, :nbins]
        logsnorm = _contract_logk(lf, (k, nbins, nproc))
        if log_normal and fold_bound > 0.0:
            logsnorm_full = _contract_logk(lk, (1, nbins, nproc))
            logsnorm = logsnorm_full + _bound_fold_deviation(
                logsnorm - logsnorm_full, fold_bound, mode=fold_bound_form
            )
        add_scale = 1.0
    else:
        logsnorm = _contract_logk(lk, (1, nbins, nproc))

    if log_normal:
        normcentral = rnorm_arr[None, :, :] * jnp.exp(logsnorm) * norm
    else:
        if rnorm_init is not None:
            logsnorm = logsnorm * jnp.asarray(rnorm_init, dtype=jnp.float64)[None, :nbins]
        normcentral = norm * rnorm_arr[None, :, :] + add_scale * logsnorm

    nexp = jnp.sum(normcentral, axis=-1)
    if return_norm:
        return nexp, normcentral
    return nexp


def _solve_quad_eq_jax(a: jnp.ndarray, b: jnp.ndarray, c: jnp.ndarray) -> jnp.ndarray:
    """Positive root of ``a x^2 + b x + c = 0`` (pure JAX)."""
    disc = jnp.maximum(b * b - 4.0 * a * c, 0.0)
    return 0.5 * (-b + jnp.sqrt(disc)) / a


def bbstat_profile_lite(
    nexp: jnp.ndarray,
    nobs: jnp.ndarray,
    sumw: jnp.ndarray,
    sumw2: jnp.ndarray,
    *,
    stat_type: str = "gamma",
    chisq: bool = False,
    varnobs: jnp.ndarray | None = None,
    beta0: jnp.ndarray | None = None,
    norm: jnp.ndarray | None = None,
    dynamic: bool = False,
    proc_zero_var_mask: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Closed-form BB-lite profiling in pure JAX matching ``rabbit/bbstat/bbstat.py``.

    Returns ``(nexp_profiled, beta, lbeta)`` where ``lbeta`` is the scalar
    BB-lite constraint NLL contribution.
    """
    nexp_arr = jnp.asarray(nexp, dtype=jnp.float64)
    nobs_arr = jnp.asarray(nobs, dtype=jnp.float64)
    nb = nexp_arr.shape[0]
    sumw_arr = jnp.asarray(sumw, dtype=jnp.float64)[:nb]
    sumw2_arr = jnp.asarray(sumw2, dtype=jnp.float64)[:nb]

    if proc_zero_var_mask is None and sumw2_arr.ndim > 1 and norm is not None:
        proc_zero_var_mask = sumw2_arr == 0.0
    if proc_zero_var_mask is not None and norm is not None:
        zv_init = jnp.asarray(proc_zero_var_mask, dtype=bool)[:nb]
        sumw_active = jnp.where(zv_init, 0.0, sumw_arr) if sumw_arr.ndim > 1 else sumw_arr
    else:
        sumw_active = sumw_arr

    sumw_bin = jnp.sum(sumw_active, axis=-1) if sumw_active.ndim > 1 else sumw_active
    varbeta = jnp.sum(sumw2_arr, axis=-1) if sumw2_arr.ndim > 1 else sumw2_arr
    betamask = (varbeta <= 0.0) | (sumw_bin == 0.0)
    kstat = jnp.where(
        betamask,
        1.0,
        jnp.square(sumw_bin) / jnp.where(betamask, 1.0, varbeta),
    )
    sbeta = jnp.sqrt(jnp.maximum(varbeta, 0.0))

    if beta0 is None:
        b0 = (
            jnp.zeros(nb, dtype=jnp.float64)
            if stat_type == "normal-additive"
            else jnp.ones(nb, dtype=jnp.float64)
        )
    else:
        b0 = jnp.asarray(beta0, dtype=jnp.float64)[:nb]

    if proc_zero_var_mask is not None and norm is not None:
        zv = jnp.asarray(proc_zero_var_mask, dtype=bool)[:nb]
        norm_arr = jnp.asarray(norm, dtype=jnp.float64)[:nb]
        n_active = jnp.sum(jnp.where(zv, 0.0, norm_arr), axis=-1)
        n_zero_var = jnp.sum(jnp.where(zv, norm_arr, 0.0), axis=-1)
    else:
        n_active = nexp_arr
        n_zero_var = jnp.zeros_like(nexp_arr)

    if dynamic and norm is not None:
        norm_arr = jnp.asarray(norm, dtype=jnp.float64)[:nb]
        nz = sumw_arr != 0.0
        ratio = jnp.where(nz, norm_arr / jnp.where(nz, sumw_arr, 1.0), 1.0)
        var_dyn = jnp.sum(sumw2_arr * jnp.square(ratio), axis=-1)
        var_ok = var_dyn > 0.0
        sbeta = jnp.where(var_ok, jnp.sqrt(jnp.where(var_ok, var_dyn, 1.0)), sbeta)
        varbeta = jnp.square(sbeta)
        if stat_type != "normal-additive":
            s_ok = var_ok & (n_active > 0.0) & (~betamask)
            s_dyn = jnp.where(
                s_ok,
                jnp.sqrt(kstat * jnp.where(s_ok, var_dyn, 1.0))
                / jnp.where(s_ok, n_active, 1.0),
                1.0,
            )
            n_zero_var = n_zero_var + n_active * (1.0 - s_dyn)
            n_active = n_active * s_dyn

    n_active_safe = jnp.where(n_active > 0.0, n_active, 1.0)

    if chisq:
        vobs = jnp.asarray(varnobs if varnobs is not None else nobs_arr, dtype=jnp.float64)[:nb]
        if stat_type == "gamma":
            beta = _solve_quad_eq_jax(
                n_active_safe * n_active_safe,
                kstat * vobs + (n_zero_var - nobs_arr) * n_active_safe,
                -kstat * vobs * b0,
            )
            beta = jnp.where(betamask, b0, beta)
        elif stat_type == "normal-multiplicative":
            beta = ((nobs_arr - n_zero_var) * n_active_safe / vobs + kstat * b0) / (
                kstat + n_active_safe * n_active_safe / vobs
            )
            beta = jnp.where(betamask, b0, beta)
        elif stat_type == "normal-additive":
            beta = (sbeta * (nobs_arr - nexp_arr) + vobs * b0) / (vobs + varbeta)
        else:
            raise ValueError(f"Unsupported binByBinStatType: {stat_type!r}")
    else:
        if stat_type == "gamma":
            beta = _solve_quad_eq_jax(
                n_active_safe * (n_active_safe + kstat),
                n_active_safe * (n_zero_var - nobs_arr - b0 * kstat) + kstat * n_zero_var,
                -b0 * kstat * n_zero_var,
            )
            beta = jnp.where(betamask, b0, beta)
        elif stat_type == "normal-multiplicative":
            beta = _solve_quad_eq_jax(
                kstat * n_active_safe,
                n_active_safe * n_active_safe - kstat * b0 * n_active_safe + kstat * n_zero_var,
                n_active_safe * (n_zero_var - nobs_arr) - kstat * b0 * n_zero_var,
            )
            beta = jnp.where(betamask, b0, beta)
        elif stat_type == "normal-additive":
            beta = _solve_quad_eq_jax(
                sbeta * sbeta,
                nexp_arr - sbeta * b0,
                -nobs_arr * jnp.where(sbeta > 0.0, 1.0, 0.0),
            )
            beta = jnp.where(sbeta > 0.0, beta, b0)
        else:
            raise ValueError(f"Unsupported binByBinStatType: {stat_type!r}")

    # Apply beta to nexp
    if stat_type == "normal-additive":
        nexp_prof = nexp_arr + sbeta * beta
        lbeta = 0.5 * jnp.sum(jnp.square(beta - b0))
    elif stat_type == "normal-multiplicative":
        nexp_prof = n_zero_var + n_active * beta
        lbeta = 0.5 * jnp.sum(jnp.where(betamask, 0.0, kstat * jnp.square(beta - b0)))
    else:
        nexp_prof = n_zero_var + n_active * beta
        b0_safe = jnp.where(b0 == 0.0, 1.0, b0)
        beta_safe = jnp.where((b0 == 0.0) | betamask, 1.0, beta)
        logb0 = jnp.log(b0_safe)
        logb = jnp.log(beta_safe)
        lbeta = jnp.sum(
            jnp.where(
                betamask,
                0.0,
                kstat * (beta - b0) - kstat * b0 * (logb - logb0),
            )
        )
    return nexp_prof, beta, lbeta


def _data_nll_jax(
    nexp: jnp.ndarray,
    nobs: jnp.ndarray,
    *,
    chisq: bool = False,
    varnobs: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Reduced Poisson or chi2 data NLL (pure JAX, 0 at nexp == nobs)."""
    nexp_arr = jnp.asarray(nexp, dtype=jnp.float64)
    nobs_arr = jnp.asarray(nobs, dtype=jnp.float64)
    if chisq:
        vobs = jnp.asarray(varnobs if varnobs is not None else nobs_arr, dtype=jnp.float64)
        return 0.5 * jnp.sum(jnp.square(nexp_arr - nobs_arr) / vobs)
    nonzero = nobs_arr > 0.0
    nobs_safe = jnp.where(nonzero, nobs_arr, 1.0)
    # Keep nexp inside log unguarded when nobs > 0 so negative yields surface as NaN
    nexp_for_log = jnp.where(nonzero, nexp_arr, 1.0)
    return jnp.sum(
        nexp_arr
        - nobs_arr
        - jnp.where(nonzero, nobs_arr * (jnp.log(nexp_for_log) - jnp.log(nobs_safe)), 0.0)
    )


def kfold_jackknife_nll(
    x: jnp.ndarray,
    param_to_rnorm_theta: Callable[[jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]],
    nobs: jnp.ndarray,
    norm_full: jnp.ndarray,
    norm_folds: jnp.ndarray,
    logk: jnp.ndarray,
    *,
    logk_folds: jnp.ndarray | None = None,
    sumw: jnp.ndarray | None = None,
    sumw2: jnp.ndarray | None = None,
    chisq: bool = False,
    varnobs: jnp.ndarray | None = None,
    bbstat: bool = False,
    bbstat_type: str = "gamma",
    bbstat_dynamic: bool = False,
    dref: jnp.ndarray | None = None,
    vref: jnp.ndarray | None = None,
    symmetric: bool = True,
    systematic_type: str = "log_normal",
    fold_bound: float = 0.0,
    fold_bound_form: str = "taper",
    prior_nll_fn: Callable[[jnp.ndarray], jnp.ndarray] | None = None,
    debiased: bool = True,
) -> jnp.ndarray:
    """Pure-JAX k-fold cross-fit jackknife objective ``w_full L_full - w_A L_A - w_B L_B``.

    Supports ``jax.jit``, ``jax.grad``, ``jax.jvp``, and ``jax.hessian``.
    When ``debiased=False``, evaluates the ordinary full-sample likelihood (used
    for warm-starting and as the sandwich meat).
    """
    rnorm, theta = param_to_rnorm_theta(x)
    rnorm_arr = jnp.asarray(rnorm, dtype=jnp.float64)
    if rnorm_arr.ndim == 1:
        rnorm_arr = rnorm_arr[None, :]
    nbins = int(jnp.asarray(nobs).shape[0])
    nproc = int(jnp.asarray(norm_full).shape[1])

    # Full-sample prediction
    mta = _mthetaalpha_jax(theta, symmetric=symmetric)
    lk = jnp.asarray(logk, dtype=jnp.float64)[:nbins]
    if mta.shape[0] == 0:
        logsnorm = jnp.zeros((nbins, nproc), dtype=jnp.float64)
    else:
        logsnorm = (lk.reshape((-1, mta.shape[0])) @ mta).reshape((nbins, nproc))
    nf_full = jnp.asarray(norm_full, dtype=jnp.float64)[:nbins]
    if systematic_type == "log_normal":
        norm_c = rnorm_arr * jnp.exp(logsnorm) * nf_full
    else:
        norm_c = nf_full * rnorm_arr + logsnorm
    nexp_full = jnp.sum(norm_c, axis=-1)

    proc_zv = None
    if sumw2 is not None:
        sw2_j = jnp.asarray(sumw2, dtype=jnp.float64)[:nbins]
        if sw2_j.ndim > 1:
            proc_zv = sw2_j == 0.0

    def _term_nll(nexp_t: jnp.ndarray, norm_t: jnp.ndarray) -> jnp.ndarray:
        if bbstat:
            assert sumw is not None and sumw2 is not None
            n_p, _, lbeta = bbstat_profile_lite(
                nexp_t,
                nobs,
                sumw,
                sumw2,
                stat_type=bbstat_type,
                chisq=chisq,
                varnobs=varnobs,
                norm=norm_t,
                dynamic=bbstat_dynamic,
                proc_zero_var_mask=proc_zv,
            )
            return _data_nll_jax(n_p, nobs, chisq=chisq, varnobs=varnobs) + lbeta
        return _data_nll_jax(nexp_t, nobs, chisq=chisq, varnobs=varnobs)

    if not debiased:
        total = _term_nll(nexp_full, norm_c)
    else:
        k = int(jnp.asarray(norm_folds).shape[0])
        w_full, w_A, w_B = jackknife_weights(k)
        n_halves, norm_halves = compute_fold_yields(
            rnorm,
            theta,
            norm_folds,
            logk,
            logk_folds=logk_folds,
            halves=True,
            symmetric=symmetric,
            systematic_type=systematic_type,
            fold_bound=fold_bound,
            fold_bound_form=fold_bound_form,
            return_norm=True,
        )
        total = (
            w_full * _term_nll(nexp_full, norm_c)
            - w_A * _term_nll(n_halves[0], norm_halves[0])
            - w_B * _term_nll(n_halves[1], norm_halves[1])
        )

    if bbstat and sumw is not None and sumw2 is not None and dref is not None and vref is not None:
        u = mcstat_bb_noise_scales(
            norm_c,
            sumw,
            sumw2,
            mode="lite",
            stat_type=bbstat_type,
            dynamic=bbstat_dynamic,
            proc_zero_var_mask=proc_zv,
        )
        total = total + _compute_mcstat_bb_compensator(
            u, dref, vref, fold_debias=debiased, meat=not debiased
        )

    if prior_nll_fn is not None:
        total = total + jnp.asarray(prior_nll_fn(x), dtype=jnp.float64)

    return total


def kfold_u_statistic_fisher(
    x: np.ndarray | jnp.ndarray,
    fold_yields_fn: Callable[[jnp.ndarray], jnp.ndarray],
    *,
    chisq: bool = False,
    varnobs: np.ndarray | jnp.ndarray | None = None,
    cov_inv: np.ndarray | jnp.ndarray | None = None,
    var_bb: np.ndarray | jnp.ndarray | None = None,
    debiased: bool = True,
) -> np.ndarray:
    """Complete k-fold U-statistic Gauss-Newton Fisher ``F_ch`` (or full ``F_full``) via JAX.

    ``fold_yields_fn(x)`` returns the raw per-fold yields ``[k, nbins]``.
    With ``n_sum = sum_i n_i``:
    - ``debiased=True``: ``k/(k-1) * [J_sum^T D J_sum - sum_i J_i^T D J_i]``
    - ``debiased=False``: ``J_sum^T D J_sum``
    Computed cleanly as the exact Hessian of the zero-residual surrogate.
    """
    x_jax = jnp.asarray(x, dtype=jnp.float64).reshape(-1)

    def surrogate(xv: jnp.ndarray) -> jnp.ndarray:
        per_fold = jnp.asarray(fold_yields_fn(xv), dtype=jnp.float64)  # [k, nbins]
        k = int(per_fold.shape[0])
        n_sum = jnp.sum(per_fold, axis=0)
        nref = jax.lax.stop_gradient(n_sum)
        vbb = None if var_bb is None else jax.lax.stop_gradient(jnp.asarray(var_bb, dtype=jnp.float64))

        if cov_inv is not None:
            Cinv = jnp.asarray(cov_inv, dtype=jnp.float64)
            if vbb is not None:
                Cinv = jnp.linalg.inv(jnp.linalg.inv(Cinv) + jnp.diag(vbb))
            r_sum = n_sum - jax.lax.stop_gradient(n_sum)
            q_sum = jnp.dot(r_sum, Cinv @ r_sum)
            if not debiased:
                return 0.5 * q_sum
            r_f = per_fold - jax.lax.stop_gradient(per_fold)
            q_f = jnp.sum(r_f * (r_f @ Cinv.T))
            coeff = k / (k - 1.0)
            return 0.5 * coeff * (q_sum - q_f)

        var = jnp.asarray(varnobs, dtype=jnp.float64) if chisq else nref
        if vbb is not None:
            var = var + vbb
        D = jnp.where(var > 0.0, 1.0 / jnp.where(var > 0.0, var, 1.0), 0.0)
        r_sum = n_sum - jax.lax.stop_gradient(n_sum)
        q_sum = jnp.sum(D * jnp.square(r_sum))
        if not debiased:
            return 0.5 * q_sum
        r_f = per_fold - jax.lax.stop_gradient(per_fold)
        q_f = jnp.sum(D[None, :] * jnp.square(r_f))
        coeff = k / (k - 1.0)
        return 0.5 * coeff * (q_sum - q_f)

    F = np.asarray(jax.hessian(surrogate)(x_jax), dtype=np.float64)
    return 0.5 * (F + F.T)


def mcstat_split_meat(
    x: np.ndarray | jnp.ndarray,
    half_loss_fn: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray],
    norm_folds: np.ndarray | jnp.ndarray,
    sumw2_folds: np.ndarray | jnp.ndarray,
    *,
    chunk_size: int = 16,
) -> np.ndarray:
    """Split-contrast meat ``B_split = L C L^T + 0.5 Q C Q^T`` matching ``Fitter.mcstat_split_meat``.

    ``half_loss_fn(x, F)`` evaluates the rescaled-half part of the jackknife
    objective ``-w_A L_A - w_B L_B`` as a pure-JAX function of ``(x, F)``.
    """
    x_jax = jnp.asarray(x, dtype=jnp.float64).reshape(-1)
    F0 = jnp.asarray(norm_folds, dtype=jnp.float64)
    Fmean = jnp.broadcast_to(jnp.mean(F0, axis=0, keepdims=True), F0.shape)
    v = jnp.asarray(sumw2_folds, dtype=jnp.float64)
    vsum = jnp.sum(v, axis=0, keepdims=True)
    n = int(x_jax.shape[0])

    def cov_apply(u: jnp.ndarray) -> jnp.ndarray:
        vu = jnp.sum(v * u, axis=0, keepdims=True)
        return v * u - v * jnp.where(vsum > 0.0, vu / jnp.where(vsum > 0.0, vsum, 1.0), 0.0)

    grad_x = jax.grad(half_loss_fn, argnums=0)
    grad_F = jax.grad(half_loss_fn, argnums=1)

    def x_transpose(F: jnp.ndarray, p: jnp.ndarray) -> jnp.ndarray:
        return jax.grad(lambda F_: jnp.dot(grad_x(x_jax, F_), p))(F)

    def x_times(F: jnp.ndarray, w: jnp.ndarray) -> jnp.ndarray:
        return jax.grad(lambda x_: jnp.sum(grad_F(x_, F) * w))(x_jax)

    def one_col(p: jnp.ndarray) -> jnp.ndarray:
        u_z = x_transpose(F0, p)
        u_0 = x_transpose(Fmean, p)
        wl = jax.lax.stop_gradient(cov_apply(u_0))
        wq = jax.lax.stop_gradient(cov_apply(u_z - u_0))
        return x_times(Fmean, wl - 0.5 * wq) + x_times(F0, 0.5 * wq)

    chunk = max(1, min(int(chunk_size), max(n, 1)))
    if n <= chunk:
        eye = jnp.eye(n, dtype=jnp.float64)
        B = np.asarray(jax.jit(jax.vmap(one_col))(eye), dtype=np.float64)
        return 0.5 * (B + B.T)

    batch_fn = jax.jit(jax.vmap(one_col))
    B = np.zeros((n, n), dtype=np.float64)
    buf = np.zeros((chunk, n), dtype=np.float64)
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        buf.fill(0.0)
        for ri, ci in enumerate(range(start, end)):
            buf[ri, ci] = 1.0
        blk = np.asarray(batch_fn(jnp.asarray(buf, dtype=jnp.float64)), dtype=np.float64)
        B[start:end, :] = blk[: end - start, :]
    return 0.5 * (B + B.T)


# =============================================================================
# Ordinary-fit warm start & non-finite trial-step recovery
# =============================================================================


def minimize_with_mcstat_warmstart(
    ordinary_loss_fn: Callable[[jnp.ndarray], jnp.ndarray],
    debiased_loss_fn: Callable[[jnp.ndarray], jnp.ndarray],
    x0: np.ndarray | Sequence[float],
    *,
    method: str = "trust-ncg",
    gtol: float = 1e-10,
    maxiter: int = 500,
    warm_start: bool = True,
    floating_mask: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Minimize a de-biased objective, warm-starting from the ordinary-likelihood minimum.

    Matches ``Fitter.minimize(mcstat_warm_start=True)`` and the non-finite trial-step
    guard in ``Fitter._fit_leg``: any trial point returning a non-finite loss or
    gradient reports ``(+inf, zeros)`` so SciPy's trust-region shrinks cleanly
    instead of stalling on NaN ``rho``.
    """
    x_init = np.asarray(x0, dtype=np.float64).reshape(-1).copy()
    n = x_init.shape[0]
    if floating_mask is None:
        fmask = np.ones(n, dtype=bool)
    else:
        arr = np.asarray(floating_mask)
        if arr.dtype == bool:
            fmask = arr.copy()
        else:
            fmask = np.zeros(n, dtype=bool)
            fmask[arr.astype(int).reshape(-1)] = True
    fmask_jax = jnp.asarray(fmask)

    def _solve_one(fn: Callable[[jnp.ndarray], jnp.ndarray], x_start: np.ndarray) -> dict[str, Any]:
        def masked_fn(xv: jnp.ndarray) -> jnp.ndarray:
            xe = jnp.where(fmask_jax, xv, jax.lax.stop_gradient(xv))
            return jnp.asarray(fn(xe), dtype=jnp.float64)

        vg_jit = jax.jit(jax.value_and_grad(masked_fn))
        g_fn = jax.grad(masked_fn)

        @jax.jit
        def hvp_jit(xv: jnp.ndarray, pv: jnp.ndarray) -> jnp.ndarray:
            pe = jnp.where(fmask_jax, pv, 0.0)
            _, hv = jax.jvp(g_fn, (xv,), (pe,))
            return jnp.where(fmask_jax, hv, 0.0)

        nonfinite_recoveries = 0

        def fun_grad(x_np: np.ndarray) -> tuple[float, np.ndarray]:
            nonlocal nonfinite_recoveries
            v, g = vg_jit(jnp.asarray(x_np, dtype=jnp.float64))
            vf = float(v)
            gnp = np.array(g, dtype=np.float64, copy=True).reshape(n)
            if not np.isfinite(vf) or not np.all(np.isfinite(gnp)):
                nonfinite_recoveries += 1
                return float(np.inf), np.zeros(n, dtype=np.float64)
            gnp[~fmask] = 0.0
            return vf, gnp

        def hessp(x_np: np.ndarray, p_np: np.ndarray) -> np.ndarray:
            hv = hvp_jit(
                jnp.asarray(x_np, dtype=jnp.float64),
                jnp.asarray(p_np, dtype=jnp.float64),
            )
            out = np.array(hv, dtype=np.float64, copy=True).reshape(n)
            out[~fmask] = 0.0
            return out

        kw: dict[str, Any] = dict(jac=True, options={"gtol": float(gtol), "maxiter": int(maxiter)})
        if method in ("trust-ncg", "trust-krylov", "Newton-CG"):
            kw["hessp"] = hessp
        elif method in ("trust-exact", "dogleg"):
            h_jit = jax.jit(jax.hessian(masked_fn))
            kw["hess"] = lambda x_np: np.asarray(h_jit(jnp.asarray(x_np, dtype=jnp.float64)), dtype=np.float64)

        res = scipy.optimize.minimize(fun_grad, x_start, method=method, **kw)
        x_sol = np.asarray(res.x, dtype=np.float64).copy()
        x_sol[~fmask] = x_init[~fmask]
        f_sol, g_sol = fun_grad(x_sol)
        H_sol = np.array(
            jax.hessian(masked_fn)(jnp.asarray(x_sol, dtype=jnp.float64)),
            dtype=np.float64,
            copy=True,
        ).reshape(n, n)
        H_sol = 0.5 * (H_sol + H_sol.T)
        H_sol[~fmask, :] = 0.0
        H_sol[:, ~fmask] = 0.0
        return {
            "x": x_sol,
            "fun": f_sol,
            "grad": g_sol,
            "hess": H_sol,
            "success": bool(res.success),
            "nit": int(getattr(res, "nit", 0)),
            "nonfinite_recoveries": nonfinite_recoveries,
        }

    ordinary_res = None
    x_debias_start = x_init.copy()
    if warm_start:
        ordinary_res = _solve_one(ordinary_loss_fn, x_init)
        x_debias_start = ordinary_res["x"].copy()

    debias_res = _solve_one(debiased_loss_fn, x_debias_start)
    debias_res["ordinary_result"] = ordinary_res
    return debias_res


# =============================================================================
# Sandwich covariance (dense + matrix-free HVP/CG) & de-biased outputs
# =============================================================================


def sandwich_covariance(
    bread: np.ndarray,
    meat: np.ndarray,
    *,
    floating_mask: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
) -> np.ndarray:
    """Dense sandwich covariance ``H^{-1} @ meat @ H^{-1}`` on floating parameters."""
    A = np.asarray(bread, dtype=np.float64)
    B = np.asarray(meat, dtype=np.float64)
    n = A.shape[0]
    if floating_mask is None:
        Ainv = np.linalg.inv(0.5 * (A + A.T))
        S = Ainv @ B @ Ainv
        return 0.5 * (S + S.T)
    arr = np.asarray(floating_mask)
    idx = np.flatnonzero(arr) if arr.dtype == bool else arr.astype(int).reshape(-1)
    AF = 0.5 * (A[np.ix_(idx, idx)] + A[np.ix_(idx, idx)].T)
    BF = B[np.ix_(idx, idx)]
    Ainv = np.linalg.inv(AF)
    SF = Ainv @ BF @ Ainv
    out = np.zeros((n, n), dtype=np.float64)
    out[np.ix_(idx, idx)] = 0.5 * (SF + SF.T)
    return out


def cov_mcstat_sandwich(
    bread: np.ndarray,
    M: np.ndarray,
    *,
    floating_mask: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
) -> np.ndarray:
    """Continuous-M sandwich covariance ``A^{-1} + A^{-1} M A^{-1} = A^{-1}(A + M)A^{-1}``."""
    A = np.asarray(bread, dtype=np.float64)
    M_arr = np.asarray(M, dtype=np.float64)
    return sandwich_covariance(A, A + M_arr, floating_mask=floating_mask)


def sandwich_covariance_hessfree(
    bread_hvp: Callable[[np.ndarray], np.ndarray],
    grad: np.ndarray,
    row_indices: Sequence[int],
    *,
    meat_hvp: Callable[[np.ndarray], np.ndarray] | None = None,
    M: np.ndarray | None = None,
    split_meat_rows_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    floating_mask: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
    rtol: float = 1e-10,
    maxiter: int | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Matrix-free HVP/CG edmval, curvature block, and sandwich block matching ``cov_block_hessfree``.

    Solves ``A c_i = e_i`` and ``A d = g`` by conjugate gradient using ``bread_hvp``,
    then computes ``Sigma_ij = c_i^T H c_j`` using ``meat_hvp`` (or ``C_ij + c_i^T M c_j``
    for continuous-M).
    """
    g = np.asarray(grad, dtype=np.float64).reshape(-1)
    n = g.shape[0]
    rows_idx = np.asarray(list(row_indices), dtype=np.int64)
    if floating_mask is None:
        f_idx = np.arange(n, dtype=int)
    else:
        arr = np.asarray(floating_mask)
        f_idx = np.flatnonzero(arr) if arr.dtype == bool else arr.astype(int).reshape(-1)
    nf = len(f_idx)
    full_to_f = {int(full_i): pos for pos, full_i in enumerate(f_idx)}

    def matvec_f(v_f: np.ndarray) -> np.ndarray:
        v_full = np.zeros(n, dtype=np.float64)
        v_full[f_idx] = v_f
        return np.asarray(bread_hvp(v_full), dtype=np.float64).reshape(n)[f_idx]

    op = scipy.sparse.linalg.LinearOperator(
        (nf, nf), matvec=matvec_f, rmatvec=matvec_f, dtype=np.float64
    )

    def _cg_solve(rhs_f: np.ndarray) -> np.ndarray:
        if np.linalg.norm(rhs_f) == 0.0:
            return np.zeros(nf, dtype=np.float64)
        sol_f, info = scipy.sparse.linalg.cg(
            op, rhs_f, rtol=rtol, atol=0.0, maxiter=maxiter
        )
        if info != 0:
            raise RuntimeError(f"CG did not converge (info={info})")
        return np.asarray(sol_f, dtype=np.float64)

    g_f = g[f_idx]
    sol_g = _cg_solve(g_f)
    edmval = float(0.5 * np.dot(g_f, sol_g))

    c_rows = np.zeros((len(rows_idx), n), dtype=np.float64)
    for r, full_i in enumerate(rows_idx):
        if int(full_i) not in full_to_f:
            continue
        rhs = np.zeros(nf, dtype=np.float64)
        rhs[full_to_f[int(full_i)]] = 1.0
        c_rows[r, f_idx] = _cg_solve(rhs)

    curv = c_rows[:, rows_idx]
    curv = 0.5 * (curv + curv.T)

    if M is not None:
        M_arr = np.asarray(M, dtype=np.float64)
        sand = curv + c_rows @ M_arr @ c_rows.T
        return edmval, curv, 0.5 * (sand + sand.T)

    if meat_hvp is None:
        return edmval, curv, curv.copy()

    Hc = np.stack(
        [np.asarray(meat_hvp(c), dtype=np.float64).reshape(n) for c in c_rows],
        axis=0,
    )
    if split_meat_rows_fn is not None:
        Hc = Hc + np.asarray(split_meat_rows_fn(c_rows), dtype=np.float64)
    sand = c_rows @ Hc.T
    return edmval, curv, 0.5 * (sand + sand.T)


def mcstat_scan_adjustment(
    cov_curv: np.ndarray,
    cov_reported: np.ndarray,
    param_indices: Sequence[int],
    deltas: np.ndarray | Sequence[Sequence[float]],
) -> np.ndarray:
    """Pace-Salvan-Sartori scan adjustment factor ``(d^T Sigma^-1 d) / (d^T C^-1 d)``.

    Matches ``Fitter.mcstat_scan_adjustment`` 1:1 (1 at ``d == 0``; constant
    ``C_psi / Sigma_psi`` in 1D).
    """
    pos = [int(i) for i in param_indices]
    C = np.asarray(cov_curv, dtype=np.float64)[np.ix_(pos, pos)]
    S = np.asarray(cov_reported, dtype=np.float64)[np.ix_(pos, pos)]
    d = np.atleast_2d(np.asarray(deltas, dtype=np.float64))
    if d.shape[1] != len(pos) and d.shape[0] == len(pos):
        d = d.T
    num = np.einsum("ni,ij,nj->n", d, np.linalg.inv(S), d)
    den = np.einsum("ni,ij,nj->n", d, np.linalg.inv(C), d)
    return np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), 1.0)


def adjusted_profile_scan(
    dnll: np.ndarray | Sequence[float],
    cov_curv: np.ndarray,
    cov_reported: np.ndarray,
    param_indices: Sequence[int],
    deltas: np.ndarray | Sequence[Sequence[float]],
) -> np.ndarray:
    """Adjusted profile-likelihood test statistic ``delta_2nll_adj = 2 * dnll * factor``."""
    dnll_arr = np.asarray(dnll, dtype=np.float64)
    factors = mcstat_scan_adjustment(cov_curv, cov_reported, param_indices, deltas)
    return 2.0 * dnll_arr * factors.reshape(dnll_arr.shape)


def weighted_chi2_sf(x: float, weights: Sequence[float] | np.ndarray) -> float:
    """``P(sum_j w_j Z_j^2 > x)`` for independent standard normal ``Z_j`` and ``w_j > 0``.

    Exact 1:1 port of Imhof's (1961) characteristic-function inversion from
    ``rabbit/fitter.py:116-163``. Equal weights reduce to ``scipy.stats.chi2.sf``.
    """
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    w = w[w > 1e-12 * max(float(np.max(w, initial=0.0)), 1e-300)]
    if len(w) == 0:
        return float(x < 0)
    if np.allclose(w, w[0], rtol=1e-12):
        return float(scipy.stats.chi2.sf(x / w[0], len(w)))

    def amp(u: float) -> float:
        return 1.0 / (u * np.prod((1.0 + (w * u) ** 2) ** 0.25))

    def half_atan(u: float) -> float:
        return 0.5 * np.sum(np.arctan(w * u))

    def integrand(u: float) -> float:
        return np.sin(half_atan(u) - 0.5 * x * u) * amp(u)

    split = 1.0 / float(np.max(w))
    head = scipy.integrate.quad(integrand, 0.0, split, limit=200)[0]
    if x > 0:
        tail = (
            scipy.integrate.quad(
                lambda u: np.sin(half_atan(u)) * amp(u),
                split,
                np.inf,
                weight="cos",
                wvar=0.5 * x,
            )[0]
            - scipy.integrate.quad(
                lambda u: np.cos(half_atan(u)) * amp(u),
                split,
                np.inf,
                weight="sin",
                wvar=0.5 * x,
            )[0]
        )
    else:
        tail = scipy.integrate.quad(integrand, split, np.inf, limit=500)[0]
    return float(min(max(0.5 + (head + tail) / np.pi, 0.0), 1.0))


def mcstat_projection_test(
    dq: float,
    psi_indices: Sequence[int],
    bread: np.ndarray,
    meat: np.ndarray,
    *,
    floating_indices: Sequence[int] | None = None,
) -> tuple[float, np.ndarray]:
    """Kent (1982) composite-likelihood ratio p-value and eigenvalues ``mu = eig(A~^+ B~)``."""
    A = np.asarray(bread, dtype=np.float64)
    H = np.asarray(meat, dtype=np.float64)
    psi = np.asarray(list(psi_indices), dtype=int)
    fl = (
        np.arange(A.shape[0], dtype=int)
        if floating_indices is None
        else np.asarray(list(floating_indices), dtype=int)
    )
    lam = np.setdiff1d(fl, psi)
    if not np.isfinite(dq):
        return float("nan"), np.full(len(psi), np.nan)
    A_ll = A[np.ix_(lam, lam)]
    A_pl = A[np.ix_(psi, lam)]
    R = np.linalg.solve(A_ll, A_pl.T).T
    A_t = A[np.ix_(psi, psi)] - R @ A_pl.T
    P = np.concatenate([np.eye(len(psi)), -R], axis=1)
    idx = np.concatenate([psi, lam])
    B_t = P @ H[np.ix_(idx, idx)] @ P.T
    a, V = np.linalg.eigh(0.5 * (A_t + A_t.T))
    keep = a > 1e-10 * np.max(np.abs(a))
    T = V[:, keep] / np.sqrt(a[keep])
    mu = np.linalg.eigvalsh(T.T @ (0.5 * (B_t + B_t.T)) @ T)
    return weighted_chi2_sf(float(dq), mu), np.sort(mu)


def mcstat_gof(
    q: float,
    shrink: np.ndarray,
    rho: np.ndarray,
    n_half_folds: tuple[int, int],
    *,
    n_constrained: int = 0,
    trace_AinvH: float | None = None,
    nfloat: int | None = None,
) -> dict[str, float]:
    """Goodness-of-fit reference distribution and p-value matching ``Fitter.mcstat_gof``."""
    s = np.asarray(shrink, dtype=np.float64).reshape(-1)
    r = np.asarray(rho, dtype=np.float64).reshape(-1)
    a, b = int(n_half_folds[0]), int(n_half_folds[1])
    if trace_AinvH is None:
        if nfloat is None:
            raise ValueError("Provide either trace_AinvH or nfloat")
        trace_AinvH = float(nfloat)
    lam = s * (1.0 + r)
    mean1 = float(np.sum(lam) + n_constrained - trace_AinvH)
    sum_lam = float(np.sum(lam)) + n_constrained
    sum_lam2 = float(np.sum(lam**2)) + n_constrained
    c = sum_lam2 / sum_lam
    nu = mean1 / c
    g_mean = -float(np.sum(s * r))
    g_var = float(np.sum(s**2 * (2.0 * r**2 + (1.0 + r) * r * (a - b) ** 2 / (a * b))))
    g_sigma = float(np.sqrt(max(g_var, 0.0)))

    if g_sigma > 0.0:
        u = np.linspace(-9.0, 9.0, 2001)
        w = scipy.stats.norm.pdf(u)
        sf = scipy.stats.chi2.sf(np.maximum((q - g_mean - g_sigma * u) / c, 0.0), nu)
        pvalue = float(np.sum(w * sf) / np.sum(w))
    else:
        pvalue = float(scipy.stats.chi2.sf((q - g_mean) / c, nu))
    return dict(
        q=float(q),
        mean=mean1 + g_mean,
        var=2.0 * c * mean1 + g_var,
        c=c,
        nu=nu,
        g_mean=g_mean,
        g_sigma=g_sigma,
        pvalue=pvalue,
    )


def mcstat_sandwich_impacts(
    cov_curv: np.ndarray,
    cov_reported: np.ndarray,
    cov_stat: np.ndarray,
    cov_stat_no_bbb: np.ndarray | None = None,
    *,
    npoi: int = 1,
    noiidxs: Sequence[int] = (),
    systgroupidxs: Sequence[Sequence[int]] = (),
    nmodel_params: int | None = None,
    param_groupidxs: Sequence[Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Decompose curvature covariance and append ``mcStatDebias`` and ``mcStat`` groups.

    Matches ``test_impact_groups_add_up_to_the_reported_uncertainty``:
    - ``mcStatDebias = sqrt(relu(diag(cov_reported) - diag(cov_curv)))``
    - ``mcStat = hypot(binByBinStat, mcStatDebias)``
    - The independent groups (syst groups, stat, binByBinStat, mcStatDebias)
      sum in quadrature to the reported sandwich uncertainty ``sqrt(diag(cov_reported))``.
    """
    C = np.asarray(cov_curv, dtype=np.float64)
    S = np.asarray(cov_reported, dtype=np.float64)
    Cstat = np.asarray(cov_stat, dtype=np.float64)
    nmodel = npoi if nmodel_params is None else int(nmodel_params)
    n = C.shape[0]
    nsyst = n - nmodel
    noi_arr = np.asarray(list(noiidxs), dtype=int)
    valid_noi = (noi_arr >= 0) & (noi_arr < nsyst)

    def gather(arr: np.ndarray) -> np.ndarray:
        v_poi = arr[:npoi]
        if len(noi_arr) == 0:
            return v_poi
        safe = np.where(valid_noi, noi_arr, 0)
        v_noi = arr[nmodel:][safe]
        mask = valid_noi.astype(np.float64).reshape(
            (len(noi_arr),) + (1,) * (arr.ndim - 1)
        )
        return np.concatenate([v_poi, v_noi * mask], axis=0)

    v = gather(C)
    sigma_c = np.sqrt(np.maximum(np.diag(C), 0.0))
    impacts = v / np.where(sigma_c > 0.0, sigma_c, 1.0)[None, :]

    def _stat_diag(mat: np.ndarray) -> np.ndarray:
        full_d = np.zeros(n, dtype=np.float64)
        full_d[: mat.shape[0]] = np.diag(mat)
        return gather(full_d)

    cols: list[np.ndarray] = []
    col_names: list[str] = []

    def _group_col(idxs: Sequence[int]) -> np.ndarray:
        g_idx = np.asarray(idxs, dtype=int)
        vg = v[:, g_idx]
        Cgg = C[np.ix_(g_idx, g_idx)]
        quad = np.einsum("ij,ji->i", vg, np.linalg.solve(Cgg, vg.T))
        return np.sqrt(np.maximum(quad, 0.0))[:, None]

    for gi, grp in enumerate(systgroupidxs):
        cols.append(_group_col([nmodel + int(i) for i in grp]))
        col_names.append(f"systGroup_{gi}")

    impacts_bbb_sq = None
    if cov_stat_no_bbb is not None:
        Cstat_nb = np.asarray(cov_stat_no_bbb, dtype=np.float64)
        cols.append(np.sqrt(np.maximum(_stat_diag(Cstat_nb), 0.0))[:, None])
        col_names.append("stat")
        impacts_bbb_sq = _stat_diag(Cstat - Cstat_nb)
        cols.append(np.sqrt(np.maximum(impacts_bbb_sq, 0.0))[:, None])
        col_names.append("binByBinStat")
    else:
        cols.append(np.sqrt(np.maximum(_stat_diag(Cstat), 0.0))[:, None])
        col_names.append("stat")

    if param_groupidxs:
        for gi, grp in enumerate(param_groupidxs):
            cols.append(_group_col([int(i) for i in grp]))
            col_names.append(f"paramGroup_{gi}")

    extra_var = np.diag(S) - np.diag(C)
    var_debias = np.maximum(gather(extra_var), 0.0)
    var_mcstat = var_debias + (
        np.maximum(impacts_bbb_sq, 0.0) if impacts_bbb_sq is not None else 0.0
    )
    cols.append(np.sqrt(var_debias)[:, None])
    col_names.append("mcStatDebias")
    cols.append(np.sqrt(var_mcstat)[:, None])
    col_names.append("mcStat")

    return {
        "impacts": impacts,
        "grouped": np.concatenate(cols, axis=1),
        "group_names": col_names,
        "reported_sigma": np.sqrt(np.maximum(gather(np.diag(S)), 0.0)),
    }


def mcstat_coverage_warnings(
    *,
    mcstat_debias: str,
    mcstat_debias_cov: str = "sandwich",
    cov_mode: str = "observed",
    bbstat_enabled: bool = True,
    bbstat_type: str = "gamma",
    bbstat_mode: str = "lite",
    bbstat_dynamic: bool = False,
) -> list[str]:
    """Coverage warnings matching ``Fitter.mcstat_coverage_warnings`` 1:1."""
    if mcstat_debias == "none":
        return []
    out: list[str] = []
    folds = mcstat_debias == "kfold"
    if mcstat_debias_cov == "curvature":
        out.append(
            "--mcStatDebiasCov curvature reports the inverse de-biased "
            "curvature, which UNDER-COVERS (it omits the template noise in the "
            "score variance); use --mcStatDebiasCov sandwich."
        )
    elif mcstat_debias_cov == "dataPropagated":
        out.append(
            "--mcStatDebiasCov dataPropagated is conservative and OVER-COVERS "
            "; --mcStatDebiasCov sandwich covers correctly."
        )
    elif folds and not bbstat_enabled:
        out.append(
            f"--mcStatDebias {mcstat_debias} without bin-by-bin stat: the "
            "reported covariance lacks the first-order template-noise variance "
            "and UNDER-COVERS when the MC statistical variance is comparable to "
            "the data's; enable bin-by-bin stat."
        )
    variance_moves = bbstat_enabled and (bbstat_dynamic or bbstat_type != "normal-additive")
    if (
        folds
        and cov_mode == "fisher"
        and mcstat_debias_cov == "sandwich"
        and bbstat_enabled
        and bbstat_type == "gamma"
        and variance_moves
        and (bbstat_dynamic or bbstat_mode == "full")
    ):
        out.append(
            "--covMode fisher with --binByBinStatType gamma and a "
            "parameter-dependent bin-by-bin stat variance (full mode or "
            "--binByBinStatDynamic): the fold methods' covariance is mildly "
            "conservative and OVER-COVERS; --covMode observed is recommended."
        )
    return out


__all__ = [
    "VALID_MCSTAT_VARIANCE_CONVENTIONS",
    "VALID_FOLD_BOUND_MODES",
    "add_mc_stat_moment",
    "build_mcstat_M",
    "check_mcstat_moment_variance",
    "continuous_m_penalty",
    "check_pd_convergence",
    "mcstat_bb_noise_scales",
    "_compute_mcstat_bb_compensator",
    "compute_mcstat_bb_compensator",
    "jackknife_weights",
    "split_halves",
    "_bound_fold_deviation",
    "bound_fold_deviation",
    "fold_bound_stability_limit",
    "opt_out_low_kstat_fold_templates",
    "share_noisy_fold_templates",
    "compute_fold_yields",
    "bbstat_profile_lite",
    "kfold_jackknife_nll",
    "kfold_u_statistic_fisher",
    "mcstat_split_meat",
    "minimize_with_mcstat_warmstart",
    "sandwich_covariance",
    "cov_mcstat_sandwich",
    "sandwich_covariance_hessfree",
    "mcstat_scan_adjustment",
    "adjusted_profile_scan",
    "weighted_chi2_sf",
    "mcstat_projection_test",
    "mcstat_gof",
    "mcstat_sandwich_impacts",
    "mcstat_coverage_warnings",
]
