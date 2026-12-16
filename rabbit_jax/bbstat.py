"""Pure-JAX FP64 bin-by-bin (Barlow-Beeston) statistical treatment.

Mirrors ``WMass/rabbit`` ``bbstat/formulas.py`` and ``bbstat/bbstat.py`` in
pure JAX FP64 with ZERO TensorFlow dependency, supporting:
  - ``mode in ("lite", "full")``
  - ``type in ("gamma", "normal-additive", "normal-multiplicative", "automatic")``
  - ``dynamic=True`` (``--binByBinStatDynamic`` yield-dependent variance in lite
    mode with exact JAX gradients through the variance)
  - ``chisq_fit`` and ``covariance_fit`` (with precomputed LU for static
    ``normal-additive``)
  - ``min_bb_kstat`` masking and selective zero-variance process handling
  - Exact ``gamma + full`` log-space Newton solver ``u = log(x - threshold)``
    with ``gamma_full_threshold_profile`` for ``beta0 == 0`` and exact
    implicit differentiation via ``jax.custom_jvp`` (NaN-free under
    ``jax.grad``, ``jax.jvp``, ``jax.hessian``, ``jax.vmap``, and ``jax.jit``
    even at ``r == 0`` or ``beta0 == 0``)
  - ``beta_variations`` unmasked-to-masked MC-stat covariance propagation and
    ``subtract_variance=True`` helper
  - ``randomize_frequentist``, ``randomize_bayes``, ``randomize_postfit``
  - ``residuals_beta0_variance(beta0)`` with exact ``beta0 -> 0`` limit.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Union

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import jax.scipy.linalg as jsp_linalg
import jax.scipy.special as jsp_special
import numpy as np

from . import _verified_kernels as _vk

logger = logging.getLogger(__name__)

VALID_BIN_BY_BIN_STAT_TYPES = ["gamma", "normal-additive", "normal-multiplicative"]


# =============================================================================
# Closed-form pure-JAX helpers (1:1 with rabbit.bbstat.formulas)
# =============================================================================


def solve_quad_eq(a: Any, b: Any, c: Any) -> jax.Array:
    """Positive root of ``a x^2 + b x + c = 0`` (Verus-verified double-where kernel)."""
    return _vk.solve_quad_eq(
        jnp.asarray(a, dtype=jnp.float64),
        jnp.asarray(b, dtype=jnp.float64),
        jnp.asarray(c, dtype=jnp.float64),
    )


def gamma_full_beta(kstat: jax.Array, beta0: jax.Array, den: jax.Array) -> jax.Array:
    """Profiled gamma + full ``beta = kstat * beta0 / den`` (Verus-verified kernel)."""
    return _vk.gamma_full_beta(kstat, beta0, den)


def gamma_full_threshold_profile(
    kstat: jax.Array,
    beta0: jax.Array,
    norm: jax.Array,
    betamask: jax.Array,
    zero_norm: jax.Array,
    ratio: jax.Array,
    threshold: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Gamma + full profile for bins whose minimum lies on the Newton threshold.

    Exact 1:1 with ``rabbit.bbstat.formulas.gamma_full_threshold_profile``.

    Returns
    -------
    on_threshold : jax.Array[bool]
        Shape ``[nbins]`` mask of bins whose minimum is on the threshold.
    beta : jax.Array
        Shape ``[nbins, nproc]`` profiled betas on the threshold (valid where
        ``on_threshold`` is True).
    newton_beta0 : jax.Array
        Shape ``[nbins, nproc]`` copy of ``beta0`` with the zero centres of
        minimum-attaining processes replaced by 1.0 in ``on_threshold`` bins
        so the discarded Newton solve stays finite.
    """
    r_min = jnp.min(ratio, axis=-1)
    has_min = ~jnp.isinf(r_min)
    r_min = jnp.where(has_min, jnp.where(has_min, r_min, jnp.zeros_like(r_min)), jnp.zeros_like(r_min))
    at_min = ~zero_norm & (ratio == r_min[..., None])
    zero_centre = beta0 == 0.0

    free = ~betamask & ~at_min & ~zero_centre
    den = kstat - norm * r_min[..., None]
    diverges = free & (den <= 0.0)
    den_safe = jnp.where(free & ~diverges, den, jnp.ones_like(den))
    beta = jnp.where(free, kstat * beta0 / den_safe, beta0)
    beta = jnp.where(at_min, jnp.zeros_like(beta), beta)
    nu_rest = jnp.sum(beta * norm, axis=-1)

    on_threshold = (
        has_min
        & jnp.all(~at_min | zero_centre, axis=-1)
        & ~jnp.any(diverges, axis=-1)
        & (nu_rest < threshold)
    )

    norm_min = jnp.sum(jnp.where(at_min, norm, jnp.zeros_like(norm)), axis=-1)
    beta_min = jnp.where(
        on_threshold, threshold - nu_rest, jnp.zeros_like(nu_rest)
    ) / jnp.where(on_threshold, norm_min, jnp.ones_like(norm_min))
    beta = jnp.where(at_min, beta_min[..., None], beta)

    newton_beta0 = jnp.where(
        on_threshold[..., None] & at_min, jnp.ones_like(beta0), beta0
    )
    return on_threshold, beta, newton_beta0


# =============================================================================
# Beta-variation variance subtraction helper (1:1 with tensorwriter.py)
# =============================================================================


def subtract_beta_variation_variance(
    sumw2_dest: np.ndarray,
    variation: np.ndarray,
    *,
    process: str = "",
    dest_channel: str = "",
    tol_rel: float = 1e-9,
) -> np.ndarray:
    """Subtract correlated variance ``sum_j variation[..., j]^2`` from destination
    ``sumw2``, zeroing within ``tol_rel * |sumw2|`` and clipping negatives to 0.

    Matches ``TensorWriter.add_beta_variations(..., subtract_variance=True)`` 1:1.
    """
    var_arr = np.asarray(variation, dtype=np.float64)
    if not np.all(np.isfinite(var_arr)):
        n_bad = int(np.sum(~np.isfinite(var_arr)))
        raise RuntimeError(
            f"{n_bad} NaN or Inf values in the beta variations"
            + (f" of {process} in {dest_channel}" if process or dest_channel else "")
        )
    sumw2 = np.asarray(sumw2_dest, dtype=np.float64)
    explained = np.sum(np.square(var_arr, dtype=np.float64), axis=-1)
    remaining = sumw2 - explained
    tol = tol_rel * np.abs(sumw2)
    remaining = np.where(np.abs(remaining) <= tol, 0.0, remaining)
    negative = remaining < 0.0
    if np.any(negative):
        with np.errstate(divide="ignore"):
            excess = explained[negative] / sumw2[negative] - 1.0
        logger.warning(
            f"Beta variations of {process} in {dest_channel} exceed its variance "
            f"in {int(np.sum(negative))} bin(s) (by up to {float(np.max(excess)):.3g} of "
            "it), set its remaining variance there to 0"
        )
        remaining = np.where(negative, 0.0, remaining)
    return remaining.astype(np.asarray(sumw2_dest).dtype)


# =============================================================================
# Gamma + full implicit-differentiation Newton solver (pure JAX)
# =============================================================================


def _make_gamma_full_newton_solver(betamask: jax.Array, chisq_fit: bool):
    """Build a ``@jax.custom_jvp`` solver for ``u*(inputs)`` in ``gamma + full`` mode.

    Uses ``jax.lax.while_loop`` for the forward Newton solve (with step clipping
    ``[-1, 1]`` and ``safe_hess = max(hess, 1e-8)``) and exact implicit
    differentiation ``du*/dz = -(dF/dz) / max(dF/du, 1e-8)`` where
    ``F(u, z) = d/du fnll(u, z)``.

    Because the JVP rule itself uses smooth differentiable JAX ops and calls
    ``_solve`` on primals, ``jax.grad``, ``jax.jvp``, ``jax.hessian``,
    ``jax.vmap``, and ``jax.jit`` all produce exact derivatives with zero NaNs
    even at exact fit residuals ``r == 0`` or ``beta0 == 0``.
    """

    def fnll_per_bin(
        u: jax.Array,
        threshold: jax.Array,
        kstat: jax.Array,
        beta0: jax.Array,
        logbeta0: jax.Array,
        norm_profile: jax.Array,
        nobs: jax.Array,
        aux: jax.Array,
    ) -> jax.Array:
        x = threshold + jnp.exp(u)
        if chisq_fit:
            varnobs = aux
            den = kstat + ((x - nobs) / varnobs)[..., None] * norm_profile
        else:
            den = (1.0 - nobs / x)[..., None] * norm_profile + kstat
        beta = gamma_full_beta(kstat, beta0, den)
        beta = jnp.where(betamask, beta0, beta)
        betasafe = jnp.where(beta0 == 0.0, jnp.ones_like(beta), beta)
        logbeta = jnp.log(betasafe)
        new_nexp = jnp.sum(beta * norm_profile, axis=-1)
        if chisq_fit:
            varnobs = aux
            # jnp.square (not **2) keeps 3rd derivative smooth (0) at r == 0.
            ln = 0.5 * jnp.square(new_nexp - nobs) / varnobs
        else:
            lognobs = aux
            nexpsafe = jnp.where(nobs == 0.0, jnp.ones_like(new_nexp), new_nexp)
            lognexp = jnp.log(nexpsafe)
            ln = new_nexp - nobs - nobs * (lognexp - lognobs)
        lbeta = jnp.sum(
            kstat * (beta - beta0) - kstat * beta0 * (logbeta - logbeta0),
            axis=-1,
        )
        return ln + lbeta

    def grad_u(
        u: jax.Array,
        threshold: jax.Array,
        kstat: jax.Array,
        beta0: jax.Array,
        logbeta0: jax.Array,
        norm_profile: jax.Array,
        nobs: jax.Array,
        aux: jax.Array,
    ) -> jax.Array:
        return jax.grad(
            lambda u_: jnp.sum(
                fnll_per_bin(
                    u_, threshold, kstat, beta0, logbeta0, norm_profile, nobs, aux
                )
            )
        )(u)

    def hess_u(
        u: jax.Array,
        threshold: jax.Array,
        kstat: jax.Array,
        beta0: jax.Array,
        logbeta0: jax.Array,
        norm_profile: jax.Array,
        nobs: jax.Array,
        aux: jax.Array,
    ) -> jax.Array:
        return jax.grad(
            lambda u_: jnp.sum(
                grad_u(
                    u_, threshold, kstat, beta0, logbeta0, norm_profile, nobs, aux
                )
            )
        )(u)

    @jax.custom_jvp
    def _solve_u(
        threshold: jax.Array,
        kstat: jax.Array,
        beta0: jax.Array,
        logbeta0: jax.Array,
        norm_profile: jax.Array,
        nobs: jax.Array,
        aux: jax.Array,
    ) -> jax.Array:
        def body(state):
            i, u, _ = state
            g = grad_u(u, threshold, kstat, beta0, logbeta0, norm_profile, nobs, aux)
            h = hess_u(u, threshold, kstat, beta0, logbeta0, norm_profile, nobs, aux)
            safe_h = jnp.maximum(h, 1e-8)
            step = jnp.clip(g / safe_h, -1.0, 1.0)
            edm = jnp.max(0.5 * jnp.square(g) / safe_h)
            return i + 1, u - step, edm

        def cond(state):
            i, _, edm = state
            return (i < 50) & (edm > 1e-12)

        u0 = jnp.zeros_like(nobs)
        edm0 = jnp.asarray(np.finfo(np.float64).max, dtype=nobs.dtype)
        _, u_star, _ = jax.lax.while_loop(cond, body, (jnp.int32(0), u0, edm0))
        return u_star

    @_solve_u.defjvp
    def _solve_u_jvp(primals, tangents):
        u_star = _solve_u(*primals)
        _, dF_dz = jax.jvp(lambda *args: grad_u(u_star, *args), primals, tangents)
        dF_du = hess_u(u_star, *primals)
        du = -dF_dz / jnp.maximum(dF_du, 1e-8)
        return u_star, du

    return _solve_u


# =============================================================================
# RNG adapter (supports JAX PRNGKey, numpy.random.Generator, int seed, None)
# =============================================================================


def _is_jax_prng_key(rng: Any) -> bool:
    if isinstance(rng, jax.Array):
        if jax.dtypes.issubdtype(rng.dtype, jax.dtypes.prng_key):
            return True
        if rng.dtype == jnp.uint32 and rng.shape == (2,):
            return True
    return False


def _draw_normal(rng: Any, mean: jax.Array, stddev: jax.Array, dtype: Any) -> jax.Array:
    if _is_jax_prng_key(rng):
        z = jax.random.normal(rng, shape=mean.shape, dtype=dtype)
        return mean + stddev * z
    gen = (
        rng
        if isinstance(rng, np.random.Generator)
        else np.random.default_rng(rng)
    )
    draws = gen.normal(
        loc=np.asarray(mean, dtype=np.float64),
        scale=np.asarray(stddev, dtype=np.float64),
    )
    return jnp.asarray(draws, dtype=dtype)


def _draw_poisson(rng: Any, lam: jax.Array, dtype: Any) -> jax.Array:
    lam_safe = jnp.maximum(lam, 0.0)
    if _is_jax_prng_key(rng):
        draws = jax.random.poisson(rng, lam=lam_safe, dtype=jnp.int64).astype(dtype)
        return draws
    gen = (
        rng
        if isinstance(rng, np.random.Generator)
        else np.random.default_rng(rng)
    )
    draws = gen.poisson(lam=np.asarray(lam_safe, dtype=np.float64))
    return jnp.asarray(draws, dtype=dtype)


def _draw_gamma(rng: Any, alpha: jax.Array, dtype: Any) -> jax.Array:
    alpha_safe = jnp.maximum(alpha, 1e-30)
    if _is_jax_prng_key(rng):
        return jax.random.gamma(rng, a=alpha_safe, dtype=dtype)
    gen = (
        rng
        if isinstance(rng, np.random.Generator)
        else np.random.default_rng(rng)
    )
    draws = gen.gamma(shape=np.asarray(alpha_safe, dtype=np.float64), scale=1.0)
    return jnp.asarray(draws, dtype=dtype)


# =============================================================================
# JaxBinByBinStat (1:1 with rabbit.bbstat.bbstat.BinByBinStat)
# =============================================================================


class JaxBinByBinStat:
    """Encapsulates bin-by-bin (Barlow-Beeston) statistical treatment in pure JAX.

    Accepts either an upstream-style ``options`` namespace OR explicit keyword
    arguments (``enabled``, ``mode``, ``stat_type``, ``dynamic``, ``chisq_fit``,
    ``covariance_fit``, ``data_cov_inv``, ``min_bb_kstat``).
    """

    valid_types = VALID_BIN_BY_BIN_STAT_TYPES

    def __init__(
        self,
        indata: Any,
        options: Any = None,
        *,
        enabled: Optional[bool] = None,
        mode: Optional[str] = None,
        stat_type: Optional[str] = None,
        dynamic: Optional[bool] = None,
        chisq_fit: Optional[bool] = None,
        covariance_fit: Optional[bool] = None,
        data_cov_inv: Optional[jax.Array] = None,
        min_bb_kstat: Optional[float] = None,
        # Upstream camelCase aliases
        chisqFit: Optional[bool] = None,
        covarianceFit: Optional[bool] = None,
    ):
        self.indata = indata
        self.dtype = jnp.dtype(getattr(indata, "dtype", jnp.float64))

        if chisq_fit is None:
            chisq_fit = bool(chisqFit) if chisqFit is not None else False
        if covariance_fit is None:
            covariance_fit = bool(covarianceFit) if covarianceFit is not None else False

        self.chisqFit = bool(chisq_fit)
        self.covarianceFit = bool(covariance_fit)
        self.data_cov_inv = (
            jnp.asarray(data_cov_inv, dtype=self.dtype)
            if data_cov_inv is not None
            else None
        )

        if options is not None:
            if enabled is None:
                enabled = not bool(getattr(options, "noBinByBinStat", False))
            if mode is None:
                mode = str(getattr(options, "binByBinStatMode", "lite"))
            if stat_type is None:
                stat_type = str(getattr(options, "binByBinStatType", "automatic"))
            if dynamic is None:
                dynamic = bool(getattr(options, "binByBinStatDynamic", False))
            if min_bb_kstat is None:
                min_bb_kstat = float(getattr(options, "minBBKstat", 0.0))

        self.enabled = True if enabled is None else bool(enabled)
        self.binByBinStatMode = "lite" if mode is None else str(mode)
        req_type = "automatic" if stat_type is None else str(stat_type)
        self.minBBKstat = 0.0 if min_bb_kstat is None else float(min_bb_kstat)
        self.dynamic = self.enabled and bool(dynamic)

        sumw_in = jnp.asarray(indata.sumw, dtype=self.dtype)
        sumw2_in = jnp.asarray(indata.sumw2, dtype=self.dtype)
        self._indata_sumw = sumw_in
        self._indata_sumw2 = sumw2_in

        if self.dynamic:
            if self.binByBinStatMode != "lite":
                raise ValueError(
                    "--binByBinStatDynamic only applies to --binByBinStatMode "
                    "lite; full mode already scales each process's variance "
                    "with its yield"
                )
            if sumw2_in.ndim < 2:
                raise ValueError(
                    "--binByBinStatDynamic needs per-process sumw2 in the input"
                )

        if req_type == "automatic":
            if self.covarianceFit:
                self.binByBinStatType = "normal-additive"
            elif self.binByBinStatMode == "full":
                self.binByBinStatType = "normal-multiplicative"
            else:
                self.binByBinStatType = "gamma"
        else:
            self.binByBinStatType = req_type

        if (
            self.covarianceFit
            and self.enabled
            and not self.binByBinStatType.startswith("normal")
        ):
            raise ValueError(
                'bin-by-bin stat only for option "--covarianceFit" with '
                '"--binByBinStatType normal"'
            )

        if self.binByBinStatType not in VALID_BIN_BY_BIN_STAT_TYPES:
            raise RuntimeError(
                f"Invalid binByBinStatType {self.binByBinStatType}, valid "
                f"choices are {VALID_BIN_BY_BIN_STAT_TYPES}"
            )

        if getattr(indata, "betavar", None) is not None and self.enabled:
            if self.binByBinStatMode != "full" or self.binByBinStatType not in (
                "gamma",
                "normal-multiplicative",
            ):
                raise ValueError(
                    "The input has beta variations (MC-stat correlations to masked "
                    "channels), these are only implemented for --binByBinStatMode full "
                    "with --binByBinStatType gamma or normal-multiplicative, got "
                    f"{self.binByBinStatMode} with {self.binByBinStatType}"
                )

        if self.binByBinStatMode == "full":
            self.beta_shape = tuple(int(s) for s in sumw_in.shape)
        elif self.binByBinStatMode == "lite":
            self.beta_shape = (int(sumw_in.shape[0]),)
        else:
            raise ValueError(
                f"Invalid binByBinStatMode {self.binByBinStatMode!r}; expected 'lite' or 'full'"
            )

        self.beta0 = self.default_beta0()
        self.logbeta0 = self.log_beta0(self.beta0)
        self.beta = self.beta0
        self.ubeta = jnp.zeros_like(self.beta)

        self.proc_zero_var_mask: Optional[jax.Array] = None
        self.betaauxlu: Optional[tuple[jax.Array, jax.Array]] = None
        self._gamma_full_solver: Optional[Any] = None

        if self.enabled:
            if self.binByBinStatMode == "full":
                self.varbeta = sumw2_in
                self.sumw = sumw_in
            else:
                if sumw2_in.ndim > 1:
                    self.proc_zero_var_mask = sumw2_in == 0.0
                    sumw_active = jnp.where(
                        self.proc_zero_var_mask, jnp.zeros_like(sumw_in), sumw_in
                    )
                    self.varbeta = jnp.sum(sumw2_in, axis=-1)
                    self.sumw = jnp.sum(sumw_active, axis=-1)
                else:
                    self.varbeta = sumw2_in
                    self.sumw = sumw_in

            self.sbeta = jnp.sqrt(jnp.maximum(self.varbeta, 0.0))
            self.betamask = (self.varbeta == 0.0) | (self.sumw == 0.0)
            if self.minBBKstat > 0.0:
                varbeta_safe = jnp.where(
                    self.betamask, jnp.ones_like(self.varbeta), self.varbeta
                )
                kstat_eff = jnp.square(self.sumw) / varbeta_safe
                low_stat = kstat_eff < jnp.asarray(self.minBBKstat, dtype=self.dtype)
                n_extra = int(jnp.sum(low_stat & ~self.betamask))
                if n_extra > 0:
                    logger.info(
                        f"--minBBKstat {self.minBBKstat}: masking {n_extra} "
                        "additional low-stat (bin, process) entries"
                    )
                self.betamask = self.betamask | low_stat

            varbeta_for_k = jnp.where(
                self.betamask, jnp.ones_like(self.varbeta), self.varbeta
            )
            self.kstat = jnp.where(
                self.betamask,
                jnp.ones_like(self.varbeta),
                jnp.square(self.sumw) / varbeta_for_k,
            )

            if self.binByBinStatType == "gamma" and self.binByBinStatMode == "full":
                self._gamma_full_solver = _make_gamma_full_newton_solver(
                    self.betamask[: int(self.indata.nbins)], self.chisqFit
                )
            elif self.binByBinStatType == "normal-additive" and self.covarianceFit:
                assert self.data_cov_inv is not None
                nb = int(self.indata.nbins)
                eye = jnp.eye(self.data_cov_inv.shape[0], dtype=self.data_cov_inv.dtype)
                if self.binByBinStatMode == "lite" and not self.dynamic:
                    s_vec = self.sbeta[:nb]
                    mat = (s_vec[:, None] * self.data_cov_inv) * s_vec[None, :] + eye
                    self.betaauxlu = jsp_linalg.lu_factor(mat)
                elif self.binByBinStatMode == "full":
                    varbetasum = jnp.sum(self.varbeta[:nb], axis=1)
                    mat = varbetasum[:, None] * self.data_cov_inv + eye
                    self.betaauxlu = jsp_linalg.lu_factor(mat)

    # --- helpers -----------------------------------------------------------

    def default_beta0(self) -> jax.Array:
        if self.binByBinStatType in ("gamma", "normal-multiplicative"):
            return jnp.ones(self.beta_shape, dtype=self.dtype)
        return jnp.zeros(self.beta_shape, dtype=self.dtype)

    @staticmethod
    def log_beta0(values: Any) -> jax.Array:
        v = jnp.asarray(values, dtype=jnp.float64)
        return jnp.log(jnp.where(v == 0.0, jnp.ones_like(v), v))

    def _constraint_centres(
        self, beta0: Any = None, logbeta0: Any = None
    ) -> tuple[jax.Array, jax.Array]:
        if beta0 is None:
            if logbeta0 is not None:
                raise ValueError("logbeta0 given without beta0")
            return self.beta0, self.logbeta0
        b0 = jnp.asarray(beta0, dtype=self.dtype)
        if logbeta0 is None:
            return b0, self.log_beta0(b0)
        return b0, jnp.asarray(logbeta0, dtype=self.dtype)

    def set_beta0(self, values: Any) -> None:
        v = jnp.asarray(values, dtype=self.dtype)
        self.beta0 = v
        self.logbeta0 = self.log_beta0(v)

    def beta0_default_assign(self) -> None:
        self.set_beta0(self.default_beta0())

    def beta_default_assign(self) -> None:
        self.beta = self.beta0

    def _constraint_width(self) -> jax.Array:
        """Standard deviation of beta under its constraint at beta = beta0."""
        if self.binByBinStatType == "normal-additive":
            return jnp.ones_like(self.beta0)
        if self.binByBinStatType == "normal-multiplicative":
            width = 1.0 / jnp.sqrt(self.kstat)
        else:
            width = jnp.sqrt(jnp.maximum(self.beta0, 0.0) / self.kstat)
        return jnp.where(self.betamask, jnp.zeros_like(width), width)

    @property
    def is_linear(self) -> bool:
        return (not self.enabled) or (self.binByBinStatType == "normal-additive")

    def needs_per_proc_norm(self) -> bool:
        if not self.enabled:
            return False
        if self.binByBinStatMode == "full" or self.dynamic:
            return True
        return self.proc_zero_var_mask is not None

    # --- residuals beta0 variance (exact beta0 -> 0 limit) -----------------

    def residuals_beta0_variance(self, beta0: Any = None) -> jax.Array:
        """Variance of ``beta0`` in residual covariance propagation, exact as ``beta0 -> 0``.

        Returns:
          - ``gamma``: ``beta0 / kstat`` (``0.0`` where masked or ``beta0 == 0``)
          - ``normal-multiplicative``: ``1.0 / kstat`` (``0.0`` where masked)
          - ``normal-additive``: ``1.0`` (mask not applied, matching upstream)
        """
        if not self.enabled:
            return jnp.zeros(self.beta_shape, dtype=self.dtype)
        b0 = self.beta0 if beta0 is None else jnp.asarray(beta0, dtype=self.dtype)
        if self.binByBinStatType == "gamma":
            return jnp.where(self.betamask, jnp.zeros_like(b0), b0 / self.kstat)
        if self.binByBinStatType == "normal-multiplicative":
            return jnp.where(
                self.betamask, jnp.zeros_like(b0), jnp.ones_like(b0) / self.kstat
            )
        return jnp.ones_like(b0)

    # --- toy randomization -------------------------------------------------

    def _keep_masked(self, values: jax.Array, kept: jax.Array) -> jax.Array:
        if self.binByBinStatType == "normal-additive":
            return values
        return jnp.where(self.betamask, kept, values)

    def randomize_bayes(self, rng: Any = None) -> Optional[jax.Array]:
        """Bayesian toy: randomize ``beta`` around ``beta0``, preserving masked entries."""
        if not self.enabled:
            return None
        if self.binByBinStatType == "gamma":
            betagen = (
                _draw_gamma(rng, self.kstat * self.beta0 + 1.0, self.dtype) / self.kstat
            )
            betagen = jnp.where(self.kstat == 0.0, 0.0, betagen)
        else:
            betagen = _draw_normal(rng, self.beta0, self._constraint_width(), self.dtype)
        self.beta = self._keep_masked(betagen, self.beta0)
        return self.beta

    def randomize_postfit(self, rng: Any = None) -> Optional[jax.Array]:
        """Starting-point toy: independent normal draw around ``beta0`` with ``_constraint_width()``."""
        if not self.enabled:
            return None
        self.beta = _draw_normal(rng, self.beta0, self._constraint_width(), self.dtype)
        return self.beta

    def randomize_frequentist(self, rng: Any = None) -> Optional[jax.Array]:
        """Frequentist toy: randomize constraint centre ``beta0`` around ``beta``, preserving masked entries."""
        if not self.enabled:
            return None
        if self.binByBinStatType == "gamma":
            beta0gen = _draw_poisson(rng, self.kstat * self.beta, self.dtype) / self.kstat
            beta0gen = jnp.where(self.kstat == 0.0, 0.0, beta0gen)
        else:
            beta0gen = _draw_normal(rng, self.beta, self._constraint_width(), self.dtype)
        self.set_beta0(self._keep_masked(beta0gen, self.default_beta0()))
        return self.beta0

    # --- constraint NLL term -----------------------------------------------

    def lbeta(
        self,
        beta: jax.Array,
        full_nll: bool = False,
        beta0: Any = None,
        logbeta0: Any = None,
    ) -> Optional[jax.Array]:
        """Constraint-NLL contribution from ``beta`` (1:1 with upstream ``lbeta``)."""
        if not self.enabled:
            return None

        beta = jnp.asarray(beta, dtype=self.dtype)
        b0, lb0 = self._constraint_centres(beta0, logbeta0)

        if self.binByBinStatType == "gamma":
            kstat = self.kstat
            if full_nll:
                betasafe = jnp.where(b0 == 0.0, jnp.ones_like(beta), beta)
                logbeta = jnp.log(betasafe)
                kb0 = kstat * b0
                kb0_safe = jnp.where(b0 == 0.0, jnp.ones_like(kb0), kb0)
                lgammaalpha = jnp.where(b0 == 0.0, 0.0, jsp_special.gammaln(kb0_safe))
                alphalntheta = -kb0 * jnp.log(kstat)
                return jnp.sum(-kb0 * logbeta + kstat * beta + lgammaalpha + alphalntheta)
            return _vk.bb_lbeta_gamma_reduced(beta, b0, lb0, kstat)
        elif self.binByBinStatType == "normal-multiplicative":
            if full_nll:
                raise NotImplementedError()
            return _vk.bb_lbeta_normal_mult(beta, b0, self.kstat, self.betamask)
        else:  # normal-additive
            if not full_nll:
                return _vk.bb_lbeta_normal_add_reduced(beta, b0)
            lbeta = 0.5 * jnp.square(beta - b0)
            sigma2 = 1.0 / self.kstat
            lbeta = (
                lbeta
                + jnp.asarray(sigma2.shape, dtype=self.dtype) * 0.9189385332046727
                + 0.5 * jnp.log(sigma2)
            )
            return jnp.sum(lbeta)

    # --- dynamic variance helpers (1:1 with --binByBinStatDynamic) ---------

    def _dynamic_variance(self, norm: jax.Array) -> jax.Array:
        nrows = int(norm.shape[0])
        sumw = self._indata_sumw[:nrows]
        sumw2 = self._indata_sumw2[:nrows]
        nonzero = sumw != 0.0
        ratio = jnp.where(
            nonzero, norm / jnp.where(nonzero, sumw, jnp.ones_like(sumw)), 1.0
        )
        return jnp.sum(sumw2 * jnp.square(ratio), axis=-1)

    def _dynamic_scales(self, norm: jax.Array) -> tuple[jax.Array, jax.Array]:
        nrows = int(norm.shape[0])
        var = self._dynamic_variance(norm)
        kstat = self.kstat[:nrows]
        betamask = self.betamask[:nrows]

        var_ok = var > 0.0
        var_safe = jnp.where(var_ok, var, jnp.ones_like(var))
        sbeta = jnp.where(var_ok, jnp.sqrt(var_safe), self.sbeta[:nrows])

        if self.proc_zero_var_mask is not None:
            zv_mask = self.proc_zero_var_mask[:nrows]
            n_active = jnp.sum(
                jnp.where(zv_mask, jnp.zeros_like(norm), norm), axis=-1
            )
        else:
            n_active = jnp.sum(norm, axis=-1)

        s_ok = var_ok & (n_active > 0.0) & ~betamask
        n_active_safe = jnp.where(s_ok, n_active, jnp.ones_like(n_active))
        s = jnp.where(
            s_ok,
            jnp.sqrt(kstat * jnp.where(s_ok, var_safe, jnp.ones_like(var)))
            / n_active_safe,
            jnp.ones_like(n_active),
        )
        return sbeta, s

    # --- profile + apply (all mode x type x likelihood combinations) -------

    def profile_and_apply(
        self,
        nexp: jax.Array,
        norm: Optional[jax.Array],
        nobs: jax.Array,
        varnobs: Optional[jax.Array] = None,
        lognobs: Optional[jax.Array] = None,
        *,
        profile: bool = True,
        compute_norm: bool = False,
        full: bool = True,
        fixed_beta: Optional[jax.Array] = None,
        add_ubeta: bool = True,
        ubeta: Optional[jax.Array] = None,
        beta0: Any = None,
        logbeta0: Any = None,
    ) -> tuple[jax.Array, Optional[jax.Array], Optional[jax.Array]]:
        """Profile ``beta`` (when ``profile=True``) and apply it to ``nexp`` / ``norm``.

        Returns ``(nexp, norm, beta)``. When disabled, returns ``(nexp, norm, None)``.
        """
        if not self.enabled:
            return nexp, norm, None

        nexp = jnp.asarray(nexp, dtype=self.dtype)
        norm_j = jnp.asarray(norm, dtype=self.dtype) if norm is not None else None
        nbins = int(self.indata.nbins)

        if self.dynamic:
            assert norm_j is not None
            sbeta_dyn, s_dyn = self._dynamic_scales(norm_j)
        else:
            sbeta_dyn = s_dyn = None

        if profile:
            nobs_j = jnp.asarray(nobs, dtype=self.dtype)
            if lognobs is None:
                lognobs_j = jnp.log(jnp.where(nobs_j == 0.0, 1.0, nobs_j))
            else:
                lognobs_j = jnp.asarray(lognobs, dtype=self.dtype)
            varnobs_j = (
                jnp.asarray(varnobs, dtype=self.dtype) if varnobs is not None else None
            )
            beta0_all, logbeta0_all = self._constraint_centres(beta0, logbeta0)

            nexp_profile = nexp[:nbins]
            b0 = beta0_all[:nbins]

            if self.binByBinStatMode == "lite" and self.proc_zero_var_mask is not None:
                assert norm_j is not None
                zv_mask = self.proc_zero_var_mask[:nbins]
                norm_real = norm_j[:nbins]
                n_active = jnp.sum(
                    jnp.where(zv_mask, jnp.zeros_like(norm_real), norm_real), axis=-1
                )
                n_zero_var = jnp.sum(
                    jnp.where(zv_mask, norm_real, jnp.zeros_like(norm_real)), axis=-1
                )
            else:
                n_active = nexp_profile
                n_zero_var = jnp.zeros_like(nexp_profile)

            if self.dynamic and self.binByBinStatType != "normal-additive":
                assert s_dyn is not None
                s = s_dyn[:nbins]
                n_zero_var = n_zero_var + n_active * (1.0 - s)
                n_active = n_active * s

            n_active_safe = jnp.where(
                n_active > 0.0, n_active, jnp.ones_like(n_active)
            )
            kstat = self.kstat[:nbins]
            betamask = self.betamask[:nbins]
            if self.dynamic:
                assert sbeta_dyn is not None
                sbeta_profile = sbeta_dyn[:nbins]
                varbeta = jnp.square(sbeta_profile)
            else:
                sbeta_profile = self.sbeta[:nbins]
                varbeta = self.varbeta[:nbins]

            if self.chisqFit:
                assert varnobs_j is not None
                if self.binByBinStatType == "gamma":
                    if self.binByBinStatMode == "lite":
                        beta = _vk.bb_profile_chisq_gamma_lite(
                            n_active_safe, n_zero_var, nobs_j, varnobs_j, kstat, b0, betamask
                        )
                    else:  # full
                        assert norm_j is not None and self._gamma_full_solver is not None
                        norm_profile = norm_j[:nbins]
                        lb0 = logbeta0_all[:nbins]
                        zero_norm = betamask | (norm_profile == 0.0)
                        norm_thresh = jnp.where(
                            zero_norm, jnp.ones_like(norm_profile), norm_profile
                        )
                        f_thresh = jnp.where(
                            zero_norm,
                            jnp.full(kstat.shape, jnp.inf, dtype=kstat.dtype),
                            kstat / norm_thresh,
                        )
                        min_f_raw = jnp.min(f_thresh, axis=1)
                        has_min_f = ~jnp.isinf(min_f_raw)
                        min_f = jnp.where(
                            has_min_f,
                            jnp.where(has_min_f, min_f_raw, jnp.zeros_like(min_f_raw)),
                            jnp.zeros_like(min_f_raw),
                        )
                        threshold = nobs_j - varnobs_j * min_f

                        on_threshold, beta_threshold, newton_beta0 = (
                            gamma_full_threshold_profile(
                                kstat, b0, norm_profile, betamask, zero_norm, f_thresh, threshold
                            )
                        )
                        u_sol = self._gamma_full_solver(
                            threshold,
                            kstat,
                            newton_beta0,
                            lb0,
                            norm_profile,
                            nobs_j,
                            varnobs_j,
                        )
                        x_sol = threshold + jnp.exp(u_sol)
                        den_sol = (
                            kstat
                            + ((x_sol - nobs_j) / varnobs_j)[..., None] * norm_profile
                        )
                        beta = gamma_full_beta(kstat, newton_beta0, den_sol)
                        beta = jnp.where(on_threshold[:, None], beta_threshold, beta)
                    beta = jnp.where(betamask, b0, beta)

                elif self.binByBinStatType == "normal-multiplicative":
                    if self.binByBinStatMode == "lite":
                        beta = _vk.bb_profile_chisq_normal_mult_lite(
                            n_active_safe, n_zero_var, nobs_j, varnobs_j, kstat, b0, betamask
                        )
                    else:  # full
                        assert norm_j is not None
                        norm_profile = norm_j[:nbins]
                        beta = _vk.bb_profile_chisq_normal_mult_full(
                            norm_profile, nobs_j, varnobs_j, kstat, b0, betamask
                        )

                else:  # normal-additive
                    sbeta = sbeta_profile
                    if self.binByBinStatMode == "lite":
                        beta = _vk.bb_profile_chisq_normal_add_lite(
                            nexp_profile, nobs_j, varnobs_j, sbeta, varbeta, b0
                        )
                    else:  # full
                        beta = _vk.bb_profile_chisq_normal_add_full(
                            nexp_profile, nobs_j, varnobs_j, sbeta, varbeta, b0
                        )

            elif self.covarianceFit:
                assert self.data_cov_inv is not None
                eye = jnp.eye(self.data_cov_inv.shape[0], dtype=self.data_cov_inv.dtype)
                if self.binByBinStatType == "normal-multiplicative":
                    if self.binByBinStatMode == "lite":
                        A = (
                            (n_active_safe[:, None] * self.data_cov_inv)
                            * n_active_safe[None, :]
                            + jnp.diag(kstat)
                        )
                        b_vec = (
                            n_active_safe * (self.data_cov_inv @ (nobs_j - n_zero_var))
                            + kstat * b0
                        )
                        beta = jnp.linalg.solve(A, b_vec)
                        beta = jnp.where(betamask, b0, beta)
                    else:  # full
                        assert norm_j is not None
                        norm_profile = norm_j[:nbins]
                        nbeta0 = jnp.sum(norm_profile * b0, axis=1)
                        n2kstat = jnp.where(
                            betamask,
                            jnp.zeros_like(norm_profile),
                            jnp.square(norm_profile) / kstat,
                        )
                        n2kstatsum = jnp.sum(n2kstat, axis=1)
                        A = n2kstatsum[:, None] * self.data_cov_inv + eye
                        b_vec = n2kstatsum * (self.data_cov_inv @ nobs_j) + nbeta0
                        nbeta = jnp.linalg.solve(A, b_vec)
                        beta = b0 - (norm_profile / kstat) * (
                            self.data_cov_inv @ (nbeta - nobs_j)
                        )[:, None]
                        beta = jnp.where(betamask, b0, beta)

                else:  # normal-additive
                    sbeta = sbeta_profile
                    if self.binByBinStatMode == "lite":
                        rhs = (
                            sbeta * (self.data_cov_inv @ (nobs_j - nexp_profile)) + b0
                        )
                        if self.dynamic or self.betaauxlu is None:
                            A = (sbeta[:, None] * self.data_cov_inv) * sbeta[None, :] + eye
                            beta = jnp.linalg.solve(A, rhs)
                        else:
                            beta = jsp_linalg.lu_solve(self.betaauxlu, rhs)
                    else:  # full
                        assert self.betaauxlu is not None
                        sbetabeta0sum = jnp.sum(sbeta * b0, axis=1)
                        varbetasum = jnp.sum(varbeta, axis=1)
                        rhs = (
                            varbetasum * (self.data_cov_inv @ (nobs_j - nexp_profile))
                            + sbetabeta0sum
                        )
                        nbeta = jsp_linalg.lu_solve(self.betaauxlu, rhs)
                        beta = b0 - sbeta * (
                            self.data_cov_inv @ (nbeta + nexp_profile - nobs_j)
                        )[:, None]

            else:  # Poisson likelihood
                if self.binByBinStatType == "gamma":
                    if self.binByBinStatMode == "lite":
                        beta = _vk.bb_profile_poisson_gamma_lite(
                            n_active_safe, n_zero_var, nobs_j, kstat, b0, betamask
                        )
                    else:  # full
                        assert norm_j is not None and self._gamma_full_solver is not None
                        norm_profile = norm_j[:nbins]
                        lb0 = logbeta0_all[:nbins]
                        zero_norm = betamask | (norm_profile == 0.0)
                        norm_thresh = jnp.where(
                            zero_norm, jnp.ones_like(norm_profile), norm_profile
                        )
                        ratio = jnp.where(
                            zero_norm,
                            jnp.full(kstat.shape, jnp.inf, dtype=kstat.dtype),
                            kstat / norm_thresh,
                        )
                        min_1pr = jnp.min(1.0 + ratio, axis=1)
                        has_min = ~jnp.isinf(min_1pr)
                        threshold = jnp.where(
                            has_min,
                            nobs_j / jnp.where(has_min, min_1pr, jnp.ones_like(min_1pr)),
                            jnp.zeros_like(nobs_j),
                        )

                        on_threshold, beta_threshold, newton_beta0 = (
                            gamma_full_threshold_profile(
                                kstat, b0, norm_profile, betamask, zero_norm, ratio, threshold
                            )
                        )
                        u_sol = self._gamma_full_solver(
                            threshold,
                            kstat,
                            newton_beta0,
                            lb0,
                            norm_profile,
                            nobs_j,
                            lognobs_j,
                        )
                        x_sol = threshold + jnp.exp(u_sol)
                        den_sol = (1.0 - nobs_j / x_sol)[..., None] * norm_profile + kstat
                        beta = gamma_full_beta(kstat, newton_beta0, den_sol)
                        beta = jnp.where(on_threshold[:, None], beta_threshold, beta)
                    beta = jnp.where(betamask, b0, beta)

                elif self.binByBinStatType == "normal-multiplicative":
                    if self.binByBinStatMode == "lite":
                        beta = _vk.bb_profile_poisson_normal_mult_lite(
                            n_active_safe, n_zero_var, nobs_j, kstat, b0, betamask
                        )
                    else:  # full
                        assert norm_j is not None
                        norm_profile = norm_j[:nbins]
                        beta = _vk.bb_profile_poisson_normal_mult_full(
                            norm_profile, nobs_j, kstat, b0, betamask
                        )

                else:  # normal-additive
                    sbeta = sbeta_profile
                    if self.binByBinStatMode == "lite":
                        beta = _vk.bb_profile_poisson_normal_add_lite(
                            nexp_profile, nobs_j, sbeta, varbeta, b0
                        )
                    else:  # full
                        assert norm_j is not None
                        norm_profile = norm_j[:nbins]
                        beta = _vk.bb_profile_poisson_normal_add_full(
                            norm_profile, nobs_j, sbeta, varbeta, b0
                        )

            if int(getattr(self.indata, "nbinsmasked", 0)):
                beta = jnp.concatenate([beta, beta0_all[nbins:]], axis=0)
        else:
            beta = self.beta if fixed_beta is None else jnp.asarray(fixed_beta, dtype=self.dtype)

        if add_ubeta:
            ub = self.ubeta if ubeta is None else jnp.asarray(ubeta, dtype=self.dtype)
            beta = beta + ub

        nrows = int(nexp.shape[0])
        betasel = beta[:nrows]
        if self.dynamic and self.binByBinStatType != "normal-additive":
            assert s_dyn is not None
            betasel = 1.0 + s_dyn * (betasel - 1.0)

        if self.binByBinStatType in ("gamma", "normal-multiplicative"):
            betamask_sel = self.betamask[:nrows]
            if self.binByBinStatMode == "full":
                assert norm_j is not None
                if getattr(self.indata, "betavar", None) is not None and full:
                    n0 = (
                        self.indata.norm.to_dense()
                        if getattr(self.indata, "sparse", False)
                        else self.indata.norm
                    )
                    n0 = jnp.asarray(n0, dtype=self.dtype)
                    sbeta_bv = jnp.sqrt(self.kstat[:nbins])
                    dbeta = sbeta_bv * (betasel[:nbins] - 1.0)
                    dbeta = jnp.where(
                        self.betamask[:nbins], jnp.zeros_like(dbeta), dbeta
                    )
                    var = jnp.einsum(
                        "ijk,jk->ik",
                        jnp.asarray(self.indata.betavar, dtype=self.dtype),
                        dbeta,
                    )
                    safe_n0 = jnp.where(n0 > 0.0, n0, 1.0)
                    ratio = var / safe_n0
                    norm_j = jnp.where(n0 > 0.0, norm_j * (1.0 + ratio), norm_j)
                norm_j = jnp.where(betamask_sel, norm_j, betasel * norm_j)
                nexp = jnp.sum(norm_j, axis=-1)
            elif self.proc_zero_var_mask is not None:
                assert norm_j is not None
                zv_mask = self.proc_zero_var_mask[:nrows]
                scale = jnp.where(
                    zv_mask | betamask_sel[..., None],
                    jnp.ones_like(norm_j),
                    betasel[..., None],
                )
                norm_j = norm_j * scale
                nexp = jnp.sum(norm_j, axis=-1)
            else:
                nexp = jnp.where(betamask_sel, nexp, nexp * betasel)
                if compute_norm and norm_j is not None:
                    norm_j = jnp.where(
                        betamask_sel[..., None], norm_j, betasel[..., None] * norm_j
                    )
        else:  # normal-additive
            sbeta_sel = sbeta_dyn if self.dynamic else self.sbeta[:nrows]
            assert sbeta_sel is not None
            if self.binByBinStatMode == "full":
                assert norm_j is not None
                norm_j = norm_j + sbeta_sel * betasel
                nexp = jnp.sum(norm_j, axis=-1)
            elif self.proc_zero_var_mask is not None:
                assert norm_j is not None
                zv_mask = self.proc_zero_var_mask[:nrows]
                active_norm = jnp.where(zv_mask, jnp.zeros_like(norm_j), norm_j)
                n_active_bin = jnp.sum(active_norm, axis=-1)
                n_active_bin_safe = jnp.where(
                    n_active_bin > 0.0, n_active_bin, jnp.ones_like(n_active_bin)
                )
                addition = (
                    sbeta_sel[..., None]
                    * betasel[..., None]
                    * active_norm
                    / n_active_bin_safe[..., None]
                )
                norm_j = norm_j + addition
                nexp = jnp.sum(norm_j, axis=-1)
            else:
                nexp_prev = nexp
                nexp = nexp + sbeta_sel * betasel
                if compute_norm and norm_j is not None:
                    nexp_safe = jnp.where(
                        nexp_prev != 0.0, nexp_prev, jnp.ones_like(nexp_prev)
                    )
                    norm_j = (
                        norm_j
                        + sbeta_sel[..., None]
                        * betasel[..., None]
                        * norm_j
                        / nexp_safe[..., None]
                    )

        return nexp, norm_j, beta


BinByBinStat = JaxBinByBinStat

__all__ = [
    "VALID_BIN_BY_BIN_STAT_TYPES",
    "solve_quad_eq",
    "gamma_full_beta",
    "gamma_full_threshold_profile",
    "subtract_beta_variation_variance",
    "JaxBinByBinStat",
    "BinByBinStat",
]
