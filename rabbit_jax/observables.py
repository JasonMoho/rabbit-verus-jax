"""Observable variance, covariance, variation, and global-impact propagation for `JaxFitter`.

Extracted from `rabbit_jax/fitter.py` to keep the core fitter module modular and
within the `verikon.toml` line-count ratchet.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp
import numpy as np

from .diagnostics import chi2_pseudo_inverse

logger = logging.getLogger(__name__)


class ObservableUncertaintyMixin:
    """Mixin providing observable expectation, covariance, variation, and global-impact methods."""

    def gaussian_global_impact_group_labels(self) -> list[str]:
        """Exact upstream `Workspace.grouped_gaussian_global_impact_axis` label order."""
        names = [
            g.decode("utf-8") if isinstance(g, bytes) else str(g)
            for g in getattr(self.indata, "systgroups", [])
        ]
        names.append("stat")
        if self.bbstat.enabled:
            names.append("binByBinStat")
            if self.bbstat.binByBinStatMode == "full":
                procs = [
                    p.decode("utf-8") if isinstance(p, bytes) else str(p)
                    for p in getattr(self.indata, "procs", [])
                ]
                names.extend([f"binByBinStat{p}" for p in procs])
        return names

    def _varbeta0_np(self) -> Optional[np.ndarray]:
        if not self.bbstat.enabled:
            return None
        if self.bbstat.binByBinStatType == "normal-additive":
            return np.ones(self.bbstat.beta_shape, dtype=np.float64)
        bm = np.asarray(self.bbstat.betamask, dtype=bool)
        ks = np.asarray(self.bbstat.kstat, dtype=np.float64)
        ks_safe = np.where(bm | (ks <= 0.0), 1.0, ks)
        return np.where(bm | (ks <= 0.0), 0.0, 1.0 / ks_safe)

    def _assemble_gaussian_global_impacts(
        self,
        dxdx0: np.ndarray,
        dxdnobs: np.ndarray,
        dxdbeta0: Optional[np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact 1:1 port of `rabbit/impacts/global_impacts.py:_gaussian_global_impacts`."""
        n_rows = int(dxdx0.shape[0])
        var_x0 = np.where(
            self.cw_np > 0.0,
            1.0 / np.where(self.cw_np > 0.0, self.cw_np, 1.0),
            0.0,
        )
        impacts = dxdx0 * np.sqrt(var_x0)[None, :]
        impacts_x0_sq = np.square(impacts)

        if self.covarianceFit and self.data_cov_inv_j is not None:
            data_cov = np.linalg.inv(np.asarray(self.data_cov_inv_j, dtype=np.float64))
            data_stat = np.einsum("ij,jk,ik->i", dxdnobs, data_cov, dxdnobs)
        else:
            varnobs_use = (
                self.varnobs_np
                if self.varnobs_np is not None
                else np.maximum(self.nobs_np, 0.0)
            )
            data_stat = np.sum(np.square(dxdnobs) * varnobs_use[None, :], axis=-1)
        impacts_data_stat = np.sqrt(np.maximum(data_stat, 0.0))

        sgroup_idxs = list(getattr(self.indata, "systgroupidxs", []))
        cols: list[np.ndarray] = []
        for members in sgroup_idxs:
            mem_full = [self.nparams + int(m) for m in members]
            if mem_full:
                cols.append(np.sqrt(np.sum(impacts_x0_sq[:, mem_full], axis=1)))
            else:
                cols.append(np.zeros(n_rows, dtype=np.float64))

        cols.append(impacts_data_stat)

        if self.bbstat.enabled:
            varbeta0 = self._varbeta0_np()
            assert varbeta0 is not None and dxdbeta0 is not None
            dx_b = dxdbeta0.reshape((n_rows, *self.bbstat.beta_shape))
            var_beta0 = np.sum(np.square(dx_b) * varbeta0[None, ...], axis=1)
            if self.bbstat.binByBinStatMode == "full":
                impacts_bb_proc = np.sqrt(np.maximum(var_beta0, 0.0))  # (n_rows, nproc)
                var_beta0_tot = np.sum(var_beta0, axis=-1)
                cols.append(np.sqrt(np.maximum(var_beta0_tot, 0.0)))
                for pi in range(int(impacts_bb_proc.shape[1])):
                    cols.append(impacts_bb_proc[:, pi])
            else:
                cols.append(np.sqrt(np.maximum(var_beta0, 0.0)))

        grouped = np.stack(cols, axis=1) if cols else np.zeros((n_rows, 0), dtype=np.float64)
        return impacts, grouped

    def _build_grad_vars_vjp(
        self,
        x_j: jax.Array,
        nobs_j: jax.Array,
        varnobs_j: Optional[jax.Array],
        x0_j: jax.Array,
        beta0_j: Optional[jax.Array],
        mt: tuple[Any, ...],
    ) -> Callable[[jax.Array], tuple[jax.Array, jax.Array, Optional[jax.Array]]]:
        """Return VJP pullback `u -> (u @ d2L/dxdx0, u @ d2L/dxdnobs, u @ d2L/dxdbeta0)` without dense matrices."""
        has_bb = bool(self.bbstat.enabled and beta0_j is not None)

        if has_bb:
            def _grad_x(x0_v: jax.Array, nobs_v: jax.Array, beta0_v: jax.Array) -> jax.Array:
                def _nll(xv: jax.Array) -> jax.Array:
                    ln_v = jnp.log(jnp.where(nobs_v > 0.0, nobs_v, 1.0))
                    return self._compute_nll_jax(
                        xv, nobs_v, ln_v, varnobs_j, x0_v, beta0_v, mt,
                        profile=True, full_nll=False, use_kfold=True, meat=False,
                    )
                return jax.grad(_nll)(x_j)

            _, vjp_fn = jax.vjp(_grad_x, x0_j, nobs_j, beta0_j)
            return lambda u: vjp_fn(u)
        else:
            def _grad_x_nobb(x0_v: jax.Array, nobs_v: jax.Array) -> jax.Array:
                def _nll(xv: jax.Array) -> jax.Array:
                    ln_v = jnp.log(jnp.where(nobs_v > 0.0, nobs_v, 1.0))
                    return self._compute_nll_jax(
                        xv, nobs_v, ln_v, varnobs_j, x0_v, None, mt,
                        profile=True, full_nll=False, use_kfold=True, meat=False,
                    )
                return jax.grad(_nll)(x_j)

            _, vjp_fn = jax.vjp(_grad_x_nobb, x0_j, nobs_j)
            return lambda u: (*vjp_fn(u), None)

    def gaussian_global_impacts_parms(
        self,
        cov: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact Gaussian-approximation global impacts on POIs/NOIs via memory-free VJP."""
        cov_use = self.cov if cov is None else np.asarray(cov, dtype=np.float64)
        noi_global = [self.nparams + int(i) for i in getattr(self.indata, "noiidxs", [])]
        targets = list(range(self.npoi)) + noi_global
        n_t = len(targets)
        group_labels = self.gaussian_global_impact_group_labels()
        self._last_gaussian_global_impact_group_labels = group_labels
        if n_t == 0:
            return (
                np.zeros((0, self.npar), dtype=np.float64),
                np.zeros((0, len(group_labels)), dtype=np.float64),
            )

        x_j = jnp.asarray(self.x, dtype=self.dtype)
        nobs_j, _, varnobs_j, x0_j, beta0_j, mt = self._current_args()
        vjp_grad = self._build_grad_vars_vjp(x_j, nobs_j, varnobs_j, x0_j, beta0_j, mt)

        u_mat = jnp.asarray(-cov_use[targets, :], dtype=self.dtype)
        dxdx0_j, dxdnobs_j, dxdbeta0_j = jax.vmap(vjp_grad)(u_mat)
        dxdx0 = np.asarray(dxdx0_j, dtype=np.float64)
        dxdnobs = np.asarray(dxdnobs_j, dtype=np.float64)
        dxdbeta0 = None if dxdbeta0_j is None else np.asarray(dxdbeta0_j, dtype=np.float64)
        return self._assemble_gaussian_global_impacts(dxdx0, dxdnobs, dxdbeta0)

    def _pd2ldbeta2_and_sbeta(
        self,
        x_j: jax.Array,
        nobs_j: jax.Array,
        lognobs_j: jax.Array,
        varnobs_j: Optional[jax.Array],
        beta0_j: jax.Array,
        mt: tuple[Any, ...],
        *,
        profile: bool,
    ) -> tuple[jax.Array, jax.Array]:
        """Compute `d^2 L / d ubeta^2` (diagonal or dense for covarianceFit+profile) and `sbeta = sqrt(d^2 lbeta / d ubeta^2)`."""
        norm_obs = self._expected_norm_jax(x_j, mt, full=False)
        nexp_obs = jnp.sum(norm_obs, axis=-1)
        if profile:
            _, _, beta_hat = self.bbstat.profile_and_apply(
                nexp_obs,
                norm_obs,
                nobs_j,
                varnobs_j,
                lognobs_j,
                profile=True,
                full=False,
                add_ubeta=False,
                beta0=beta0_j,
            )
            assert beta_hat is not None
            beta_hat = jax.lax.stop_gradient(beta_hat)
        else:
            beta_hat = jax.lax.stop_gradient(jnp.asarray(self.bbstat.beta, dtype=self.dtype))

        u0 = jnp.zeros_like(beta_hat)

        def _lbeta_u(u: jax.Array) -> jax.Array:
            lb = self.bbstat.lbeta(beta_hat + u, full_nll=False, beta0=beta0_j)
            return jnp.asarray(0.0, dtype=self.dtype) if lb is None else lb

        _, d2_lbeta = jax.jvp(jax.grad(_lbeta_u), (u0,), (jnp.ones_like(u0),))
        sbeta = jnp.sqrt(jnp.maximum(d2_lbeta, 0.0))

        if not profile:
            return d2_lbeta, sbeta

        def _loss_u(u: jax.Array) -> jax.Array:
            nexp_p, _, beta_tot = self.bbstat.profile_and_apply(
                nexp_obs,
                norm_obs,
                nobs_j,
                varnobs_j,
                lognobs_j,
                profile=False,
                full=False,
                fixed_beta=beta_hat,
                add_ubeta=True,
                ubeta=u,
                beta0=beta0_j,
            )
            ln_val = self._data_nll_scalar(nexp_p[: self.nbins], nobs_j, varnobs_j)
            lb_val = self.bbstat.lbeta(beta_tot, full_nll=False, beta0=beta0_j)
            return ln_val + (jnp.asarray(0.0, dtype=self.dtype) if lb_val is None else lb_val)

        if self.covarianceFit:
            u_flat0 = jnp.zeros((int(u0.size),), dtype=self.dtype)
            pd2_mat = jax.jacfwd(jax.grad(lambda uf: _loss_u(uf.reshape(u0.shape))))(u_flat0)
            return pd2_mat, sbeta

        _, d2_loss = jax.jvp(jax.grad(_loss_u), (u0,), (jnp.ones_like(u0),))
        return d2_loss, sbeta

    def _compute_expected_jax(
        self,
        xv: jax.Array,
        fun_exp: Callable[..., Any],
        *,
        inclusive: bool = True,
        profile: bool = False,
        full: bool = True,
        need_observables: bool = True,
        nobs_j: jax.Array,
        lognobs_j: jax.Array,
        varnobs_j: Optional[jax.Array],
        beta0_j: Optional[jax.Array],
        ubeta_v: Optional[jax.Array],
        mt: tuple[Any, ...],
        fixed_beta: Optional[jax.Array] = None,
    ) -> jax.Array:
        if not need_observables:
            return jnp.asarray(fun_exp(xv), dtype=self.dtype)
        norm = self._expected_norm_jax(xv, mt, full=full)
        nexp = jnp.sum(norm, axis=-1)
        if self.bbstat.enabled:
            nexp, norm, _ = self.bbstat.profile_and_apply(
                nexp,
                norm,
                nobs_j,
                varnobs_j,
                lognobs_j,
                profile=profile,
                compute_norm=not inclusive,
                full=full,
                fixed_beta=fixed_beta,
                add_ubeta=(ubeta_v is not None),
                ubeta=ubeta_v,
                beta0=beta0_j,
            )
        observables = nexp if inclusive else norm
        return jnp.asarray(fun_exp(xv, observables), dtype=self.dtype)

    def expected_with_variance(
        self,
        fun_exp: Callable[..., Any],
        *,
        compute_cov: bool = False,
        compute_global_impacts: bool = False,
        compute_gaussian_global_impacts: bool = False,
        profile: bool = False,
        inclusive: bool = True,
        full: bool = True,
        need_observables: bool = True,
        cov: Optional[np.ndarray] = None,
        chunk_size: int = 64,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        Optional[np.ndarray],
        Optional[np.ndarray],
        Optional[np.ndarray],
        Optional[np.ndarray],
        Optional[np.ndarray],
    ]:
        """Propagate parameter + Barlow-Beeston uncertainties & global impacts onto any mapping output.

        Uses chunked pure-FP64 JAX VJP/JVP so dense `(nbins, nsyst)` or `(n_beta, npar)`
        tensors are never materialized when computing variances or observable impacts.
        """
        if compute_global_impacts and (not profile) and self.prefit_unconstrained_nuisance_uncertainty != 0.0:
            raise NotImplementedError(
                "Global impacts calculation not implemented for prefit case where "
                "prefitUnconstrainedNuisanceUncertainty != 0."
            )

        cov_use = np.asarray(self.cov if cov is None else cov, dtype=np.float64)
        mcstat_impacts = bool(
            compute_global_impacts
            and getattr(self, "mcstat_debias_active", False)
            and getattr(self, "cov_curv", None) is not None
            and profile
        )
        cov_curv_use = (
            np.asarray(self.cov_curv, dtype=np.float64)
            if (mcstat_impacts and self.cov_curv is not None)
            else cov_use
        )

        x_j = jnp.asarray(self.x, dtype=self.dtype)
        nobs_j, lognobs_j, varnobs_j, x0_j, beta0_j, mt = self._current_args()
        has_bb = bool(self.bbstat.enabled and beta0_j is not None)

        if has_bb:
            ubeta0 = jnp.zeros(self.bbstat.beta_shape, dtype=self.dtype)

            def _eval_flat_bb(xv: jax.Array, uv: jax.Array) -> jax.Array:
                out = self._compute_expected_jax(
                    xv,
                    fun_exp,
                    inclusive=inclusive,
                    profile=profile,
                    full=full,
                    need_observables=need_observables,
                    nobs_j=nobs_j,
                    lognobs_j=lognobs_j,
                    varnobs_j=varnobs_j,
                    beta0_j=beta0_j,
                    ubeta_v=uv,
                    mt=mt,
                )
                return jnp.reshape(out, (-1,))

            exp_val_j = self._compute_expected_jax(
                x_j,
                fun_exp,
                inclusive=inclusive,
                profile=profile,
                full=full,
                need_observables=need_observables,
                nobs_j=nobs_j,
                lognobs_j=lognobs_j,
                varnobs_j=varnobs_j,
                beta0_j=beta0_j,
                ubeta_v=ubeta0,
                mt=mt,
            )
            _, vjp_exp = jax.vjp(_eval_flat_bb, x_j, ubeta0)
            pd2ldbeta2_j, sbeta_j = self._pd2ldbeta2_and_sbeta(
                x_j, nobs_j, lognobs_j, varnobs_j, beta0_j, mt, profile=profile
            )
            sbeta_np = np.asarray(sbeta_j, dtype=np.float64)
            pd2_np = np.asarray(pd2ldbeta2_j, dtype=np.float64)
            bm_np = np.asarray(self.bbstat.betamask, dtype=bool)
            is_norm_add = self.bbstat.binByBinStatType == "normal-additive"
            is_full_bb = self.bbstat.binByBinStatMode == "full"
            if self.covarianceFit and profile:
                pd2_inv_mat = np.linalg.inv(pd2_np)
                inv_pd2_diag = None
            else:
                pd2_inv_mat = None
                if is_norm_add:
                    inv_pd2_diag = np.where(pd2_np != 0.0, 1.0 / np.where(pd2_np != 0.0, pd2_np, 1.0), 0.0)
                else:
                    inv_pd2_diag = np.where(
                        bm_np | (pd2_np == 0.0),
                        0.0,
                        1.0 / np.where(bm_np | (pd2_np == 0.0), 1.0, pd2_np),
                    )
        else:
            def _eval_flat_nobb(xv: jax.Array) -> jax.Array:
                out = self._compute_expected_jax(
                    xv,
                    fun_exp,
                    inclusive=inclusive,
                    profile=profile,
                    full=full,
                    need_observables=need_observables,
                    nobs_j=nobs_j,
                    lognobs_j=lognobs_j,
                    varnobs_j=varnobs_j,
                    beta0_j=None,
                    ubeta_v=None,
                    mt=mt,
                )
                return jnp.reshape(out, (-1,))

            exp_val_j = self._compute_expected_jax(
                x_j,
                fun_exp,
                inclusive=inclusive,
                profile=profile,
                full=full,
                need_observables=need_observables,
                nobs_j=nobs_j,
                lognobs_j=lognobs_j,
                varnobs_j=varnobs_j,
                beta0_j=None,
                ubeta_v=None,
                mt=mt,
            )
            _, vjp_exp = jax.vjp(_eval_flat_nobb, x_j)
            sbeta_j = None
            sbeta_np = None
            pd2_inv_mat = None
            inv_pd2_diag = None
            is_full_bb = False

        exp_np = np.asarray(exp_val_j, dtype=np.float64)
        exp_shape = exp_np.shape
        m = int(exp_np.size)
        npar = self.npar

        expvar_flat = np.zeros(m, dtype=np.float64)
        expcov = np.zeros((m, m), dtype=np.float64) if compute_cov else None

        # Pre-allocate global impact outputs if requested
        sgroup_idxs = list(getattr(self.indata, "systgroupidxs", []))
        gi_labels = self.global_impact_group_labels(has_mcstat_extra=mcstat_impacts)
        impacts_x0_all = np.zeros((m, npar), dtype=np.float64) if compute_global_impacts else None
        impacts_grp_all = (
            np.zeros((m, len(gi_labels)), dtype=np.float64) if compute_global_impacts else None
        )
        sqrt_cw = np.sqrt(np.maximum(self.cw_np, 0.0))

        # For full covariance accumulation across chunks we keep `J_x` (only when `compute_cov=True`)
        jx_all = np.zeros((m, npar), dtype=np.float64) if compute_cov else None
        ju_scaled_blocks: list[np.ndarray] = []
        ju_raw_blocks: list[np.ndarray] = []

        # Prepare forward-mode JVP for profiled beta global impacts (never builds dbeta/dx!)
        jvp_beta_single = None
        jvp_beta_batch = None
        if compute_global_impacts and has_bb and profile:
            jvp_beta_single, _ = self._build_global_impacts_beta_kernels()
            jvp_beta_batch = self._jit_beta_jvp_batch

        vmap_vjp = jax.vmap(vjp_exp)
        cs = max(1, min(int(chunk_size), max(1, m)))

        for start in range(0, m, cs):
            end = min(m, start + cs)
            b = end - start
            cot = jnp.zeros((b, m), dtype=self.dtype).at[jnp.arange(b), jnp.arange(start, end)].set(1.0)
            res_vjp = vmap_vjp(cot)
            jx_blk = np.asarray(res_vjp[0], dtype=np.float64)  # (b, npar)
            ju_blk = np.asarray(res_vjp[1], dtype=np.float64) if has_bb else None  # (b, *beta_shape)

            cov_jx_blk = jx_blk @ cov_use  # (b, npar)
            var_x_blk = np.einsum("ij,ij->i", jx_blk, cov_jx_blk)

            var_bb_direct_blk = np.zeros(b, dtype=np.float64)
            pd2_inv_ju_blk: Optional[np.ndarray] = None
            if has_bb and ju_blk is not None:
                if pd2_inv_mat is not None:
                    ju_flat = ju_blk.reshape((b, -1))
                    pd2_inv_ju_flat = ju_flat @ pd2_inv_mat.T
                    var_bb_direct_blk = np.einsum("ij,ij->i", ju_flat, pd2_inv_ju_flat)
                    pd2_inv_ju_blk = pd2_inv_ju_flat.reshape(ju_blk.shape)
                else:
                    assert inv_pd2_diag is not None
                    pd2_inv_ju_blk = ju_blk * inv_pd2_diag[None, ...]
                    var_bb_direct_blk = np.sum(
                        (ju_blk * pd2_inv_ju_blk).reshape((b, -1)), axis=1
                    )

            expvar_flat[start:end] = var_x_blk + var_bb_direct_blk

            if compute_cov:
                assert jx_all is not None
                jx_all[start:end, :] = jx_blk
                if has_bb and ju_blk is not None and pd2_inv_ju_blk is not None:
                    ju_raw_blocks.append(ju_blk.reshape((b, -1)))
                    ju_scaled_blocks.append(pd2_inv_ju_blk.reshape((b, -1)))

            if compute_global_impacts:
                assert impacts_x0_all is not None and impacts_grp_all is not None
                if mcstat_impacts:
                    cov_gi_jx_blk = jx_blk @ cov_curv_use
                    var_x_gi_blk = np.einsum("ij,ij->i", jx_blk, cov_gi_jx_blk)
                    var_mcstat_extra_blk = var_x_blk - var_x_gi_blk
                    expvar_gi_blk = var_x_gi_blk + var_bb_direct_blk
                else:
                    cov_gi_jx_blk = cov_jx_blk
                    var_mcstat_extra_blk = None
                    expvar_gi_blk = expvar_flat[start:end]

                imp_x0_blk = cov_gi_jx_blk * sqrt_cw[None, :]
                impacts_x0_all[start:end, :] = imp_x0_blk
                imp_x0_sq_blk = np.square(imp_x0_blk)
                var_x0_blk = np.sum(imp_x0_sq_blk, axis=1)

                var_bb_gi_blk = np.zeros(b, dtype=np.float64)
                imp_bb_proc_blk: Optional[np.ndarray] = None
                if has_bb and sbeta_np is not None and pd2_inv_ju_blk is not None:
                    imp_beta_blk = sbeta_np[None, ...] * pd2_inv_ju_blk
                    if profile and jvp_beta_single is not None and jvp_beta_batch is not None:
                        c_j = jnp.asarray(cov_gi_jx_blk, dtype=self.dtype)
                        if b == 1:
                            dbeta_j = jvp_beta_single(
                                x_j, c_j[0], nobs_j, lognobs_j, varnobs_j, beta0_j, mt
                            )[None, ...]
                        else:
                            dbeta_j = jvp_beta_batch(
                                x_j, c_j, nobs_j, lognobs_j, varnobs_j, beta0_j, mt
                            )
                        imp_beta_blk = imp_beta_blk + sbeta_np[None, ...] * np.asarray(
                            dbeta_j, dtype=np.float64
                        )
                    imp_beta_sq = np.square(imp_beta_blk)
                    if is_full_bb:
                        v_proc = np.sum(imp_beta_sq, axis=1)  # (b, nproc)
                        imp_bb_proc_blk = np.sqrt(np.maximum(v_proc, 0.0))
                        var_bb_gi_blk = np.sum(v_proc, axis=1)
                    else:
                        var_bb_gi_blk = np.sum(imp_beta_sq.reshape((b, -1)), axis=1)

                var_nobs_blk = expvar_gi_blk - var_x0_blk - (var_bb_gi_blk if has_bb else 0.0)
                imp_stat_blk = np.sqrt(np.maximum(var_nobs_blk, 0.0))

                cols_blk: list[np.ndarray] = []
                for members in sgroup_idxs:
                    mem_full = [self.nparams + int(mi) for mi in members]
                    if mem_full:
                        cols_blk.append(np.sqrt(np.sum(imp_x0_sq_blk[:, mem_full], axis=1)))
                    else:
                        cols_blk.append(np.zeros(b, dtype=np.float64))
                cols_blk.append(imp_stat_blk)
                if has_bb:
                    cols_blk.append(np.sqrt(np.maximum(var_bb_gi_blk, 0.0)))
                    if imp_bb_proc_blk is not None:
                        for pi in range(int(imp_bb_proc_blk.shape[1])):
                            cols_blk.append(imp_bb_proc_blk[:, pi])
                if var_mcstat_extra_blk is not None:
                    v_deb = np.maximum(var_mcstat_extra_blk, 0.0)
                    v_mc = v_deb + (var_bb_gi_blk if has_bb else 0.0)
                    cols_blk.append(np.sqrt(v_deb))
                    cols_blk.append(np.sqrt(np.maximum(v_mc, 0.0)))
                impacts_grp_all[start:end, :] = (
                    np.stack(cols_blk, axis=1) if cols_blk else np.zeros((b, 0), dtype=np.float64)
                )

        if compute_cov:
            assert expcov is not None and jx_all is not None
            expcov = (jx_all @ cov_use) @ jx_all.T
            if has_bb and ju_raw_blocks:
                ju_raw_all = np.concatenate(ju_raw_blocks, axis=0)
                ju_scaled_all = np.concatenate(ju_scaled_blocks, axis=0)
                expcov = expcov + ju_raw_all @ ju_scaled_all.T
            expcov = 0.5 * (expcov + expcov.T)
            expvar_flat = np.diag(expcov)

        expvar = expvar_flat.reshape(exp_shape)
        impacts = (
            impacts_x0_all.reshape((*exp_shape, npar))
            if impacts_x0_all is not None
            else None
        )
        impacts_grouped = (
            impacts_grp_all.reshape((*exp_shape, len(gi_labels)))
            if impacts_grp_all is not None
            else None
        )

        # Optional Gaussian global impacts on observables via memory-free chunked VJP
        impacts_gauss: Optional[np.ndarray] = None
        impacts_gauss_grp: Optional[np.ndarray] = None
        if compute_gaussian_global_impacts:
            imp_g_flat, imp_g_grp_flat = self._gaussian_global_impacts_obs(
                fun_exp,
                inclusive=inclusive,
                profile=profile,
                full=full,
                need_observables=need_observables,
                cov_use=cov_use,
                chunk_size=cs,
            )
            impacts_gauss = imp_g_flat.reshape((*exp_shape, npar))
            impacts_gauss_grp = imp_g_grp_flat.reshape((*exp_shape, imp_g_grp_flat.shape[-1]))

        return (
            exp_np,
            expvar,
            expcov,
            impacts,
            impacts_grouped,
            impacts_gauss,
            impacts_gauss_grp,
        )

    def _gaussian_global_impacts_obs(
        self,
        fun_exp: Callable[..., Any],
        *,
        inclusive: bool = True,
        profile: bool = True,
        full: bool = True,
        need_observables: bool = True,
        cov_use: np.ndarray,
        chunk_size: int = 64,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Observable Gaussian global impacts via chunked VJP (`_dndvars` 1:1 with upstream)."""
        x_j = jnp.asarray(self.x, dtype=self.dtype)
        nobs_j, _, varnobs_j, x0_j, beta0_j, mt = self._current_args()
        has_bb = bool(self.bbstat.enabled and beta0_j is not None)
        vjp_grad = self._build_grad_vars_vjp(x_j, nobs_j, varnobs_j, x0_j, beta0_j, mt)
        vmap_vjp_grad = jax.vmap(vjp_grad)

        if has_bb:
            def _n_all_bb(xv: jax.Array, x0_v: jax.Array, nobs_v: jax.Array, beta0_v: jax.Array) -> jax.Array:
                del x0_v
                ln_v = jnp.log(jnp.where(nobs_v > 0.0, nobs_v, 1.0))
                out = self._compute_expected_jax(
                    xv,
                    fun_exp,
                    inclusive=inclusive,
                    profile=profile,
                    full=full,
                    need_observables=need_observables,
                    nobs_j=nobs_v,
                    lognobs_j=ln_v,
                    varnobs_j=varnobs_j,
                    beta0_j=beta0_v,
                    ubeta_v=None,
                    mt=mt,
                    fixed_beta=None if profile else beta0_v,
                )
                return jnp.reshape(out, (-1,))

            n_flat, vjp_n = jax.vjp(_n_all_bb, x_j, x0_j, nobs_j, beta0_j)
        else:
            def _n_all_nobb(xv: jax.Array, x0_v: jax.Array, nobs_v: jax.Array) -> jax.Array:
                del x0_v
                ln_v = jnp.log(jnp.where(nobs_v > 0.0, nobs_v, 1.0))
                out = self._compute_expected_jax(
                    xv,
                    fun_exp,
                    inclusive=inclusive,
                    profile=profile,
                    full=full,
                    need_observables=need_observables,
                    nobs_j=nobs_v,
                    lognobs_j=ln_v,
                    varnobs_j=varnobs_j,
                    beta0_j=None,
                    ubeta_v=None,
                    mt=mt,
                )
                return jnp.reshape(out, (-1,))

            n_flat, vjp_n = jax.vjp(_n_all_nobb, x_j, x0_j, nobs_j)

        m = int(n_flat.size)
        g_labels = self.gaussian_global_impact_group_labels()
        imp_all = np.zeros((m, self.npar), dtype=np.float64)
        grp_all = np.zeros((m, len(g_labels)), dtype=np.float64)
        vmap_vjp_n = jax.vmap(vjp_n)
        cs = max(1, min(int(chunk_size), max(1, m)))

        for start in range(0, m, cs):
            end = min(m, start + cs)
            b = end - start
            cot = jnp.zeros((b, m), dtype=self.dtype).at[jnp.arange(b), jnp.arange(start, end)].set(1.0)
            if has_bb:
                pdndx_j, pdndx0_j, pdndnobs_j, pdndbeta0_j = vmap_vjp_n(cot)
            else:
                pdndx_j, pdndx0_j, pdndnobs_j = vmap_vjp_n(cot)
                pdndbeta0_j = None

            u_blk = jnp.asarray(-(np.asarray(pdndx_j, dtype=np.float64) @ cov_use), dtype=self.dtype)
            ch_x0_j, ch_nobs_j, ch_beta0_j = vmap_vjp_grad(u_blk)

            dndx0_blk = np.asarray(pdndx0_j + ch_x0_j, dtype=np.float64)
            dndnobs_blk = np.asarray(pdndnobs_j + ch_nobs_j, dtype=np.float64)
            if has_bb:
                assert pdndbeta0_j is not None and ch_beta0_j is not None
                dndbeta0_blk = np.asarray(pdndbeta0_j + ch_beta0_j, dtype=np.float64)
            else:
                dndbeta0_blk = None

            imp_blk, grp_blk = self._assemble_gaussian_global_impacts(
                dndx0_blk, dndnobs_blk, dndbeta0_blk
            )
            imp_all[start:end, :] = imp_blk
            grp_all[start:end, :] = grp_blk

        return imp_all, grp_all

    def expected_variations(
        self,
        fun_exp: Callable[..., Any],
        *,
        correlations: bool = False,
        inclusive: bool = True,
        full: bool = True,
        need_observables: bool = True,
        cov: Optional[np.ndarray] = None,
        chunk_size: int = 64,
    ) -> np.ndarray:
        """Compute per-parameter `[down, up]` systematic variations of any mapping output (1:1 upstream)."""
        cov_use = np.asarray(self.cov if cov is None else cov, dtype=np.float64)
        x_j = jnp.asarray(self.x, dtype=self.dtype)
        nobs_j, lognobs_j, varnobs_j, _, beta0_j, mt = self._current_args()

        def _eval_flat(xv: jax.Array) -> jax.Array:
            out = self._compute_expected_jax(
                xv,
                fun_exp,
                inclusive=inclusive,
                profile=correlations,
                full=full,
                need_observables=need_observables,
                nobs_j=nobs_j,
                lognobs_j=lognobs_j,
                varnobs_j=varnobs_j,
                beta0_j=beta0_j,
                ubeta_v=None,
                mt=mt,
            )
            return jnp.reshape(out, (-1,))

        exp_j = self._compute_expected_jax(
            x_j,
            fun_exp,
            inclusive=inclusive,
            profile=correlations,
            full=full,
            need_observables=need_observables,
            nobs_j=nobs_j,
            lognobs_j=lognobs_j,
            varnobs_j=varnobs_j,
            beta0_j=beta0_j,
            ubeta_v=None,
            mt=mt,
        )
        exp_np = np.asarray(exp_j, dtype=np.float64)
        exp_shape = exp_np.shape
        m = int(exp_np.size)

        _, vjp_exp = jax.vjp(_eval_flat, x_j)
        vmap_vjp = jax.vmap(vjp_exp)

        diag_cov = np.maximum(np.diag(cov_use), 0.0)
        sigma = np.sqrt(diag_cov)
        if correlations:
            inv_sigma = np.where(sigma > 0.0, 1.0 / np.where(sigma > 0.0, sigma, 1.0), 0.0)
            dx_mat = cov_use * inv_sigma[None, :]
        else:
            dx_mat = None

        dexp_flat = np.zeros((m, self.npar), dtype=np.float64)
        cs = max(1, min(int(chunk_size), max(1, m)))
        for start in range(0, m, cs):
            end = min(m, start + cs)
            b = end - start
            cot = jnp.zeros((b, m), dtype=self.dtype).at[jnp.arange(b), jnp.arange(start, end)].set(1.0)
            jx_blk = np.asarray(vmap_vjp(cot)[0], dtype=np.float64)
            if correlations and dx_mat is not None:
                dexp_flat[start:end, :] = jx_blk @ dx_mat
            else:
                dexp_flat[start:end, :] = jx_blk * sigma[None, :]

        dexp = dexp_flat.reshape((*exp_shape, self.npar))
        down = exp_np[..., None] - dexp
        up = exp_np[..., None] + dexp
        return np.stack([down, up], axis=-1)

    def expected_events(
        self,
        mapping: Any,
        *,
        inclusive: bool = True,
        compute_variance: bool = True,
        compute_cov: bool = False,
        compute_global_impacts: bool = False,
        compute_gaussian_global_impacts: bool = False,
        compute_variations: bool = False,
        correlated_variations: bool = False,
        profile: bool = True,
        compute_chi2: bool = False,
        cov: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, list[Any]]:
        """High-level mapping evaluation matching upstream `Fitter.expected_events` 1:1."""
        if compute_variations and (
            compute_variance
            or compute_cov
            or compute_global_impacts
            or compute_gaussian_global_impacts
        ):
            raise NotImplementedError(
                "compute_variations cannot be combined with variance/cov/impacts in a single call"
            )

        fun = mapping.compute_flat if inclusive else mapping.compute_flat_per_process
        need_obs = bool(getattr(mapping, "need_observables", True))
        need_procs = bool(getattr(mapping, "need_processes", False))
        eff_inclusive = bool(inclusive and (not need_procs))

        aux: list[Any] = [None] * 6
        if (
            compute_cov
            or compute_variance
            or compute_global_impacts
            or compute_gaussian_global_impacts
        ):
            out = self.expected_with_variance(
                fun,
                profile=profile,
                compute_cov=compute_cov,
                compute_global_impacts=compute_global_impacts,
                compute_gaussian_global_impacts=compute_gaussian_global_impacts,
                need_observables=need_obs,
                inclusive=eff_inclusive,
                cov=cov,
            )
            exp = out[0]
            aux = list(out[1:])
        elif compute_variations:
            exp = self.expected_variations(
                fun,
                correlations=correlated_variations,
                inclusive=eff_inclusive,
                need_observables=need_obs,
                cov=cov,
            )
        else:
            x_j = jnp.asarray(self.x, dtype=self.dtype)
            nobs_j, lognobs_j, varnobs_j, _, beta0_j, mt = self._current_args()
            exp = np.asarray(
                self._compute_expected_jax(
                    x_j,
                    fun,
                    inclusive=eff_inclusive,
                    profile=profile,
                    full=True,
                    need_observables=need_obs,
                    nobs_j=nobs_j,
                    lognobs_j=lognobs_j,
                    varnobs_j=varnobs_j,
                    beta0_j=beta0_j,
                    ubeta_v=None,
                    mt=mt,
                ),
                dtype=np.float64,
            )

        if compute_chi2:
            try:
                chi2_val, ndf = self.mapping_chi2(mapping, profile=profile, cov=cov)
            except Exception as exc:
                logger.warning(f"Failed to compute chi2 for mapping '{mapping.key}': {exc}")
                chi2_val, ndf = None, None
            aux.append(chi2_val)
            aux.append(ndf)
        else:
            aux.append(None)
            aux.append(None)

        return exp, aux

    def mapping_chi2(
        self,
        mapping: Any,
        *,
        profile: bool = True,
        cov: Optional[np.ndarray] = None,
    ) -> tuple[float, int]:
        """Compute prefit or postfit linear chi2/ndf for a mapping (1:1 with upstream `Fitter.chi2`)."""
        ndf_red = int(getattr(mapping, "ndf_reduction", 0))
        if not profile:
            exp_m, _, cov_exp, *_ = self.expected_with_variance(
                mapping.compute_flat,
                compute_cov=True,
                profile=False,
                inclusive=not bool(getattr(mapping, "need_processes", False)),
                full=False,
                need_observables=bool(getattr(mapping, "need_observables", True)),
                cov=cov,
            )
            obs_m, _, cov_obs = mapping.get_data(
                self.nobs_np,
                data_var=self.varnobs_np,
                data_cov_inv=np.asarray(self.data_cov_inv_j, dtype=np.float64)
                if self.data_cov_inv_j is not None
                else None,
            )
            res = np.asarray(exp_m, dtype=np.float64).reshape(-1) - np.asarray(obs_m, dtype=np.float64).reshape(-1)
            cov_tot = np.asarray(cov_exp, dtype=np.float64) + np.asarray(cov_obs, dtype=np.float64)
            c2, ndf = chi2_pseudo_inverse(res, cov_tot, ndf_reduction=ndf_red)
            return float(c2), int(ndf)

        # Postfit: use exact fit-response covariance (unless regularized/constrained/external)
        if not self._regularizers and self.regularizer is None and not self.constraints and not self.external_terms:
            need_procs = bool(getattr(mapping, "need_processes", False))
            x_j = jnp.asarray(self.x, dtype=self.dtype)
            nobs_j, lognobs_j, varnobs_j, _, beta0_j, mt = self._current_args()

            def _exp_fn(xv: jax.Array) -> jax.Array:
                return jnp.reshape(
                    self._compute_expected_jax(
                        xv,
                        mapping.compute_flat,
                        inclusive=not need_procs,
                        profile=True,
                        full=False,
                        need_observables=bool(getattr(mapping, "need_observables", True)),
                        nobs_j=nobs_j,
                        lognobs_j=lognobs_j,
                        varnobs_j=varnobs_j,
                        beta0_j=beta0_j,
                        ubeta_v=None,
                        mt=mt,
                    ),
                    (-1,),
                )

            def _obs_fn(nv: jax.Array) -> jax.Array:
                return jnp.reshape(jnp.asarray(mapping.compute_flat(None, nv), dtype=self.dtype), (-1,))

            c_res = self.chi2_mapping_response(
                mapping_fn=_exp_fn,
                obs_fn=_obs_fn,
                ndf_reduction=ndf_red,
            )
            return float(c_res["chi2"]), int(c_res["ndf"])

        # Fallback for regularized/constrained postfit: propagate residuals via `_dndvars`
        need_procs = bool(getattr(mapping, "need_processes", False))
        x_j = jnp.asarray(self.x, dtype=self.dtype)
        nobs_j, _, varnobs_j, x0_j, beta0_j, mt = self._current_args()
        cov_use = np.asarray(self.cov if cov is None else cov, dtype=np.float64)
        vjp_grad = self._build_grad_vars_vjp(x_j, nobs_j, varnobs_j, x0_j, beta0_j, mt)
        vmap_vjp_grad = jax.vmap(vjp_grad)
        has_bb = bool(self.bbstat.enabled and beta0_j is not None)

        def _res_of_vars(xv: jax.Array, x0_v: jax.Array, nobs_v: jax.Array, *rest: jax.Array) -> jax.Array:
            del x0_v
            b0_v = rest[0] if rest else None
            ln_v = jnp.log(jnp.where(nobs_v > 0.0, nobs_v, 1.0))
            exp_v = self._compute_expected_jax(
                xv,
                mapping.compute_flat,
                inclusive=not need_procs,
                profile=True,
                full=False,
                need_observables=bool(getattr(mapping, "need_observables", True)),
                nobs_j=nobs_v,
                lognobs_j=ln_v,
                varnobs_j=varnobs_j,
                beta0_j=b0_v,
                ubeta_v=None,
                mt=mt,
            )
            obs_v = jnp.asarray(mapping.compute_flat(None, nobs_v), dtype=self.dtype)
            return jnp.reshape(exp_v, (-1,)) - jnp.reshape(obs_v, (-1,))

        if has_bb:
            res_j, vjp_r = jax.vjp(_res_of_vars, x_j, x0_j, nobs_j, beta0_j)
        else:
            res_j, vjp_r = jax.vjp(_res_of_vars, x_j, x0_j, nobs_j)
        m = int(res_j.size)
        eye = jnp.eye(m, dtype=self.dtype)
        r_vjp = jax.vmap(vjp_r)(eye)
        pdndx = np.asarray(r_vjp[0], dtype=np.float64)
        pdndx0 = np.asarray(r_vjp[1], dtype=np.float64)
        pdndnobs = np.asarray(r_vjp[2], dtype=np.float64)
        pdndb0 = np.asarray(r_vjp[3], dtype=np.float64) if has_bb else None

        u_mat = jnp.asarray(-(pdndx @ cov_use), dtype=self.dtype)
        ch_x0, ch_nobs, ch_b0 = vmap_vjp_grad(u_mat)
        drdx0 = pdndx0 + np.asarray(ch_x0, dtype=np.float64)
        drdnobs = pdndnobs + np.asarray(ch_nobs, dtype=np.float64)
        var_x0 = np.where(self.cw_np > 0.0, 1.0 / np.where(self.cw_np > 0.0, self.cw_np, 1.0), 0.0)
        res_cov = (drdx0 * var_x0[None, :]) @ drdx0.T
        if self.covarianceFit and self.data_cov_inv_j is not None:
            res_cov += drdnobs @ np.linalg.solve(np.asarray(self.data_cov_inv_j, dtype=np.float64), drdnobs.T)
        else:
            vn = self.varnobs_np if self.varnobs_np is not None else np.maximum(self.nobs_np, 0.0)
            res_cov += (drdnobs * vn[None, :]) @ drdnobs.T
        if has_bb and pdndb0 is not None and ch_b0 is not None:
            drdb0 = (pdndb0 + np.asarray(ch_b0, dtype=np.float64)).reshape((m, -1))
            vb0 = self._varbeta0_np()
            assert vb0 is not None
            res_cov += (drdb0 * vb0.reshape(-1)[None, :]) @ drdb0.T
        c2, ndf = chi2_pseudo_inverse(np.asarray(res_j, dtype=np.float64), res_cov, ndf_reduction=ndf_red)
        return float(c2), int(ndf)

