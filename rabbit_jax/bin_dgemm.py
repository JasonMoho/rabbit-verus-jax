"""Bin-chunked cuBLAS FP64 DGEMM Hessian, Fisher, and k-fold split-meat assembly engine.

Extracted from ``rabbit_jax.fitter`` to keep ``JaxFitter`` modular while preserving
100% API compatibility via thin delegate methods on ``JaxFitter``.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp
import numpy as np

from . import _verified_dispatch as _vd
from .hybrid_logk import (
    HybridLogkSpec,
    compute_chunk_sparse_caps,
    materialize_hybrid_bin_chunk,
)
from .mcstat import split_halves


def _is_oom_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return (
        "RESOURCE_EXHAUSTED" in msg
        or "OUT OF MEMORY" in msg
        or "CUDA_ERROR_OUT_OF_MEMORY" in msg
    )


def can_use_bin_dgemm(fitter: Any, *, use_kfold: bool = True, meat: bool = False) -> bool:
    ext_terms = (
        fitter.external_terms if (use_kfold and not meat) else fitter.external_terms_non_mcstat
    )
    return bool(
        fitter._can_use_linearized_hvp()
        and fitter.systematic_type == "log_normal"
        and fitter.symmetric_tensor
        and (not ext_terms)
        and (fitter.regularizer is None)
        and (fitter._force_bin_dgemm or fitter.nsyst >= 256)
    )


def make_bin_chunk_materializer(
    fitter: Any, *, is_folds: bool, cb: int
) -> tuple[Callable[..., jax.Array], Optional[np.ndarray], Optional[HybridLogkSpec]]:
    """Build a single-compilation GPU bin-chunk materializer `(cb, nproc, k_dim)`."""
    if is_folds:
        spec = fitter._logk_folds_hybrid_spec
        indptr_h = fitter._logk_folds_indptr_h
    else:
        spec = fitter._logk_hybrid_spec
        indptr_h = fitter._logk_obs_indptr_h

    if spec is not None and indptr_h is not None:
        caps = compute_chunk_sparse_caps(indptr_h, spec, cb)

        def _mat_hyb(lk_buf, r0, rc, p0, cnt):
            return materialize_hybrid_bin_chunk(
                lk_buf, spec, r0, rc, p0, cnt, cb=cb, caps_per_proc=caps
            )

        return _mat_hyb, indptr_h, spec

    # Dense 2D fallback materializer (fixed shape cb with zero tail padding)
    n_rows_tot = (
        (int(fitter._n_folds) * fitter.nbins) if (is_folds and fitter._n_folds) else fitter.nbins
    )
    nproc = fitter.nproc
    k_dim = fitter._logk_k_dim

    def _mat_dense(lk_2d, r0, rc, p0, cnt):
        del p0, cnt
        lk_3d = lk_2d.reshape((n_rows_tot, nproc, k_dim))
        row_mask = (jnp.arange(cb, dtype=jnp.int32) < rc)[:, None, None]
        if n_rows_tot >= cb:
            safe_r0 = jnp.minimum(r0, jnp.int32(n_rows_tot - cb))
            shift = r0 - safe_r0
            sl = jax.lax.dynamic_slice(
                lk_3d, (safe_r0, jnp.int32(0), jnp.int32(0)), (cb, nproc, k_dim)
            )
            g_idx = jnp.minimum(jnp.arange(cb, dtype=jnp.int32) + shift, cb - 1)
            return jnp.where(row_mask, sl[g_idx], 0.0)
        padded = jnp.zeros((cb, nproc, k_dim), dtype=jnp.float64).at[:n_rows_tot].set(lk_3d)
        return jnp.where(row_mask, padded, 0.0)

    return _mat_dense, None, None


def chunk_sparse_ptrs(
    fitter: Any,
    indptr_h: Optional[np.ndarray],
    spec: Optional[HybridLogkSpec],
    r0: int,
    rc: int,
) -> tuple[jax.Array, jax.Array]:
    if indptr_h is None or spec is None or not spec.has_sparse:
        z = jnp.zeros((fitter.nproc,), dtype=jnp.int32)
        return z, z
    p0 = np.empty((fitter.nproc,), dtype=np.int32)
    cnt = np.empty((fitter.nproc,), dtype=np.int32)
    nr = spec.n_rows
    for p in range(fitter.nproc):
        base = p * nr
        a = int(indptr_h[base + r0])
        b = int(indptr_h[base + r0 + rc])
        p0[p] = a
        cnt[p] = b - a
    return jnp.asarray(p0, dtype=jnp.int32), jnp.asarray(cnt, dtype=jnp.int32)


def get_log_linear_pm_table(
    fitter: Any,
) -> Optional[
    tuple[np.ndarray, np.ndarray, jax.Array, jax.Array, jax.Array, jax.Array]
]:
    """Return cached GPU log-linear ParamModel Jacobian table, or None.

    Returns ``(covered_mask, lin_param_idxs_np, lin_param_idxs_j, pm_procs_j, pidx_j, coeff_j)``.
    When ``not fitter.allowNegativeParam`` and ``fitter.npoi > 0``, POIs are squared in
    ``_to_physical_x`` and are never marked log-linear.
    """
    if fitter._lin_pm_table_built:
        return fitter._lin_pm_table_cached
    fitter._lin_pm_table_built = True
    if fitter.nparams <= 0:
        fitter._lin_pm_table_cached = None
        return None
    fn = getattr(fitter.param_model, "linear_log_jacobian_table", None)
    if fn is None:
        fitter._lin_pm_table_cached = None
        return None
    tbl = fn(full=False)
    if tbl is None:
        fitter._lin_pm_table_cached = None
        return None

    covered_mask = np.asarray(tbl.covered_mask, dtype=bool).copy()
    if covered_mask.shape != (fitter.nparams,):
        fitter._lin_pm_table_cached = None
        return None

    lin_idxs_raw = np.asarray(tbl.lin_param_idxs, dtype=np.int32)
    pm_procs_np = np.asarray(tbl.pm_procs, dtype=np.int32)
    pidx_np = np.asarray(tbl.pidx, dtype=np.int32)
    coeff_np = np.asarray(tbl.coeff, dtype=np.float64)

    if (not fitter.allowNegativeParam) and fitter.npoi > 0 and np.any(covered_mask[: fitter.npoi]):
        covered_mask[: fitter.npoi] = False
        keep_local = lin_idxs_raw >= fitter.npoi
        if not np.any(keep_local):
            fitter._lin_pm_table_cached = None
            return None
        new_lin_idxs = lin_idxs_raw[keep_local].astype(np.int32)
        old_to_new = np.full((lin_idxs_raw.size,), -1, dtype=np.int32)
        old_to_new[keep_local] = np.arange(new_lin_idxs.size, dtype=np.int32)
        if pidx_np.size > 0:
            mapped = old_to_new[pidx_np]
            drop = mapped < 0
            pidx_np = np.where(drop, 0, mapped).astype(np.int32)
            coeff_np = np.where(drop, 0.0, coeff_np).astype(np.float64)
        lin_idxs_np = new_lin_idxs
    else:
        lin_idxs_np = lin_idxs_raw

    if lin_idxs_np.size == 0:
        fitter._lin_pm_table_cached = None
        return None

    if pidx_np.shape[0] > fitter.nbins:
        pidx_np = pidx_np[: fitter.nbins]
        coeff_np = coeff_np[: fitter.nbins]

    fitter._lin_pm_table_cached = (
        covered_mask,
        lin_idxs_np,
        jnp.asarray(lin_idxs_np, dtype=jnp.int32),
        jnp.asarray(pm_procs_np, dtype=jnp.int32),
        jnp.asarray(pidx_np, dtype=jnp.int32),
        jnp.asarray(coeff_np, dtype=fitter.dtype),
    )
    return fitter._lin_pm_table_cached


def assemble_pm_rows_only(
    fitter: Any,
    chunk_fn: Callable[..., jax.Array],
    cache: tuple[Any, ...],
    mt: tuple[Any, ...],
    h_np: np.ndarray,
    *,
    extra_factor: float = 1.0,
    pm_indices: Optional[np.ndarray] = None,
) -> None:
    """Fill `[active_pm, :]` and `[:, active_pm]` blocks via linearized HVP on uncovered PM params."""
    if fitter.nparams <= 0:
        return
    if pm_indices is None:
        active_pm = np.where((~fitter.frozen_mask) & (np.arange(fitter.npar) < fitter.nparams))[0]
    else:
        active_pm = np.asarray(pm_indices, dtype=np.int64)
    if active_pm.size == 0:
        return
    chunk = fitter._choose_hvp_chunk_size(
        int(active_pm.size), extra_factor=extra_factor, linearized=True
    )
    while True:
        try:
            eye_buf = np.zeros((chunk, fitter.npar), dtype=np.float64)
            for start in range(0, active_pm.size, chunk):
                sl = active_pm[start : start + chunk]
                eye_buf.fill(0.0)
                eye_buf[np.arange(sl.size), sl] = 1.0
                hv_block = np.asarray(
                    chunk_fn(jnp.asarray(eye_buf, dtype=fitter.dtype), cache, mt),
                    dtype=np.float64,
                )
                h_np[sl, :] = hv_block[: sl.size, :]
            break
        except Exception as exc:
            if _is_oom_error(exc) and chunk > 1:
                chunk = max(1, chunk // 2)
                continue
            raise
    h_np[:, active_pm] = h_np[active_pm, :].T


def slice_pad_bins(arr: jax.Array, b0: jax.Array, rc: jax.Array, cb: int) -> jax.Array:
    n = int(arr.shape[0])
    tail = tuple(int(s) for s in arr.shape[1:])
    row_mask = (jnp.arange(cb, dtype=jnp.int32) < rc).reshape((cb,) + (1,) * len(tail))
    zero = jnp.zeros((), dtype=arr.dtype)
    if n >= cb:
        sb = jnp.minimum(b0, jnp.int32(n - cb))
        sl = jax.lax.dynamic_slice(arr, (sb,) + (jnp.int32(0),) * len(tail), (cb,) + tail)
        gi = jnp.minimum(jnp.arange(cb, dtype=jnp.int32) + (b0 - sb), cb - 1)
        return jnp.where(row_mask, sl[gi], zero)
    pad = jnp.zeros((cb,) + tail, dtype=arr.dtype).at[:n].set(arr)
    return jnp.where(row_mask, pad, zero)


def finalize_bin_dgemm_matrix(
    fitter: Any,
    H_tt: jax.Array,
    pm_chunk_fn: Optional[Callable[..., Any]],
    cache: tuple[Any, ...],
    mt: tuple[Any, ...],
    *,
    extra_factor: float = 1.0,
    H_pt: Optional[jax.Array] = None,
    H_pp: Optional[jax.Array] = None,
    lin_param_idxs: Optional[np.ndarray] = None,
    covered_pm_mask: Optional[np.ndarray] = None,
    return_jax: bool = False,
) -> np.ndarray | jax.Array:
    active_pm = np.where((~fitter.frozen_mask) & (np.arange(fitter.npar) < fitter.nparams))[0]
    if covered_pm_mask is not None and active_pm.size > 0:
        uncovered_pm = active_pm[~covered_pm_mask[active_pm]]
    else:
        uncovered_pm = active_pm

    if return_jax and uncovered_pm.size == 0:
        if fitter.nparams == 0:
            H_j = H_tt
        elif (
            H_pp is not None
            and H_pt is not None
            and lin_param_idxs is not None
            and lin_param_idxs.size == fitter.nparams
            and np.array_equal(lin_param_idxs, np.arange(fitter.nparams, dtype=np.int32))
        ):
            H_j = jnp.block([[H_pp, H_pt], [H_pt.T, H_tt]])
        else:
            H_j = jnp.zeros((fitter.npar, fitter.npar), dtype=fitter.dtype)
            H_j = H_j.at[fitter.nparams :, fitter.nparams :].set(H_tt)
            if (
                H_pp is not None
                and H_pt is not None
                and lin_param_idxs is not None
                and lin_param_idxs.size > 0
            ):
                lin_j = jnp.asarray(lin_param_idxs, dtype=jnp.int32)
                H_j = H_j.at[jnp.ix_(lin_j, lin_j)].set(H_pp)
                H_j = H_j.at[lin_j, fitter.nparams :].set(H_pt)
                H_j = H_j.at[fitter.nparams :, lin_j].set(H_pt.T)
        H_j = 0.5 * (H_j + H_j.T)
        if fitter._has_frozen:
            active_mask_j = jnp.asarray(~fitter.frozen_mask, dtype=fitter.dtype)
            H_j = H_j * active_mask_j[:, None] * active_mask_j[None, :]
        return H_j

    h_np = np.zeros((fitter.npar, fitter.npar), dtype=np.float64)
    h_np[fitter.nparams :, fitter.nparams :] = np.asarray(H_tt, dtype=np.float64)
    if (
        H_pp is not None
        and H_pt is not None
        and lin_param_idxs is not None
        and lin_param_idxs.size > 0
    ):
        H_pp_np = np.asarray(H_pp, dtype=np.float64)
        H_pt_np = np.asarray(H_pt, dtype=np.float64)
        h_np[np.ix_(lin_param_idxs, lin_param_idxs)] = H_pp_np
        h_np[lin_param_idxs, fitter.nparams :] = H_pt_np
        h_np[fitter.nparams :, lin_param_idxs] = H_pt_np.T
    if uncovered_pm.size > 0 and pm_chunk_fn is not None:
        fitter._assemble_pm_rows_only(
            pm_chunk_fn, cache, mt, h_np, extra_factor=extra_factor, pm_indices=uncovered_pm
        )
    h_np = 0.5 * (h_np + h_np.T)
    if fitter._has_frozen:
        h_np[fitter.frozen_mask, :] = 0.0
        h_np[:, fitter.frozen_mask] = 0.0
    if return_jax:
        return jnp.asarray(h_np, dtype=fitter.dtype)
    return h_np


def get_bin_dgemm_hess_kernels(
    fitter: Any,
    *,
    kfold_on: bool,
    split_lk: bool,
    use_fold_bound: bool,
    cb: int,
    has_lin_pm: bool,
    n_lin: int,
    n_pm_procs: int,
    max_terms: int,
    pm_procs_j: Optional[jax.Array],
) -> tuple[Any, ...]:
    key = (
        bool(kfold_on),
        bool(split_lk),
        bool(use_fold_bound),
        int(cb),
        bool(has_lin_pm),
        int(n_lin),
        int(n_pm_procs),
        int(max_terms),
    )
    cached = fitter._jit_bin_dgemm_hess_kernels.get(key)
    if cached is not None:
        return cached

    use_jit = bool(getattr(fitter.options, "jitCompile", True))
    wrap = jax.jit if use_jit else (lambda fn: fn)
    K = fitter.nsyst
    npr = fitter.nproc
    nbins = fitter.nbins
    dtype = fitter.dtype
    eye_p = jnp.eye(npr, dtype=dtype)
    active_pm_scatter = bool(has_lin_pm and n_pm_procs > 0 and max_terms > 0)

    mat_obs, indptr_obs, spec_obs = fitter._make_bin_chunk_materializer(is_folds=False, cb=cb)
    if split_lk:
        mat_f, indptr_f, spec_f = fitter._make_bin_chunk_materializer(is_folds=True, cb=cb)
    else:
        mat_f, indptr_f, spec_f = None, None, None

    def _build_J_c(pidx_all, coeff_all, b0, rc):
        pidx_c = slice_pad_bins(pidx_all, b0, rc, cb)
        coeff_c = slice_pad_bins(coeff_all, b0, rc, cb)
        b_grid = jnp.broadcast_to(jnp.arange(cb, dtype=jnp.int32)[:, None, None], pidx_c.shape)
        q_grid = jnp.broadcast_to(
            jnp.arange(n_pm_procs, dtype=jnp.int32)[None, :, None], pidx_c.shape
        )
        J_c = jnp.zeros((n_lin, cb, n_pm_procs), dtype=dtype)
        return J_c.at[pidx_c, b_grid, q_grid].add(coeff_c)

    def _build_weights(y_full, clip_full, g_full, W_full, y_f, clip_f, d2_fb, g_yf, W_A, W_B):
        dummy = jnp.zeros((1,), dtype=dtype)
        M_full_raw = (
            y_full[:, :, None] * W_full * y_full[:, None, :]
            + jnp.einsum("bp,pq->bpq", g_full * y_full, eye_p)
        )
        M_full_tt = (clip_full[:, :, None] * clip_full[:, None, :]) * M_full_raw
        if active_pm_scatter:
            assert pm_procs_j is not None
            M_full_raw_pm = M_full_raw[:, pm_procs_j, :]
            M_full_pt = clip_full[:, None, :] * M_full_raw_pm
            M_full_pp = M_full_raw_pm[:, :, pm_procs_j]
        else:
            M_full_pt = dummy
            M_full_pp = dummy

        if kfold_on:
            M_f0_raw = (
                y_f[0, :, :, None] * (4.0 * W_A) * y_f[0, :, None, :]
                + jnp.einsum("bp,pq->bpq", g_yf[0] * y_f[0], eye_p)
            )
            M_f1_raw = (
                y_f[1, :, :, None] * (4.0 * W_B) * y_f[1, :, None, :]
                + jnp.einsum("bp,pq->bpq", g_yf[1] * y_f[1], eye_p)
            )
            M_f0_tt = (clip_f[0, :, :, None] * clip_f[0, :, None, :]) * M_f0_raw
            M_f1_tt = (clip_f[1, :, :, None] * clip_f[1, :, None, :]) * M_f1_raw
            if active_pm_scatter:
                assert pm_procs_j is not None
                M_f0_raw_pm = M_f0_raw[:, pm_procs_j, :]
                M_f1_raw_pm = M_f1_raw[:, pm_procs_j, :]
                M_f0_pt = clip_f[0, :, None, :] * M_f0_raw_pm
                M_f1_pt = clip_f[1, :, None, :] * M_f1_raw_pm
                M_pp_tot = (
                    M_full_pp + M_f0_raw_pm[:, :, pm_procs_j] + M_f1_raw_pm[:, :, pm_procs_j]
                )
            else:
                M_f0_pt = dummy
                M_f1_pt = dummy
                M_pp_tot = dummy

            if not split_lk:
                M_tt_comb = M_full_tt + M_f0_tt + M_f1_tt
                M_pt_comb = (M_full_pt + M_f0_pt + M_f1_pt) if active_pm_scatter else dummy
                return M_tt_comb, dummy, dummy, M_pt_comb, dummy, M_pp_tot

            M_f_tt = jnp.stack([M_f0_tt, M_f1_tt], axis=0)
            d2_c = (g_yf * y_f * clip_f * d2_fb) if use_fold_bound else dummy
            M_f_pt = jnp.stack([M_f0_pt, M_f1_pt], axis=0) if active_pm_scatter else dummy
            return M_full_tt, M_f_tt, d2_c, M_full_pt, M_f_pt, M_pp_tot

        return M_full_tt, dummy, dummy, M_full_pt, dummy, M_full_pp

    if kfold_on and split_lk:
        def _accum(
            H_tt_in, H_pt_in, H_pp_in,
            lk_obs, lk_f,
            M_full_tt_all, M_f_tt_all, M_full_pt_all, M_f_pt_all, M_pp_all,
            d1_all, d2_all, pidx_all, coeff_all,
            b0, rc, p0_o, cnt_o, p0_f0, cnt_f0, p0_f1, cnt_f1,
        ):
            L_full = mat_obs(lk_obs, b0, rc, p0_o, cnt_o)
            M_fc = slice_pad_bins(M_full_tt_all, b0, rc, cb)
            assert mat_f is not None

            if use_fold_bound:
                # Exact 3x3 block algebraic reduction:
                #   L_full^T M_f L_full + sum_k [ L_eff_k^T M_k L_eff_k + L_diff_k^T D2_k L_diff_k ]
                # collapses from 5 to 3 (cb*npr, K) cuBLAS DGEMMs with zero extra VRAM
                # (only L_full + one L_fold live at once) and exact round-off parity.
                M_0 = slice_pad_bins(M_f_tt_all[0], b0, rc, cb)
                M_1 = slice_pad_bins(M_f_tt_all[1], b0, rc, cb)
                b_0 = slice_pad_bins(d1_all[0], b0, rc, cb)
                b_1 = slice_pad_bins(d1_all[1], b0, rc, cb)
                a_0 = 1.0 - b_0
                a_1 = 1.0 - b_1
                D2_0 = jnp.einsum("bp,pq->bpq", slice_pad_bins(d2_all[0], b0, rc, cb), eye_p)
                D2_1 = jnp.einsum("bp,pq->bpq", slice_pad_bins(d2_all[1], b0, rc, cb), eye_p)

                A_ff = (
                    M_fc
                    + a_0[:, :, None] * M_0 * a_0[:, None, :] + D2_0
                    + a_1[:, :, None] * M_1 * a_1[:, None, :] + D2_1
                )
                A_00 = b_0[:, :, None] * M_0 * b_0[:, None, :] + D2_0
                A_11 = b_1[:, :, None] * M_1 * b_1[:, None, :] + D2_1
                A_f0 = a_0[:, :, None] * M_0 * b_0[:, None, :] - D2_0
                A_f1 = a_1[:, :, None] * M_1 * b_1[:, None, :] - D2_1

                U_full = jnp.einsum("bpq,bqk->bpk", A_ff, L_full)
                H_tt_out = H_tt_in

                if active_pm_scatter:
                    M_fpt_c = slice_pad_bins(M_full_pt_all, b0, rc, cb)
                    M_0pt_c = slice_pad_bins(M_f_pt_all[0], b0, rc, cb)
                    M_1pt_c = slice_pad_bins(M_f_pt_all[1], b0, rc, cb)
                    M_pt_full_eff = (
                        M_fpt_c
                        + M_0pt_c * a_0[:, None, :]
                        + M_1pt_c * a_1[:, None, :]
                    )
                    U_pt_tot = jnp.einsum("bpq,bqk->bpk", M_pt_full_eff, L_full)
                    M_kpt_list = (M_0pt_c * b_0[:, None, :], M_1pt_c * b_1[:, None, :])
                else:
                    U_pt_tot = None
                    M_kpt_list = (None, None)

                for f_idx, (pf, cf, A_fk, A_kk) in enumerate((
                    (p0_f0, cnt_f0, A_f0, A_00),
                    (p0_f1, cnt_f1, A_f1, A_11),
                )):
                    r0_f = jnp.int32(f_idx * nbins) + b0
                    L_fold = mat_f(lk_f, r0_f, rc, pf, cf)
                    U_full = U_full + jnp.einsum("bpq,bqk->bpk", A_fk, L_fold)
                    U_k = (
                        jnp.einsum("bqp,bqk->bpk", A_fk, L_full)
                        + jnp.einsum("bpq,bqk->bpk", A_kk, L_fold)
                    )
                    H_tt_out = (
                        H_tt_out
                        + U_k.reshape((cb * npr, K)).T @ L_fold.reshape((cb * npr, K))
                    )
                    if active_pm_scatter:
                        assert U_pt_tot is not None
                        M_kpt_eff = M_kpt_list[f_idx]
                        assert M_kpt_eff is not None
                        U_pt_tot = U_pt_tot + jnp.einsum("bpq,bqk->bpk", M_kpt_eff, L_fold)

                H_tt_out = (
                    H_tt_out
                    + U_full.reshape((cb * npr, K)).T @ L_full.reshape((cb * npr, K))
                )
            else:
                U_full = jnp.einsum("bpq,bqk->bpk", M_fc, L_full)
                H_tt_out = (
                    H_tt_in
                    + U_full.reshape((cb * npr, K)).T @ L_full.reshape((cb * npr, K))
                )

                if active_pm_scatter:
                    M_fpt_c = slice_pad_bins(M_full_pt_all, b0, rc, cb)
                    U_pt_tot = jnp.einsum("bpq,bqk->bpk", M_fpt_c, L_full)
                else:
                    U_pt_tot = None

                for f_idx, (pf, cf) in enumerate(((p0_f0, cnt_f0), (p0_f1, cnt_f1))):
                    r0_f = jnp.int32(f_idx * nbins) + b0
                    L_fold = mat_f(lk_f, r0_f, rc, pf, cf)
                    M_kc = slice_pad_bins(M_f_tt_all[f_idx], b0, rc, cb)
                    U_k = jnp.einsum("bpq,bqk->bpk", M_kc, L_fold)
                    H_tt_out = (
                        H_tt_out
                        + U_k.reshape((cb * npr, K)).T @ L_fold.reshape((cb * npr, K))
                    )
                    if active_pm_scatter:
                        assert U_pt_tot is not None
                        M_kpt_c = slice_pad_bins(M_f_pt_all[f_idx], b0, rc, cb)
                        U_pt_tot = U_pt_tot + jnp.einsum("bpq,bqk->bpk", M_kpt_c, L_fold)

            if active_pm_scatter:
                assert U_pt_tot is not None
                J_c = _build_J_c(pidx_all, coeff_all, b0, rc)
                J_2d = J_c.reshape((n_lin, cb * n_pm_procs))
                H_pt_out = H_pt_in + J_2d @ U_pt_tot.reshape((cb * n_pm_procs, K))
                M_pp_c = slice_pad_bins(M_pp_all, b0, rc, cb)
                JM = jnp.einsum("ibp,bpq->ibq", J_c, M_pp_c)
                H_pp_out = H_pp_in + JM.reshape((n_lin, cb * n_pm_procs)) @ J_2d.T
            else:
                H_pt_out = H_pt_in
                H_pp_out = H_pp_in
            return H_tt_out, H_pt_out, H_pp_out
    else:
        def _accum(
            H_tt_in, H_pt_in, H_pp_in,
            lk_obs, M_tt_all, M_pt_all, M_pp_all, pidx_all, coeff_all,
            b0, rc, p0, cnt,
        ):
            L_c = mat_obs(lk_obs, b0, rc, p0, cnt)
            M_c = slice_pad_bins(M_tt_all, b0, rc, cb)
            U_c = jnp.einsum("bpq,bqk->bpk", M_c, L_c)
            H_tt_out = H_tt_in + U_c.reshape((cb * npr, K)).T @ L_c.reshape((cb * npr, K))
            if active_pm_scatter:
                J_c = _build_J_c(pidx_all, coeff_all, b0, rc)
                J_2d = J_c.reshape((n_lin, cb * n_pm_procs))
                M_pt_c = slice_pad_bins(M_pt_all, b0, rc, cb)
                U_pt = jnp.einsum("bpq,bqk->bpk", M_pt_c, L_c)
                H_pt_out = H_pt_in + J_2d @ U_pt.reshape((cb * n_pm_procs, K))
                M_pp_c = slice_pad_bins(M_pp_all, b0, rc, cb)
                JM = jnp.einsum("ibp,bpq->ibq", J_c, M_pp_c)
                H_pp_out = H_pp_in + JM.reshape((n_lin, cb * n_pm_procs)) @ J_2d.T
            else:
                H_pt_out = H_pt_in
                H_pp_out = H_pp_in
            return H_tt_out, H_pt_out, H_pp_out

    entry = (
        wrap(_build_weights),
        wrap(_accum),
        indptr_obs,
        spec_obs,
        indptr_f,
        spec_f,
    )
    fitter._jit_bin_dgemm_hess_kernels[key] = entry
    return entry


def assemble_hessian_bin_dgemm(
    fitter: Any,
    cache: tuple[Any, ...],
    mt: tuple[Any, ...],
    *,
    use_kfold: bool,
    meat: bool,
    return_jax: bool = False,
) -> np.ndarray | jax.Array:
    """Assemble exact [npar, npar] observed/meat/k-fold Hessian via bin-chunked cuBLAS DGEMM."""
    kfold_on = bool(use_kfold and (not meat) and fitter._fold_debias_active())
    k_folds = int(fitter._n_folds) if (kfold_on and fitter._n_folds is not None) else 0
    if kfold_on and k_folds != 2:
        # General k != 2 uses exact linearized chunked HVP
        _, _, chunk_j = fitter._get_linearized_hvp_kernels(use_kfold=use_kfold, meat=meat)
        h_np = fitter._assemble_hessian_linearized_chunked(chunk_j, cache, mt)
        return jnp.asarray(h_np, dtype=fitter.dtype) if return_jax else h_np

    split_lk = bool(kfold_on and (fitter._logk_folds_j is not None))
    use_fold_bound = bool(split_lk and fitter.mcstat_fold_bound > 0.0)
    K = fitter.nsyst
    npr = fitter.nproc

    pm_tbl = fitter._get_log_linear_pm_table()
    if pm_tbl is not None:
        covered_mask, lin_idxs_np, lin_idxs_j, pm_procs_j, pidx_j, coeff_j = pm_tbl
        has_lin_pm = True
        n_lin = int(lin_idxs_np.size)
        n_pm_procs = int(pm_procs_j.shape[0])
        max_terms = int(pidx_j.shape[-1])
    else:
        covered_mask = None
        lin_idxs_np = None
        lin_idxs_j = None
        pm_procs_j = None
        pidx_j = jnp.zeros((1,), dtype=jnp.int32)
        coeff_j = jnp.zeros((1,), dtype=fitter.dtype)
        has_lin_pm = False
        n_lin = 0
        n_pm_procs = 0
        max_terms = 0

    # Verus-verified bin chunk size bounded strictly within 768 MiB working set
    pm_bytes_per_bin = (n_lin * n_pm_procs * 8 * 2) if (has_lin_pm and n_pm_procs > 0) else 0
    bytes_per_bin = max(8, int(npr * K * 8 * (4 if split_lk else 2)) + pm_bytes_per_bin)
    cb = _vd.choose_fold_chunk_size_safe(fitter.nbins, bytes_per_bin, 768 * 1024 * 1024, 2048)

    build_w, accum_fn, indptr_obs, spec_obs, indptr_f, spec_f = fitter._get_bin_dgemm_hess_kernels(
        kfold_on=kfold_on,
        split_lk=split_lk,
        use_fold_bound=use_fold_bound,
        cb=cb,
        has_lin_pm=has_lin_pm,
        n_lin=n_lin,
        n_pm_procs=n_pm_procs,
        max_terms=max_terms,
        pm_procs_j=pm_procs_j,
    )

    (
        _,
        _,
        _,
        y_full,
        clip_full,
        g_full,
        W_full,
        _,
        _,
        _,
        _,
        y_f,
        clip_f,
        d1_fb,
        d2_fb,
        g_yf,
        W_A,
        W_B,
    ) = cache

    M_full_tt_j, M_f_tt_j, d2_c_j, M_full_pt_j, M_f_pt_j, M_pp_tot_j = build_w(
        y_full, clip_full, g_full, W_full, y_f, clip_f, d2_fb, g_yf, W_A, W_B
    )

    lk_obs = mt[1]
    lk_f = mt[3]
    H_tt = jnp.zeros((K, K), dtype=fitter.dtype)
    H_pt = (
        jnp.zeros((n_lin, K), dtype=fitter.dtype)
        if has_lin_pm
        else jnp.zeros((1,), dtype=fitter.dtype)
    )
    H_pp = (
        jnp.zeros((n_lin, n_lin), dtype=fitter.dtype)
        if has_lin_pm
        else jnp.zeros((1,), dtype=fitter.dtype)
    )

    if kfold_on and split_lk:
        for b0 in range(0, fitter.nbins, cb):
            rc = min(cb, fitter.nbins - b0)
            p0_o, cnt_o = fitter._chunk_sparse_ptrs(indptr_obs, spec_obs, b0, rc)
            p0_f0, cnt_f0 = fitter._chunk_sparse_ptrs(indptr_f, spec_f, b0, rc)
            p0_f1, cnt_f1 = fitter._chunk_sparse_ptrs(indptr_f, spec_f, fitter.nbins + b0, rc)
            H_tt, H_pt, H_pp = accum_fn(
                H_tt, H_pt, H_pp,
                lk_obs, lk_f,
                M_full_tt_j, M_f_tt_j, M_full_pt_j, M_f_pt_j, M_pp_tot_j,
                d1_fb, d2_c_j, pidx_j, coeff_j,
                jnp.int32(b0), jnp.int32(rc), p0_o, cnt_o, p0_f0, cnt_f0, p0_f1, cnt_f1,
            )
    else:
        for b0 in range(0, fitter.nbins, cb):
            rc = min(cb, fitter.nbins - b0)
            p0_o, cnt_o = fitter._chunk_sparse_ptrs(indptr_obs, spec_obs, b0, rc)
            H_tt, H_pt, H_pp = accum_fn(
                H_tt, H_pt, H_pp,
                lk_obs, M_full_tt_j, M_full_pt_j, M_pp_tot_j, pidx_j, coeff_j,
                jnp.int32(b0), jnp.int32(rc), p0_o, cnt_o,
            )

    H_tt = H_tt + jnp.diag(fitter.cw[fitter.nparams :])
    if has_lin_pm:
        assert lin_idxs_j is not None
        H_pp = H_pp + jnp.diag(fitter.cw[lin_idxs_j])

    active_pm = np.where((~fitter.frozen_mask) & (np.arange(fitter.npar) < fitter.nparams))[0]
    need_pm_hvp = bool(
        active_pm.size > 0
        and (covered_mask is None or np.any(~covered_mask[active_pm]))
    )
    pm_chunk = (
        fitter._get_linearized_hvp_kernels(use_kfold=use_kfold, meat=meat)[2]
        if need_pm_hvp
        else None
    )
    return fitter._finalize_bin_dgemm_matrix(
        H_tt,
        pm_chunk,
        cache,
        mt,
        H_pt=H_pt if has_lin_pm else None,
        H_pp=H_pp if has_lin_pm else None,
        lin_param_idxs=lin_idxs_np,
        covered_pm_mask=covered_mask,
        return_jax=return_jax,
    )


def get_bin_dgemm_fisher_kernels(
    fitter: Any,
    *,
    fold_active: bool,
    k_folds: int,
    split_lk: bool,
    use_fold_bound: bool,
    debiased: bool,
    has_marg: bool,
    cb: int,
    has_lin_pm: bool,
    n_lin: int,
    n_pm_procs: int,
    max_terms: int,
    pm_procs_j: Optional[jax.Array],
) -> tuple[Any, ...]:
    key = (
        bool(fold_active),
        int(k_folds),
        bool(split_lk),
        bool(use_fold_bound),
        bool(debiased),
        bool(has_marg),
        int(cb),
        bool(has_lin_pm),
        int(n_lin),
        int(n_pm_procs),
        int(max_terms),
    )
    cached = fitter._jit_bin_dgemm_fisher_kernels.get(key)
    if cached is not None:
        return cached

    use_jit = bool(getattr(fitter.options, "jitCompile", True))
    wrap = jax.jit if use_jit else (lambda fn: fn)
    K = fitter.nsyst
    npr = fitter.nproc
    nbins = fitter.nbins
    dtype = fitter.dtype
    active_pm_scatter = bool(has_lin_pm and n_pm_procs > 0 and max_terms > 0)

    mat_obs, indptr_obs, spec_obs = fitter._make_bin_chunk_materializer(is_folds=False, cb=cb)
    mat_f, indptr_f, spec_f = (
        fitter._make_bin_chunk_materializer(is_folds=True, cb=cb)
        if split_lk
        else (None, None, None)
    )

    def _build_J_c(pidx_all, coeff_all, b0, rc):
        pidx_c = slice_pad_bins(pidx_all, b0, rc, cb)
        coeff_c = slice_pad_bins(coeff_all, b0, rc, cb)
        b_grid = jnp.broadcast_to(jnp.arange(cb, dtype=jnp.int32)[:, None, None], pidx_c.shape)
        q_grid = jnp.broadcast_to(
            jnp.arange(n_pm_procs, dtype=jnp.int32)[None, :, None], pidx_c.shape
        )
        J_c = jnp.zeros((n_lin, cb, n_pm_procs), dtype=dtype)
        return J_c.at[pidx_c, b_grid, q_grid].add(coeff_c)

    def _build_weights(y_full, clip_full, y_f, clip_f, D, W_marg):
        dummy = jnp.zeros((1,), dtype=dtype)
        sqrt_D = jnp.sqrt(jnp.maximum(D, 0.0))
        w_full_th = sqrt_D[:, None] * y_full * clip_full
        w_f_th = (sqrt_D[None, :, None] * y_f * clip_f) if fold_active else dummy
        if active_pm_scatter:
            assert pm_procs_j is not None
            w_full_pm = sqrt_D[:, None] * y_full[:, pm_procs_j]
            w_f_pm = (sqrt_D[None, :, None] * y_f[:, :, pm_procs_j]) if fold_active else dummy
        else:
            w_full_pm = dummy
            w_f_pm = dummy
        if has_marg:
            M_marg_raw = y_full[:, :, None] * W_marg * y_full[:, None, :]
            M_marg_tt = (clip_full[:, :, None] * clip_full[:, None, :]) * M_marg_raw
            if active_pm_scatter:
                assert pm_procs_j is not None
                M_marg_raw_pm = M_marg_raw[:, pm_procs_j, :]
                M_marg_pt = clip_full[:, None, :] * M_marg_raw_pm
                M_marg_pp = M_marg_raw_pm[:, :, pm_procs_j]
            else:
                M_marg_pt = dummy
                M_marg_pp = dummy
        else:
            M_marg_tt = dummy
            M_marg_pt = dummy
            M_marg_pp = dummy
        return w_full_th, w_f_th, w_full_pm, w_f_pm, M_marg_tt, M_marg_pt, M_marg_pp

    if fold_active and split_lk:
        coeff = (k_folds / (k_folds - 1.0)) if debiased else 1.0

        def _accum(
            H_tt_in, H_pt_in, H_pp_in,
            lk_o, lk_fl,
            wf_th, wf_pm, d1_all,
            M_m_tt, M_m_pt, M_m_pp,
            pidx_all, coeff_all,
            b0, rc, p0_o, cnt_o, p0_f_arr, cnt_f_arr,
        ):
            need_o = use_fold_bound or has_marg
            L_o = mat_obs(lk_o, b0, rc, p0_o, cnt_o) if need_o else None
            assert mat_f is not None
            J_c = _build_J_c(pidx_all, coeff_all, b0, rc) if active_pm_scatter else None

            V_th_list = []
            V_pm_list = []
            for f_idx in range(k_folds):
                r0_f = jnp.int32(f_idx * nbins) + b0
                L_fl = mat_f(lk_fl, r0_f, rc, p0_f_arr[f_idx], cnt_f_arr[f_idx])
                if use_fold_bound:
                    assert L_o is not None
                    d1_c = slice_pad_bins(d1_all[f_idx], b0, rc, cb)[:, :, None]
                    L_eff = L_o + d1_c * (L_fl - L_o)
                else:
                    L_eff = L_fl
                wf_c = slice_pad_bins(wf_th[f_idx], b0, rc, cb)
                V_th_list.append(jnp.einsum("bp,bpk->bk", wf_c, L_eff))
                if active_pm_scatter:
                    assert J_c is not None
                    wpm_c = slice_pad_bins(wf_pm[f_idx], b0, rc, cb)
                    V_pm_list.append(jnp.einsum("ibp,bp->bi", J_c, wpm_c))

            V_th_sum = sum(V_th_list[1:], V_th_list[0])
            if debiased:
                acc_tt = V_th_sum.T @ V_th_sum
                for V_k in V_th_list:
                    acc_tt = acc_tt - V_k.T @ V_k
                H_tt_out = H_tt_in + coeff * acc_tt
            else:
                H_tt_out = H_tt_in + V_th_sum.T @ V_th_sum

            if active_pm_scatter:
                V_pm_sum = sum(V_pm_list[1:], V_pm_list[0])
                if debiased:
                    acc_pt = V_pm_sum.T @ V_th_sum
                    acc_pp = V_pm_sum.T @ V_pm_sum
                    for Vp_k, Vt_k in zip(V_pm_list, V_th_list):
                        acc_pt = acc_pt - Vp_k.T @ Vt_k
                        acc_pp = acc_pp - Vp_k.T @ Vp_k
                    H_pt_out = H_pt_in + coeff * acc_pt
                    H_pp_out = H_pp_in + coeff * acc_pp
                else:
                    H_pt_out = H_pt_in + V_pm_sum.T @ V_th_sum
                    H_pp_out = H_pp_in + V_pm_sum.T @ V_pm_sum
            else:
                H_pt_out = H_pt_in
                H_pp_out = H_pp_in

            if has_marg:
                assert L_o is not None
                Mm_c = slice_pad_bins(M_m_tt, b0, rc, cb)
                Um = jnp.einsum("bpq,bqk->bpk", Mm_c, L_o)
                H_tt_out = H_tt_out + Um.reshape((cb * npr, K)).T @ L_o.reshape((cb * npr, K))
                if active_pm_scatter:
                    assert J_c is not None
                    J_2d = J_c.reshape((n_lin, cb * n_pm_procs))
                    Mm_pt_c = slice_pad_bins(M_m_pt, b0, rc, cb)
                    Um_pt = jnp.einsum("bpq,bqk->bpk", Mm_pt_c, L_o)
                    H_pt_out = H_pt_out + J_2d @ Um_pt.reshape((cb * n_pm_procs, K))
                    Mm_pp_c = slice_pad_bins(M_m_pp, b0, rc, cb)
                    Jm = jnp.einsum("ibp,bpq->ibq", J_c, Mm_pp_c)
                    H_pp_out = H_pp_out + Jm.reshape((n_lin, cb * n_pm_procs)) @ J_2d.T
            return H_tt_out, H_pt_out, H_pp_out
    else:
        def _accum(
            H_tt_in, H_pt_in, H_pp_in,
            lk_o,
            w_full_th, wf_th, w_full_pm, wf_pm,
            M_m_tt, M_m_pt, M_m_pp,
            pidx_all, coeff_all,
            b0, rc, p0_o, cnt_o,
        ):
            L_o = mat_obs(lk_o, b0, rc, p0_o, cnt_o)
            J_c = _build_J_c(pidx_all, coeff_all, b0, rc) if active_pm_scatter else None
            if fold_active:
                coeff = (k_folds / (k_folds - 1.0)) if debiased else 1.0
                V_th_list = [
                    jnp.einsum("bp,bpk->bk", slice_pad_bins(wf_th[fi], b0, rc, cb), L_o)
                    for fi in range(k_folds)
                ]
                V_th_sum = sum(V_th_list[1:], V_th_list[0])
                if debiased:
                    acc_tt = V_th_sum.T @ V_th_sum
                    for V_k in V_th_list:
                        acc_tt = acc_tt - V_k.T @ V_k
                    H_tt_out = H_tt_in + coeff * acc_tt
                else:
                    H_tt_out = H_tt_in + V_th_sum.T @ V_th_sum

                if active_pm_scatter:
                    assert J_c is not None
                    V_pm_list = [
                        jnp.einsum("ibp,bp->bi", J_c, slice_pad_bins(wf_pm[fi], b0, rc, cb))
                        for fi in range(k_folds)
                    ]
                    V_pm_sum = sum(V_pm_list[1:], V_pm_list[0])
                    if debiased:
                        acc_pt = V_pm_sum.T @ V_th_sum
                        acc_pp = V_pm_sum.T @ V_pm_sum
                        for Vp_k, Vt_k in zip(V_pm_list, V_th_list):
                            acc_pt = acc_pt - Vp_k.T @ Vt_k
                            acc_pp = acc_pp - Vp_k.T @ Vp_k
                        H_pt_out = H_pt_in + coeff * acc_pt
                        H_pp_out = H_pp_in + coeff * acc_pp
                    else:
                        H_pt_out = H_pt_in + V_pm_sum.T @ V_th_sum
                        H_pp_out = H_pp_in + V_pm_sum.T @ V_pm_sum
                else:
                    H_pt_out = H_pt_in
                    H_pp_out = H_pp_in
            else:
                wf_c = slice_pad_bins(w_full_th, b0, rc, cb)
                V_th = jnp.einsum("bp,bpk->bk", wf_c, L_o)
                H_tt_out = H_tt_in + V_th.T @ V_th
                if active_pm_scatter:
                    assert J_c is not None
                    wpm_c = slice_pad_bins(w_full_pm, b0, rc, cb)
                    V_pm = jnp.einsum("ibp,bp->bi", J_c, wpm_c)
                    H_pt_out = H_pt_in + V_pm.T @ V_th
                    H_pp_out = H_pp_in + V_pm.T @ V_pm
                else:
                    H_pt_out = H_pt_in
                    H_pp_out = H_pp_in

            if has_marg:
                Mm_c = slice_pad_bins(M_m_tt, b0, rc, cb)
                Um = jnp.einsum("bpq,bqk->bpk", Mm_c, L_o)
                H_tt_out = H_tt_out + Um.reshape((cb * npr, K)).T @ L_o.reshape((cb * npr, K))
                if active_pm_scatter:
                    assert J_c is not None
                    J_2d = J_c.reshape((n_lin, cb * n_pm_procs))
                    Mm_pt_c = slice_pad_bins(M_m_pt, b0, rc, cb)
                    Um_pt = jnp.einsum("bpq,bqk->bpk", Mm_pt_c, L_o)
                    H_pt_out = H_pt_out + J_2d @ Um_pt.reshape((cb * n_pm_procs, K))
                    Mm_pp_c = slice_pad_bins(M_m_pp, b0, rc, cb)
                    Jm = jnp.einsum("ibp,bpq->ibq", J_c, Mm_pp_c)
                    H_pp_out = H_pp_out + Jm.reshape((n_lin, cb * n_pm_procs)) @ J_2d.T
            return H_tt_out, H_pt_out, H_pp_out

    entry = (
        wrap(_build_weights),
        wrap(_accum),
        indptr_obs,
        spec_obs,
        indptr_f,
        spec_f,
    )
    fitter._jit_bin_dgemm_fisher_kernels[key] = entry
    return entry


def assemble_fisher_bin_dgemm(
    fitter: Any,
    cache: tuple[Any, ...],
    mt: tuple[Any, ...],
    *,
    debiased: bool,
    return_jax: bool = False,
) -> np.ndarray | jax.Array:
    """Assemble exact [npar, npar] Fisher curvature via rank-1 bin-chunked cuBLAS DGEMM."""
    fold_active = bool(fitter.mcStatDebias == "kfold" and fitter._norm_folds_j is not None)
    k_folds = int(fitter._n_folds) if (fold_active and fitter._n_folds is not None) else 0
    split_lk = bool(fold_active and (fitter._logk_folds_j is not None))
    use_fold_bound = bool(split_lk and fitter.mcstat_fold_bound > 0.0)
    K = fitter.nsyst
    npr = fitter.nproc

    (
        _,
        _,
        _,
        y_full,
        clip_full,
        _,
        _,
        y_f,
        clip_f,
        d1_fb,
        D,
        W_marg,
    ) = cache
    has_marg = bool(
        fitter._mcstat_bb_comp_active and not (debiased and fold_active) and (W_marg.ndim == 3)
    )

    pm_tbl = fitter._get_log_linear_pm_table()
    if pm_tbl is not None:
        covered_mask, lin_idxs_np, lin_idxs_j, pm_procs_j, pidx_j, coeff_j = pm_tbl
        has_lin_pm = True
        n_lin = int(lin_idxs_np.size)
        n_pm_procs = int(pm_procs_j.shape[0])
        max_terms = int(pidx_j.shape[-1])
    else:
        covered_mask = None
        lin_idxs_np = None
        lin_idxs_j = None
        pm_procs_j = None
        pidx_j = jnp.zeros((1,), dtype=jnp.int32)
        coeff_j = jnp.zeros((1,), dtype=fitter.dtype)
        has_lin_pm = False
        n_lin = 0
        n_pm_procs = 0
        max_terms = 0

    pm_bytes_per_bin = (
        n_lin * n_pm_procs * 8 * 2 + n_lin * 8 * (k_folds + 2 if fold_active else 2)
    ) if (has_lin_pm and n_pm_procs > 0) else 0
    bytes_per_bin = max(8, int(npr * K * 8 * (3 if split_lk else 2)) + pm_bytes_per_bin)
    cb = _vd.choose_fold_chunk_size_safe(fitter.nbins, bytes_per_bin, 768 * 1024 * 1024, 3072)

    build_w, accum_fn, indptr_obs, spec_obs, indptr_f, spec_f = fitter._get_bin_dgemm_fisher_kernels(
        fold_active=fold_active,
        k_folds=k_folds,
        split_lk=split_lk,
        use_fold_bound=use_fold_bound,
        debiased=debiased,
        has_marg=has_marg,
        cb=cb,
        has_lin_pm=has_lin_pm,
        n_lin=n_lin,
        n_pm_procs=n_pm_procs,
        max_terms=max_terms,
        pm_procs_j=pm_procs_j,
    )

    w_full_th, w_f_th, w_full_pm, w_f_pm, M_m_tt, M_m_pt, M_m_pp = build_w(
        y_full, clip_full, y_f, clip_f, D, W_marg
    )

    lk_obs = mt[1]
    lk_f = mt[3]
    H_tt = jnp.zeros((K, K), dtype=fitter.dtype)
    H_pt = (
        jnp.zeros((n_lin, K), dtype=fitter.dtype)
        if has_lin_pm
        else jnp.zeros((1,), dtype=fitter.dtype)
    )
    H_pp = (
        jnp.zeros((n_lin, n_lin), dtype=fitter.dtype)
        if has_lin_pm
        else jnp.zeros((1,), dtype=fitter.dtype)
    )

    if fold_active and split_lk:
        for b0 in range(0, fitter.nbins, cb):
            rc = min(cb, fitter.nbins - b0)
            p0_o, cnt_o = fitter._chunk_sparse_ptrs(indptr_obs, spec_obs, b0, rc)
            p0_fl = []
            cnt_fl = []
            for f_idx in range(k_folds):
                pf, cf = fitter._chunk_sparse_ptrs(indptr_f, spec_f, f_idx * fitter.nbins + b0, rc)
                p0_fl.append(pf)
                cnt_fl.append(cf)
            H_tt, H_pt, H_pp = accum_fn(
                H_tt, H_pt, H_pp,
                lk_obs, lk_f,
                w_f_th, w_f_pm, d1_fb,
                M_m_tt, M_m_pt, M_m_pp,
                pidx_j, coeff_j,
                jnp.int32(b0), jnp.int32(rc), p0_o, cnt_o,
                jnp.stack(p0_fl, axis=0), jnp.stack(cnt_fl, axis=0),
            )
    else:
        for b0 in range(0, fitter.nbins, cb):
            rc = min(cb, fitter.nbins - b0)
            p0_o, cnt_o = fitter._chunk_sparse_ptrs(indptr_obs, spec_obs, b0, rc)
            H_tt, H_pt, H_pp = accum_fn(
                H_tt, H_pt, H_pp,
                lk_obs,
                w_full_th, w_f_th, w_full_pm, w_f_pm,
                M_m_tt, M_m_pt, M_m_pp,
                pidx_j, coeff_j,
                jnp.int32(b0), jnp.int32(rc), p0_o, cnt_o,
            )

    H_tt = H_tt + jnp.diag(fitter.cw[fitter.nparams :])
    if has_lin_pm:
        assert lin_idxs_j is not None
        H_pp = H_pp + jnp.diag(fitter.cw[lin_idxs_j])

    active_pm = np.where((~fitter.frozen_mask) & (np.arange(fitter.npar) < fitter.nparams))[0]
    need_pm_hvp = bool(
        active_pm.size > 0
        and (covered_mask is None or np.any(~covered_mask[active_pm]))
    )
    pm_chunk = (
        fitter._get_linearized_fisher_kernels(debiased=debiased)[1]
        if need_pm_hvp
        else None
    )
    return fitter._finalize_bin_dgemm_matrix(
        H_tt,
        pm_chunk,
        cache,
        mt,
        H_pt=H_pt if has_lin_pm else None,
        H_pp=H_pp if has_lin_pm else None,
        lin_param_idxs=lin_idxs_np,
        covered_pm_mask=covered_mask,
        return_jax=return_jax,
    )


def assemble_split_meat_bin_dgemm(
    fitter: Any,
    cache: tuple[Any, ...],
    mt: tuple[Any, ...],
) -> np.ndarray:
    """Assemble exact [npar, npar] k-fold split-contrast meat via bin-chunked cuBLAS DGEMM."""
    assert fitter._n_folds is not None
    k_folds = int(fitter._n_folds)
    split_lk = fitter._logk_folds_j is not None
    use_fold_bound = bool(split_lk and fitter.mcstat_fold_bound > 0.0)
    K = fitter.nsyst
    npr = fitter.nproc
    knpr = k_folds * npr

    bytes_per_bin = max(8, int(knpr * K * 8 * 3))
    cb = _vd.choose_fold_chunk_size_safe(fitter.nbins, bytes_per_bin, 768 * 1024 * 1024, 1024)

    mat_obs, indptr_obs, spec_obs = fitter._make_bin_chunk_materializer(is_folds=False, cb=cb)
    mat_f, indptr_f, spec_f = (
        fitter._make_bin_chunk_materializer(is_folds=True, cb=cb)
        if split_lk
        else (None, None, None)
    )

    (
        _,
        _,
        d1_fb,
        clip_f,
        _,
        S,
        F0,
        Fmean,
        v,
        inv_vsum,
        g_f0,
        W_A0,
        W_B0,
        g_fm,
        W_Am,
        W_Bm,
    ) = cache

    @jax.jit
    def _build_M_split():
        # Compute exact per-bin [nbins, k*nproc, k*nproc] operator in k*nproc vectorized passes
        def _one_basis(e_flat):
            # e_flat: (k*nproc,) -> (k, 1, nproc)
            e_3d = e_flat.reshape((k_folds, 1, npr))
            dS = S * clip_f * e_3d

            def _x_T(F_, g_f, WA, WB):
                dy_h = split_halves(F_ * dS)
                d2_A = jnp.einsum("bpq,bq->bp", WA, dy_h[0])
                d2_B = jnp.einsum("bpq,bq->bp", WB, dy_h[1])
                d2_f = fitter._split_halves_transpose(d2_A, d2_B, k_folds)
                return g_f * dS + S * d2_f

            def _cov_apply(u):
                vu = jnp.sum(v * u, axis=0, keepdims=True)
                return v * u - v * (vu * inv_vsum)

            def _q_S(F_, g_f, WA, WB, w):
                dy_h = split_halves(S * w)
                d2_A = jnp.einsum("bpq,bq->bp", WA, dy_h[0])
                d2_B = jnp.einsum("bpq,bq->bp", WB, dy_h[1])
                d2_f = fitter._split_halves_transpose(d2_A, d2_B, k_folds)
                return g_f * w + F_ * d2_f

            u_z = _x_T(F0, g_f0, W_A0, W_B0)
            u_0 = _x_T(Fmean, g_fm, W_Am, W_Bm)
            wl = _cov_apply(u_0)
            wq = _cov_apply(u_z - u_0)
            w_m = wl - 0.5 * wq
            w_0 = 0.5 * wq
            q_S = _q_S(Fmean, g_fm, W_Am, W_Bm, w_m) + _q_S(F0, g_f0, W_A0, W_B0, w_0)
            out_3d = q_S * S * clip_f  # (k, nbins, nproc)
            return jnp.transpose(out_3d, (1, 0, 2)).reshape((fitter.nbins, knpr))

        cols = jax.vmap(_one_basis, in_axes=0)(jnp.eye(knpr, dtype=fitter.dtype))
        return jnp.transpose(cols, (1, 2, 0))  # (nbins, knpr, knpr)

    M_split_all = _build_M_split()

    @jax.jit
    def _accum_split(H_in, lk_o, lk_fl, M_all, d1_all, b0, rc, p0_o, cnt_o, p0_f_arr, cnt_f_arr):
        L_o = mat_obs(lk_o, b0, rc, p0_o, cnt_o) if ((not split_lk) or use_fold_bound) else None
        L_list = []
        for f_idx in range(k_folds):
            if split_lk:
                assert mat_f is not None
                r0_f = jnp.int32(f_idx * fitter.nbins) + b0
                L_fl = mat_f(lk_fl, r0_f, rc, p0_f_arr[f_idx], cnt_f_arr[f_idx])
                if use_fold_bound:
                    assert L_o is not None
                    d1_c = slice_pad_bins(d1_all[f_idx], b0, rc, cb)[:, :, None]
                    L_list.append(L_o + d1_c * (L_fl - L_o))
                else:
                    L_list.append(L_fl)
            else:
                assert L_o is not None
                L_list.append(L_o)
        L_all = jnp.concatenate(L_list, axis=1)  # (cb, k*nproc, K)
        M_c = slice_pad_bins(M_all, b0, rc, cb)
        U_c = jnp.einsum("bmn,bnk->bmk", M_c, L_all)
        return H_in + U_c.reshape((cb * knpr, K)).T @ L_all.reshape((cb * knpr, K))

    lk_obs = mt[1]
    lk_f = mt[3]
    H_tt = jnp.zeros((K, K), dtype=fitter.dtype)
    for b0 in range(0, fitter.nbins, cb):
        rc = min(cb, fitter.nbins - b0)
        p0_o, cnt_o = fitter._chunk_sparse_ptrs(indptr_obs, spec_obs, b0, rc)
        p0_fl = []
        cnt_fl = []
        for f_idx in range(k_folds):
            if split_lk:
                pf, cf = fitter._chunk_sparse_ptrs(indptr_f, spec_f, f_idx * fitter.nbins + b0, rc)
            else:
                pf = jnp.zeros((npr,), dtype=jnp.int32)
                cf = jnp.zeros((npr,), dtype=jnp.int32)
            p0_fl.append(pf)
            cnt_fl.append(cf)
        H_tt = _accum_split(
            H_tt, lk_obs, lk_f, M_split_all, d1_fb,
            jnp.int32(b0), jnp.int32(rc), p0_o, cnt_o,
            jnp.stack(p0_fl, axis=0), jnp.stack(cnt_fl, axis=0),
        )

    pm_chunk = fitter._get_linearized_split_meat_kernels()[1] if fitter.nparams > 0 else None
    return fitter._finalize_bin_dgemm_matrix(H_tt, pm_chunk, cache, mt, extra_factor=1.3)
