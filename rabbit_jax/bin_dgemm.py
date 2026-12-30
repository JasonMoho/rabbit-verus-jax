"""Bin-chunked cuBLAS FP64 DGEMM Hessian, Fisher, and k-fold split-meat assembly engine.

Extracted from ``rabbit_jax.fitter`` to keep ``JaxFitter`` modular while preserving
100% API compatibility via thin delegate methods on ``JaxFitter``.

Performance architecture (exact algebraic parity <= 1e-13 vs dense reference):
  1. Block-partitioned dense/sparse ``K`` column assembly for ``HybridLogk``:
     partitions systematic columns into global-dense ``D`` (``K_d``) and purely-sparse
     ``S`` (``K_s``), adaptively chooses a Verus-budgeted chunk size ``cb`` to preserve
     sparse locality, compacts only chunk-active sparse columns (``cap_s << K_s``), and
     assembles the symmetric block matrix ``H = [[H_dd, H_ds], [H_ds^T, H_ss]]`` without
     densifying inactive sparse columns or computing the redundant lower ``H_sd`` block.
  2. Symmetric half-triangle (row-strip upper-triangle) DGEMM accumulation for large
     symmetric blocks (``>= 512`` columns), eliminating ~44% redundant lower-triangle
     FLOPs while preserving peak cuBLAS/BLAS contiguous matmul width.
  3. Hoisted, shape-keyed JIT kernels with log-linear ``ParamModel`` fusion across all
     three engines: observed/k-fold Hessian, Fisher curvature, and k-fold split-meat.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp
import numpy as np

from . import _verified_dispatch as _vd
from .hybrid_logk import (
    HybridLogkSpec,
    compute_chunk_sparse_caps,
    materialize_hybrid_bin_chunk,
    materialize_hybrid_bin_chunk_split,
)
from .mcstat import split_halves


def _is_oom_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return (
        "RESOURCE_EXHAUSTED" in msg
        or "OUT OF MEMORY" in msg
        or "CUDA_ERROR_OUT_OF_MEMORY" in msg
    )


# ---------------------------------------------------------------------------
# Symmetric half-triangle (upper row-strip) DGEMM helpers
# ---------------------------------------------------------------------------


def _sym_upper_tiles(
    n_cols: int, *, min_tile: int = 256, max_tiles: int = 12
) -> tuple[tuple[int, int], ...]:
    """Return contiguous row-strip tiles for upper-triangle symmetric ``U^T @ L``.

    Returns an empty tuple when ``n_cols < 2 * min_tile`` so small matrices execute
    as a single contiguous BLAS call with zero slicing overhead.
    """
    n = int(n_cols)
    if n < 2 * min_tile:
        return ()
    n_tiles = min(max_tiles, max(2, n // min_tile))
    edges = [int((i * n) // n_tiles) for i in range(n_tiles + 1)]
    return tuple((edges[i], edges[i + 1]) for i in range(n_tiles))


def _sym_upper_matmul_update(
    H_acc: jax.Array,
    U: jax.Array,
    L: jax.Array,
    tiles: tuple[tuple[int, int], ...],
    *,
    scale: float = 1.0,
) -> jax.Array:
    """Accumulate ``scale * (U^T @ L)`` into the upper block-triangle of ``H_acc``.

    Uses ``T`` wide contiguous matmuls ``U[:, s_i:e_i].T @ L[:, s_i:N]`` (FLOPs
    fraction ``(T + 1) / (2T)``) instead of a full ``N x N`` asymmetric DGEMM.
    Call ``_mirror_upper_tiles`` once after accumulation finishes.
    """
    if not tiles:
        prod = U.T @ L
        return H_acc + (prod if scale == 1.0 else (scale * prod))
    n_cols = int(U.shape[1])
    for s_i, e_i in tiles:
        blk = U[:, s_i:e_i].T @ L[:, s_i:n_cols]
        H_acc = H_acc.at[s_i:e_i, s_i:n_cols].add(blk if scale == 1.0 else (scale * blk))
    return H_acc


def _mirror_upper_tiles(H: jax.Array, tiles: tuple[tuple[int, int], ...]) -> jax.Array:
    """Mirror upper block-triangle into lower triangle and symmetrize diagonal blocks."""
    if not tiles:
        return H
    n = int(H.shape[0])
    for s_i, e_i in tiles:
        if e_i < n:
            H = H.at[e_i:n, s_i:e_i].set(H[s_i:e_i, e_i:n].T)
        d_blk = H[s_i:e_i, s_i:e_i]
        H = H.at[s_i:e_i, s_i:e_i].set(0.5 * (d_blk + d_blk.T))
    return H


# ---------------------------------------------------------------------------
# Block-partitioned dense/sparse K-column planner for HybridLogk
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _HybridKPartitionPlan:
    """Precomputed exact dense/sparse ``K`` column partition and per-chunk active sparse maps."""

    cb: int
    k_total: int
    k_d: int
    k_s: int
    cap_s: int
    d_cols_j: jax.Array
    s_cols_j: jax.Array
    col_to_d_j: jax.Array
    obs_dense_local_idxs: tuple[jax.Array, ...]
    f_dense_local_idxs: Optional[tuple[jax.Array, ...]]
    has_d_sparse_obs: bool
    has_d_sparse_f: bool
    # Per-chunk (b0, rc, inv_s_map_j, act_s_local_j)
    chunks: tuple[tuple[int, int, jax.Array, jax.Array], ...]


def _collect_chunk_active_sparse_cols(
    *,
    nbins: int,
    nproc: int,
    cb: int,
    k_s: int,
    col_to_s: np.ndarray,
    indptr_obs: np.ndarray,
    s_idx_obs_h: np.ndarray,
    has_sp_obs: bool,
    split_lk: bool,
    k_folds: int,
    indptr_f: Optional[np.ndarray],
    s_idx_f_h: np.ndarray,
    has_sp_f: bool,
) -> tuple[list[tuple[int, int, np.ndarray]], int]:
    """Compute sorted unique local sparse-only column indices active in each bin chunk."""
    nr_f = k_folds * nbins if split_lk else 0
    chunk_lists: list[tuple[int, int, np.ndarray]] = []
    cap_s = 0
    for b0 in range(0, nbins, cb):
        rc = min(cb, nbins - b0)
        parts: list[np.ndarray] = []
        if has_sp_obs and s_idx_obs_h.size > 0:
            for p in range(nproc):
                base = p * nbins
                a = int(indptr_obs[base + b0])
                b = int(indptr_obs[base + b0 + rc])
                if b > a:
                    parts.append(s_idx_obs_h[a:b])
        if split_lk and has_sp_f and indptr_f is not None and s_idx_f_h.size > 0:
            for p in range(nproc):
                base_p = p * nr_f
                for f_idx in range(k_folds):
                    a = int(indptr_f[base_p + f_idx * nbins + b0])
                    b = int(indptr_f[base_p + f_idx * nbins + b0 + rc])
                    if b > a:
                        parts.append(s_idx_f_h[a:b])
        if parts:
            raw = parts[0] if len(parts) == 1 else np.concatenate(parts)
            mapped = col_to_s[raw]
            mapped = mapped[mapped < k_s]
            act = np.unique(mapped).astype(np.int32) if mapped.size > 0 else np.zeros((0,), dtype=np.int32)
        else:
            act = np.zeros((0,), dtype=np.int32)
        if act.size > cap_s:
            cap_s = int(act.size)
        chunk_lists.append((b0, rc, act))
    return chunk_lists, cap_s


def _get_hybrid_k_partition_plan(
    fitter: Any,
    lk_obs: Any,
    lk_f: Any,
    *,
    split_lk: bool,
    k_folds: int,
    cb_max: int,
) -> Optional[_HybridKPartitionPlan]:
    """Build and cache an exact dense/sparse ``K`` partition plan when ``HybridLogk`` benefits.

    Returns ``None`` if ``logk`` is not stored as ``HybridLogk`` or if sparse compaction
    would not meaningfully reduce active column width (falling back to full-``K`` symmetric
    half-triangle DGEMM).
    """
    spec_obs: Optional[HybridLogkSpec] = getattr(fitter, "_logk_hybrid_spec", None)
    indptr_obs: Optional[np.ndarray] = getattr(fitter, "_logk_obs_indptr_h", None)
    spec_f: Optional[HybridLogkSpec] = getattr(fitter, "_logk_folds_hybrid_spec", None) if split_lk else None
    indptr_f: Optional[np.ndarray] = getattr(fitter, "_logk_folds_indptr_h", None) if split_lk else None

    if spec_obs is None or indptr_obs is None:
        return None
    if split_lk and (spec_f is None or indptr_f is None):
        return None

    K = int(fitter.nsyst)
    if spec_obs.k_dim != K or (split_lk and spec_f is not None and spec_f.k_dim != K):
        return None
    if K <= 0:
        return None

    cache = getattr(fitter, "_bin_dgemm_k_partition_cache", None)
    if cache is None:
        cache = {}
        fitter._bin_dgemm_k_partition_cache = cache

    key = (bool(split_lk), int(k_folds), int(cb_max))
    if key in cache:
        return cache[key]

    nbins = int(fitter.nbins)
    nproc = int(fitter.nproc)

    # 1. Global-dense column union D across all processes (and folds if split_lk)
    dense_mask = np.zeros((K,), dtype=bool)
    obs_dense_np = [np.asarray(idx_j, dtype=np.int32) for idx_j in lk_obs[1]]
    for arr in obs_dense_np:
        if arr.size > 0:
            dense_mask[arr] = True
    f_dense_np: list[np.ndarray] = []
    if split_lk and lk_f is not None:
        f_dense_np = [np.asarray(idx_j, dtype=np.int32) for idx_j in lk_f[1]]
        for arr in f_dense_np:
            if arr.size > 0:
                dense_mask[arr] = True

    dense_cols = np.flatnonzero(dense_mask).astype(np.int32)
    k_d = int(dense_cols.size)
    col_to_d = np.full((K,), k_d, dtype=np.int32)
    if k_d > 0:
        col_to_d[dense_cols] = np.arange(k_d, dtype=np.int32)

    # 2. Purely-sparse column set S = active sparse columns disjoint from D
    s_idx_obs_h = np.asarray(lk_obs[3], dtype=np.int32) if spec_obs.has_sparse else np.zeros((0,), dtype=np.int32)
    s_idx_f_h = (
        np.asarray(lk_f[3], dtype=np.int32)
        if (split_lk and spec_f is not None and spec_f.has_sparse and lk_f is not None)
        else np.zeros((0,), dtype=np.int32)
    )

    sparse_mask = np.zeros((K,), dtype=bool)
    has_d_sparse_obs = False
    if s_idx_obs_h.size > 0:
        sparse_mask[s_idx_obs_h] = True
        if k_d > 0:
            has_d_sparse_obs = bool(np.any(dense_mask[s_idx_obs_h]))
    has_d_sparse_f = False
    if s_idx_f_h.size > 0:
        sparse_mask[s_idx_f_h] = True
        if k_d > 0:
            has_d_sparse_f = bool(np.any(dense_mask[s_idx_f_h]))

    sparse_mask &= ~dense_mask
    sparse_cols = np.flatnonzero(sparse_mask).astype(np.int32)
    k_s = int(sparse_cols.size)
    col_to_s = np.full((K,), k_s, dtype=np.int32)
    if k_s > 0:
        col_to_s[sparse_cols] = np.arange(k_s, dtype=np.int32)

    # 3. Adaptively pick cb <= cb_max (strictly honoring Verus VRAM budget) to minimize
    #    chunk-active sparse width cap_s while keeping BLAS rows cb * nproc >= 256.
    best_cb = int(cb_max)
    best_chunks: list[tuple[int, int, np.ndarray]] = []
    best_cap_s = 0
    if k_s > 0:
        min_cb = max(16, (256 + nproc - 1) // max(1, nproc))
        cands: list[int] = [int(cb_max)]
        cur = int(cb_max)
        while cur >= 2 * min_cb:
            nxt = cur // 2
            n_ch = (nbins + nxt - 1) // nxt
            if n_ch > 64:
                break
            cands.append(nxt)
            cur = nxt

        best_cost = float("inf")
        for cb_cand in cands:
            ch_list, cap_cand = _collect_chunk_active_sparse_cols(
                nbins=nbins,
                nproc=nproc,
                cb=cb_cand,
                k_s=k_s,
                col_to_s=col_to_s,
                indptr_obs=indptr_obs,
                s_idx_obs_h=s_idx_obs_h,
                has_sp_obs=spec_obs.has_sparse,
                split_lk=split_lk,
                k_folds=k_folds,
                indptr_f=indptr_f,
                s_idx_f_h=s_idx_f_h,
                has_sp_f=(spec_f.has_sparse if spec_f is not None else False),
            )
            n_ch = len(ch_list)
            eff_k2 = 0.55 * k_d * k_d + 2.0 * k_d * cap_cand + 0.65 * cap_cand * cap_cand
            cost = eff_k2 * (1.0 + 0.02 * n_ch)
            if cost < best_cost:
                best_cost = cost
                best_cb = cb_cand
                best_chunks = ch_list
                best_cap_s = cap_cand
    else:
        for b0 in range(0, nbins, best_cb):
            rc = min(best_cb, nbins - b0)
            best_chunks.append((b0, rc, np.zeros((0,), dtype=np.int32)))

    # Only activate split path when active width (k_d + cap_s) is strictly smaller than 0.85 * K.
    if (k_d + best_cap_s) >= int(0.85 * K):
        cache[key] = None
        return None

    obs_dense_local_idxs = tuple(
        jnp.asarray(col_to_d[arr], dtype=jnp.int32) for arr in obs_dense_np
    )
    f_dense_local_idxs = (
        tuple(jnp.asarray(col_to_d[arr], dtype=jnp.int32) for arr in f_dense_np)
        if split_lk
        else None
    )

    chunks_dev: list[tuple[int, int, jax.Array, jax.Array]] = []
    for b0, rc, act_local in best_chunks:
        inv_map = np.full((K,), best_cap_s, dtype=np.int32)
        act_padded = np.full((best_cap_s,), k_s, dtype=np.int32)
        if act_local.size > 0:
            slots = np.arange(act_local.size, dtype=np.int32)
            inv_map[sparse_cols[act_local]] = slots
            act_padded[: act_local.size] = act_local
        chunks_dev.append(
            (
                int(b0),
                int(rc),
                jnp.asarray(inv_map, dtype=jnp.int32),
                jnp.asarray(act_padded, dtype=jnp.int32),
            )
        )

    plan = _HybridKPartitionPlan(
        cb=int(best_cb),
        k_total=K,
        k_d=k_d,
        k_s=k_s,
        cap_s=int(best_cap_s),
        d_cols_j=jnp.asarray(dense_cols, dtype=jnp.int32),
        s_cols_j=jnp.asarray(sparse_cols, dtype=jnp.int32),
        col_to_d_j=jnp.asarray(col_to_d, dtype=jnp.int32),
        obs_dense_local_idxs=obs_dense_local_idxs,
        f_dense_local_idxs=f_dense_local_idxs,
        has_d_sparse_obs=has_d_sparse_obs,
        has_d_sparse_f=has_d_sparse_f,
        chunks=tuple(chunks_dev),
    )
    cache[key] = plan
    return plan


# ---------------------------------------------------------------------------
# Eligibility, materializers, PM table, and matrix finalization
# ---------------------------------------------------------------------------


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
        and (not getattr(fitter, "regularizers", None))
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


def _make_split_bin_chunk_materializer(
    fitter: Any,
    plan: _HybridKPartitionPlan,
    *,
    is_folds: bool,
) -> tuple[Callable[..., tuple[jax.Array, jax.Array]], np.ndarray, HybridLogkSpec]:
    """Build a single-compilation split `(L_d, L_s)` materializer for ``HybridLogk``."""
    if is_folds:
        spec = fitter._logk_folds_hybrid_spec
        indptr_h = fitter._logk_folds_indptr_h
        assert plan.f_dense_local_idxs is not None
        dense_local_idxs = plan.f_dense_local_idxs
        has_d_sparse = plan.has_d_sparse_f
    else:
        spec = fitter._logk_hybrid_spec
        indptr_h = fitter._logk_obs_indptr_h
        dense_local_idxs = plan.obs_dense_local_idxs
        has_d_sparse = plan.has_d_sparse_obs

    assert spec is not None and indptr_h is not None
    cb = plan.cb
    caps = compute_chunk_sparse_caps(indptr_h, spec, cb)

    def _mat_split(lk_buf, r0, rc, p0, cnt, inv_s_map):
        return materialize_hybrid_bin_chunk_split(
            lk_buf,
            spec,
            r0,
            rc,
            p0,
            cnt,
            inv_s_map,
            cb=cb,
            caps_per_proc=caps,
            k_d=plan.k_d,
            cap_s=plan.cap_s,
            dense_local_idxs=dense_local_idxs,
            col_to_d=plan.col_to_d_j,
            has_d_sparse=has_d_sparse,
        )

    return _mat_split, indptr_h, spec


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


def _make_finalize_split_fn(
    plan: _HybridKPartitionPlan,
    *,
    dtype: Any,
    has_lin_pm: bool,
    n_lin: int,
    tiles_d: tuple[tuple[int, int], ...],
) -> Callable[..., tuple[jax.Array, jax.Array]]:
    """Build JIT-traceable block-assembly finalizer mapping ``(H_dd, H_ds, H_ss) -> H_tt``."""
    K = plan.k_total
    k_d = plan.k_d
    k_s = plan.k_s
    d_cols_j = plan.d_cols_j
    s_cols_j = plan.s_cols_j

    def _finalize(
        H_dd: jax.Array,
        H_ds: jax.Array,
        H_ss: jax.Array,
        H_pt_d: jax.Array,
        H_pt_s: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        H_tt = jnp.zeros((K, K), dtype=dtype)
        if k_d > 0:
            H_dd_full = _mirror_upper_tiles(H_dd, tiles_d)
            H_tt = H_tt.at[d_cols_j[:, None], d_cols_j[None, :]].set(H_dd_full)
        if k_s > 0:
            H_ss_sym = 0.5 * (H_ss + H_ss.T)
            H_tt = H_tt.at[s_cols_j[:, None], s_cols_j[None, :]].set(H_ss_sym)
        if k_d > 0 and k_s > 0:
            H_tt = H_tt.at[d_cols_j[:, None], s_cols_j[None, :]].set(H_ds)
            H_tt = H_tt.at[s_cols_j[:, None], d_cols_j[None, :]].set(H_ds.T)
        if has_lin_pm:
            H_pt = jnp.zeros((n_lin, K), dtype=dtype)
            if k_d > 0:
                H_pt = H_pt.at[:, d_cols_j].set(H_pt_d)
            if k_s > 0:
                H_pt = H_pt.at[:, s_cols_j].set(H_pt_s)
        else:
            H_pt = jnp.zeros((1,), dtype=dtype)
        return H_tt, H_pt

    return _finalize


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


# ---------------------------------------------------------------------------
# 1. Observed / k-fold Hessian bin-DGEMM engine
# ---------------------------------------------------------------------------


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
    plan: Optional[_HybridKPartitionPlan] = None,
) -> tuple[Any, ...]:
    use_split_k = plan is not None
    k_d = plan.k_d if plan is not None else 0
    k_s = plan.k_s if plan is not None else 0
    cap_s = plan.cap_s if plan is not None else 0
    key = (
        bool(kfold_on),
        bool(split_lk),
        bool(use_fold_bound),
        int(cb),
        bool(has_lin_pm),
        int(n_lin),
        int(n_pm_procs),
        int(max_terms),
        bool(use_split_k),
        int(k_d),
        int(k_s),
        int(cap_s),
    )
    cached = fitter._jit_bin_dgemm_hess_kernels.get(key)
    if cached is not None:
        return cached

    use_jit = bool(getattr(fitter.options, "jitCompile", True))
    wrap = jax.jit if use_jit else (lambda fn: fn)
    wrap_donate_split = (
        (lambda fn: jax.jit(fn, donate_argnums=(0, 1, 2, 3, 4, 5)))
        if use_jit
        else (lambda fn: fn)
    )
    wrap_donate_full = (
        (lambda fn: jax.jit(fn, donate_argnums=(0, 1, 2)))
        if use_jit
        else (lambda fn: fn)
    )
    K = fitter.nsyst
    npr = fitter.nproc
    nbins = fitter.nbins
    dtype = fitter.dtype
    eye_p = jnp.eye(npr, dtype=dtype)
    active_pm_scatter = bool(has_lin_pm and n_pm_procs > 0 and max_terms > 0)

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

    if use_split_k:
        assert plan is not None
        mat_obs_sp, indptr_obs, spec_obs = _make_split_bin_chunk_materializer(
            fitter, plan, is_folds=False
        )
        if split_lk:
            mat_f_sp, indptr_f, spec_f = _make_split_bin_chunk_materializer(
                fitter, plan, is_folds=True
            )
        else:
            mat_f_sp, indptr_f, spec_f = None, None, None

        tiles_d = _sym_upper_tiles(k_d)
        tiles_s = _sym_upper_tiles(cap_s)
        finalize_fn = wrap(
            _make_finalize_split_fn(
                plan, dtype=dtype, has_lin_pm=has_lin_pm, n_lin=n_lin, tiles_d=tiles_d
            )
        )

        if kfold_on and split_lk:
            def _accum_split_k(
                H_dd_in, H_ds_in, H_ss_in, H_pt_d_in, H_pt_s_in, H_pp_in,
                lk_obs, lk_f,
                M_full_tt_all, M_f_tt_all, M_full_pt_all, M_f_pt_all, M_pp_all,
                d1_all, d2_all, pidx_all, coeff_all,
                b0, rc, p0_o, cnt_o, p0_f0, cnt_f0, p0_f1, cnt_f1,
                inv_s_map, act_s_local,
            ):
                Ld_full, Ls_full = mat_obs_sp(lk_obs, b0, rc, p0_o, cnt_o, inv_s_map)
                M_fc = slice_pad_bins(M_full_tt_all, b0, rc, cb)
                assert mat_f_sp is not None

                H_dd_out = H_dd_in
                H_ds_c = jnp.zeros((k_d, cap_s), dtype=dtype) if (k_d > 0 and cap_s > 0) else None
                H_ss_c = jnp.zeros((cap_s, cap_s), dtype=dtype) if cap_s > 0 else None

                if use_fold_bound:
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

                    Ud_full = jnp.einsum("bpq,bqk->bpk", A_ff, Ld_full) if k_d > 0 else None
                    Us_full = jnp.einsum("bpq,bqk->bpk", A_ff, Ls_full) if cap_s > 0 else None

                    if active_pm_scatter:
                        M_fpt_c = slice_pad_bins(M_full_pt_all, b0, rc, cb)
                        M_0pt_c = slice_pad_bins(M_f_pt_all[0], b0, rc, cb)
                        M_1pt_c = slice_pad_bins(M_f_pt_all[1], b0, rc, cb)
                        M_pt_full_eff = (
                            M_fpt_c
                            + M_0pt_c * a_0[:, None, :]
                            + M_1pt_c * a_1[:, None, :]
                        )
                        Upt_d = jnp.einsum("bpq,bqk->bpk", M_pt_full_eff, Ld_full) if k_d > 0 else None
                        Upt_s = jnp.einsum("bpq,bqk->bpk", M_pt_full_eff, Ls_full) if cap_s > 0 else None
                        M_kpt_list = (M_0pt_c * b_0[:, None, :], M_1pt_c * b_1[:, None, :])
                    else:
                        Upt_d = None
                        Upt_s = None
                        M_kpt_list = (None, None)

                    for f_idx, (pf, cf, A_fk, A_kk) in enumerate((
                        (p0_f0, cnt_f0, A_f0, A_00),
                        (p0_f1, cnt_f1, A_f1, A_11),
                    )):
                        r0_f = jnp.int32(f_idx * nbins) + b0
                        Ld_f, Ls_f = mat_f_sp(lk_f, r0_f, rc, pf, cf, inv_s_map)
                        if k_d > 0:
                            assert Ud_full is not None
                            Ud_full = Ud_full + jnp.einsum("bpq,bqk->bpk", A_fk, Ld_f)
                            Ud_k = (
                                jnp.einsum("bqp,bqk->bpk", A_fk, Ld_full)
                                + jnp.einsum("bpq,bqk->bpk", A_kk, Ld_f)
                            )
                            Ud_k_2d = Ud_k.reshape((cb * npr, k_d))
                            Ld_f_2d = Ld_f.reshape((cb * npr, k_d))
                            H_dd_out = _sym_upper_matmul_update(H_dd_out, Ud_k_2d, Ld_f_2d, tiles_d)
                            if cap_s > 0:
                                assert H_ds_c is not None
                                H_ds_c = H_ds_c + Ud_k_2d.T @ Ls_f.reshape((cb * npr, cap_s))
                        if cap_s > 0:
                            assert Us_full is not None and H_ss_c is not None
                            Us_full = Us_full + jnp.einsum("bpq,bqk->bpk", A_fk, Ls_f)
                            Us_k = (
                                jnp.einsum("bqp,bqk->bpk", A_fk, Ls_full)
                                + jnp.einsum("bpq,bqk->bpk", A_kk, Ls_f)
                            )
                            H_ss_c = _sym_upper_matmul_update(
                                H_ss_c,
                                Us_k.reshape((cb * npr, cap_s)),
                                Ls_f.reshape((cb * npr, cap_s)),
                                tiles_s,
                            )
                        if active_pm_scatter:
                            M_kpt_eff = M_kpt_list[f_idx]
                            assert M_kpt_eff is not None
                            if k_d > 0:
                                assert Upt_d is not None
                                Upt_d = Upt_d + jnp.einsum("bpq,bqk->bpk", M_kpt_eff, Ld_f)
                            if cap_s > 0:
                                assert Upt_s is not None
                                Upt_s = Upt_s + jnp.einsum("bpq,bqk->bpk", M_kpt_eff, Ls_f)

                    if k_d > 0:
                        assert Ud_full is not None
                        Ud_full_2d = Ud_full.reshape((cb * npr, k_d))
                        Ld_full_2d = Ld_full.reshape((cb * npr, k_d))
                        H_dd_out = _sym_upper_matmul_update(H_dd_out, Ud_full_2d, Ld_full_2d, tiles_d)
                        if cap_s > 0:
                            assert H_ds_c is not None
                            H_ds_c = H_ds_c + Ud_full_2d.T @ Ls_full.reshape((cb * npr, cap_s))
                    if cap_s > 0:
                        assert Us_full is not None and H_ss_c is not None
                        H_ss_c = _sym_upper_matmul_update(
                            H_ss_c,
                            Us_full.reshape((cb * npr, cap_s)),
                            Ls_full.reshape((cb * npr, cap_s)),
                            tiles_s,
                        )
                else:
                    if k_d > 0:
                        Ud_full_2d = jnp.einsum("bpq,bqk->bpk", M_fc, Ld_full).reshape((cb * npr, k_d))
                        H_dd_out = _sym_upper_matmul_update(
                            H_dd_out, Ud_full_2d, Ld_full.reshape((cb * npr, k_d)), tiles_d
                        )
                        if cap_s > 0:
                            assert H_ds_c is not None
                            H_ds_c = H_ds_c + Ud_full_2d.T @ Ls_full.reshape((cb * npr, cap_s))
                    if cap_s > 0:
                        assert H_ss_c is not None
                        Us_full_2d = jnp.einsum("bpq,bqk->bpk", M_fc, Ls_full).reshape((cb * npr, cap_s))
                        H_ss_c = _sym_upper_matmul_update(
                            H_ss_c, Us_full_2d, Ls_full.reshape((cb * npr, cap_s)), tiles_s
                        )

                    if active_pm_scatter:
                        M_fpt_c = slice_pad_bins(M_full_pt_all, b0, rc, cb)
                        Upt_d = jnp.einsum("bpq,bqk->bpk", M_fpt_c, Ld_full) if k_d > 0 else None
                        Upt_s = jnp.einsum("bpq,bqk->bpk", M_fpt_c, Ls_full) if cap_s > 0 else None
                    else:
                        Upt_d = None
                        Upt_s = None

                    for f_idx, (pf, cf) in enumerate(((p0_f0, cnt_f0), (p0_f1, cnt_f1))):
                        r0_f = jnp.int32(f_idx * nbins) + b0
                        Ld_f, Ls_f = mat_f_sp(lk_f, r0_f, rc, pf, cf, inv_s_map)
                        M_kc = slice_pad_bins(M_f_tt_all[f_idx], b0, rc, cb)
                        if k_d > 0:
                            Ud_k_2d = jnp.einsum("bpq,bqk->bpk", M_kc, Ld_f).reshape((cb * npr, k_d))
                            H_dd_out = _sym_upper_matmul_update(
                                H_dd_out, Ud_k_2d, Ld_f.reshape((cb * npr, k_d)), tiles_d
                            )
                            if cap_s > 0:
                                assert H_ds_c is not None
                                H_ds_c = H_ds_c + Ud_k_2d.T @ Ls_f.reshape((cb * npr, cap_s))
                        if cap_s > 0:
                            assert H_ss_c is not None
                            Us_k_2d = jnp.einsum("bpq,bqk->bpk", M_kc, Ls_f).reshape((cb * npr, cap_s))
                            H_ss_c = _sym_upper_matmul_update(
                                H_ss_c, Us_k_2d, Ls_f.reshape((cb * npr, cap_s)), tiles_s
                            )
                        if active_pm_scatter:
                            M_kpt_c = slice_pad_bins(M_f_pt_all[f_idx], b0, rc, cb)
                            if k_d > 0:
                                assert Upt_d is not None
                                Upt_d = Upt_d + jnp.einsum("bpq,bqk->bpk", M_kpt_c, Ld_f)
                            if cap_s > 0:
                                assert Upt_s is not None
                                Upt_s = Upt_s + jnp.einsum("bpq,bqk->bpk", M_kpt_c, Ls_f)

                H_ds_out = (
                    H_ds_in.at[:, act_s_local].add(H_ds_c, mode="drop")
                    if (k_d > 0 and cap_s > 0 and H_ds_c is not None)
                    else H_ds_in
                )
                if cap_s > 0 and H_ss_c is not None:
                    H_ss_c_full = _mirror_upper_tiles(H_ss_c, tiles_s)
                    H_ss_out = H_ss_in.at[act_s_local[:, None], act_s_local[None, :]].add(
                        H_ss_c_full, mode="drop"
                    )
                else:
                    H_ss_out = H_ss_in

                if active_pm_scatter:
                    J_c = _build_J_c(pidx_all, coeff_all, b0, rc)
                    J_2d = J_c.reshape((n_lin, cb * n_pm_procs))
                    if k_d > 0:
                        assert Upt_d is not None
                        H_pt_d_out = H_pt_d_in + J_2d @ Upt_d.reshape((cb * n_pm_procs, k_d))
                    else:
                        H_pt_d_out = H_pt_d_in
                    if cap_s > 0:
                        assert Upt_s is not None
                        H_pt_s_out = H_pt_s_in.at[:, act_s_local].add(
                            J_2d @ Upt_s.reshape((cb * n_pm_procs, cap_s)), mode="drop"
                        )
                    else:
                        H_pt_s_out = H_pt_s_in
                    M_pp_c = slice_pad_bins(M_pp_all, b0, rc, cb)
                    JM = jnp.einsum("ibp,bpq->ibq", J_c, M_pp_c)
                    H_pp_out = H_pp_in + JM.reshape((n_lin, cb * n_pm_procs)) @ J_2d.T
                else:
                    H_pt_d_out = H_pt_d_in
                    H_pt_s_out = H_pt_s_in
                    H_pp_out = H_pp_in
                return H_dd_out, H_ds_out, H_ss_out, H_pt_d_out, H_pt_s_out, H_pp_out
        else:
            def _accum_split_k(
                H_dd_in, H_ds_in, H_ss_in, H_pt_d_in, H_pt_s_in, H_pp_in,
                lk_obs, M_tt_all, M_pt_all, M_pp_all, pidx_all, coeff_all,
                b0, rc, p0, cnt, inv_s_map, act_s_local,
            ):
                Ld_c, Ls_c = mat_obs_sp(lk_obs, b0, rc, p0, cnt, inv_s_map)
                M_c = slice_pad_bins(M_tt_all, b0, rc, cb)
                H_dd_out = H_dd_in
                if k_d > 0:
                    Ud_2d = jnp.einsum("bpq,bqk->bpk", M_c, Ld_c).reshape((cb * npr, k_d))
                    H_dd_out = _sym_upper_matmul_update(
                        H_dd_out, Ud_2d, Ld_c.reshape((cb * npr, k_d)), tiles_d
                    )
                    if cap_s > 0:
                        H_ds_out = H_ds_in.at[:, act_s_local].add(
                            Ud_2d.T @ Ls_c.reshape((cb * npr, cap_s)), mode="drop"
                        )
                    else:
                        H_ds_out = H_ds_in
                else:
                    H_ds_out = H_ds_in

                if cap_s > 0:
                    Us_2d = jnp.einsum("bpq,bqk->bpk", M_c, Ls_c).reshape((cb * npr, cap_s))
                    H_ss_c = _sym_upper_matmul_update(
                        jnp.zeros((cap_s, cap_s), dtype=dtype),
                        Us_2d,
                        Ls_c.reshape((cb * npr, cap_s)),
                        tiles_s,
                    )
                    H_ss_c = _mirror_upper_tiles(H_ss_c, tiles_s)
                    H_ss_out = H_ss_in.at[act_s_local[:, None], act_s_local[None, :]].add(
                        H_ss_c, mode="drop"
                    )
                else:
                    H_ss_out = H_ss_in

                if active_pm_scatter:
                    J_c = _build_J_c(pidx_all, coeff_all, b0, rc)
                    J_2d = J_c.reshape((n_lin, cb * n_pm_procs))
                    M_pt_c = slice_pad_bins(M_pt_all, b0, rc, cb)
                    if k_d > 0:
                        Upt_d = jnp.einsum("bpq,bqk->bpk", M_pt_c, Ld_c)
                        H_pt_d_out = H_pt_d_in + J_2d @ Upt_d.reshape((cb * n_pm_procs, k_d))
                    else:
                        H_pt_d_out = H_pt_d_in
                    if cap_s > 0:
                        Upt_s = jnp.einsum("bpq,bqk->bpk", M_pt_c, Ls_c)
                        H_pt_s_out = H_pt_s_in.at[:, act_s_local].add(
                            J_2d @ Upt_s.reshape((cb * n_pm_procs, cap_s)), mode="drop"
                        )
                    else:
                        H_pt_s_out = H_pt_s_in
                    M_pp_c = slice_pad_bins(M_pp_all, b0, rc, cb)
                    JM = jnp.einsum("ibp,bpq->ibq", J_c, M_pp_c)
                    H_pp_out = H_pp_in + JM.reshape((n_lin, cb * n_pm_procs)) @ J_2d.T
                else:
                    H_pt_d_out = H_pt_d_in
                    H_pt_s_out = H_pt_s_in
                    H_pp_out = H_pp_in
                return H_dd_out, H_ds_out, H_ss_out, H_pt_d_out, H_pt_s_out, H_pp_out

        entry = (
            wrap(_build_weights),
            wrap_donate_split(_accum_split_k),
            indptr_obs,
            spec_obs,
            indptr_f,
            spec_f,
            finalize_fn,
            (),
        )
        fitter._jit_bin_dgemm_hess_kernels[key] = entry
        return entry

    # --- Full-K path with symmetric half-triangle DGEMM ---
    mat_obs, indptr_obs, spec_obs = fitter._make_bin_chunk_materializer(is_folds=False, cb=cb)
    if split_lk:
        mat_f, indptr_f, spec_f = fitter._make_bin_chunk_materializer(is_folds=True, cb=cb)
    else:
        mat_f, indptr_f, spec_f = None, None, None

    tiles_full = _sym_upper_tiles(K)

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
                    H_tt_out = _sym_upper_matmul_update(
                        H_tt_out,
                        U_k.reshape((cb * npr, K)),
                        L_fold.reshape((cb * npr, K)),
                        tiles_full,
                    )
                    if active_pm_scatter:
                        assert U_pt_tot is not None
                        M_kpt_eff = M_kpt_list[f_idx]
                        assert M_kpt_eff is not None
                        U_pt_tot = U_pt_tot + jnp.einsum("bpq,bqk->bpk", M_kpt_eff, L_fold)

                H_tt_out = _sym_upper_matmul_update(
                    H_tt_out,
                    U_full.reshape((cb * npr, K)),
                    L_full.reshape((cb * npr, K)),
                    tiles_full,
                )
            else:
                U_full = jnp.einsum("bpq,bqk->bpk", M_fc, L_full)
                H_tt_out = _sym_upper_matmul_update(
                    H_tt_in,
                    U_full.reshape((cb * npr, K)),
                    L_full.reshape((cb * npr, K)),
                    tiles_full,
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
                    H_tt_out = _sym_upper_matmul_update(
                        H_tt_out,
                        U_k.reshape((cb * npr, K)),
                        L_fold.reshape((cb * npr, K)),
                        tiles_full,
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
            H_tt_out = _sym_upper_matmul_update(
                H_tt_in,
                U_c.reshape((cb * npr, K)),
                L_c.reshape((cb * npr, K)),
                tiles_full,
            )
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

    mirror_fn = wrap(lambda H: _mirror_upper_tiles(H, tiles_full)) if tiles_full else None
    entry = (
        wrap(_build_weights),
        wrap_donate_full(_accum),
        indptr_obs,
        spec_obs,
        indptr_f,
        spec_f,
        mirror_fn,
        tiles_full,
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
    cb_max = _vd.choose_fold_chunk_size_safe(fitter.nbins, bytes_per_bin, 768 * 1024 * 1024, 2048)

    lk_obs = mt[1]
    lk_f = mt[3]
    plan = _get_hybrid_k_partition_plan(
        fitter, lk_obs, lk_f, split_lk=split_lk, k_folds=(2 if split_lk else 1), cb_max=cb_max
    )
    cb = plan.cb if plan is not None else cb_max

    (
        build_w,
        accum_fn,
        indptr_obs,
        spec_obs,
        indptr_f,
        spec_f,
        post_fn,
        tiles_full,
    ) = fitter._get_bin_dgemm_hess_kernels(
        kfold_on=kfold_on,
        split_lk=split_lk,
        use_fold_bound=use_fold_bound,
        cb=cb,
        has_lin_pm=has_lin_pm,
        n_lin=n_lin,
        n_pm_procs=n_pm_procs,
        max_terms=max_terms,
        pm_procs_j=pm_procs_j,
        plan=plan,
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

    H_pp = (
        jnp.zeros((n_lin, n_lin), dtype=fitter.dtype)
        if has_lin_pm
        else jnp.zeros((1,), dtype=fitter.dtype)
    )

    if plan is not None:
        H_dd = jnp.zeros((plan.k_d, plan.k_d), dtype=fitter.dtype)
        H_ds = jnp.zeros((plan.k_d, plan.k_s), dtype=fitter.dtype)
        H_ss = jnp.zeros((plan.k_s, plan.k_s), dtype=fitter.dtype)
        H_pt_d = (
            jnp.zeros((n_lin, plan.k_d), dtype=fitter.dtype)
            if has_lin_pm
            else jnp.zeros((1,), dtype=fitter.dtype)
        )
        H_pt_s = (
            jnp.zeros((n_lin, plan.k_s), dtype=fitter.dtype)
            if has_lin_pm
            else jnp.zeros((1,), dtype=fitter.dtype)
        )

        if kfold_on and split_lk:
            for b0, rc, inv_s_map, act_s_local in plan.chunks:
                p0_o, cnt_o = fitter._chunk_sparse_ptrs(indptr_obs, spec_obs, b0, rc)
                p0_f0, cnt_f0 = fitter._chunk_sparse_ptrs(indptr_f, spec_f, b0, rc)
                p0_f1, cnt_f1 = fitter._chunk_sparse_ptrs(indptr_f, spec_f, fitter.nbins + b0, rc)
                H_dd, H_ds, H_ss, H_pt_d, H_pt_s, H_pp = accum_fn(
                    H_dd, H_ds, H_ss, H_pt_d, H_pt_s, H_pp,
                    lk_obs, lk_f,
                    M_full_tt_j, M_f_tt_j, M_full_pt_j, M_f_pt_j, M_pp_tot_j,
                    d1_fb, d2_c_j, pidx_j, coeff_j,
                    jnp.int32(b0), jnp.int32(rc), p0_o, cnt_o, p0_f0, cnt_f0, p0_f1, cnt_f1,
                    inv_s_map, act_s_local,
                )
        else:
            for b0, rc, inv_s_map, act_s_local in plan.chunks:
                p0_o, cnt_o = fitter._chunk_sparse_ptrs(indptr_obs, spec_obs, b0, rc)
                H_dd, H_ds, H_ss, H_pt_d, H_pt_s, H_pp = accum_fn(
                    H_dd, H_ds, H_ss, H_pt_d, H_pt_s, H_pp,
                    lk_obs, M_full_tt_j, M_full_pt_j, M_pp_tot_j, pidx_j, coeff_j,
                    jnp.int32(b0), jnp.int32(rc), p0_o, cnt_o,
                    inv_s_map, act_s_local,
                )
        H_tt, H_pt = post_fn(H_dd, H_ds, H_ss, H_pt_d, H_pt_s)
    else:
        H_tt = jnp.zeros((K, K), dtype=fitter.dtype)
        H_pt = (
            jnp.zeros((n_lin, K), dtype=fitter.dtype)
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
        if post_fn is not None and tiles_full:
            H_tt = post_fn(H_tt)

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


# ---------------------------------------------------------------------------
# 2. Fisher curvature bin-DGEMM engine
# ---------------------------------------------------------------------------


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
    plan: Optional[_HybridKPartitionPlan] = None,
) -> tuple[Any, ...]:
    use_split_k = plan is not None
    k_d = plan.k_d if plan is not None else 0
    k_s = plan.k_s if plan is not None else 0
    cap_s = plan.cap_s if plan is not None else 0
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
        bool(use_split_k),
        int(k_d),
        int(k_s),
        int(cap_s),
    )
    cached = fitter._jit_bin_dgemm_fisher_kernels.get(key)
    if cached is not None:
        return cached

    use_jit = bool(getattr(fitter.options, "jitCompile", True))
    wrap = jax.jit if use_jit else (lambda fn: fn)
    wrap_donate_split = (
        (lambda fn: jax.jit(fn, donate_argnums=(0, 1, 2, 3, 4, 5)))
        if use_jit
        else (lambda fn: fn)
    )
    wrap_donate_full = (
        (lambda fn: jax.jit(fn, donate_argnums=(0, 1, 2)))
        if use_jit
        else (lambda fn: fn)
    )
    K = fitter.nsyst
    npr = fitter.nproc
    nbins = fitter.nbins
    dtype = fitter.dtype
    active_pm_scatter = bool(has_lin_pm and n_pm_procs > 0 and max_terms > 0)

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

    if use_split_k:
        assert plan is not None
        mat_obs_sp, indptr_obs, spec_obs = _make_split_bin_chunk_materializer(
            fitter, plan, is_folds=False
        )
        mat_f_sp, indptr_f, spec_f = (
            _make_split_bin_chunk_materializer(fitter, plan, is_folds=True)
            if split_lk
            else (None, None, None)
        )
        tiles_d = _sym_upper_tiles(k_d)
        tiles_s = _sym_upper_tiles(cap_s)
        finalize_fn = wrap(
            _make_finalize_split_fn(
                plan, dtype=dtype, has_lin_pm=has_lin_pm, n_lin=n_lin, tiles_d=tiles_d
            )
        )

        def _accum_split_v(
            H_dd_in, H_ds_in, H_ss_in, H_pt_d_in, H_pt_s_in, H_pp_in,
            Vd_list, Vs_list, Vpm_list, coeff, act_s_local,
        ):
            H_dd_out = H_dd_in
            H_ds_c = jnp.zeros((k_d, cap_s), dtype=dtype) if (k_d > 0 and cap_s > 0) else None
            H_ss_c = jnp.zeros((cap_s, cap_s), dtype=dtype) if cap_s > 0 else None
            H_pt_d_out = H_pt_d_in
            H_pt_s_c = jnp.zeros((n_lin, cap_s), dtype=dtype) if (active_pm_scatter and cap_s > 0) else None
            H_pp_out = H_pp_in

            Vd_sum = sum(Vd_list[1:], Vd_list[0]) if (k_d > 0 and Vd_list) else None
            Vs_sum = sum(Vs_list[1:], Vs_list[0]) if (cap_s > 0 and Vs_list) else None
            Vpm_sum = sum(Vpm_list[1:], Vpm_list[0]) if (active_pm_scatter and Vpm_list) else None

            if debiased and fold_active:
                if k_d > 0 and Vd_sum is not None:
                    H_dd_out = _sym_upper_matmul_update(H_dd_out, Vd_sum, Vd_sum, tiles_d, scale=coeff)
                    for Vd_k in Vd_list:
                        H_dd_out = _sym_upper_matmul_update(H_dd_out, Vd_k, Vd_k, tiles_d, scale=-coeff)
                    if cap_s > 0 and Vs_sum is not None:
                        assert H_ds_c is not None
                        acc_ds = Vd_sum.T @ Vs_sum
                        for Vd_k, Vs_k in zip(Vd_list, Vs_list):
                            acc_ds = acc_ds - Vd_k.T @ Vs_k
                        H_ds_c = H_ds_c + coeff * acc_ds
                if cap_s > 0 and Vs_sum is not None:
                    assert H_ss_c is not None
                    H_ss_c = _sym_upper_matmul_update(H_ss_c, Vs_sum, Vs_sum, tiles_s, scale=coeff)
                    for Vs_k in Vs_list:
                        H_ss_c = _sym_upper_matmul_update(H_ss_c, Vs_k, Vs_k, tiles_s, scale=-coeff)
                if active_pm_scatter and Vpm_sum is not None:
                    acc_pp = Vpm_sum.T @ Vpm_sum
                    for Vp_k in Vpm_list:
                        acc_pp = acc_pp - Vp_k.T @ Vp_k
                    H_pp_out = H_pp_out + coeff * acc_pp
                    if k_d > 0 and Vd_sum is not None:
                        acc_pt_d = Vpm_sum.T @ Vd_sum
                        for Vp_k, Vd_k in zip(Vpm_list, Vd_list):
                            acc_pt_d = acc_pt_d - Vp_k.T @ Vd_k
                        H_pt_d_out = H_pt_d_out + coeff * acc_pt_d
                    if cap_s > 0 and Vs_sum is not None:
                        assert H_pt_s_c is not None
                        acc_pt_s = Vpm_sum.T @ Vs_sum
                        for Vp_k, Vs_k in zip(Vpm_list, Vs_list):
                            acc_pt_s = acc_pt_s - Vp_k.T @ Vs_k
                        H_pt_s_c = H_pt_s_c + coeff * acc_pt_s
            else:
                if k_d > 0 and Vd_sum is not None:
                    H_dd_out = _sym_upper_matmul_update(H_dd_out, Vd_sum, Vd_sum, tiles_d)
                    if cap_s > 0 and Vs_sum is not None:
                        assert H_ds_c is not None
                        H_ds_c = H_ds_c + Vd_sum.T @ Vs_sum
                if cap_s > 0 and Vs_sum is not None:
                    assert H_ss_c is not None
                    H_ss_c = _sym_upper_matmul_update(H_ss_c, Vs_sum, Vs_sum, tiles_s)
                if active_pm_scatter and Vpm_sum is not None:
                    H_pp_out = H_pp_out + Vpm_sum.T @ Vpm_sum
                    if k_d > 0 and Vd_sum is not None:
                        H_pt_d_out = H_pt_d_out + Vpm_sum.T @ Vd_sum
                    if cap_s > 0 and Vs_sum is not None:
                        assert H_pt_s_c is not None
                        H_pt_s_c = H_pt_s_c + Vpm_sum.T @ Vs_sum

            H_ds_out = (
                H_ds_in.at[:, act_s_local].add(H_ds_c, mode="drop")
                if (k_d > 0 and cap_s > 0 and H_ds_c is not None)
                else H_ds_in
            )
            if cap_s > 0 and H_ss_c is not None:
                H_ss_out = H_ss_in.at[act_s_local[:, None], act_s_local[None, :]].add(
                    _mirror_upper_tiles(H_ss_c, tiles_s), mode="drop"
                )
            else:
                H_ss_out = H_ss_in
            H_pt_s_out = (
                H_pt_s_in.at[:, act_s_local].add(H_pt_s_c, mode="drop")
                if (active_pm_scatter and cap_s > 0 and H_pt_s_c is not None)
                else H_pt_s_in
            )
            return H_dd_out, H_ds_out, H_ss_out, H_pt_d_out, H_pt_s_out, H_pp_out

        def _add_marg_split(
            H_dd, H_ds, H_ss, H_pt_d, H_pt_s, H_pp,
            Ld_o, Ls_o, J_c, M_m_tt, M_m_pt, M_m_pp, b0, rc, act_s_local,
        ):
            Mm_c = slice_pad_bins(M_m_tt, b0, rc, cb)
            if k_d > 0:
                Um_d = jnp.einsum("bpq,bqk->bpk", Mm_c, Ld_o).reshape((cb * npr, k_d))
                H_dd = _sym_upper_matmul_update(H_dd, Um_d, Ld_o.reshape((cb * npr, k_d)), tiles_d)
                if cap_s > 0:
                    H_ds = H_ds.at[:, act_s_local].add(
                        Um_d.T @ Ls_o.reshape((cb * npr, cap_s)), mode="drop"
                    )
            if cap_s > 0:
                Um_s = jnp.einsum("bpq,bqk->bpk", Mm_c, Ls_o).reshape((cb * npr, cap_s))
                H_ss_m = _sym_upper_matmul_update(
                    jnp.zeros((cap_s, cap_s), dtype=dtype),
                    Um_s,
                    Ls_o.reshape((cb * npr, cap_s)),
                    tiles_s,
                )
                H_ss = H_ss.at[act_s_local[:, None], act_s_local[None, :]].add(
                    _mirror_upper_tiles(H_ss_m, tiles_s), mode="drop"
                )
            if active_pm_scatter:
                assert J_c is not None
                J_2d = J_c.reshape((n_lin, cb * n_pm_procs))
                Mm_pt_c = slice_pad_bins(M_m_pt, b0, rc, cb)
                if k_d > 0:
                    Um_pt_d = jnp.einsum("bpq,bqk->bpk", Mm_pt_c, Ld_o)
                    H_pt_d = H_pt_d + J_2d @ Um_pt_d.reshape((cb * n_pm_procs, k_d))
                if cap_s > 0:
                    Um_pt_s = jnp.einsum("bpq,bqk->bpk", Mm_pt_c, Ls_o)
                    H_pt_s = H_pt_s.at[:, act_s_local].add(
                        J_2d @ Um_pt_s.reshape((cb * n_pm_procs, cap_s)), mode="drop"
                    )
                Mm_pp_c = slice_pad_bins(M_m_pp, b0, rc, cb)
                Jm = jnp.einsum("ibp,bpq->ibq", J_c, Mm_pp_c)
                H_pp = H_pp + Jm.reshape((n_lin, cb * n_pm_procs)) @ J_2d.T
            return H_dd, H_ds, H_ss, H_pt_d, H_pt_s, H_pp

        if fold_active and split_lk:
            coeff = (k_folds / (k_folds - 1.0)) if debiased else 1.0

            def _accum_split_k(
                H_dd_in, H_ds_in, H_ss_in, H_pt_d_in, H_pt_s_in, H_pp_in,
                lk_o, lk_fl,
                wf_th, wf_pm, d1_all,
                M_m_tt, M_m_pt, M_m_pp,
                pidx_all, coeff_all,
                b0, rc, p0_o, cnt_o, p0_f_arr, cnt_f_arr,
                inv_s_map, act_s_local,
            ):
                need_o = use_fold_bound or has_marg
                Ld_o, Ls_o = mat_obs_sp(lk_o, b0, rc, p0_o, cnt_o, inv_s_map) if need_o else (None, None)
                assert mat_f_sp is not None
                J_c = _build_J_c(pidx_all, coeff_all, b0, rc) if active_pm_scatter else None

                Vd_list, Vs_list, Vpm_list = [], [], []
                for f_idx in range(k_folds):
                    r0_f = jnp.int32(f_idx * nbins) + b0
                    Ld_fl, Ls_fl = mat_f_sp(lk_fl, r0_f, rc, p0_f_arr[f_idx], cnt_f_arr[f_idx], inv_s_map)
                    if use_fold_bound:
                        assert Ld_o is not None and Ls_o is not None
                        d1_c = slice_pad_bins(d1_all[f_idx], b0, rc, cb)[:, :, None]
                        Ld_eff = Ld_o + d1_c * (Ld_fl - Ld_o) if k_d > 0 else Ld_fl
                        Ls_eff = Ls_o + d1_c * (Ls_fl - Ls_o) if cap_s > 0 else Ls_fl
                    else:
                        Ld_eff, Ls_eff = Ld_fl, Ls_fl
                    wf_c = slice_pad_bins(wf_th[f_idx], b0, rc, cb)
                    if k_d > 0:
                        Vd_list.append(jnp.einsum("bp,bpk->bk", wf_c, Ld_eff))
                    if cap_s > 0:
                        Vs_list.append(jnp.einsum("bp,bpk->bk", wf_c, Ls_eff))
                    if active_pm_scatter:
                        assert J_c is not None
                        wpm_c = slice_pad_bins(wf_pm[f_idx], b0, rc, cb)
                        Vpm_list.append(jnp.einsum("ibp,bp->bi", J_c, wpm_c))

                H_dd, H_ds, H_ss, H_pt_d, H_pt_s, H_pp = _accum_split_v(
                    H_dd_in, H_ds_in, H_ss_in, H_pt_d_in, H_pt_s_in, H_pp_in,
                    Vd_list, Vs_list, Vpm_list, coeff, act_s_local,
                )
                if has_marg:
                    assert Ld_o is not None and Ls_o is not None
                    H_dd, H_ds, H_ss, H_pt_d, H_pt_s, H_pp = _add_marg_split(
                        H_dd, H_ds, H_ss, H_pt_d, H_pt_s, H_pp,
                        Ld_o, Ls_o, J_c, M_m_tt, M_m_pt, M_m_pp, b0, rc, act_s_local,
                    )
                return H_dd, H_ds, H_ss, H_pt_d, H_pt_s, H_pp
        else:
            coeff = (k_folds / (k_folds - 1.0)) if (fold_active and debiased) else 1.0

            def _accum_split_k(
                H_dd_in, H_ds_in, H_ss_in, H_pt_d_in, H_pt_s_in, H_pp_in,
                lk_o,
                w_full_th, wf_th, w_full_pm, wf_pm,
                M_m_tt, M_m_pt, M_m_pp,
                pidx_all, coeff_all,
                b0, rc, p0_o, cnt_o,
                inv_s_map, act_s_local,
            ):
                Ld_o, Ls_o = mat_obs_sp(lk_o, b0, rc, p0_o, cnt_o, inv_s_map)
                J_c = _build_J_c(pidx_all, coeff_all, b0, rc) if active_pm_scatter else None
                if fold_active:
                    Vd_list = [
                        jnp.einsum("bp,bpk->bk", slice_pad_bins(wf_th[fi], b0, rc, cb), Ld_o)
                        for fi in range(k_folds)
                    ] if k_d > 0 else []
                    Vs_list = [
                        jnp.einsum("bp,bpk->bk", slice_pad_bins(wf_th[fi], b0, rc, cb), Ls_o)
                        for fi in range(k_folds)
                    ] if cap_s > 0 else []
                    Vpm_list = (
                        [
                            jnp.einsum("ibp,bp->bi", J_c, slice_pad_bins(wf_pm[fi], b0, rc, cb))
                            for fi in range(k_folds)
                        ]
                        if active_pm_scatter
                        else []
                    )
                else:
                    wf_c = slice_pad_bins(w_full_th, b0, rc, cb)
                    Vd_list = [jnp.einsum("bp,bpk->bk", wf_c, Ld_o)] if k_d > 0 else []
                    Vs_list = [jnp.einsum("bp,bpk->bk", wf_c, Ls_o)] if cap_s > 0 else []
                    Vpm_list = (
                        [jnp.einsum("ibp,bp->bi", J_c, slice_pad_bins(w_full_pm, b0, rc, cb))]
                        if active_pm_scatter
                        else []
                    )

                H_dd, H_ds, H_ss, H_pt_d, H_pt_s, H_pp = _accum_split_v(
                    H_dd_in, H_ds_in, H_ss_in, H_pt_d_in, H_pt_s_in, H_pp_in,
                    Vd_list, Vs_list, Vpm_list, coeff, act_s_local,
                )
                if has_marg:
                    H_dd, H_ds, H_ss, H_pt_d, H_pt_s, H_pp = _add_marg_split(
                        H_dd, H_ds, H_ss, H_pt_d, H_pt_s, H_pp,
                        Ld_o, Ls_o, J_c, M_m_tt, M_m_pt, M_m_pp, b0, rc, act_s_local,
                    )
                return H_dd, H_ds, H_ss, H_pt_d, H_pt_s, H_pp

        entry = (
            wrap(_build_weights),
            wrap_donate_split(_accum_split_k),
            indptr_obs,
            spec_obs,
            indptr_f,
            spec_f,
            finalize_fn,
            (),
        )
        fitter._jit_bin_dgemm_fisher_kernels[key] = entry
        return entry

    # --- Full-K Fisher path with symmetric half-triangle ---
    mat_obs, indptr_obs, spec_obs = fitter._make_bin_chunk_materializer(is_folds=False, cb=cb)
    mat_f, indptr_f, spec_f = (
        fitter._make_bin_chunk_materializer(is_folds=True, cb=cb)
        if split_lk
        else (None, None, None)
    )
    tiles_full = _sym_upper_tiles(K)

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
                H_tt_out = _sym_upper_matmul_update(H_tt_in, V_th_sum, V_th_sum, tiles_full, scale=coeff)
                for V_k in V_th_list:
                    H_tt_out = _sym_upper_matmul_update(H_tt_out, V_k, V_k, tiles_full, scale=-coeff)
            else:
                H_tt_out = _sym_upper_matmul_update(H_tt_in, V_th_sum, V_th_sum, tiles_full)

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
                H_tt_out = _sym_upper_matmul_update(
                    H_tt_out, Um.reshape((cb * npr, K)), L_o.reshape((cb * npr, K)), tiles_full
                )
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
                    H_tt_out = _sym_upper_matmul_update(H_tt_in, V_th_sum, V_th_sum, tiles_full, scale=coeff)
                    for V_k in V_th_list:
                        H_tt_out = _sym_upper_matmul_update(H_tt_out, V_k, V_k, tiles_full, scale=-coeff)
                else:
                    H_tt_out = _sym_upper_matmul_update(H_tt_in, V_th_sum, V_th_sum, tiles_full)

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
                H_tt_out = _sym_upper_matmul_update(H_tt_in, V_th, V_th, tiles_full)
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
                H_tt_out = _sym_upper_matmul_update(
                    H_tt_out, Um.reshape((cb * npr, K)), L_o.reshape((cb * npr, K)), tiles_full
                )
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

    mirror_fn = wrap(lambda H: _mirror_upper_tiles(H, tiles_full)) if tiles_full else None
    entry = (
        wrap(_build_weights),
        wrap_donate_full(_accum),
        indptr_obs,
        spec_obs,
        indptr_f,
        spec_f,
        mirror_fn,
        tiles_full,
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
    cb_max = _vd.choose_fold_chunk_size_safe(fitter.nbins, bytes_per_bin, 768 * 1024 * 1024, 3072)

    lk_obs = mt[1]
    lk_f = mt[3]
    plan = _get_hybrid_k_partition_plan(
        fitter, lk_obs, lk_f, split_lk=split_lk, k_folds=(k_folds if split_lk else 1), cb_max=cb_max
    )
    cb = plan.cb if plan is not None else cb_max

    (
        build_w,
        accum_fn,
        indptr_obs,
        spec_obs,
        indptr_f,
        spec_f,
        post_fn,
        tiles_full,
    ) = fitter._get_bin_dgemm_fisher_kernels(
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
        plan=plan,
    )

    w_full_th, w_f_th, w_full_pm, w_f_pm, M_m_tt, M_m_pt, M_m_pp = build_w(
        y_full, clip_full, y_f, clip_f, D, W_marg
    )

    H_pp = (
        jnp.zeros((n_lin, n_lin), dtype=fitter.dtype)
        if has_lin_pm
        else jnp.zeros((1,), dtype=fitter.dtype)
    )

    if plan is not None:
        H_dd = jnp.zeros((plan.k_d, plan.k_d), dtype=fitter.dtype)
        H_ds = jnp.zeros((plan.k_d, plan.k_s), dtype=fitter.dtype)
        H_ss = jnp.zeros((plan.k_s, plan.k_s), dtype=fitter.dtype)
        H_pt_d = (
            jnp.zeros((n_lin, plan.k_d), dtype=fitter.dtype)
            if has_lin_pm
            else jnp.zeros((1,), dtype=fitter.dtype)
        )
        H_pt_s = (
            jnp.zeros((n_lin, plan.k_s), dtype=fitter.dtype)
            if has_lin_pm
            else jnp.zeros((1,), dtype=fitter.dtype)
        )
        if fold_active and split_lk:
            for b0, rc, inv_s_map, act_s_local in plan.chunks:
                p0_o, cnt_o = fitter._chunk_sparse_ptrs(indptr_obs, spec_obs, b0, rc)
                p0_fl = []
                cnt_fl = []
                for f_idx in range(k_folds):
                    pf, cf = fitter._chunk_sparse_ptrs(indptr_f, spec_f, f_idx * fitter.nbins + b0, rc)
                    p0_fl.append(pf)
                    cnt_fl.append(cf)
                H_dd, H_ds, H_ss, H_pt_d, H_pt_s, H_pp = accum_fn(
                    H_dd, H_ds, H_ss, H_pt_d, H_pt_s, H_pp,
                    lk_obs, lk_f,
                    w_f_th, w_f_pm, d1_fb,
                    M_m_tt, M_m_pt, M_m_pp,
                    pidx_j, coeff_j,
                    jnp.int32(b0), jnp.int32(rc), p0_o, cnt_o,
                    jnp.stack(p0_fl, axis=0), jnp.stack(cnt_fl, axis=0),
                    inv_s_map, act_s_local,
                )
        else:
            for b0, rc, inv_s_map, act_s_local in plan.chunks:
                p0_o, cnt_o = fitter._chunk_sparse_ptrs(indptr_obs, spec_obs, b0, rc)
                H_dd, H_ds, H_ss, H_pt_d, H_pt_s, H_pp = accum_fn(
                    H_dd, H_ds, H_ss, H_pt_d, H_pt_s, H_pp,
                    lk_obs,
                    w_full_th, w_f_th, w_full_pm, w_f_pm,
                    M_m_tt, M_m_pt, M_m_pp,
                    pidx_j, coeff_j,
                    jnp.int32(b0), jnp.int32(rc), p0_o, cnt_o,
                    inv_s_map, act_s_local,
                )
        H_tt, H_pt = post_fn(H_dd, H_ds, H_ss, H_pt_d, H_pt_s)
    else:
        H_tt = jnp.zeros((K, K), dtype=fitter.dtype)
        H_pt = (
            jnp.zeros((n_lin, K), dtype=fitter.dtype)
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
        if post_fn is not None and tiles_full:
            H_tt = post_fn(H_tt)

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


# ---------------------------------------------------------------------------
# 3. K-fold split-meat bin-DGEMM engine (hoisted/cached JIT + PM fusion + split-K)
# ---------------------------------------------------------------------------


def get_bin_dgemm_split_meat_kernels(
    fitter: Any,
    *,
    k_folds: int,
    split_lk: bool,
    use_fold_bound: bool,
    cb: int,
    has_lin_pm: bool,
    n_lin: int,
    n_pm_procs: int,
    max_terms: int,
    pm_procs_j: Optional[jax.Array],
    plan: Optional[_HybridKPartitionPlan] = None,
) -> tuple[Any, ...]:
    """Build and cache JIT-compiled k-fold split-meat DGEMM kernels (zero Re-JIT per call)."""
    cache_dict = getattr(fitter, "_jit_bin_dgemm_split_meat_kernels", None)
    if cache_dict is None:
        cache_dict = {}
        fitter._jit_bin_dgemm_split_meat_kernels = cache_dict

    use_split_k = plan is not None
    k_d = plan.k_d if plan is not None else 0
    k_s = plan.k_s if plan is not None else 0
    cap_s = plan.cap_s if plan is not None else 0
    key = (
        int(k_folds),
        bool(split_lk),
        bool(use_fold_bound),
        int(cb),
        bool(has_lin_pm),
        int(n_lin),
        int(n_pm_procs),
        int(max_terms),
        bool(use_split_k),
        int(k_d),
        int(k_s),
        int(cap_s),
    )
    cached = cache_dict.get(key)
    if cached is not None:
        return cached

    use_jit = bool(getattr(fitter.options, "jitCompile", True))
    wrap = jax.jit if use_jit else (lambda fn: fn)
    wrap_donate_split = (
        (lambda fn: jax.jit(fn, donate_argnums=(0, 1, 2, 3, 4, 5)))
        if use_jit
        else (lambda fn: fn)
    )
    wrap_donate_full = (
        (lambda fn: jax.jit(fn, donate_argnums=(0, 1, 2)))
        if use_jit
        else (lambda fn: fn)
    )
    K = fitter.nsyst
    npr = fitter.nproc
    nbins = fitter.nbins
    knpr = k_folds * npr
    m_rows = knpr if split_lk else npr
    dtype = fitter.dtype
    active_pm_scatter = bool(has_lin_pm and n_pm_procs > 0 and max_terms > 0)

    def _build_J_c(pidx_all, coeff_all, b0, rc):
        pidx_c = slice_pad_bins(pidx_all, b0, rc, cb)
        coeff_c = slice_pad_bins(coeff_all, b0, rc, cb)
        b_grid = jnp.broadcast_to(jnp.arange(cb, dtype=jnp.int32)[:, None, None], pidx_c.shape)
        q_grid = jnp.broadcast_to(
            jnp.arange(n_pm_procs, dtype=jnp.int32)[None, :, None], pidx_c.shape
        )
        J_c = jnp.zeros((n_lin, cb, n_pm_procs), dtype=dtype)
        return J_c.at[pidx_c, b_grid, q_grid].add(coeff_c)

    def _build_M_split(clip_f, S, F0, Fmean, v, inv_vsum, g_f0, W_A0, W_B0, g_fm, W_Am, W_Bm):
        """Build exact per-bin split-meat operators (explicit args, zero closed-over arrays)."""
        dummy = jnp.zeros((1,), dtype=dtype)

        def _one_basis(e_flat):
            # Raw operator without clip_f: dS = S * e_3d -> out_3d = q_S * S
            e_3d = e_flat.reshape((k_folds, 1, npr))
            dS = S * e_3d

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
            out_3d = q_S * S  # (k, nbins, npr)
            return jnp.transpose(out_3d, (1, 0, 2)).reshape((nbins, knpr))

        cols = jax.vmap(_one_basis, in_axes=0)(jnp.eye(knpr, dtype=dtype))
        M_raw = jnp.transpose(cols, (1, 2, 0)).reshape((nbins, k_folds, npr, k_folds, npr))
        clip_b = jnp.transpose(clip_f, (1, 0, 2))  # (nbins, k_folds, npr)

        M_tt_5d = clip_b[:, :, :, None, None] * M_raw * clip_b[:, None, None, :, :]
        if split_lk:
            M_tt = M_tt_5d.reshape((nbins, knpr, knpr))
        else:
            # Shared logk across folds: collapse (f1, f2) before bin-chunk DGEMM (k^2 -> 1)!
            M_tt = jnp.sum(M_tt_5d, axis=(1, 3))  # (nbins, npr, npr)

        if active_pm_scatter:
            assert pm_procs_j is not None
            M_raw_f1 = jnp.sum(M_raw, axis=1)[:, pm_procs_j, :, :]  # (nbins, n_pm_procs, k_folds, npr)
            M_pt_4d = M_raw_f1 * clip_b[:, None, :, :]
            if split_lk:
                M_pt = M_pt_4d.reshape((nbins, n_pm_procs, knpr))
            else:
                M_pt = jnp.sum(M_pt_4d, axis=2)  # (nbins, n_pm_procs, npr)
            M_pp = jnp.sum(M_raw_f1, axis=2)[:, :, pm_procs_j]  # (nbins, n_pm_procs, n_pm_procs)
        else:
            M_pt = dummy
            M_pp = dummy

        return M_tt, M_pt, M_pp

    if use_split_k:
        assert plan is not None
        mat_obs_sp, indptr_obs, spec_obs = _make_split_bin_chunk_materializer(
            fitter, plan, is_folds=False
        )
        mat_f_sp, indptr_f, spec_f = (
            _make_split_bin_chunk_materializer(fitter, plan, is_folds=True)
            if split_lk
            else (None, None, None)
        )
        tiles_d = _sym_upper_tiles(k_d)
        tiles_s = _sym_upper_tiles(cap_s)
        finalize_fn = wrap(
            _make_finalize_split_fn(
                plan, dtype=dtype, has_lin_pm=has_lin_pm, n_lin=n_lin, tiles_d=tiles_d
            )
        )

        def _accum_split_k(
            H_dd_in, H_ds_in, H_ss_in, H_pt_d_in, H_pt_s_in, H_pp_in,
            lk_o, lk_fl, M_tt_all, M_pt_all, M_pp_all, d1_all, pidx_all, coeff_all,
            b0, rc, p0_o, cnt_o, p0_f_arr, cnt_f_arr, inv_s_map, act_s_local,
        ):
            need_o = (not split_lk) or use_fold_bound
            Ld_o, Ls_o = mat_obs_sp(lk_o, b0, rc, p0_o, cnt_o, inv_s_map) if need_o else (None, None)
            if split_lk:
                assert mat_f_sp is not None
                Ld_list, Ls_list = [], []
                for f_idx in range(k_folds):
                    r0_f = jnp.int32(f_idx * nbins) + b0
                    Ld_fl, Ls_fl = mat_f_sp(lk_fl, r0_f, rc, p0_f_arr[f_idx], cnt_f_arr[f_idx], inv_s_map)
                    if use_fold_bound:
                        assert Ld_o is not None and Ls_o is not None
                        d1_c = slice_pad_bins(d1_all[f_idx], b0, rc, cb)[:, :, None]
                        if k_d > 0:
                            Ld_list.append(Ld_o + d1_c * (Ld_fl - Ld_o))
                        if cap_s > 0:
                            Ls_list.append(Ls_o + d1_c * (Ls_fl - Ls_o))
                    else:
                        if k_d > 0:
                            Ld_list.append(Ld_fl)
                        if cap_s > 0:
                            Ls_list.append(Ls_fl)
                Ld_all = jnp.concatenate(Ld_list, axis=1) if k_d > 0 else None
                Ls_all = jnp.concatenate(Ls_list, axis=1) if cap_s > 0 else None
            else:
                Ld_all = Ld_o if k_d > 0 else None
                Ls_all = Ls_o if cap_s > 0 else None

            M_c = slice_pad_bins(M_tt_all, b0, rc, cb)
            H_dd_out = H_dd_in
            if k_d > 0:
                assert Ld_all is not None
                Ud_2d = jnp.einsum("bmn,bnk->bmk", M_c, Ld_all).reshape((cb * m_rows, k_d))
                H_dd_out = _sym_upper_matmul_update(
                    H_dd_out, Ud_2d, Ld_all.reshape((cb * m_rows, k_d)), tiles_d
                )
                if cap_s > 0:
                    assert Ls_all is not None
                    H_ds_out = H_ds_in.at[:, act_s_local].add(
                        Ud_2d.T @ Ls_all.reshape((cb * m_rows, cap_s)), mode="drop"
                    )
                else:
                    H_ds_out = H_ds_in
            else:
                H_ds_out = H_ds_in

            if cap_s > 0:
                assert Ls_all is not None
                Us_2d = jnp.einsum("bmn,bnk->bmk", M_c, Ls_all).reshape((cb * m_rows, cap_s))
                H_ss_c = _sym_upper_matmul_update(
                    jnp.zeros((cap_s, cap_s), dtype=dtype),
                    Us_2d,
                    Ls_all.reshape((cb * m_rows, cap_s)),
                    tiles_s,
                )
                H_ss_out = H_ss_in.at[act_s_local[:, None], act_s_local[None, :]].add(
                    _mirror_upper_tiles(H_ss_c, tiles_s), mode="drop"
                )
            else:
                H_ss_out = H_ss_in

            if active_pm_scatter:
                J_c = _build_J_c(pidx_all, coeff_all, b0, rc)
                J_2d = J_c.reshape((n_lin, cb * n_pm_procs))
                M_pt_c = slice_pad_bins(M_pt_all, b0, rc, cb)
                if k_d > 0:
                    assert Ld_all is not None
                    Upt_d = jnp.einsum("bpn,bnk->bpk", M_pt_c, Ld_all)
                    H_pt_d_out = H_pt_d_in + J_2d @ Upt_d.reshape((cb * n_pm_procs, k_d))
                else:
                    H_pt_d_out = H_pt_d_in
                if cap_s > 0:
                    assert Ls_all is not None
                    Upt_s = jnp.einsum("bpn,bnk->bpk", M_pt_c, Ls_all)
                    H_pt_s_out = H_pt_s_in.at[:, act_s_local].add(
                        J_2d @ Upt_s.reshape((cb * n_pm_procs, cap_s)), mode="drop"
                    )
                else:
                    H_pt_s_out = H_pt_s_in
                M_pp_c = slice_pad_bins(M_pp_all, b0, rc, cb)
                JM = jnp.einsum("ibp,bpq->ibq", J_c, M_pp_c)
                H_pp_out = H_pp_in + JM.reshape((n_lin, cb * n_pm_procs)) @ J_2d.T
            else:
                H_pt_d_out = H_pt_d_in
                H_pt_s_out = H_pt_s_in
                H_pp_out = H_pp_in

            return H_dd_out, H_ds_out, H_ss_out, H_pt_d_out, H_pt_s_out, H_pp_out

        entry = (
            wrap(_build_M_split),
            wrap_donate_split(_accum_split_k),
            indptr_obs,
            spec_obs,
            indptr_f,
            spec_f,
            finalize_fn,
            (),
        )
        cache_dict[key] = entry
        return entry

    # --- Full-K split-meat path with symmetric half-triangle + PM fusion ---
    mat_obs, indptr_obs, spec_obs = fitter._make_bin_chunk_materializer(is_folds=False, cb=cb)
    mat_f, indptr_f, spec_f = (
        fitter._make_bin_chunk_materializer(is_folds=True, cb=cb)
        if split_lk
        else (None, None, None)
    )
    tiles_full = _sym_upper_tiles(K)

    def _accum_split(
        H_tt_in, H_pt_in, H_pp_in,
        lk_o, lk_fl, M_tt_all, M_pt_all, M_pp_all, d1_all, pidx_all, coeff_all,
        b0, rc, p0_o, cnt_o, p0_f_arr, cnt_f_arr,
    ):
        need_o = (not split_lk) or use_fold_bound
        L_o = mat_obs(lk_o, b0, rc, p0_o, cnt_o) if need_o else None
        if split_lk:
            assert mat_f is not None
            L_list = []
            for f_idx in range(k_folds):
                r0_f = jnp.int32(f_idx * nbins) + b0
                L_fl = mat_f(lk_fl, r0_f, rc, p0_f_arr[f_idx], cnt_f_arr[f_idx])
                if use_fold_bound:
                    assert L_o is not None
                    d1_c = slice_pad_bins(d1_all[f_idx], b0, rc, cb)[:, :, None]
                    L_list.append(L_o + d1_c * (L_fl - L_o))
                else:
                    L_list.append(L_fl)
            L_all = jnp.concatenate(L_list, axis=1)  # (cb, k*npr, K)
        else:
            assert L_o is not None
            L_all = L_o  # (cb, npr, K)

        M_c = slice_pad_bins(M_tt_all, b0, rc, cb)
        U_c = jnp.einsum("bmn,bnk->bmk", M_c, L_all)
        H_tt_out = _sym_upper_matmul_update(
            H_tt_in, U_c.reshape((cb * m_rows, K)), L_all.reshape((cb * m_rows, K)), tiles_full
        )

        if active_pm_scatter:
            J_c = _build_J_c(pidx_all, coeff_all, b0, rc)
            J_2d = J_c.reshape((n_lin, cb * n_pm_procs))
            M_pt_c = slice_pad_bins(M_pt_all, b0, rc, cb)
            U_pt = jnp.einsum("bpn,bnk->bpk", M_pt_c, L_all)
            H_pt_out = H_pt_in + J_2d @ U_pt.reshape((cb * n_pm_procs, K))
            M_pp_c = slice_pad_bins(M_pp_all, b0, rc, cb)
            JM = jnp.einsum("ibp,bpq->ibq", J_c, M_pp_c)
            H_pp_out = H_pp_in + JM.reshape((n_lin, cb * n_pm_procs)) @ J_2d.T
        else:
            H_pt_out = H_pt_in
            H_pp_out = H_pp_in
        return H_tt_out, H_pt_out, H_pp_out

    mirror_fn = wrap(lambda H: _mirror_upper_tiles(H, tiles_full)) if tiles_full else None
    entry = (
        wrap(_build_M_split),
        wrap_donate_full(_accum_split),
        indptr_obs,
        spec_obs,
        indptr_f,
        spec_f,
        mirror_fn,
        tiles_full,
    )
    cache_dict[key] = entry
    return entry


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
    m_rows = (k_folds * npr) if split_lk else npr

    pm_tbl = fitter._get_log_linear_pm_table()
    if pm_tbl is not None:
        covered_mask, lin_idxs_np, _, pm_procs_j, pidx_j, coeff_j = pm_tbl
        has_lin_pm = True
        n_lin = int(lin_idxs_np.size)
        n_pm_procs = int(pm_procs_j.shape[0])
        max_terms = int(pidx_j.shape[-1])
    else:
        covered_mask = None
        lin_idxs_np = None
        pm_procs_j = None
        pidx_j = jnp.zeros((1,), dtype=jnp.int32)
        coeff_j = jnp.zeros((1,), dtype=fitter.dtype)
        has_lin_pm = False
        n_lin = 0
        n_pm_procs = 0
        max_terms = 0

    pm_bytes_per_bin = (n_lin * n_pm_procs * 8 * 2) if (has_lin_pm and n_pm_procs > 0) else 0
    bytes_per_bin = max(8, int(m_rows * K * 8 * 3) + pm_bytes_per_bin)
    cb_max = _vd.choose_fold_chunk_size_safe(fitter.nbins, bytes_per_bin, 768 * 1024 * 1024, 1024)

    lk_obs = mt[1]
    lk_f = mt[3]
    plan = _get_hybrid_k_partition_plan(
        fitter, lk_obs, lk_f, split_lk=split_lk, k_folds=(k_folds if split_lk else 1), cb_max=cb_max
    )
    cb = plan.cb if plan is not None else cb_max

    (
        build_M_split,
        accum_fn,
        indptr_obs,
        spec_obs,
        indptr_f,
        spec_f,
        post_fn,
        tiles_full,
    ) = get_bin_dgemm_split_meat_kernels(
        fitter,
        k_folds=k_folds,
        split_lk=split_lk,
        use_fold_bound=use_fold_bound,
        cb=cb,
        has_lin_pm=has_lin_pm,
        n_lin=n_lin,
        n_pm_procs=n_pm_procs,
        max_terms=max_terms,
        pm_procs_j=pm_procs_j,
        plan=plan,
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

    M_tt_all, M_pt_all, M_pp_all = build_M_split(
        clip_f, S, F0, Fmean, v, inv_vsum, g_f0, W_A0, W_B0, g_fm, W_Am, W_Bm
    )

    H_pp = (
        jnp.zeros((n_lin, n_lin), dtype=fitter.dtype)
        if has_lin_pm
        else jnp.zeros((1,), dtype=fitter.dtype)
    )

    if plan is not None:
        H_dd = jnp.zeros((plan.k_d, plan.k_d), dtype=fitter.dtype)
        H_ds = jnp.zeros((plan.k_d, plan.k_s), dtype=fitter.dtype)
        H_ss = jnp.zeros((plan.k_s, plan.k_s), dtype=fitter.dtype)
        H_pt_d = (
            jnp.zeros((n_lin, plan.k_d), dtype=fitter.dtype)
            if has_lin_pm
            else jnp.zeros((1,), dtype=fitter.dtype)
        )
        H_pt_s = (
            jnp.zeros((n_lin, plan.k_s), dtype=fitter.dtype)
            if has_lin_pm
            else jnp.zeros((1,), dtype=fitter.dtype)
        )
        for b0, rc, inv_s_map, act_s_local in plan.chunks:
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
            H_dd, H_ds, H_ss, H_pt_d, H_pt_s, H_pp = accum_fn(
                H_dd, H_ds, H_ss, H_pt_d, H_pt_s, H_pp,
                lk_obs, lk_f, M_tt_all, M_pt_all, M_pp_all, d1_fb, pidx_j, coeff_j,
                jnp.int32(b0), jnp.int32(rc), p0_o, cnt_o,
                jnp.stack(p0_fl, axis=0), jnp.stack(cnt_fl, axis=0),
                inv_s_map, act_s_local,
            )
        H_tt, H_pt = post_fn(H_dd, H_ds, H_ss, H_pt_d, H_pt_s)
    else:
        H_tt = jnp.zeros((K, K), dtype=fitter.dtype)
        H_pt = (
            jnp.zeros((n_lin, K), dtype=fitter.dtype)
            if has_lin_pm
            else jnp.zeros((1,), dtype=fitter.dtype)
        )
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
            H_tt, H_pt, H_pp = accum_fn(
                H_tt, H_pt, H_pp,
                lk_obs, lk_f, M_tt_all, M_pt_all, M_pp_all, d1_fb, pidx_j, coeff_j,
                jnp.int32(b0), jnp.int32(rc), p0_o, cnt_o,
                jnp.stack(p0_fl, axis=0), jnp.stack(cnt_fl, axis=0),
            )
        if post_fn is not None and tiles_full:
            H_tt = post_fn(H_tt)

    active_pm = np.where((~fitter.frozen_mask) & (np.arange(fitter.npar) < fitter.nparams))[0]
    need_pm_hvp = bool(
        active_pm.size > 0
        and (covered_mask is None or np.any(~covered_mask[active_pm]))
    )
    pm_chunk = fitter._get_linearized_split_meat_kernels()[1] if need_pm_hvp else None
    return np.asarray(
        fitter._finalize_bin_dgemm_matrix(
            H_tt,
            pm_chunk,
            cache,
            mt,
            extra_factor=1.3,
            H_pt=H_pt if has_lin_pm else None,
            H_pp=H_pp if has_lin_pm else None,
            lin_param_idxs=lin_idxs_np,
            covered_pm_mask=covered_mask,
            return_jax=False,
        ),
        dtype=np.float64,
    )
