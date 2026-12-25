"""Verus-verified Hybrid Per-Process Dense + BCSR Sparse `logk` / `logk_folds` Contraction.

Exploits the bimodal sparsity structure of CMS production systematic tensors:
  - Global systematics (e.g. PDF, QCD scales) are >90% dense on heavy processes ->
    packed per-process into contiguous FP64 blocks for peak cuBLAS DGEMV/DGEMM.
  - Localized systematics (e.g. per-eta/pt/charge calibration, Fake, minor backgrounds)
    are ~1-2% nonzero -> stored in a single process-major BCSR matrix for cuSPARSE SpMV/SpMM.
  - All-zero process-columns are dropped completely.

Column classification, disjointness, completeness, algebraic dot-product exactness,
and strict memory reduction are formally proved in Verus (`verus/src/sparse_partition.rs`).
All GPU arrays are passed explicitly inside the `model_tensors` pytree (ZERO closed-over constants).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
from jax.experimental import sparse as jsparse
import numpy as np

from . import _verus_native as _vn

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HybridLogkSpec:
    """Static metadata (hashable, non-array) describing a `HybridLogk` layout."""

    n_rows: int  # nbins (or n_folds * nbins)
    n_folds: int  # 1 for nominal logk, k for logk_folds
    nbins: int
    nproc: int
    k_dim: int
    dense_proc_ids: tuple[int, ...]  # processes with >= 1 dense column
    has_sparse: bool
    s_nnz: int
    dense_bytes: int
    hybrid_bytes: int


def build_hybrid_logk_from_host(
    arr: np.ndarray,
    *,
    n_folds: int = 1,
    nbins: int,
    nproc: int,
    k_dim: int,
    thresh_num: int = 1,
    thresh_den: int = 4,
    min_dense_bytes: int = 2 * 1024 * 1024,
    savings_num: int = 3,
    savings_den: int = 4,
    chunk_rows: int = 2048,
    force: bool = False,
) -> Optional[tuple[tuple[Any, ...], HybridLogkSpec, np.ndarray]]:
    """Compress a host FP64 `logk` or `logk_folds` array into GPU `HybridLogk` buffers.

    Delegates Pass 1 (per-proc nnz counting, Verus column tri-partition, savings gate)
    and Pass 2 (single-pass dense-block & process-major CSR packing) to Verus-verified
    native Rust (`verus/src/preprocess.rs`).
    """
    del chunk_rows  # streaming single-pass verified Rust kernel needs no host chunk slices
    n_rows = int(n_folds) * int(nbins)
    if n_rows <= 0 or nproc <= 0 or k_dim <= 0:
        return None

    arr_3d = np.asarray(arr, dtype=np.float64).reshape((n_rows, int(nproc), int(k_dim)))
    dense_bytes = int(n_rows * nproc * k_dim * 8)

    packed = _vn.hybrid_count_and_pack(
        arr_3d,
        thresh_num=thresh_num,
        thresh_den=thresh_den,
        min_dense_bytes=min_dense_bytes,
        savings_num=savings_num,
        savings_den=savings_den,
        force=force,
    )
    if packed is None:
        return None

    (
        dense_proc_ids,
        dense_blocks_host,
        dense_idxs_host,
        s_data_np,
        s_indices_np,
        s_indptr_np,
        s_local_rows_np,
        est_dense_bytes,
        est_sparse_bytes,
    ) = packed

    est_sparse_nnz = int(s_data_np.size)
    has_sparse = est_sparse_nnz > 0
    hybrid_bytes = est_dense_bytes + est_sparse_bytes

    dense_blocks_j = tuple(jax.device_put(blk) for blk in dense_blocks_host)
    dense_idxs_j = tuple(jax.device_put(idx) for idx in dense_idxs_host)
    s_indptr_host = s_indptr_np.copy()
    arrays = (
        dense_blocks_j,
        dense_idxs_j,
        jax.device_put(s_data_np),
        jax.device_put(s_indices_np),
        jax.device_put(s_indptr_np),
        jax.device_put(s_local_rows_np),
    )

    spec = HybridLogkSpec(
        n_rows=n_rows,
        n_folds=int(n_folds),
        nbins=int(nbins),
        nproc=int(nproc),
        k_dim=int(k_dim),
        dense_proc_ids=tuple(dense_proc_ids),
        has_sparse=has_sparse,
        s_nnz=est_sparse_nnz,
        dense_bytes=dense_bytes,
        hybrid_bytes=hybrid_bytes,
    )
    logger.info(
        f"[hybrid_logk] compressed ({n_folds}x{nbins}x{nproc}x{k_dim}): "
        f"{dense_bytes / 1e6:.1f} MB -> {hybrid_bytes / 1e6:.1f} MB "
        f"({dense_bytes / max(hybrid_bytes, 1):.2f}x smaller; "
        f"dense={est_dense_bytes / 1e6:.1f} MB across {len(dense_proc_ids)}/{nproc} procs, "
        f"BCSR={est_sparse_bytes / 1e6:.1f} MB, nnz={est_sparse_nnz})"
    )
    return arrays, spec, s_indptr_host


def hybrid_logk_matvec(
    arrays: tuple[Any, ...],
    spec: HybridLogkSpec,
    mta: jax.Array,
) -> jax.Array:
    """Exact pure-JAX contraction `L @ mta` returning shape `(nbins, nproc)` or `(n_folds, nbins, nproc)`.

    Composes transparently with `jax.jit`, `jax.grad`, `jax.jvp`, and `jax.vmap`.
    """
    dense_blocks, dense_idxs, s_data, s_indices, s_indptr = arrays[:5]

    # Sparse BCSR part (process-major [nproc * n_rows, k_dim] -> [n_rows, nproc])
    if spec.has_sparse:
        bcsr = jsparse.BCSR(
            (s_data, s_indices, s_indptr),
            shape=(spec.nproc * spec.n_rows, spec.k_dim),
        )
        sp_flat = bcsr @ mta  # (nproc * n_rows,)
        out = sp_flat.reshape((spec.nproc, spec.n_rows)).T  # (n_rows, nproc)
    else:
        out = None

    # Dense per-process cuBLAS blocks
    if spec.dense_proc_ids:
        dense_map = {
            p: blk @ mta[idx]
            for p, blk, idx in zip(spec.dense_proc_ids, dense_blocks, dense_idxs)
        }
        if out is None:
            zero_col = jnp.zeros((spec.n_rows,), dtype=mta.dtype)
            cols = [dense_map.get(p, zero_col) for p in range(spec.nproc)]
            out = jnp.stack(cols, axis=-1)
        else:
            # Add only active dense columns without extra zero allocations
            cols = [
                (out[:, p] + dense_map[p]) if p in dense_map else out[:, p]
                for p in range(spec.nproc)
            ]
            out = jnp.stack(cols, axis=-1)
    elif out is None:
        out = jnp.zeros((spec.n_rows, spec.nproc), dtype=mta.dtype)

    if spec.n_folds > 1:
        return out.reshape((spec.n_folds, spec.nbins, spec.nproc))
    return out


def hybrid_logk_rmatvec(
    arrays: tuple[Any, ...],
    spec: HybridLogkSpec,
    u_z: jax.Array,
) -> jax.Array:
    """Exact adjoint contraction `L^T @ u_z` returning shape `(k_dim,)`.

    Uses direct per-process `blk.T @ u_p` for dense blocks and JAX's built-in
    cuSPARSE transpose VJP for the BCSR residual (zero extra GPU memory).
    """
    dense_blocks, dense_idxs, s_data, s_indices, s_indptr = arrays[:5]
    u_2d = u_z.reshape((spec.n_rows, spec.nproc))

    if spec.has_sparse:
        bcsr = jsparse.BCSR(
            (s_data, s_indices, s_indptr),
            shape=(spec.nproc * spec.n_rows, spec.k_dim),
        )
        u_pmaj = u_2d.T.reshape((spec.nproc * spec.n_rows,))
        _, vjp_fn = jax.vjp(lambda m: bcsr @ m, jnp.zeros((spec.k_dim,), dtype=u_z.dtype))
        out = vjp_fn(u_pmaj)[0]
    else:
        out = jnp.zeros((spec.k_dim,), dtype=u_z.dtype)

    for p, blk, idx in zip(spec.dense_proc_ids, dense_blocks, dense_idxs):
        out = out.at[idx].add(blk.T @ u_2d[:, p])

    return out


def compute_chunk_sparse_caps(
    s_indptr_host: np.ndarray,
    spec: HybridLogkSpec,
    chunk_bins: int,
) -> tuple[int, ...]:
    """Compute exact per-process max sparse nnz across all `(fold, bin_chunk)` windows."""
    if not spec.has_sparse:
        return tuple(0 for _ in range(spec.nproc))
    return _vn.compute_chunk_sparse_caps(
        s_indptr_host, spec.n_folds, spec.nbins, spec.nproc, int(chunk_bins)
    )


def materialize_hybrid_bin_chunk(
    arrays: tuple[Any, ...],
    spec: HybridLogkSpec,
    r0: jax.Array,
    rc: jax.Array,
    ptr0_per_proc: jax.Array,
    cnt_per_proc: jax.Array,
    *,
    cb: int,
    caps_per_proc: tuple[int, ...],
) -> jax.Array:
    """Materialize a `(cb, nproc, k_dim)` dense bin chunk from `HybridLogk` on GPU.

    Uses fixed static shapes `(cb, caps_per_proc)` with `dynamic_slice` + masking so XLA
    compiles ONCE across all chunks and folds (zero host->device data copy per chunk).
    Rows `>= rc` are strictly zeroed.
    """
    dense_blocks, dense_idxs, s_data, s_indices, _, s_local_rows = arrays
    L_c = jnp.zeros((cb, spec.nproc, spec.k_dim), dtype=jnp.float64)
    row_mask = (jnp.arange(cb, dtype=jnp.int32) < rc)[:, None]

    # 1. Dense blocks (direct coalesced dynamic_slice per active process)
    # Clamp start index so dynamic_slice never reads past n_rows; mask out rows >= rc.
    safe_r0 = jnp.minimum(r0, jnp.int32(max(0, spec.n_rows - cb)))
    row_shift = r0 - safe_r0
    zero_i32 = jnp.int32(0)
    for p, blk, idx in zip(spec.dense_proc_ids, dense_blocks, dense_idxs):
        d_cols = int(blk.shape[1])
        if spec.n_rows >= cb:
            sl = jax.lax.dynamic_slice(blk, (safe_r0, zero_i32), (cb, d_cols))
            # If r0 > safe_r0 (tail chunk where n_rows - r0 < cb), shift rows left by row_shift
            # via safe gather indices in [0, cb-1], then zero out >= rc.
            gather_idx = jnp.minimum(jnp.arange(cb, dtype=jnp.int32) + row_shift, cb - 1)
            sl_aligned = jnp.where(row_mask, sl[gather_idx], 0.0)
        else:
            # Tiny workspace where n_rows < cb
            sl_aligned = jnp.zeros((cb, d_cols), dtype=jnp.float64).at[: spec.n_rows, :].set(blk)
            sl_aligned = jnp.where(row_mask, sl_aligned, 0.0)
        L_c = L_c.at[:, p, idx].set(sl_aligned)

    # 2. Sparse entries (disjoint from dense columns by Verus `partition_columns` theorem!)
    if spec.has_sparse:
        s_len = int(s_data.shape[0])
        for p in range(spec.nproc):
            cap = int(caps_per_proc[p])
            if cap <= 0:
                continue
            p0 = ptr0_per_proc[p]
            cnt = cnt_per_proc[p]
            if s_len >= cap:
                safe_p0 = jnp.minimum(p0, jnp.int32(s_len - cap))
                p_shift = p0 - safe_p0
                vals_w = jax.lax.dynamic_slice(s_data, (safe_p0,), (cap,))
                cols_w = jax.lax.dynamic_slice(s_indices, (safe_p0,), (cap,))
                rows_w = jax.lax.dynamic_slice(s_local_rows, (safe_p0,), (cap,))
                g_idx = jnp.minimum(jnp.arange(cap, dtype=jnp.int32) + p_shift, cap - 1)
                vals = vals_w[g_idx]
                cols = cols_w[g_idx]
                rows = rows_w[g_idx] - r0
            else:
                g_idx = jnp.minimum(p0 + jnp.arange(cap, dtype=jnp.int32), max(0, s_len - 1))
                vals = s_data[g_idx]
                cols = s_indices[g_idx]
                rows = s_local_rows[g_idx] - r0

            valid = (jnp.arange(cap, dtype=jnp.int32) < cnt) & (rows >= 0) & (rows < rc)
            vals_m = jnp.where(valid, vals, 0.0)
            rows_m = jnp.where(valid, rows, 0)
            cols_m = jnp.where(valid, cols, 0)
            L_c = L_c.at[rows_m, p, cols_m].add(vals_m)

    return L_c


def materialize_hybrid_bin_chunk_split(
    arrays: tuple[Any, ...],
    spec: HybridLogkSpec,
    r0: jax.Array,
    rc: jax.Array,
    ptr0_per_proc: jax.Array,
    cnt_per_proc: jax.Array,
    inv_s_map: jax.Array,
    *,
    cb: int,
    caps_per_proc: tuple[int, ...],
    k_d: int,
    cap_s: int,
    dense_local_idxs: tuple[jax.Array, ...],
    col_to_d: jax.Array,
    has_d_sparse: bool,
) -> tuple[jax.Array, jax.Array]:
    """Materialize a bin chunk split into `(L_d, L_s)` without densifying inactive sparse columns.

    - ``L_d`` has shape ``(cb, nproc, k_d)`` holding all global-dense columns (including any
      per-process sparse entries belonging to those columns).
    - ``L_s`` has shape ``(cb, nproc, cap_s)`` holding only the chunk-active purely-sparse
      columns, compacted via ``inv_s_map`` (mapping inactive/dense columns to sentinel ``cap_s``
      and dropped via ``mode='drop'``).

    Rows ``>= rc`` and padded sparse slots ``>= n_act`` are strictly zeroed, preserving
    exact algebraic identity with ``materialize_hybrid_bin_chunk``.
    """
    dense_blocks, _, s_data, s_indices, _, s_local_rows = arrays
    row_mask = (jnp.arange(cb, dtype=jnp.int32) < rc)[:, None]

    # 1. Global-dense columns (k_d)
    if k_d > 0:
        L_d = jnp.zeros((cb, spec.nproc, k_d), dtype=jnp.float64)
        safe_r0 = jnp.minimum(r0, jnp.int32(max(0, spec.n_rows - cb)))
        row_shift = r0 - safe_r0
        zero_i32 = jnp.int32(0)
        for p, blk, d_loc_idx in zip(spec.dense_proc_ids, dense_blocks, dense_local_idxs):
            d_cols = int(blk.shape[1])
            if spec.n_rows >= cb:
                sl = jax.lax.dynamic_slice(blk, (safe_r0, zero_i32), (cb, d_cols))
                gather_idx = jnp.minimum(jnp.arange(cb, dtype=jnp.int32) + row_shift, cb - 1)
                sl_aligned = jnp.where(row_mask, sl[gather_idx], 0.0)
            else:
                sl_aligned = jnp.zeros((cb, d_cols), dtype=jnp.float64).at[: spec.n_rows, :].set(blk)
                sl_aligned = jnp.where(row_mask, sl_aligned, 0.0)
            L_d = L_d.at[:, p, d_loc_idx].set(sl_aligned)
    else:
        L_d = jnp.zeros((cb, spec.nproc, 0), dtype=jnp.float64)

    # 2. Sparse entries: scatter into L_d (for cols in D that are sparse on this proc)
    #    and into chunk-compacted L_s (for chunk-active purely-sparse cols in S).
    L_s = (
        jnp.zeros((cb, spec.nproc, cap_s), dtype=jnp.float64)
        if cap_s > 0
        else jnp.zeros((cb, spec.nproc, 0), dtype=jnp.float64)
    )
    if spec.has_sparse and ((k_d > 0 and has_d_sparse) or cap_s > 0):
        s_len = int(s_data.shape[0])
        for p in range(spec.nproc):
            cap = int(caps_per_proc[p])
            if cap <= 0:
                continue
            p0 = ptr0_per_proc[p]
            cnt = cnt_per_proc[p]
            if s_len >= cap:
                safe_p0 = jnp.minimum(p0, jnp.int32(s_len - cap))
                p_shift = p0 - safe_p0
                vals_w = jax.lax.dynamic_slice(s_data, (safe_p0,), (cap,))
                cols_w = jax.lax.dynamic_slice(s_indices, (safe_p0,), (cap,))
                rows_w = jax.lax.dynamic_slice(s_local_rows, (safe_p0,), (cap,))
                g_idx = jnp.minimum(jnp.arange(cap, dtype=jnp.int32) + p_shift, cap - 1)
                vals = vals_w[g_idx]
                cols = cols_w[g_idx]
                rows = rows_w[g_idx] - r0
            else:
                g_idx = jnp.minimum(p0 + jnp.arange(cap, dtype=jnp.int32), max(0, s_len - 1))
                vals = s_data[g_idx]
                cols = s_indices[g_idx]
                rows = s_local_rows[g_idx] - r0

            valid = (jnp.arange(cap, dtype=jnp.int32) < cnt) & (rows >= 0) & (rows < rc)
            vals_m = jnp.where(valid, vals, 0.0)
            rows_m = jnp.where(valid, rows, 0)
            if k_d > 0 and has_d_sparse:
                d_cols_m = jnp.where(valid, col_to_d[cols], jnp.int32(k_d))
                L_d = L_d.at[rows_m, p, d_cols_m].add(vals_m, mode="drop")
            if cap_s > 0:
                s_cols_m = jnp.where(valid, inv_s_map[cols], jnp.int32(cap_s))
                L_s = L_s.at[rows_m, p, s_cols_m].add(vals_m, mode="drop")

    return L_d, L_s


__all__ = [
    "HybridLogkSpec",
    "build_hybrid_logk_from_host",
    "hybrid_logk_matvec",
    "hybrid_logk_rmatvec",
    "compute_chunk_sparse_caps",
    "materialize_hybrid_bin_chunk",
    "materialize_hybrid_bin_chunk_split",
]
