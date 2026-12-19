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
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Optional

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
from jax.experimental import sparse as jsparse
import numpy as np

from . import _verified_dispatch as _vd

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
) -> Optional[tuple[tuple[Any, ...], HybridLogkSpec]]:
    """Compress a host FP64 `logk` or `logk_folds` array into GPU `HybridLogk` buffers.

    Returns `(arrays_pytree, spec)` if Verus-verified `should_use_hybrid_logk` accepts
    compression (or `force=True`), else `None` (caller keeps compact dense 2D buffer).

    `arrays_pytree` layout (all explicit JAX arrays — zero closed-over constants):
        `(dense_blocks_tuple, dense_col_idxs_tuple, s_data, s_indices, s_indptr)`
    """
    n_rows = int(n_folds) * int(nbins)
    if n_rows <= 0 or nproc <= 0 or k_dim <= 0:
        return None

    arr_3d = np.asarray(arr, dtype=np.float64).reshape((n_rows, int(nproc), int(k_dim)))
    dense_bytes = int(n_rows * nproc * k_dim * 8)

    # Fast check before scanning tiny arrays unless forced
    if (not force) and dense_bytes < int(min_dense_bytes):
        return None

    step = max(1, min(int(chunk_rows), n_rows))
    n_workers = max(1, min(int(nproc), 8))

    # Pass 1: exact per-(proc, col) nnz counts parallelized across processes (NumPy releases GIL!)
    def _count_proc(p: int) -> np.ndarray:
        cnt_p = np.zeros((k_dim,), dtype=np.int64)
        for r0 in range(0, n_rows, step):
            r1 = min(n_rows, r0 + step)
            cnt_p += np.count_nonzero(arr_3d[r0:r1, p, :], axis=0)
        return cnt_p

    if n_workers > 1 and dense_bytes >= 32 * 1024 * 1024:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            col_nnz_list = list(pool.map(_count_proc, range(nproc)))
        col_nnz = np.stack(col_nnz_list, axis=0)
    else:
        col_nnz = np.zeros((nproc, k_dim), dtype=np.int64)
        for r0 in range(0, n_rows, step):
            r1 = min(n_rows, r0 + step)
            col_nnz += np.count_nonzero(arr_3d[r0:r1], axis=0)

    # Verus-verified strictly-sorted, pairwise-disjoint column tri-partition per process
    dense_cols_per_proc: list[np.ndarray] = []
    sparse_cols_per_proc: list[np.ndarray] = []
    sparse_nnz_per_proc: list[int] = []
    dense_proc_ids: list[int] = []
    est_dense_bytes = 0
    est_sparse_nnz = 0

    for p in range(nproc):
        d_list, s_list, _ = _vd.partition_columns(
            col_nnz[p].tolist(), n_rows, thresh_num, thresh_den
        )
        d_arr = np.asarray(d_list, dtype=np.int32)
        s_arr = np.asarray(s_list, dtype=np.int32)
        dense_cols_per_proc.append(d_arr)
        sparse_cols_per_proc.append(s_arr)
        if d_arr.size > 0:
            dense_proc_ids.append(p)
            est_dense_bytes += int(n_rows * d_arr.size * 8 + d_arr.size * 4)
        snnz_p = int(np.sum(col_nnz[p, s_arr])) if s_arr.size > 0 else 0
        sparse_nnz_per_proc.append(snnz_p)
        est_sparse_nnz += snnz_p

    est_sparse_bytes = (
        int(est_sparse_nnz * 12 + (nproc * n_rows + 1) * 4) if est_sparse_nnz > 0 else 0
    )
    hybrid_bytes = est_dense_bytes + est_sparse_bytes

    if not force:
        if not _vd.should_use_hybrid_logk(
            dense_bytes,
            hybrid_bytes,
            min_dense_bytes,
            savings_num,
            savings_den,
        ):
            return None

    # Pass 2: build contiguous dense blocks & already-sorted process-major CSR in parallel
    # across processes (single contiguous slice per chunk+proc, zero sorting!).
    has_sparse = est_sparse_nnz > 0
    if has_sparse:
        s_data_np = np.empty((est_sparse_nnz,), dtype=np.float64)
        s_indices_np = np.empty((est_sparse_nnz,), dtype=np.int32)
        s_indptr_np = np.zeros((nproc * n_rows + 1,), dtype=np.int32)
    else:
        s_data_np = np.zeros((0,), dtype=np.float64)
        s_indices_np = np.zeros((0,), dtype=np.int32)
        s_indptr_np = np.zeros((nproc * n_rows + 1,), dtype=np.int32)

    csr_offsets = np.zeros((nproc + 1,), dtype=np.int64)
    for p in range(nproc):
        csr_offsets[p + 1] = csr_offsets[p] + sparse_nnz_per_proc[p]

    dense_blocks_host: list[Optional[np.ndarray]] = [None] * nproc

    def _extract_proc(p: int) -> None:
        d_arr = dense_cols_per_proc[p]
        s_arr = sparse_cols_per_proc[p]
        has_d = d_arr.size > 0
        has_s = s_arr.size > 0 and sparse_nnz_per_proc[p] > 0
        if (not has_d) and (not has_s):
            return
        blk = np.empty((n_rows, d_arr.size), dtype=np.float64) if has_d else None
        pos = int(csr_offsets[p])
        row_base = p * n_rows

        for r0 in range(0, n_rows, step):
            r1 = min(n_rows, r0 + step)
            rc = r1 - r0
            sub_p = np.ascontiguousarray(arr_3d[r0:r1, p, :])
            if blk is not None:
                np.take(sub_p, d_arr, axis=1, out=blk[r0:r1])
            if has_s:
                sub_s = np.take(sub_p, s_arr, axis=1)
                nz_r, nz_c = np.nonzero(sub_s)
                cnt = int(nz_r.size)
                if cnt > 0:
                    s_data_np[pos : pos + cnt] = sub_s[nz_r, nz_c]
                    s_indices_np[pos : pos + cnt] = s_arr[nz_c]
                    s_indptr_np[row_base + r0 + 1 : row_base + r1 + 1] = np.bincount(
                        nz_r, minlength=rc
                    )
                    pos += cnt
        if has_s:
            assert pos == int(csr_offsets[p + 1]), f"CSR nnz mismatch for proc {p}: {pos} vs {csr_offsets[p + 1]}"
        if blk is not None:
            dense_blocks_host[p] = blk

    if n_workers > 1 and dense_bytes >= 32 * 1024 * 1024:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            list(pool.map(_extract_proc, range(nproc)))
    else:
        for p in range(nproc):
            _extract_proc(p)

    dense_blocks_j: list[jax.Array] = []
    dense_idxs_j: list[jax.Array] = []
    for p in dense_proc_ids:
        blk = dense_blocks_host[p]
        assert blk is not None
        dense_blocks_j.append(jax.device_put(blk))
        dense_idxs_j.append(jax.device_put(dense_cols_per_proc[p]))
        dense_blocks_host[p] = None

    if has_sparse:
        np.cumsum(s_indptr_np, out=s_indptr_np)
        assert int(s_indptr_np[-1]) == est_sparse_nnz
        # Precompute per-nonzero local row index (0..n_rows-1) for O(1) GPU bin-chunk materialization
        row_counts_all = np.diff(s_indptr_np)
        row_ids_pmaj = np.repeat(np.arange(nproc * n_rows, dtype=np.int32), row_counts_all)
        s_local_rows_np = (row_ids_pmaj % n_rows).astype(np.int32)
        del row_counts_all, row_ids_pmaj
    else:
        s_local_rows_np = np.zeros((0,), dtype=np.int32)

    s_indptr_host = s_indptr_np.copy()
    s_data_j = jax.device_put(s_data_np)
    s_indices_j = jax.device_put(s_indices_np)
    s_indptr_j = jax.device_put(s_indptr_np)
    s_local_rows_j = jax.device_put(s_local_rows_np)
    del s_data_np, s_indices_np, s_indptr_np, s_local_rows_np

    spec = HybridLogkSpec(
        n_rows=n_rows,
        n_folds=int(n_folds),
        nbins=int(nbins),
        nproc=int(nproc),
        k_dim=int(k_dim),
        dense_proc_ids=tuple(dense_proc_ids),
        has_sparse=has_sparse,
        s_nnz=int(est_sparse_nnz),
        dense_bytes=dense_bytes,
        hybrid_bytes=hybrid_bytes,
    )
    arrays = (
        tuple(dense_blocks_j),
        tuple(dense_idxs_j),
        s_data_j,
        s_indices_j,
        s_indptr_j,
        s_local_rows_j,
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
    cb = max(1, min(int(chunk_bins), spec.nbins))
    caps = []
    for p in range(spec.nproc):
        row_base = p * spec.n_rows
        mx = 0
        for f in range(spec.n_folds):
            f_off = f * spec.nbins
            for b0 in range(0, spec.nbins, cb):
                b1 = min(spec.nbins, b0 + cb)
                c = int(s_indptr_host[row_base + f_off + b1] - s_indptr_host[row_base + f_off + b0])
                if c > mx:
                    mx = c
        caps.append(mx)
    return tuple(caps)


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


__all__ = [
    "HybridLogkSpec",
    "build_hybrid_logk_from_host",
    "hybrid_logk_matvec",
    "hybrid_logk_rmatvec",
    "compute_chunk_sparse_caps",
    "materialize_hybrid_bin_chunk",
]
