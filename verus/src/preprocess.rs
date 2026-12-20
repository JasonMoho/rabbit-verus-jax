//! Verus-verified Native Host Preprocessing, Packing & Validation Kernels.
//!
//! Formally verifies pure non-AD host preprocessing moved out of hand-written Python:
//!   1. Hybrid Dense+BCSR matrix construction & single-pass CSR/dense packing (`hybrid_logk.py`)
//!   2. Exact per-process chunk sparse capacity computation (`hybrid_logk.py`)
//!   3. Barlow-Beeston host statistics, variance & mask computation (`bbstat.py`)
//!   4. K-fold MC-stat low-kstat opt-out & noisy-fold template sharing (`mcstat.py`)
//!   5. HDF5 workspace layout & systematic/parameter-group index validation (`io_and_aux.py`, `fitter.py`)
//!   6. Constraint bound validation & active-bound face classification (`constraints.py`)
//!
//! 0 `admit`, 0 `assume`, 0 `external_body`.
//! Only postcondition-free `assume_specification` for Rust `core` `f64` primitives.

use vstd::prelude::*;
use crate::sparse_partition::{ColKind, classify_column};

verus! {

pub assume_specification [ f64::sqrt ] (x: f64) -> f64;
pub assume_specification [ f64::abs ] (x: f64) -> f64;
pub assume_specification [ f64::is_nan ] (x: f64) -> bool;
pub assume_specification [ f64::is_finite ] (x: f64) -> bool;

proof fn lemma_step_mul_bound(i: usize, n: usize, stride: usize)
    requires
        i < n,
    ensures
        (i as int) * (stride as int) + (stride as int) == (i as int + 1) * (stride as int),
        (i as int + 1) * (stride as int) <= (n as int) * (stride as int),
{
    assert((i as int) * (stride as int) + (stride as int) == (i as int + 1) * (stride as int))
        by (nonlinear_arith);
    assert((i as int + 1) * (stride as int) <= (n as int) * (stride as int))
        by (nonlinear_arith)
        requires i < n, stride >= 0;
}

proof fn lemma_mul_ge_one(a: usize, b: usize)
    requires
        a >= 1,
        b >= 1,
    ensures
        (a as int) * (b as int) >= 1,
{
    assert((a as int) * (b as int) >= 1) by (nonlinear_arith)
        requires a >= 1, b >= 1;
}

proof fn lemma_mul_le_mul(a: usize, b: int, c: int)
    requires
        a >= 1,
        b >= 0,
        (a as int) * b == c,
    ensures
        b <= c,
{
    assert(b <= (a as int) * b) by (nonlinear_arith)
        requires a >= 1, b >= 0;
}

// ============================================================================
// 1. Hybrid Dense + BCSR Matrix Construction, Partitioning & Single-Pass Packing
// ============================================================================

/// Count exact nonzero FP64 entries per `(proc, col)` over row-major `[n_rows, nproc, k_dim]`.
pub fn count_col_nnz_3d(
    arr: &[f64],
    n_rows: usize,
    nproc: usize,
    k_dim: usize,
    out_nnz: &mut [u64],
)
    requires
        n_rows > 0,
        nproc > 0,
        k_dim > 0,
        (nproc as int) * (k_dim as int) == old(out_nnz)@.len(),
        (n_rows as int) * (old(out_nnz)@.len() as int) == arr@.len(),
    ensures
        final(out_nnz)@.len() == old(out_nnz)@.len(),
        forall|idx: int| 0 <= idx < final(out_nnz)@.len() ==> final(out_nnz)@[idx] <= (n_rows as u64),
{
    let arr_len = arr.len();
    let row_stride = out_nnz.len();
    let mut z: usize = 0;
    while z < row_stride
        invariant
            0 <= z <= row_stride,
            out_nnz@.len() == row_stride,
            row_stride == old(out_nnz)@.len(),
            forall|k: int| 0 <= k < z ==> out_nnz@[k] == 0u64,
        decreases row_stride - z,
    {
        out_nnz[z] = 0u64;
        z = z + 1;
    }

    let mut r: usize = 0;
    let mut row_off: usize = 0;
    while r < n_rows
        invariant
            0 <= r <= n_rows,
            out_nnz@.len() == row_stride,
            row_stride == old(out_nnz)@.len(),
            arr@.len() == arr_len,
            (row_off as int) == (r as int) * (row_stride as int),
            (n_rows as int) * (row_stride as int) == (arr_len as int),
            forall|k: int| 0 <= k < row_stride ==> out_nnz@[k] <= (r as u64),
        decreases n_rows - r,
    {
        proof { lemma_step_mul_bound(r, n_rows, row_stride); }
        let mut idx: usize = 0;
        while idx < row_stride
            invariant
                0 <= idx <= row_stride,
                0 <= r < n_rows,
                out_nnz@.len() == row_stride,
                arr@.len() == arr_len,
                (row_off as int) + (row_stride as int) <= (arr_len as int),
                forall|k: int| 0 <= k < idx ==> out_nnz@[k] <= (r as u64) + 1u64,
                forall|k: int| idx <= k < row_stride ==> out_nnz@[k] <= (r as u64),
            decreases row_stride - idx,
        {
            if arr[row_off + idx] != 0.0 {
                let prev = out_nnz[idx];
                out_nnz[idx] = prev + 1u64;
            }
            idx = idx + 1;
        }
        row_off = row_off + row_stride;
        r = r + 1;
    }
}

/// Classify all `(proc, col)` entries into `{0=Zero, 1=Sparse, 2=Dense}` using verified
/// `classify_column`, assigning dense column positions, per-process dense counts, and sparse nnz.
/// Returns `(total_dense_cols_sum, total_sparse_nnz)`.
pub fn classify_and_plan_hybrid(
    col_nnz: &[u64],
    n_rows: usize,
    nproc: usize,
    k_dim: usize,
    thresh_num: u64,
    thresh_den: u64,
    out_col_kind: &mut [u8],
    out_col_dense_pos: &mut [usize],
    out_dense_counts: &mut [usize],
    out_sparse_nnz: &mut [usize],
) -> (totals: (u64, u64))
    requires
        n_rows > 0,
        nproc > 0,
        k_dim > 0,
        thresh_den > 0,
        thresh_num <= thresh_den,
        (nproc as int) * (k_dim as int) == col_nnz@.len(),
        old(out_col_kind)@.len() == col_nnz@.len(),
        old(out_col_dense_pos)@.len() == col_nnz@.len(),
        old(out_dense_counts)@.len() == nproc,
        old(out_sparse_nnz)@.len() == nproc,
    ensures
        final(out_col_kind)@.len() == col_nnz@.len(),
        final(out_col_dense_pos)@.len() == col_nnz@.len(),
        final(out_dense_counts)@.len() == nproc,
        final(out_sparse_nnz)@.len() == nproc,
        forall|i: int| 0 <= i < final(out_col_kind)@.len() ==> final(out_col_kind)@[i] <= 2u8,
        forall|p: int| 0 <= p < nproc ==> final(out_dense_counts)@[p] <= k_dim,
{
    let pk_len = col_nnz.len();
    let mut total_dense_cols: u64 = 0;
    let mut total_sparse_nnz: u64 = 0;
    let mut p: usize = 0;
    let mut p_off: usize = 0;

    while p < nproc
        invariant
            0 <= p <= nproc,
            col_nnz@.len() == pk_len,
            (p_off as int) == (p as int) * (k_dim as int),
            (nproc as int) * (k_dim as int) == (pk_len as int),
            p_off <= pk_len,
            out_col_kind@.len() == pk_len,
            out_col_dense_pos@.len() == pk_len,
            out_dense_counts@.len() == nproc,
            out_sparse_nnz@.len() == nproc,
            n_rows > 0,
            thresh_den > 0,
            thresh_num <= thresh_den,
            forall|i: int| 0 <= i < p_off ==> out_col_kind@[i] <= 2u8,
            forall|q: int| 0 <= q < p ==> out_dense_counts@[q] <= k_dim,
        decreases nproc - p,
    {
        proof { lemma_step_mul_bound(p, nproc, k_dim); }
        let mut d_cnt: usize = 0;
        let mut s_nnz: usize = 0;
        let mut c: usize = 0;
        while c < k_dim
            invariant
                0 <= c <= k_dim,
                0 <= p < nproc,
                col_nnz@.len() == pk_len,
                (p_off as int) + (k_dim as int) <= (pk_len as int),
                out_col_kind@.len() == pk_len,
                out_col_dense_pos@.len() == pk_len,
                out_dense_counts@.len() == nproc,
                out_sparse_nnz@.len() == nproc,
                n_rows > 0,
                thresh_den > 0,
                thresh_num <= thresh_den,
                d_cnt <= c,
                forall|i: int| 0 <= i < p_off + c ==> out_col_kind@[i] <= 2u8,
                forall|q: int| 0 <= q < p ==> out_dense_counts@[q] <= k_dim,
            decreases k_dim - c,
        {
            let raw_nnz = col_nnz[p_off + c];
            let nnz_val = if raw_nnz > (n_rows as u64) { n_rows as u64 } else { raw_nnz };
            let kind = classify_column(nnz_val, n_rows as u64, thresh_num, thresh_den);
            match kind {
                ColKind::Zero => {
                    out_col_kind[p_off + c] = 0u8;
                    out_col_dense_pos[p_off + c] = 0usize;
                },
                ColKind::Sparse => {
                    out_col_kind[p_off + c] = 1u8;
                    out_col_dense_pos[p_off + c] = 0usize;
                    let add_u = nnz_val as usize;
                    if s_nnz <= usize::MAX - add_u {
                        s_nnz = s_nnz + add_u;
                    }
                },
                ColKind::Dense => {
                    out_col_kind[p_off + c] = 2u8;
                    out_col_dense_pos[p_off + c] = d_cnt;
                    d_cnt = d_cnt + 1;
                },
            }
            c = c + 1;
        }
        out_dense_counts[p] = d_cnt;
        out_sparse_nnz[p] = s_nnz;
        if total_dense_cols <= u64::MAX - (d_cnt as u64) {
            total_dense_cols = total_dense_cols + (d_cnt as u64);
        }
        if total_sparse_nnz <= u64::MAX - (s_nnz as u64) {
            total_sparse_nnz = total_sparse_nnz + (s_nnz as u64);
        }
        p_off = p_off + k_dim;
        p = p + 1;
    }
    (total_dense_cols, total_sparse_nnz)
}

/// Extract packed strictly-ascending `i32` dense column indices per process.
pub fn extract_dense_col_indices(
    col_kind: &[u8],
    nproc: usize,
    k_dim: usize,
    dense_col_offsets: &[usize],
    out_dense_idxs: &mut [i32],
) -> (ok: bool)
    requires
        nproc > 0,
        k_dim > 0,
        (k_dim as int) <= (i32::MAX as int),
        (nproc as int) * (k_dim as int) == col_kind@.len(),
        dense_col_offsets@.len() == nproc + 1,
    ensures
        final(out_dense_idxs)@.len() == old(out_dense_idxs)@.len(),
{
    let pk_len = col_kind.len();
    let total_cap = out_dense_idxs.len();
    let mut p: usize = 0;
    let mut p_off: usize = 0;
    while p < nproc
        invariant
            0 <= p <= nproc,
            col_kind@.len() == pk_len,
            (p_off as int) == (p as int) * (k_dim as int),
            (nproc as int) * (k_dim as int) == (pk_len as int),
            dense_col_offsets@.len() == nproc + 1,
            out_dense_idxs@.len() == total_cap,
            total_cap == old(out_dense_idxs)@.len(),
            (k_dim as int) <= (i32::MAX as int),
        decreases nproc - p,
    {
        proof { lemma_step_mul_bound(p, nproc, k_dim); }
        let start = dense_col_offsets[p];
        let stop = dense_col_offsets[p + 1];
        if stop < start || stop > total_cap {
            return false;
        }
        let mut pos = start;
        let mut c: usize = 0;
        while c < k_dim
            invariant
                0 <= c <= k_dim,
                0 <= p < nproc,
                col_kind@.len() == pk_len,
                (p_off as int) + (k_dim as int) <= (pk_len as int),
                out_dense_idxs@.len() == total_cap,
                total_cap == old(out_dense_idxs)@.len(),
                start <= pos <= stop,
                stop <= total_cap,
                (k_dim as int) <= (i32::MAX as int),
            decreases k_dim - c,
        {
            if col_kind[p_off + c] == 2u8 {
                if pos >= stop {
                    return false;
                }
                out_dense_idxs[pos] = c as i32;
                pos = pos + 1;
            }
            c = c + 1;
        }
        if pos != stop {
            return false;
        }
        p_off = p_off + k_dim;
        p = p + 1;
    }
    true
}

/// Single-pass verified hybrid dense+BCSR packer.
///
/// Packs ALL per-process contiguous dense blocks into `out_dense_vals` AND constructs the
/// complete process-major CSR (`out_s_data`, `out_s_indices`, `out_s_indptr`, `out_s_local_rows`)
/// in one verified pass with zero sorting and zero temporary copies.
pub fn pack_hybrid_logk(
    arr: &[f64],
    n_rows: usize,
    nproc: usize,
    k_dim: usize,
    col_kind: &[u8],
    col_dense_pos: &[usize],
    dense_val_offsets: &[usize],
    dense_ncols: &[usize],
    out_dense_vals: &mut [f64],
    out_s_data: &mut [f64],
    out_s_indices: &mut [i32],
    out_s_indptr: &mut [i32],
    out_s_local_rows: &mut [i32],
) -> (ok: bool)
    requires
        n_rows > 0,
        nproc > 0,
        k_dim > 0,
        (n_rows as int) <= (i32::MAX as int),
        (k_dim as int) <= (i32::MAX as int),
        (nproc as int) * (k_dim as int) == col_kind@.len(),
        col_dense_pos@.len() == col_kind@.len(),
        (n_rows as int) * (col_kind@.len() as int) == arr@.len(),
        dense_val_offsets@.len() == nproc + 1,
        dense_ncols@.len() == nproc,
        old(out_s_indices)@.len() == old(out_s_data)@.len(),
        old(out_s_local_rows)@.len() == old(out_s_data)@.len(),
        (old(out_s_data)@.len() as int) <= (i32::MAX as int),
        old(out_s_indptr)@.len() == (nproc as int) * (n_rows as int) + 1,
    ensures
        final(out_dense_vals)@.len() == old(out_dense_vals)@.len(),
        final(out_s_data)@.len() == old(out_s_data)@.len(),
        final(out_s_indices)@.len() == old(out_s_indices)@.len(),
        final(out_s_indptr)@.len() == old(out_s_indptr)@.len(),
        final(out_s_local_rows)@.len() == old(out_s_local_rows)@.len(),
        ok ==> (
            final(out_s_indptr)@[0] == 0i32
            && final(out_s_indptr)@[final(out_s_indptr)@.len() - 1] == (final(out_s_data)@.len() as i32)
        ),
{
    let arr_len = arr.len();
    let row_stride = col_kind.len();
    let s_cap = out_s_data.len();
    let d_cap = out_dense_vals.len();
    let indptr_len = out_s_indptr.len();

    out_s_indptr[0] = 0i32;

    let mut s_pos: usize = 0;
    let mut p: usize = 0;
    let mut p_off: usize = 0;
    let mut indptr_row: usize = 0;

    while p < nproc
        invariant
            0 <= p <= nproc,
            n_rows > 0,
            nproc > 0,
            k_dim > 0,
            (n_rows as int) <= (i32::MAX as int),
            (k_dim as int) <= (i32::MAX as int),
            arr@.len() == arr_len,
            row_stride == (nproc as int) * (k_dim as int),
            row_stride == col_kind@.len(),
            col_dense_pos@.len() == row_stride,
            (n_rows as int) * (row_stride as int) == (arr_len as int),
            dense_val_offsets@.len() == nproc + 1,
            dense_ncols@.len() == nproc,
            out_dense_vals@.len() == d_cap,
            d_cap == old(out_dense_vals)@.len(),
            out_s_data@.len() == s_cap,
            s_cap == old(out_s_data)@.len(),
            out_s_indices@.len() == s_cap,
            s_cap == old(out_s_indices)@.len(),
            out_s_local_rows@.len() == s_cap,
            s_cap == old(out_s_local_rows)@.len(),
            out_s_indptr@.len() == indptr_len,
            indptr_len == old(out_s_indptr)@.len(),
            (indptr_len as int) == (nproc as int) * (n_rows as int) + 1,
            (s_cap as int) <= (i32::MAX as int),
            0 <= s_pos <= s_cap,
            (p_off as int) == (p as int) * (k_dim as int),
            (indptr_row as int) == (p as int) * (n_rows as int),
            indptr_row < indptr_len,
            out_s_indptr@[0] == 0i32,
            out_s_indptr@[indptr_row as int] == (s_pos as i32),
        decreases nproc - p,
    {
        proof {
            lemma_step_mul_bound(p, nproc, k_dim);
            lemma_step_mul_bound(p, nproc, n_rows);
        }
        let d_base = dense_val_offsets[p];
        let d_end = dense_val_offsets[p + 1];
        let d_nc = dense_ncols[p];
        if d_end < d_base || d_end > d_cap {
            return false;
        }

        let mut r: usize = 0;
        let mut arr_row_off: usize = 0;
        let mut d_row_off: usize = d_base;
        while r < n_rows
            invariant
                0 <= r <= n_rows,
                0 <= p < nproc,
                (n_rows as int) <= (i32::MAX as int),
                (k_dim as int) <= (i32::MAX as int),
                arr@.len() == arr_len,
                row_stride == (nproc as int) * (k_dim as int),
                row_stride == col_kind@.len(),
                col_dense_pos@.len() == row_stride,
                (n_rows as int) * (row_stride as int) == (arr_len as int),
                out_dense_vals@.len() == d_cap,
                d_cap == old(out_dense_vals)@.len(),
                out_s_data@.len() == s_cap,
                s_cap == old(out_s_data)@.len(),
                out_s_indices@.len() == s_cap,
                s_cap == old(out_s_indices)@.len(),
                out_s_local_rows@.len() == s_cap,
                s_cap == old(out_s_local_rows)@.len(),
                out_s_indptr@.len() == indptr_len,
                indptr_len == old(out_s_indptr)@.len(),
                (indptr_len as int) == (nproc as int) * (n_rows as int) + 1,
                (s_cap as int) <= (i32::MAX as int),
                0 <= s_pos <= s_cap,
                (p_off as int) + (k_dim as int) <= (row_stride as int),
                (arr_row_off as int) == (r as int) * (row_stride as int),
                (indptr_row as int) == (p as int) * (n_rows as int),
                (indptr_row as int) + (n_rows as int) < (indptr_len as int),
                d_base <= d_row_off <= d_end,
                d_end <= d_cap,
                out_s_indptr@[0] == 0i32,
                out_s_indptr@[(indptr_row + r) as int] == (s_pos as i32),
            decreases n_rows - r,
        {
            proof { lemma_step_mul_bound(r, n_rows, row_stride); }
            if d_nc > d_end - d_row_off {
                return false;
            }
            let src_base = arr_row_off + p_off;
            let mut c: usize = 0;
            while c < k_dim
                invariant
                    0 <= c <= k_dim,
                    0 <= r < n_rows,
                    0 <= p < nproc,
                    (n_rows as int) <= (i32::MAX as int),
                    (k_dim as int) <= (i32::MAX as int),
                    arr@.len() == arr_len,
                    row_stride == col_kind@.len(),
                    col_dense_pos@.len() == row_stride,
                    (p_off as int) + (k_dim as int) <= (row_stride as int),
                    (src_base as int) + (k_dim as int) <= (arr_len as int),
                    out_dense_vals@.len() == d_cap,
                    d_cap == old(out_dense_vals)@.len(),
                    out_s_data@.len() == s_cap,
                    s_cap == old(out_s_data)@.len(),
                    out_s_indices@.len() == s_cap,
                    s_cap == old(out_s_indices)@.len(),
                    out_s_local_rows@.len() == s_cap,
                    s_cap == old(out_s_local_rows)@.len(),
                    out_s_indptr@.len() == indptr_len,
                    indptr_len == old(out_s_indptr)@.len(),
                    indptr_len >= 1,
                    (s_cap as int) <= (i32::MAX as int),
                    0 <= s_pos <= s_cap,
                    d_row_off + d_nc <= d_end,
                    d_end <= d_cap,
                    out_s_indptr@[0] == 0i32,
                decreases k_dim - c,
            {
                let kind = col_kind[p_off + c];
                if kind == 2u8 {
                    let dp = col_dense_pos[p_off + c];
                    if dp >= d_nc {
                        return false;
                    }
                    out_dense_vals[d_row_off + dp] = arr[src_base + c];
                } else if kind == 1u8 {
                    let v = arr[src_base + c];
                    if v != 0.0 {
                        if s_pos >= s_cap {
                            return false;
                        }
                        out_s_data[s_pos] = v;
                        out_s_indices[s_pos] = c as i32;
                        out_s_local_rows[s_pos] = r as i32;
                        s_pos = s_pos + 1;
                    }
                }
                c = c + 1;
            }
            out_s_indptr[indptr_row + r + 1] = s_pos as i32;
            arr_row_off = arr_row_off + row_stride;
            d_row_off = d_row_off + d_nc;
            r = r + 1;
        }
        p_off = p_off + k_dim;
        indptr_row = indptr_row + n_rows;
        p = p + 1;
    }

    s_pos == s_cap
}

/// Verified per-process maximum sparse nnz across all `(fold, bin_chunk)` windows.
pub fn compute_chunk_sparse_caps_verified(
    s_indptr: &[i32],
    n_folds: usize,
    nbins: usize,
    nproc: usize,
    chunk_bins: usize,
    out_caps: &mut [i32],
)
    requires
        n_folds > 0,
        nbins > 0,
        nproc > 0,
        chunk_bins > 0,
        old(out_caps)@.len() == nproc,
        s_indptr@.len() == (nproc as int) * ((n_folds as int) * (nbins as int)) + 1,
    ensures
        final(out_caps)@.len() == nproc,
        forall|p: int| 0 <= p < nproc ==> final(out_caps)@[p] >= 0i32,
{
    let indptr_len = s_indptr.len();
    let cb: usize = if chunk_bins < nbins { chunk_bins } else { nbins };
    proof {
        lemma_mul_ge_one(n_folds, nbins);
        lemma_mul_le_mul(nproc, (n_folds as int) * (nbins as int), (indptr_len as int) - 1);
    }
    let n_rows: usize = n_folds * nbins;

    let mut p: usize = 0;
    let mut p_base: usize = 0;
    while p < nproc
        invariant
            0 <= p <= nproc,
            n_folds > 0,
            nbins > 0,
            nproc > 0,
            1 <= cb <= nbins,
            s_indptr@.len() == indptr_len,
            (n_rows as int) == (n_folds as int) * (nbins as int),
            (p_base as int) == (p as int) * (n_rows as int),
            (indptr_len as int) == (nproc as int) * (n_rows as int) + 1,
            out_caps@.len() == nproc,
            forall|q: int| 0 <= q < p ==> out_caps@[q] >= 0i32,
        decreases nproc - p,
    {
        proof { lemma_step_mul_bound(p, nproc, n_rows); }
        let mut mx: i32 = 0;
        let mut f: usize = 0;
        let mut f_off: usize = 0;
        while f < n_folds
            invariant
                0 <= f <= n_folds,
                0 <= p < nproc,
                1 <= cb <= nbins,
                s_indptr@.len() == indptr_len,
                (n_rows as int) == (n_folds as int) * (nbins as int),
                (p_base as int) + (n_rows as int) < (indptr_len as int),
                (f_off as int) == (f as int) * (nbins as int),
                mx >= 0i32,
            decreases n_folds - f,
        {
            proof { lemma_step_mul_bound(f, n_folds, nbins); }
            let base = p_base + f_off;
            let mut b0: usize = 0;
            while b0 < nbins
                invariant
                    0 <= b0 <= nbins,
                    1 <= cb <= nbins,
                    s_indptr@.len() == indptr_len,
                    (base as int) + (nbins as int) < (indptr_len as int),
                    mx >= 0i32,
                decreases nbins - b0,
            {
                let rem = nbins - b0;
                let step = if cb < rem { cb } else { rem };
                let b1 = b0 + step;
                let hi = s_indptr[base + b1];
                let lo = s_indptr[base + b0];
                if hi >= lo {
                    let diff_u: i64 = (hi as i64) - (lo as i64);
                    if diff_u > (mx as i64) && diff_u <= (i32::MAX as i64) {
                        mx = diff_u as i32;
                    }
                }
                b0 = b1;
            }
            f_off = f_off + nbins;
            f = f + 1;
        }
        out_caps[p] = mx;
        p_base = p_base + n_rows;
        p = p + 1;
    }
}

// ============================================================================
// 2. Barlow-Beeston Host Statistics & Mask Preprocessing
// ============================================================================

/// Verified Barlow-Beeston host preprocessing (`lite` 1D/2D & `full` 2D).
///
/// Computes `out_sumw`, `out_varbeta`, `out_sbeta = sqrt(max(varbeta, 0))`,
/// `out_betamask`, `out_kstat`, and (for 2D lite) `out_proc_zero_var`.
/// Returns `n_extra_masked` (entries newly masked by `min_bb_kstat`).
pub fn compute_bb_stats_and_masks(
    sumw: &[f64],
    sumw2: &[f64],
    nbins: usize,
    nproc: usize,
    is_full: bool,
    min_bb_kstat: f64,
    out_sumw: &mut [f64],
    out_varbeta: &mut [f64],
    out_sbeta: &mut [f64],
    out_betamask: &mut [u8],
    out_kstat: &mut [f64],
    out_proc_zero_var: &mut [u8],
) -> (n_extra_masked: usize)
    requires
        nbins > 0,
        nproc > 0,
        (nbins as int) * (nproc as int) == sumw@.len(),
        sumw2@.len() == sumw@.len(),
        old(out_proc_zero_var)@.len() == sumw@.len(),
        old(out_sumw)@.len() == (if is_full { sumw@.len() } else { nbins as nat }),
        old(out_varbeta)@.len() == old(out_sumw)@.len(),
        old(out_sbeta)@.len() == old(out_sumw)@.len(),
        old(out_betamask)@.len() == old(out_sumw)@.len(),
        old(out_kstat)@.len() == old(out_sumw)@.len(),
    ensures
        final(out_sumw)@.len() == old(out_sumw)@.len(),
        final(out_varbeta)@.len() == old(out_varbeta)@.len(),
        final(out_sbeta)@.len() == old(out_sbeta)@.len(),
        final(out_betamask)@.len() == old(out_betamask)@.len(),
        final(out_kstat)@.len() == old(out_kstat)@.len(),
        final(out_proc_zero_var)@.len() == old(out_proc_zero_var)@.len(),
        n_extra_masked <= final(out_sumw)@.len(),
        forall|i: int| 0 <= i < final(out_betamask)@.len() ==> final(out_betamask)@[i] <= 1u8,
        forall|i: int| 0 <= i < final(out_proc_zero_var)@.len() ==> final(out_proc_zero_var)@[i] <= 1u8,
{
    let total_in = sumw.len();
    let mut z: usize = 0;
    while z < total_in
        invariant
            0 <= z <= total_in,
            total_in == sumw@.len(),
            sumw2@.len() == total_in,
            out_proc_zero_var@.len() == total_in,
            total_in == old(out_proc_zero_var)@.len(),
            forall|k: int| 0 <= k < z ==> out_proc_zero_var@[k] <= 1u8,
        decreases total_in - z,
    {
        out_proc_zero_var[z] = if sumw2[z] == 0.0 { 1u8 } else { 0u8 };
        z = z + 1;
    }

    let out_len = out_sumw.len();
    if is_full {
        let mut i: usize = 0;
        while i < out_len
            invariant
                0 <= i <= out_len,
                out_len == total_in,
                sumw@.len() == total_in,
                sumw2@.len() == total_in,
                out_sumw@.len() == out_len,
                out_varbeta@.len() == out_len,
                out_len == old(out_sumw)@.len(),
                out_len == old(out_varbeta)@.len(),
            decreases out_len - i,
        {
            out_sumw[i] = sumw[i];
            out_varbeta[i] = sumw2[i];
            i = i + 1;
        }
    } else {
        let mut b: usize = 0;
        let mut b_off: usize = 0;
        while b < nbins
            invariant
                0 <= b <= nbins,
                out_len == nbins,
                sumw@.len() == total_in,
                sumw2@.len() == total_in,
                (b_off as int) == (b as int) * (nproc as int),
                (nbins as int) * (nproc as int) == (total_in as int),
                out_sumw@.len() == out_len,
                out_varbeta@.len() == out_len,
                out_len == old(out_sumw)@.len(),
                out_len == old(out_varbeta)@.len(),
            decreases nbins - b,
        {
            proof { lemma_step_mul_bound(b, nbins, nproc); }
            let mut acc_w: f64 = 0.0;
            let mut acc_w2: f64 = 0.0;
            let mut p: usize = 0;
            while p < nproc
                invariant
                    0 <= p <= nproc,
                    0 <= b < nbins,
                    sumw@.len() == total_in,
                    sumw2@.len() == total_in,
                    (b_off as int) + (nproc as int) <= (total_in as int),
                decreases nproc - p,
            {
                let w2 = sumw2[b_off + p];
                acc_w2 = acc_w2 + w2;
                if w2 != 0.0 {
                    acc_w = acc_w + sumw[b_off + p];
                }
                p = p + 1;
            }
            out_sumw[b] = acc_w;
            out_varbeta[b] = acc_w2;
            b_off = b_off + nproc;
            b = b + 1;
        }
    }

    let mut n_extra: usize = 0;
    let mut i: usize = 0;
    while i < out_len
        invariant
            0 <= i <= out_len,
            0 <= n_extra <= i,
            out_sumw@.len() == out_len,
            out_varbeta@.len() == out_len,
            out_sbeta@.len() == out_len,
            out_betamask@.len() == out_len,
            out_kstat@.len() == out_len,
            out_len == old(out_sumw)@.len(),
            out_len == old(out_varbeta)@.len(),
            out_len == old(out_sbeta)@.len(),
            out_len == old(out_betamask)@.len(),
            out_len == old(out_kstat)@.len(),
            forall|k: int| 0 <= k < i ==> out_betamask@[k] <= 1u8,
        decreases out_len - i,
    {
        let sw = out_sumw[i];
        let vb = out_varbeta[i];
        let vb_pos = if vb > 0.0 { vb } else { 0.0 };
        out_sbeta[i] = vb_pos.sqrt();

        let base_masked = (vb == 0.0) || (sw == 0.0);
        let vb_safe = if base_masked { 1.0 } else { vb };
        let k_eff = (sw * sw) / vb_safe;
        let low_stat = (min_bb_kstat > 0.0) && (k_eff < min_bb_kstat);
        if low_stat && !base_masked {
            n_extra = n_extra + 1;
        }
        let masked = base_masked || low_stat;
        out_betamask[i] = if masked { 1u8 } else { 0u8 };
        out_kstat[i] = if masked { 1.0 } else { (sw * sw) / vb_safe };
        i = i + 1;
    }

    n_extra
}

// ============================================================================
// 3. K-Fold MC-Stat Template Protections (Opt-Out & Noisy-Fold Sharing)
// ============================================================================

/// Verified in-place low-kstat fold template opt-out (`opt_out_low_kstat_fold_templates`).
pub fn opt_out_low_kstat_folds_verified(
    norm: &[f64],
    sumw: &[f64],
    sumw2: &[f64],
    norm_folds: &mut [f64],
    sumw2_folds: &mut [f64],
    logk: &[f64],
    logk_folds: &mut [f64],
    has_logk_folds: bool,
    k_folds: usize,
    nbf: usize,
    nproc: usize,
    logk_stride: usize,
    min_kstat: f64,
    is_normal: bool,
    out_flag: &mut [u8],
) -> (n_flagged: usize)
    requires
        k_folds > 0,
        nbf > 0,
        nproc > 0,
        (nbf as int) * (nproc as int) == old(out_flag)@.len(),
        norm@.len() >= old(out_flag)@.len(),
        sumw@.len() >= old(out_flag)@.len(),
        sumw2@.len() >= old(out_flag)@.len(),
        old(norm_folds)@.len() == (k_folds as int) * (old(out_flag)@.len() as int),
        old(sumw2_folds)@.len() == old(norm_folds)@.len(),
        !has_logk_folds || (
            logk@.len() >= (old(out_flag)@.len() as int) * (logk_stride as int)
            && old(logk_folds)@.len() == (k_folds as int) * ((old(out_flag)@.len() as int) * (logk_stride as int))
        ),
    ensures
        final(norm_folds)@.len() == old(norm_folds)@.len(),
        final(sumw2_folds)@.len() == old(sumw2_folds)@.len(),
        final(logk_folds)@.len() == old(logk_folds)@.len(),
        final(out_flag)@.len() == old(out_flag)@.len(),
        n_flagged <= final(out_flag)@.len(),
        forall|i: int| 0 <= i < final(out_flag)@.len() ==> final(out_flag)@[i] <= 1u8,
{
    let bp_len = out_flag.len();
    let nf_len = norm_folds.len();
    let lk_len = logk.len();
    let lf_len = logk_folds.len();
    let inv_k: f64 = 1.0 / (k_folds as f64);
    let fold_lk_stride: usize = if has_logk_folds {
        proof {
            lemma_mul_le_mul(k_folds, (bp_len as int) * (logk_stride as int), lf_len as int);
        }
        bp_len * logk_stride
    } else {
        0usize
    };

    let mut n_flagged: usize = 0;
    let mut bp: usize = 0;
    let mut lk_bp_off: usize = 0;
    while bp < bp_len
        invariant
            0 <= bp <= bp_len,
            0 <= n_flagged <= bp,
            k_folds > 0,
            out_flag@.len() == bp_len,
            bp_len == old(out_flag)@.len(),
            norm@.len() >= bp_len,
            sumw@.len() >= bp_len,
            sumw2@.len() >= bp_len,
            norm_folds@.len() == nf_len,
            sumw2_folds@.len() == nf_len,
            nf_len == old(norm_folds)@.len(),
            nf_len == old(sumw2_folds)@.len(),
            (nf_len as int) == (k_folds as int) * (bp_len as int),
            logk@.len() == lk_len,
            logk_folds@.len() == lf_len,
            lf_len == old(logk_folds)@.len(),
            !has_logk_folds || (
                (fold_lk_stride as int) == (bp_len as int) * (logk_stride as int)
                && (lk_bp_off as int) == (bp as int) * (logk_stride as int)
                && (lk_len as int) >= (fold_lk_stride as int)
                && (lf_len as int) == (k_folds as int) * (fold_lk_stride as int)
            ),
            forall|i: int| 0 <= i < bp ==> out_flag@[i] <= 1u8,
        decreases bp_len - bp,
    {
        let mut has_folds = false;
        let mut fi: usize = 0;
        let mut f_bp_off: usize = 0;
        while fi < k_folds
            invariant
                0 <= fi <= k_folds,
                0 <= bp < bp_len,
                (f_bp_off as int) == (fi as int) * (bp_len as int),
                sumw2_folds@.len() == nf_len,
                (nf_len as int) == (k_folds as int) * (bp_len as int),
            decreases k_folds - fi,
        {
            proof { lemma_step_mul_bound(fi, k_folds, bp_len); }
            if sumw2_folds[f_bp_off + bp] > 0.0 {
                has_folds = true;
            }
            f_bp_off = f_bp_off + bp_len;
            fi = fi + 1;
        }

        let sw2 = sumw2[bp];
        let is_low_kstat = if sw2 > 0.0 {
            let sw = sumw[bp];
            ((sw * sw) / sw2) < min_kstat
        } else {
            false
        };
        let flag = is_low_kstat && has_folds;
        out_flag[bp] = if flag { 1u8 } else { 0u8 };

        if flag {
            n_flagged = n_flagged + 1;
            let shared_norm = norm[bp] * inv_k;
            let mut fi2: usize = 0;
            let mut f_off2: usize = 0;
            while fi2 < k_folds
                invariant
                    0 <= fi2 <= k_folds,
                    0 <= bp < bp_len,
                    (f_off2 as int) == (fi2 as int) * (bp_len as int),
                    norm_folds@.len() == nf_len,
                    sumw2_folds@.len() == nf_len,
                    (nf_len as int) == (k_folds as int) * (bp_len as int),
                decreases k_folds - fi2,
            {
                proof { lemma_step_mul_bound(fi2, k_folds, bp_len); }
                norm_folds[f_off2 + bp] = shared_norm;
                sumw2_folds[f_off2 + bp] = 0.0;
                f_off2 = f_off2 + bp_len;
                fi2 = fi2 + 1;
            }

            if has_logk_folds && logk_stride > 0 {
                proof { lemma_step_mul_bound(bp, bp_len, logk_stride); }
                let mut fi3: usize = 0;
                let mut f_lk_off: usize = 0;
                while fi3 < k_folds
                    invariant
                        0 <= fi3 <= k_folds,
                        0 <= bp < bp_len,
                        logk@.len() == lk_len,
                        logk_folds@.len() == lf_len,
                        (f_lk_off as int) == (fi3 as int) * (fold_lk_stride as int),
                        (lk_bp_off as int) + (logk_stride as int) <= (fold_lk_stride as int),
                        (fold_lk_stride as int) <= (lk_len as int),
                        (lf_len as int) == (k_folds as int) * (fold_lk_stride as int),
                    decreases k_folds - fi3,
                {
                    proof { lemma_step_mul_bound(fi3, k_folds, fold_lk_stride); }
                    let dst_base = f_lk_off + lk_bp_off;
                    let mut s: usize = 0;
                    while s < logk_stride
                        invariant
                            0 <= s <= logk_stride,
                            logk@.len() == lk_len,
                            logk_folds@.len() == lf_len,
                            (lk_bp_off as int) + (logk_stride as int) <= (lk_len as int),
                            (dst_base as int) + (logk_stride as int) <= (lf_len as int),
                        decreases logk_stride - s,
                    {
                        let v = logk[lk_bp_off + s];
                        logk_folds[dst_base + s] = if is_normal { v * inv_k } else { v };
                        s = s + 1;
                    }
                    f_lk_off = f_lk_off + fold_lk_stride;
                    fi3 = fi3 + 1;
                }
            }
        }

        if has_logk_folds {
            proof { lemma_step_mul_bound(bp, bp_len, logk_stride); }
            lk_bp_off = lk_bp_off + logk_stride;
        }
        bp = bp + 1;
    }

    n_flagged
}

/// Verified streaming noisy-fold template sharing (`share_noisy_fold_templates`).
/// Supports symmetric (`n_asym == 1`) and asymmetric (`n_asym == 2`), `log_normal` and `normal`.
pub fn share_noisy_folds_verified(
    norm: &[f64],
    norm_folds: &[f64],
    logk: &[f64],
    logk_folds: &mut [f64],
    k_folds: usize,
    nbf: usize,
    nproc: usize,
    n_asym: usize,
    nsyst: usize,
    max_dev: f64,
    is_normal: bool,
    out_flag: &mut [u8],
    out_dev: &mut [f64],
) -> (n_flagged: usize)
    requires
        k_folds > 0,
        nbf > 0,
        nproc > 0,
        n_asym == 1 || n_asym == 2,
        (nbf as int) * (nproc as int) == old(out_flag)@.len(),
        old(out_dev)@.len() == old(out_flag)@.len(),
        norm@.len() >= old(out_flag)@.len(),
        norm_folds@.len() == (k_folds as int) * (old(out_flag)@.len() as int),
        logk@.len() >= (old(out_flag)@.len() as int) * ((n_asym as int) * (nsyst as int)),
        old(logk_folds)@.len() == (k_folds as int) * ((old(out_flag)@.len() as int) * ((n_asym as int) * (nsyst as int))),
    ensures
        final(logk_folds)@.len() == old(logk_folds)@.len(),
        final(out_flag)@.len() == old(out_flag)@.len(),
        final(out_dev)@.len() == old(out_dev)@.len(),
        n_flagged <= final(out_flag)@.len(),
        forall|i: int| 0 <= i < final(out_flag)@.len() ==> final(out_flag)@[i] <= 1u8,
{
    let bp_len = out_flag.len();
    let nf_len = norm_folds.len();
    let lk_len = logk.len();
    let lf_len = logk_folds.len();
    let inv_k: f64 = 1.0 / (k_folds as f64);

    proof {
        lemma_mul_ge_one(nbf, nproc);
        lemma_mul_le_mul(k_folds, (bp_len as int) * ((n_asym as int) * (nsyst as int)), lf_len as int);
        lemma_mul_le_mul(bp_len, (n_asym as int) * (nsyst as int), (bp_len as int) * ((n_asym as int) * (nsyst as int)));
    }
    let bp_stride: usize = n_asym * nsyst;
    let fold_lk_stride: usize = bp_len * bp_stride;

    let mut n_flagged: usize = 0;
    let mut bp: usize = 0;
    let mut lk_bp_off: usize = 0;

    while bp < bp_len
        invariant
            0 <= bp <= bp_len,
            0 <= n_flagged <= bp,
            k_folds > 0,
            n_asym == 1 || n_asym == 2,
            (bp_stride as int) == (n_asym as int) * (nsyst as int),
            (fold_lk_stride as int) == (bp_len as int) * (bp_stride as int),
            (lk_bp_off as int) == (bp as int) * (bp_stride as int),
            out_flag@.len() == bp_len,
            out_dev@.len() == bp_len,
            bp_len == old(out_flag)@.len(),
            bp_len == old(out_dev)@.len(),
            norm@.len() >= bp_len,
            norm_folds@.len() == nf_len,
            (nf_len as int) == (k_folds as int) * (bp_len as int),
            logk@.len() == lk_len,
            (lk_len as int) >= (fold_lk_stride as int),
            logk_folds@.len() == lf_len,
            lf_len == old(logk_folds)@.len(),
            (lf_len as int) == (k_folds as int) * (fold_lk_stride as int),
            forall|i: int| 0 <= i < bp ==> out_flag@[i] <= 1u8,
        decreases bp_len - bp,
    {
        proof { lemma_step_mul_bound(bp, bp_len, bp_stride); }
        let mut dev_max: f64 = 0.0;
        let denom = norm[bp].abs() * inv_k;

        let mut fi: usize = 0;
        let mut f_bp_off: usize = 0;
        let mut f_lk_off: usize = 0;
        while fi < k_folds
            invariant
                0 <= fi <= k_folds,
                0 <= bp < bp_len,
                n_asym == 1 || n_asym == 2,
                (bp_stride as int) == (n_asym as int) * (nsyst as int),
                (f_bp_off as int) == (fi as int) * (bp_len as int),
                (f_lk_off as int) == (fi as int) * (fold_lk_stride as int),
                (lk_bp_off as int) + (bp_stride as int) <= (fold_lk_stride as int),
                norm_folds@.len() == nf_len,
                (nf_len as int) == (k_folds as int) * (bp_len as int),
                logk@.len() == lk_len,
                (lk_len as int) >= (fold_lk_stride as int),
                logk_folds@.len() == lf_len,
                (lf_len as int) == (k_folds as int) * (fold_lk_stride as int),
            decreases k_folds - fi,
        {
            proof {
                lemma_step_mul_bound(fi, k_folds, bp_len);
                lemma_step_mul_bound(fi, k_folds, fold_lk_stride);
            }
            let src_base = f_lk_off + lk_bp_off;
            let mut sum_sq: f64 = 0.0;
            let mut s: usize = 0;
            while s < nsyst
                invariant
                    0 <= s <= nsyst,
                    n_asym == 1 || n_asym == 2,
                    (bp_stride as int) == (n_asym as int) * (nsyst as int),
                    logk@.len() == lk_len,
                    logk_folds@.len() == lf_len,
                    (lk_bp_off as int) + (bp_stride as int) <= (lk_len as int),
                    (src_base as int) + (bp_stride as int) <= (lf_len as int),
                decreases nsyst - s,
            {
                let d_s: f64 = if n_asym == 1 {
                    let sh = if is_normal { logk[lk_bp_off + s] * inv_k } else { logk[lk_bp_off + s] };
                    logk_folds[src_base + s] - sh
                } else {
                    let sh0 = if is_normal { logk[lk_bp_off + s] * inv_k } else { logk[lk_bp_off + s] };
                    let sh1 = if is_normal { logk[lk_bp_off + nsyst + s] * inv_k } else { logk[lk_bp_off + nsyst + s] };
                    (logk_folds[src_base + s] - sh0).abs()
                        + (logk_folds[src_base + nsyst + s] - sh1).abs()
                };
                sum_sq = sum_sq + d_s * d_s;
                s = s + 1;
            }

            let df_raw = sum_sq.sqrt();
            let df = if is_normal {
                if denom > 0.0 { df_raw / denom } else { 0.0 }
            } else {
                if norm_folds[f_bp_off + bp] == 0.0 { 0.0 } else { df_raw }
            };
            if df > dev_max {
                dev_max = df;
            }

            f_bp_off = f_bp_off + bp_len;
            f_lk_off = f_lk_off + fold_lk_stride;
            fi = fi + 1;
        }

        out_dev[bp] = dev_max;
        let flag = (max_dev > 0.0) && (dev_max > max_dev);
        out_flag[bp] = if flag { 1u8 } else { 0u8 };

        if flag {
            n_flagged = n_flagged + 1;
            if bp_stride > 0 {
                let mut fi2: usize = 0;
                let mut f_lk_off2: usize = 0;
                while fi2 < k_folds
                    invariant
                        0 <= fi2 <= k_folds,
                        (f_lk_off2 as int) == (fi2 as int) * (fold_lk_stride as int),
                        (lk_bp_off as int) + (bp_stride as int) <= (fold_lk_stride as int),
                        logk@.len() == lk_len,
                        (lk_len as int) >= (fold_lk_stride as int),
                        logk_folds@.len() == lf_len,
                        (lf_len as int) == (k_folds as int) * (fold_lk_stride as int),
                    decreases k_folds - fi2,
                {
                    proof { lemma_step_mul_bound(fi2, k_folds, fold_lk_stride); }
                    let dst_base = f_lk_off2 + lk_bp_off;
                    let mut j: usize = 0;
                    while j < bp_stride
                        invariant
                            0 <= j <= bp_stride,
                            logk@.len() == lk_len,
                            logk_folds@.len() == lf_len,
                            (lk_bp_off as int) + (bp_stride as int) <= (lk_len as int),
                            (dst_base as int) + (bp_stride as int) <= (lf_len as int),
                        decreases bp_stride - j,
                    {
                        let v = logk[lk_bp_off + j];
                        logk_folds[dst_base + j] = if is_normal { v * inv_k } else { v };
                        j = j + 1;
                    }
                    f_lk_off2 = f_lk_off2 + fold_lk_stride;
                    fi2 = fi2 + 1;
                }
            }
        }

        lk_bp_off = lk_bp_off + bp_stride;
        bp = bp + 1;
    }

    n_flagged
}

// ============================================================================
// 4. HDF5 Layout & Systematic / Parameter-Group Index Validation
// ============================================================================

pub open spec fn spec_hdf5_layout_valid(
    nbins: u64,
    nbinsfull: u64,
    nproc: u64,
    nsyst: u64,
    nsystnoconstraint: u64,
    nsignals: u64,
    logk_dim0: u64,
    logk_dim1: u64,
    has_logk: bool,
    has_folds: bool,
    k_folds: u64,
    fold_nbins: u64,
) -> bool {
    nbins > 0
        && nbins <= nbinsfull
        && nproc > 0
        && nsystnoconstraint <= nsyst
        && nsignals <= nproc
        && (!has_logk || (logk_dim0 >= nbins && logk_dim1 == nproc))
        && (!has_folds || (k_folds >= 2 && fold_nbins >= nbins && fold_nbins <= nbinsfull))
}

/// Verified HDF5 workspace layout validator (returns `0` iff valid, else error code `1..7`).
pub fn validate_hdf5_layout(
    nbins: u64,
    nbinsfull: u64,
    nproc: u64,
    nsyst: u64,
    nsystnoconstraint: u64,
    nsignals: u64,
    logk_dim0: u64,
    logk_dim1: u64,
    has_logk: bool,
    has_folds: bool,
    k_folds: u64,
    fold_nbins: u64,
) -> (code: u32)
    ensures
        (code == 0u32) <==> spec_hdf5_layout_valid(
            nbins, nbinsfull, nproc, nsyst, nsystnoconstraint, nsignals,
            logk_dim0, logk_dim1, has_logk, has_folds, k_folds, fold_nbins,
        ),
{
    if nbins == 0 {
        1u32
    } else if nbins > nbinsfull {
        2u32
    } else if nproc == 0 {
        3u32
    } else if nsystnoconstraint > nsyst {
        4u32
    } else if nsignals > nproc {
        5u32
    } else if has_logk && (logk_dim0 < nbins || logk_dim1 != nproc) {
        6u32
    } else if has_folds && (k_folds < 2 || fold_nbins < nbins || fold_nbins > nbinsfull) {
        7u32
    } else {
        0u32
    }
}

/// Verified index-bounds checker for `systgroupidxs`, `noiidxs`, and sparse COO indices.
pub fn validate_index_bounds(indices: &[i64], upper_bound: i64) -> (ok: bool)
    ensures
        ok <==> (forall|i: int| 0 <= i < indices@.len() ==> 0i64 <= indices@[i] && indices@[i] < upper_bound),
{
    let n = indices.len();
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == indices@.len(),
            forall|j: int| 0 <= j < i ==> 0i64 <= indices@[j] && indices@[j] < upper_bound,
        decreases n - i,
    {
        let idx = indices[i];
        if idx < 0 || idx >= upper_bound {
            return false;
        }
        i = i + 1;
    }
    true
}

/// Verified floating-parameter mask & index normalizer (`constraints.py` & `fitter.py`).
/// Returns `-1` on out-of-bounds index; otherwise returns exact count `0 <= count <= n`.
pub fn normalize_floating_mask(
    n: usize,
    is_bool_mask: bool,
    mask_in: &[u8],
    idx_in: &[i64],
    out_mask: &mut [u8],
    out_indices: &mut [i64],
) -> (count: i64)
    requires
        (n as int) <= (i64::MAX as int),
        old(out_mask)@.len() == n,
        old(out_indices)@.len() == n,
        !is_bool_mask || mask_in@.len() == n,
    ensures
        final(out_mask)@.len() == n,
        final(out_indices)@.len() == n,
        count >= -1i64,
        count <= (n as i64),
        count >= 0 ==> (
            forall|k: int| 0 <= k < count ==> 0i64 <= final(out_indices)@[k] && final(out_indices)@[k] < (n as i64)
        ),
{
    let mut z: usize = 0;
    while z < n
        invariant
            0 <= z <= n,
            out_mask@.len() == n,
            forall|k: int| 0 <= k < z ==> out_mask@[k] == 0u8,
        decreases n - z,
    {
        out_mask[z] = 0u8;
        z = z + 1;
    }

    if is_bool_mask {
        let mut cnt: usize = 0;
        let mut i: usize = 0;
        while i < n
            invariant
                0 <= i <= n,
                0 <= cnt <= i,
                (n as int) <= (i64::MAX as int),
                mask_in@.len() == n,
                out_mask@.len() == n,
                out_indices@.len() == n,
                forall|k: int| 0 <= k < cnt ==> 0i64 <= out_indices@[k] && out_indices@[k] < (n as i64),
            decreases n - i,
        {
            if mask_in[i] != 0u8 {
                out_mask[i] = 1u8;
                out_indices[cnt] = i as i64;
                cnt = cnt + 1;
            }
            i = i + 1;
        }
        cnt as i64
    } else {
        let m = idx_in.len();
        let mut j: usize = 0;
        while j < m
            invariant
                0 <= j <= m,
                m == idx_in@.len(),
                out_mask@.len() == n,
                out_indices@.len() == n,
                (n as int) <= (i64::MAX as int),
            decreases m - j,
        {
            let v = idx_in[j];
            if v < 0 || v >= (n as i64) {
                return -1i64;
            }
            out_mask[v as usize] = 1u8;
            j = j + 1;
        }
        let mut cnt: usize = 0;
        let mut i: usize = 0;
        while i < n
            invariant
                0 <= i <= n,
                0 <= cnt <= i,
                (n as int) <= (i64::MAX as int),
                out_mask@.len() == n,
                out_indices@.len() == n,
                forall|k: int| 0 <= k < cnt ==> 0i64 <= out_indices@[k] && out_indices@[k] < (n as i64),
            decreases n - i,
        {
            if out_mask[i] != 0u8 {
                out_indices[cnt] = i as i64;
                cnt = cnt + 1;
            }
            i = i + 1;
        }
        cnt as i64
    }
}

// ============================================================================
// 5. Constraint Bound Validation & Active-Face Classification
// ============================================================================

/// Verified box/constraint bound validator: rejects NaN bounds and inverted `lb > ub`.
pub fn validate_constraint_bounds(lb: &[f64], ub: &[f64]) -> (ok: bool)
    requires
        lb@.len() == ub@.len(),
{
    let n = lb.len();
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == lb@.len(),
            ub@.len() == n,
        decreases n - i,
    {
        let lo = lb[i];
        let hi = ub[i];
        if lo.is_nan() || hi.is_nan() || lo > hi {
            return false;
        }
        i = i + 1;
    }
    true
}

/// Verified active-bound classifier (`-1` lower, `+1` upper, `2` equality, `0` interior).
pub fn classify_active_bounds(
    x: &[f64],
    lb: &[f64],
    ub: &[f64],
    tol: f64,
    out_state: &mut [i8],
) -> (n_active: usize)
    requires
        x@.len() == lb@.len(),
        x@.len() == ub@.len(),
        old(out_state)@.len() == x@.len(),
    ensures
        final(out_state)@.len() == old(out_state)@.len(),
        n_active <= x@.len(),
        forall|i: int| 0 <= i < final(out_state)@.len() ==>
            -1i8 <= final(out_state)@[i] && final(out_state)@[i] <= 2i8,
{
    let n = x.len();
    let mut n_active: usize = 0;
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            0 <= n_active <= i,
            n == x@.len(),
            lb@.len() == n,
            ub@.len() == n,
            out_state@.len() == n,
            n == old(out_state)@.len(),
            forall|k: int| 0 <= k < i ==> -1i8 <= out_state@[k] && out_state@[k] <= 2i8,
        decreases n - i,
    {
        let xi = x[i];
        let lo = lb[i];
        let hi = ub[i];
        let eq_bnd = lo.is_finite() && hi.is_finite() && (hi - lo).abs() <= tol;
        let at_lo = lo.is_finite() && (xi - lo) <= tol;
        let at_hi = hi.is_finite() && (hi - xi) <= tol;
        if eq_bnd {
            out_state[i] = 2i8;
            n_active = n_active + 1;
        } else if at_lo {
            out_state[i] = -1i8;
            n_active = n_active + 1;
        } else if at_hi {
            out_state[i] = 1i8;
            n_active = n_active + 1;
        } else {
            out_state[i] = 0i8;
        }
        i = i + 1;
    }
    n_active
}

} // verus!
