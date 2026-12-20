//! C-ABI shared library entrypoint (`librabbit_verus`) exposing Verus-verified
//! host preprocessing, hybrid Dense+BCSR packing, HDF5 layout/index validation,
//! Barlow-Beeston stats, k-fold protections, constraint checks, and VRAM budgets.
//!
//! ZERO algorithmic loops or math in this file: every `unsafe extern "C"` function
//! is a razor-thin raw-pointer-to-slice wrapper forwarding immediately into `verus!{}`.

pub mod dispatch;
pub mod vram_budget;
pub mod sparse_partition;
pub mod preprocess;

#[verifier::external]
#[inline(always)]
unsafe fn slice_ref<'a, T>(ptr: *const T, len: usize) -> &'a [T] {
    if len == 0 { &[] } else { std::slice::from_raw_parts(ptr, len) }
}

#[verifier::external]
#[inline(always)]
unsafe fn slice_mut<'a, T>(ptr: *mut T, len: usize) -> &'a mut [T] {
    if len == 0 { &mut [] } else { std::slice::from_raw_parts_mut(ptr, len) }
}

#[verifier::external]
#[no_mangle]
pub unsafe extern "C" fn rabbit_verus_count_col_nnz_3d(
    arr: *const f64, n_rows: usize, nproc: usize, k_dim: usize, out_nnz: *mut u64,
) -> i32 {
    let (Some(pk), Some(total)) = (nproc.checked_mul(k_dim), nproc.checked_mul(k_dim).and_then(|x| x.checked_mul(n_rows))) else { return -1; };
    if n_rows == 0 || pk == 0 || arr.is_null() || out_nnz.is_null() { return -1; }
    preprocess::count_col_nnz_3d(slice_ref(arr, total), n_rows, nproc, k_dim, slice_mut(out_nnz, pk));
    0
}

#[verifier::external]
#[no_mangle]
pub unsafe extern "C" fn rabbit_verus_classify_and_plan_hybrid(
    col_nnz: *const u64, n_rows: usize, nproc: usize, k_dim: usize, thresh_num: u64, thresh_den: u64,
    out_col_kind: *mut u8, out_col_dense_pos: *mut usize, out_dense_counts: *mut usize,
    out_sparse_nnz: *mut usize, out_total_dense_cols: *mut u64, out_total_sparse_nnz: *mut u64,
) -> i32 {
    let Some(pk) = nproc.checked_mul(k_dim) else { return -1; };
    if n_rows == 0 || pk == 0 || thresh_den == 0 || thresh_num > thresh_den
        || col_nnz.is_null() || out_col_kind.is_null() || out_col_dense_pos.is_null()
        || out_dense_counts.is_null() || out_sparse_nnz.is_null()
        || out_total_dense_cols.is_null() || out_total_sparse_nnz.is_null() { return -1; }
    let (td, ts) = preprocess::classify_and_plan_hybrid(
        slice_ref(col_nnz, pk), n_rows, nproc, k_dim, thresh_num, thresh_den,
        slice_mut(out_col_kind, pk), slice_mut(out_col_dense_pos, pk),
        slice_mut(out_dense_counts, nproc), slice_mut(out_sparse_nnz, nproc),
    );
    *out_total_dense_cols = td;
    *out_total_sparse_nnz = ts;
    0
}

#[verifier::external]
#[no_mangle]
pub unsafe extern "C" fn rabbit_verus_extract_dense_col_indices(
    col_kind: *const u8, nproc: usize, k_dim: usize,
    dense_col_offsets: *const usize, out_dense_idxs: *mut i32, out_len: usize,
) -> i32 {
    let Some(pk) = nproc.checked_mul(k_dim) else { return -1; };
    if pk == 0 || k_dim > i32::MAX as usize || col_kind.is_null() || dense_col_offsets.is_null() || (out_len > 0 && out_dense_idxs.is_null()) { return -1; }
    if preprocess::extract_dense_col_indices(slice_ref(col_kind, pk), nproc, k_dim, slice_ref(dense_col_offsets, nproc + 1), slice_mut(out_dense_idxs, out_len)) { 0 } else { -1 }
}

#[verifier::external]
#[no_mangle]
pub unsafe extern "C" fn rabbit_verus_pack_hybrid_logk(
    arr: *const f64, n_rows: usize, nproc: usize, k_dim: usize,
    col_kind: *const u8, col_dense_pos: *const usize, dense_val_offsets: *const usize, dense_ncols: *const usize,
    out_dense_vals: *mut f64, d_cap: usize,
    out_s_data: *mut f64, out_s_indices: *mut i32, out_s_indptr: *mut i32, out_s_local_rows: *mut i32, s_cap: usize,
) -> i32 {
    let (Some(pk), Some(total), Some(pn)) = (nproc.checked_mul(k_dim), nproc.checked_mul(k_dim).and_then(|x| x.checked_mul(n_rows)), nproc.checked_mul(n_rows)) else { return -1; };
    if n_rows == 0 || pk == 0 || n_rows > i32::MAX as usize || k_dim > i32::MAX as usize || s_cap > i32::MAX as usize
        || arr.is_null() || col_kind.is_null() || col_dense_pos.is_null() || dense_val_offsets.is_null() || dense_ncols.is_null() || out_s_indptr.is_null()
        || (d_cap > 0 && out_dense_vals.is_null()) || (s_cap > 0 && (out_s_data.is_null() || out_s_indices.is_null() || out_s_local_rows.is_null())) { return -1; }
    if preprocess::pack_hybrid_logk(
        slice_ref(arr, total), n_rows, nproc, k_dim, slice_ref(col_kind, pk), slice_ref(col_dense_pos, pk),
        slice_ref(dense_val_offsets, nproc + 1), slice_ref(dense_ncols, nproc), slice_mut(out_dense_vals, d_cap),
        slice_mut(out_s_data, s_cap), slice_mut(out_s_indices, s_cap), slice_mut(out_s_indptr, pn + 1), slice_mut(out_s_local_rows, s_cap),
    ) { 0 } else { -1 }
}

#[verifier::external]
#[no_mangle]
pub unsafe extern "C" fn rabbit_verus_compute_chunk_sparse_caps(
    s_indptr: *const i32, n_folds: usize, nbins: usize, nproc: usize, chunk_bins: usize, out_caps: *mut i32,
) -> i32 {
    let Some(pn) = nproc.checked_mul(n_folds).and_then(|x| x.checked_mul(nbins)) else { return -1; };
    if pn == 0 || chunk_bins == 0 || s_indptr.is_null() || out_caps.is_null() { return -1; }
    preprocess::compute_chunk_sparse_caps_verified(slice_ref(s_indptr, pn + 1), n_folds, nbins, nproc, chunk_bins, slice_mut(out_caps, nproc));
    0
}

#[verifier::external]
#[no_mangle]
pub unsafe extern "C" fn rabbit_verus_compute_bb_stats_and_masks(
    sumw: *const f64, sumw2: *const f64, nbins: usize, nproc: usize, is_full: u8, min_bb_kstat: f64,
    out_sumw: *mut f64, out_varbeta: *mut f64, out_sbeta: *mut f64, out_betamask: *mut u8, out_kstat: *mut f64, out_proc_zero_var: *mut u8,
) -> i64 {
    let Some(total) = nbins.checked_mul(nproc) else { return -1; };
    let out_len = if is_full != 0 { total } else { nbins };
    if total == 0 || sumw.is_null() || sumw2.is_null() || out_sumw.is_null() || out_varbeta.is_null()
        || out_sbeta.is_null() || out_betamask.is_null() || out_kstat.is_null() || out_proc_zero_var.is_null() { return -1; }
    preprocess::compute_bb_stats_and_masks(
        slice_ref(sumw, total), slice_ref(sumw2, total), nbins, nproc, is_full != 0, min_bb_kstat,
        slice_mut(out_sumw, out_len), slice_mut(out_varbeta, out_len), slice_mut(out_sbeta, out_len),
        slice_mut(out_betamask, out_len), slice_mut(out_kstat, out_len), slice_mut(out_proc_zero_var, total),
    ) as i64
}

#[verifier::external]
#[no_mangle]
pub unsafe extern "C" fn rabbit_verus_opt_out_low_kstat_folds(
    norm: *const f64, sumw: *const f64, sumw2: *const f64, norm_folds: *mut f64, sumw2_folds: *mut f64,
    logk: *const f64, logk_folds: *mut f64, has_logk_folds: u8,
    k_folds: usize, nbf: usize, nproc: usize, logk_stride: usize, min_kstat: f64, is_normal: u8, out_flag: *mut u8,
) -> i64 {
    let (Some(bp), Some(kbp)) = (nbf.checked_mul(nproc), nbf.checked_mul(nproc).and_then(|x| x.checked_mul(k_folds))) else { return -1; };
    let (Some(lk_len), Some(lf_len)) = (bp.checked_mul(logk_stride), kbp.checked_mul(logk_stride)) else { return -1; };
    let has_lf = has_logk_folds != 0;
    if kbp == 0 || norm.is_null() || sumw.is_null() || sumw2.is_null() || norm_folds.is_null() || sumw2_folds.is_null() || out_flag.is_null()
        || (has_lf && logk_stride > 0 && (logk.is_null() || logk_folds.is_null())) { return -1; }
    preprocess::opt_out_low_kstat_folds_verified(
        slice_ref(norm, bp), slice_ref(sumw, bp), slice_ref(sumw2, bp), slice_mut(norm_folds, kbp), slice_mut(sumw2_folds, kbp),
        slice_ref(logk, if has_lf { lk_len } else { 0 }), slice_mut(logk_folds, if has_lf { lf_len } else { 0 }),
        has_lf, k_folds, nbf, nproc, logk_stride, min_kstat, is_normal != 0, slice_mut(out_flag, bp),
    ) as i64
}

#[verifier::external]
#[no_mangle]
pub unsafe extern "C" fn rabbit_verus_share_noisy_folds(
    norm: *const f64, norm_folds: *const f64, logk: *const f64, logk_folds: *mut f64,
    k_folds: usize, nbf: usize, nproc: usize, n_asym: usize, nsyst: usize, max_dev: f64, is_normal: u8,
    out_flag: *mut u8, out_dev: *mut f64,
) -> i64 {
    let (Some(bp), Some(kbp), Some(stride)) = (nbf.checked_mul(nproc), nbf.checked_mul(nproc).and_then(|x| x.checked_mul(k_folds)), n_asym.checked_mul(nsyst)) else { return -1; };
    let (Some(lk_len), Some(lf_len)) = (bp.checked_mul(stride), kbp.checked_mul(stride)) else { return -1; };
    if kbp == 0 || (n_asym != 1 && n_asym != 2) || norm.is_null() || norm_folds.is_null() || out_flag.is_null() || out_dev.is_null()
        || (stride > 0 && (logk.is_null() || logk_folds.is_null())) { return -1; }
    preprocess::share_noisy_folds_verified(
        slice_ref(norm, bp), slice_ref(norm_folds, kbp), slice_ref(logk, lk_len), slice_mut(logk_folds, lf_len),
        k_folds, nbf, nproc, n_asym, nsyst, max_dev, is_normal != 0, slice_mut(out_flag, bp), slice_mut(out_dev, bp),
    ) as i64
}

#[verifier::external]
#[no_mangle]
pub extern "C" fn rabbit_verus_validate_hdf5_layout(
    nbins: u64, nbinsfull: u64, nproc: u64, nsyst: u64, nsystnoconstraint: u64, nsignals: u64,
    logk_dim0: u64, logk_dim1: u64, has_logk: u8, has_folds: u8, k_folds: u64, fold_nbins: u64,
) -> u32 {
    preprocess::validate_hdf5_layout(nbins, nbinsfull, nproc, nsyst, nsystnoconstraint, nsignals, logk_dim0, logk_dim1, has_logk != 0, has_folds != 0, k_folds, fold_nbins)
}

#[verifier::external]
#[no_mangle]
pub unsafe extern "C" fn rabbit_verus_validate_index_bounds(indices: *const i64, len: usize, upper_bound: i64) -> u8 {
    if len > 0 && indices.is_null() { return 0; }
    if preprocess::validate_index_bounds(slice_ref(indices, len), upper_bound) { 1 } else { 0 }
}

#[verifier::external]
#[no_mangle]
pub unsafe extern "C" fn rabbit_verus_normalize_floating_mask(
    n: usize, is_bool_mask: u8, mask_in: *const u8, idx_in: *const i64, idx_len: usize, out_mask: *mut u8, out_indices: *mut i64,
) -> i64 {
    if n > i64::MAX as usize || (n > 0 && (out_mask.is_null() || out_indices.is_null()))
        || (is_bool_mask != 0 && n > 0 && mask_in.is_null()) || (is_bool_mask == 0 && idx_len > 0 && idx_in.is_null()) { return -1; }
    preprocess::normalize_floating_mask(n, is_bool_mask != 0, slice_ref(mask_in, if is_bool_mask != 0 { n } else { 0 }), slice_ref(idx_in, if is_bool_mask == 0 { idx_len } else { 0 }), slice_mut(out_mask, n), slice_mut(out_indices, n))
}

#[verifier::external]
#[no_mangle]
pub unsafe extern "C" fn rabbit_verus_validate_constraint_bounds(lb: *const f64, ub: *const f64, len: usize) -> u8 {
    if len > 0 && (lb.is_null() || ub.is_null()) { return 0; }
    if preprocess::validate_constraint_bounds(slice_ref(lb, len), slice_ref(ub, len)) { 1 } else { 0 }
}

#[verifier::external]
#[no_mangle]
pub unsafe extern "C" fn rabbit_verus_classify_active_bounds(x: *const f64, lb: *const f64, ub: *const f64, len: usize, tol: f64, out_state: *mut i8) -> i64 {
    if len > 0 && (x.is_null() || lb.is_null() || ub.is_null() || out_state.is_null()) { return -1; }
    preprocess::classify_active_bounds(slice_ref(x, len), slice_ref(lb, len), slice_ref(ub, len), tol, slice_mut(out_state, len)) as i64
}

#[verifier::external]
#[no_mangle]
pub extern "C" fn rabbit_verus_choose_chunk_within_budget(n_items: u64, bpi: u64, budget: u64, max_chunk: u64) -> u64 {
    if n_items == 0 || bpi == 0 || max_chunk == 0 || budget < bpi { return 0; }
    vram_budget::choose_chunk_within_budget(n_items, bpi, budget, max_chunk)
}

#[verifier::external]
#[no_mangle]
pub extern "C" fn rabbit_verus_should_use_hybrid_logk(dense_bytes: u64, hybrid_bytes: u64, min_dense_bytes: u64, sn: u64, sd: u64) -> u8 {
    if sd == 0 || sn > sd { return 0; }
    if sparse_partition::should_use_hybrid_logk(dense_bytes, hybrid_bytes, min_dense_bytes, sn, sd) { 1 } else { 0 }
}
