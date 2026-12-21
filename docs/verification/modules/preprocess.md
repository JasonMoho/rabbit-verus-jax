[← Back to Verification Summary](../README.md)

# Preprocess

*Source:* `verus/src/preprocess.rs`

> Verus-verified Native Host Preprocessing, Packing & Validation Kernels.

**Status:** `1,344 / 1,346` Rust lines verified (99.9%) · `13` public function(s) · `0` skipped proofs.

| Function | What It Does | Guarantee |
| :--- | :--- | :--- |
| [`count_col_nnz_3d`](#count_col_nnz_3d) | Count exact nonzero FP64 entries per `(proc, col)` over row-major `[n_rows, nproc, k_dim]`. | Proved spec |
| [`classify_and_plan_hybrid`](#classify_and_plan_hybrid) | Classify all `(proc, col)` entries into `{0=Zero, 1=Sparse, 2=Dense}` using verified `classify_column`, assigning… | Proved spec |
| [`extract_dense_col_indices`](#extract_dense_col_indices) | Extract packed strictly-ascending `i32` dense column indices per process. | Proved spec |
| [`pack_hybrid_logk`](#pack_hybrid_logk) | Single-pass verified hybrid dense+BCSR packer. | Proved spec |
| [`compute_chunk_sparse_caps_verified`](#compute_chunk_sparse_caps_verified) | Per-process maximum sparse nnz across all `(fold, bin_chunk)` windows. | Proved spec |
| [`compute_bb_stats_and_masks`](#compute_bb_stats_and_masks) | Barlow-Beeston host preprocessing (`lite` 1D/2D & `full` 2D). | Proved spec |
| [`opt_out_low_kstat_folds_verified`](#opt_out_low_kstat_folds_verified) | In-place low-kstat fold template opt-out (`opt_out_low_kstat_fold_templates`). | Proved spec |
| [`share_noisy_folds_verified`](#share_noisy_folds_verified) | Streaming noisy-fold template sharing (`share_noisy_fold_templates`). | Proved spec |
| [`validate_hdf5_layout`](#validate_hdf5_layout) | HDF5 workspace layout validator (returns `0` iff valid, else error code `1..7`). | Proved spec |
| [`validate_index_bounds`](#validate_index_bounds) | Index-bounds checker for `systgroupidxs`, `noiidxs`, and sparse COO indices. | Proved spec |
| [`normalize_floating_mask`](#normalize_floating_mask) | Floating-parameter mask & index normalizer (`constraints.py` & `fitter.py`). | Proved spec |
| [`validate_constraint_bounds`](#validate_constraint_bounds) | Box/constraint bound validator: rejects NaN bounds and inverted `lb > ub`. | Bounds & overflow safe |
| [`classify_active_bounds`](#classify_active_bounds) | Active-bound classifier (`-1` lower, `+1` upper, `2` equality, `0` interior). | Proved spec |

### `count_col_nnz_3d`
Count exact nonzero FP64 entries per `(proc, col)` over row-major `[n_rows, nproc, k_dim]`.

- **Guarantee:** Proved spec · **Source:** `verus/src/preprocess.rs:L66` · **Called from:** `rabbit_verus_count_col_nnz_3d`, `rabbit_jax/_verus_native.py`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** *covered by downstream integration tests (no direct unit test match)*

<details><summary>View Rust/Verus specification</summary>

```rust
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
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L441
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
```
</details>

### `classify_and_plan_hybrid`
Classify all `(proc, col)` entries into `{0=Zero, 1=Sparse, 2=Dense}` using verified `classify_column`, assigning dense column positions, per-process dense counts, and sparse nnz. Returns `(total_dense_cols_sum, total_sparse_nnz)`.

- **Guarantee:** Proved spec · **Source:** `verus/src/preprocess.rs:L138` · **Called from:** `rabbit_verus_classify_and_plan_hybrid`, `rabbit_jax/_verus_native.py`
- **Tested by:** *covered by downstream integration tests (no direct unit test match)*

<details><summary>View Rust/Verus specification</summary>

```rust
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
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L441
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
```
</details>

### `extract_dense_col_indices`
Extract packed strictly-ascending `i32` dense column indices per process.

- **Guarantee:** Proved spec · **Source:** `verus/src/preprocess.rs:L254` · **Called from:** `rabbit_verus_extract_dense_col_indices`, `rabbit_jax/_verus_native.py`
- **Tested by:** *covered by downstream integration tests (no direct unit test match)*

<details><summary>View Rust/Verus specification</summary>

```rust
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
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L441
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
```
</details>

### `pack_hybrid_logk`
Single-pass verified hybrid dense+BCSR packer.

- **Guarantee:** Proved spec · **Source:** `verus/src/preprocess.rs:L330` · **Called from:** `rabbit_verus_pack_hybrid_logk`, `rabbit_jax/_verus_native.py`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** *covered by downstream integration tests (no direct unit test match)*

<details><summary>View Rust/Verus specification</summary>

```rust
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
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L441
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
```
</details>

### `compute_chunk_sparse_caps_verified`
Verified per-process maximum sparse nnz across all `(fold, bin_chunk)` windows.

- **Guarantee:** Proved spec · **Source:** `verus/src/preprocess.rs:L538` · **Called from:** `rabbit_verus_compute_chunk_sparse_caps`
- **Tested by:** tests/test_gpu_sparse_opt.py::test_hybrid_logk_exact_matvec_rmatvec_and_chunk_materialization *(via `compute_chunk_sparse_caps -> rabbit_verus_compute_chunk_sparse_caps`)*

<details><summary>View Rust/Verus specification</summary>

```rust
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
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L441
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
```
</details>

### `compute_bb_stats_and_masks`
Verified Barlow-Beeston host preprocessing (`lite` 1D/2D & `full` 2D).

- **Guarantee:** Proved spec · **Source:** `verus/src/preprocess.rs:L641` · **Called from:** `rabbit_verus_compute_bb_stats_and_masks`, `rabbit_jax/_verus_native.py`, `rabbit_jax/bbstat.py`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** `tests/test_gpu_sparse_opt.py::test_verus_native_preprocessing_parity`

<details><summary>View Rust/Verus specification</summary>

```rust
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
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L441
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
```
</details>

### `opt_out_low_kstat_folds_verified`
Verified in-place low-kstat fold template opt-out (`opt_out_low_kstat_fold_templates`).

- **Guarantee:** Proved spec · **Source:** `verus/src/preprocess.rs:L801` · **Called from:** `rabbit_verus_opt_out_low_kstat_folds`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** tests/test_gpu_sparse_opt.py::test_verus_native_preprocessing_parity *(via `opt_out_low_kstat_folds_native -> rabbit_verus_opt_out_low_kstat_folds`)*

<details><summary>View Rust/Verus specification</summary>

```rust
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
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L441
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
```
</details>

### `share_noisy_folds_verified`
Verified streaming noisy-fold template sharing (`share_noisy_fold_templates`). Supports symmetric (`n_asym == 1`) and asymmetric (`n_asym == 2`), `log_normal` and `normal`.

- **Guarantee:** Proved spec · **Source:** `verus/src/preprocess.rs:L986` · **Called from:** `rabbit_verus_share_noisy_folds`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** tests/test_gpu_sparse_opt.py::test_verus_native_preprocessing_parity *(via `share_noisy_folds_native -> rabbit_verus_share_noisy_folds`)*

<details><summary>View Rust/Verus specification</summary>

```rust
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
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L441
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
```
</details>

### `validate_hdf5_layout`
Verified HDF5 workspace layout validator (returns `0` iff valid, else error code `1..7`).

- **Guarantee:** Proved spec · **Source:** `verus/src/preprocess.rs:L1208` · **Called from:** `rabbit_verus_validate_hdf5_layout`, `rabbit_jax/_verus_native.py`, `rabbit_jax/io_and_aux.py`
- **Tested by:** `tests/test_gpu_sparse_opt.py::test_verus_native_preprocessing_parity`

<details><summary>View Rust/Verus specification</summary>

```rust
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
```
**Helper specifications used above:**
```rust
// verus/src/preprocess.rs:L1184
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
) -> bool
{
    nbins > 0
    && nbins <= nbinsfull
    && nproc > 0
    && nsystnoconstraint <= nsyst
    && nsignals <= nproc
    && (!has_logk || (logk_dim0 >= nbins && logk_dim1 == nproc))
    && (!has_folds || (k_folds >= 2 && fold_nbins >= nbins && fold_nbins <= nbinsfull))
}
```
</details>

### `validate_index_bounds`
Verified index-bounds checker for `systgroupidxs`, `noiidxs`, and sparse COO indices.

- **Guarantee:** Proved spec · **Source:** `verus/src/preprocess.rs:L1248` · **Called from:** `rabbit_verus_validate_index_bounds`, `rabbit_jax/_verus_native.py`, `rabbit_jax/io_and_aux.py`
- **Tested by:** `tests/test_gpu_sparse_opt.py::test_verus_native_preprocessing_parity`

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn validate_index_bounds(indices: &[i64], upper_bound: i64) -> (ok: bool)
    ensures
        ok <==> (forall|i: int| 0 <= i < indices@.len() ==> 0i64 <= indices@[i] && indices@[i] < upper_bound),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L441
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
```
</details>

### `normalize_floating_mask`
Verified floating-parameter mask & index normalizer (`constraints.py` & `fitter.py`). Returns `-1` on out-of-bounds index; otherwise returns exact count `0 <= count <= n`.

- **Guarantee:** Proved spec · **Source:** `verus/src/preprocess.rs:L1272` · **Called from:** `rabbit_verus_normalize_floating_mask`, `rabbit_jax/_verus_native.py`, `rabbit_jax/constraints.py`
- **Tested by:** `tests/test_gpu_sparse_opt.py::test_verus_native_preprocessing_parity`

<details><summary>View Rust/Verus specification</summary>

```rust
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
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L441
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
```
</details>

### `validate_constraint_bounds`
Verified box/constraint bound validator: rejects NaN bounds and inverted `lb > ub`.

- **Guarantee:** Bounds & overflow safe · **Source:** `verus/src/preprocess.rs:L1374` · **Called from:** `rabbit_verus_validate_constraint_bounds`, `rabbit_jax/_verus_native.py`, `rabbit_jax/constraints.py`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** `tests/test_gpu_sparse_opt.py::test_verus_native_preprocessing_parity`

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn validate_constraint_bounds(lb: &[f64], ub: &[f64]) -> (ok: bool)
    requires
        lb@.len() == ub@.len(),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L441
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
```
</details>

### `classify_active_bounds`
Verified active-bound classifier (`-1` lower, `+1` upper, `2` equality, `0` interior).

- **Guarantee:** Proved spec · **Source:** `verus/src/preprocess.rs:L1398` · **Called from:** `rabbit_verus_classify_active_bounds`, `rabbit_jax/_verus_native.py`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** `tests/test_gpu_sparse_opt.py::test_verus_native_preprocessing_parity`

<details><summary>View Rust/Verus specification</summary>

```rust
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
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L441
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
```
</details>
