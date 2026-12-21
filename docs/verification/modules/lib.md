[← Back to Verification Summary](../README.md) · [Maintainer Internals](../internals.md)

# C-ABI Entry Shims (Internal)

*Source:* `verus/src/lib.rs`

> C-ABI shared library entrypoint (`librabbit_verus`) exposing Verus-verified

**Status:** `0 / 180` Rust lines verified (0.0%) · `0` public function(s) · `0` skipped proofs.

<details><summary>Internal module helpers (15 functions)</summary>

#### `rabbit_verus_count_col_nnz_3d`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Unverified glue · **Source:** `verus/src/lib.rs:L27`
- **Tested by:** *covered by downstream integration tests (no direct unit test match)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub unsafe extern "C" fn rabbit_verus_count_col_nnz_3d(
    arr: *const f64, n_rows: usize, nproc: usize, k_dim: usize, out_nnz: *mut u64,
) -> i32
```
</details>

#### `rabbit_verus_classify_and_plan_hybrid`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Unverified glue · **Source:** `verus/src/lib.rs:L38`
- **Tested by:** *covered by downstream integration tests (no direct unit test match)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub unsafe extern "C" fn rabbit_verus_classify_and_plan_hybrid(
    col_nnz: *const u64, n_rows: usize, nproc: usize, k_dim: usize, thresh_num: u64, thresh_den: u64,
    out_col_kind: *mut u8, out_col_dense_pos: *mut usize, out_dense_counts: *mut usize,
    out_sparse_nnz: *mut usize, out_total_dense_cols: *mut u64, out_total_sparse_nnz: *mut u64,
) -> i32
```
</details>

#### `rabbit_verus_extract_dense_col_indices`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Unverified glue · **Source:** `verus/src/lib.rs:L60`
- **Tested by:** *covered by downstream integration tests (no direct unit test match)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub unsafe extern "C" fn rabbit_verus_extract_dense_col_indices(
    col_kind: *const u8, nproc: usize, k_dim: usize,
    dense_col_offsets: *const usize, out_dense_idxs: *mut i32, out_len: usize,
) -> i32
```
</details>

#### `rabbit_verus_pack_hybrid_logk`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Unverified glue · **Source:** `verus/src/lib.rs:L71`
- **Tested by:** *covered by downstream integration tests (no direct unit test match)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub unsafe extern "C" fn rabbit_verus_pack_hybrid_logk(
    arr: *const f64, n_rows: usize, nproc: usize, k_dim: usize,
    col_kind: *const u8, col_dense_pos: *const usize, dense_val_offsets: *const usize, dense_ncols: *const usize,
    out_dense_vals: *mut f64, d_cap: usize,
    out_s_data: *mut f64, out_s_indices: *mut i32, out_s_indptr: *mut i32, out_s_local_rows: *mut i32, s_cap: usize,
) -> i32
```
</details>

#### `rabbit_verus_compute_chunk_sparse_caps`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Unverified glue · **Source:** `verus/src/lib.rs:L90`
- **Tested by:** tests/test_gpu_sparse_opt.py::test_hybrid_logk_exact_matvec_rmatvec_and_chunk_materialization *(via `compute_chunk_sparse_caps`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub unsafe extern "C" fn rabbit_verus_compute_chunk_sparse_caps(
    s_indptr: *const i32, n_folds: usize, nbins: usize, nproc: usize, chunk_bins: usize, out_caps: *mut i32,
) -> i32
```
</details>

#### `rabbit_verus_compute_bb_stats_and_masks`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Unverified glue · **Source:** `verus/src/lib.rs:L101`
- **Tested by:** tests/test_gpu_sparse_opt.py::test_verus_native_preprocessing_parity *(via `compute_bb_stats_and_masks`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub unsafe extern "C" fn rabbit_verus_compute_bb_stats_and_masks(
    sumw: *const f64, sumw2: *const f64, nbins: usize, nproc: usize, is_full: u8, min_bb_kstat: f64,
    out_sumw: *mut f64, out_varbeta: *mut f64, out_sbeta: *mut f64, out_betamask: *mut u8, out_kstat: *mut f64, out_proc_zero_var: *mut u8,
) -> i64
```
</details>

#### `rabbit_verus_opt_out_low_kstat_folds`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Unverified glue · **Source:** `verus/src/lib.rs:L118`
- **Tested by:** tests/test_gpu_sparse_opt.py::test_verus_native_preprocessing_parity *(via `opt_out_low_kstat_folds_native`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub unsafe extern "C" fn rabbit_verus_opt_out_low_kstat_folds(
    norm: *const f64, sumw: *const f64, sumw2: *const f64, norm_folds: *mut f64, sumw2_folds: *mut f64,
    logk: *const f64, logk_folds: *mut f64, has_logk_folds: u8,
    k_folds: usize, nbf: usize, nproc: usize, logk_stride: usize, min_kstat: f64, is_normal: u8, out_flag: *mut u8,
) -> i64
```
</details>

#### `rabbit_verus_share_noisy_folds`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Unverified glue · **Source:** `verus/src/lib.rs:L137`
- **Tested by:** tests/test_gpu_sparse_opt.py::test_verus_native_preprocessing_parity *(via `share_noisy_folds_native`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub unsafe extern "C" fn rabbit_verus_share_noisy_folds(
    norm: *const f64, norm_folds: *const f64, logk: *const f64, logk_folds: *mut f64,
    k_folds: usize, nbf: usize, nproc: usize, n_asym: usize, nsyst: usize, max_dev: f64, is_normal: u8,
    out_flag: *mut u8, out_dev: *mut f64,
) -> i64
```
</details>

#### `rabbit_verus_validate_hdf5_layout`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Unverified glue · **Source:** `verus/src/lib.rs:L154`
- **Tested by:** tests/test_gpu_sparse_opt.py::test_verus_native_preprocessing_parity *(via `validate_hdf5_layout`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub extern "C" fn rabbit_verus_validate_hdf5_layout(
    nbins: u64, nbinsfull: u64, nproc: u64, nsyst: u64, nsystnoconstraint: u64, nsignals: u64,
    logk_dim0: u64, logk_dim1: u64, has_logk: u8, has_folds: u8, k_folds: u64, fold_nbins: u64,
) -> u32
```
</details>

#### `rabbit_verus_validate_index_bounds`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Unverified glue · **Source:** `verus/src/lib.rs:L163`
- **Tested by:** tests/test_gpu_sparse_opt.py::test_verus_native_preprocessing_parity *(via `validate_index_bounds`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub unsafe extern "C" fn rabbit_verus_validate_index_bounds(indices: *const i64, len: usize, upper_bound: i64) -> u8
```
</details>

#### `rabbit_verus_normalize_floating_mask`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Unverified glue · **Source:** `verus/src/lib.rs:L170`
- **Tested by:** tests/test_gpu_sparse_opt.py::test_verus_native_preprocessing_parity *(via `normalize_floating_mask`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub unsafe extern "C" fn rabbit_verus_normalize_floating_mask(
    n: usize, is_bool_mask: u8, mask_in: *const u8, idx_in: *const i64, idx_len: usize, out_mask: *mut u8, out_indices: *mut i64,
) -> i64
```
</details>

#### `rabbit_verus_validate_constraint_bounds`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Unverified glue · **Source:** `verus/src/lib.rs:L180`
- **Tested by:** tests/test_gpu_sparse_opt.py::test_verus_native_preprocessing_parity *(via `validate_constraint_bounds`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub unsafe extern "C" fn rabbit_verus_validate_constraint_bounds(lb: *const f64, ub: *const f64, len: usize) -> u8
```
</details>

#### `rabbit_verus_classify_active_bounds`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Unverified glue · **Source:** `verus/src/lib.rs:L187`
- **Tested by:** tests/test_gpu_sparse_opt.py::test_verus_native_preprocessing_parity *(via `classify_active_bounds`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub unsafe extern "C" fn rabbit_verus_classify_active_bounds(x: *const f64, lb: *const f64, ub: *const f64, len: usize, tol: f64, out_state: *mut i8) -> i64
```
</details>

#### `rabbit_verus_choose_chunk_within_budget`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Unverified glue · **Source:** `verus/src/lib.rs:L194`
- **Tested by:** *covered by downstream integration tests (no direct unit test match)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub extern "C" fn rabbit_verus_choose_chunk_within_budget(n_items: u64, bpi: u64, budget: u64, max_chunk: u64) -> u64
```
</details>

#### `rabbit_verus_should_use_hybrid_logk`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Unverified glue · **Source:** `verus/src/lib.rs:L201`
- **Tested by:** *covered by downstream integration tests (no direct unit test match)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub extern "C" fn rabbit_verus_should_use_hybrid_logk(dense_bytes: u64, hybrid_bytes: u64, min_dense_bytes: u64, sn: u64, sd: u64) -> u8
```
</details>

</details>
