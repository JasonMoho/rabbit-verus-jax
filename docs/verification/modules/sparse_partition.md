[← Back to Verification Summary](../README.md)

# Sparse Partition

*Source:* `verus/src/sparse_partition.rs`

> Verus-verified Hybrid Dense + Sparse Column Tri-Partition & Algebraic Equivalence Proofs.

**Status:** `310 / 311` Rust lines verified (99.7%) · `3` public function(s) · `0` skipped proofs.

| Function | What It Does | Guarantee |
| :--- | :--- | :--- |
| [`classify_column`](#classify_column) | Executable column classifier matching `spec_classify_column` without u64 overflow via exact u128… | Proved spec |
| [`partition_columns`](#partition_columns) | Column tri-partition: splits `0..col_nnz.len()` into strictly sorted, pairwise disjoint `dense_cols` and… | Proved spec |
| [`should_use_hybrid_logk`](#should_use_hybrid_logk) | Memory-savings gate: enables hybrid dense+sparse `logk` only when `dense_bytes >= min_dense_bytes` and… | Proved spec |

### `classify_column`
Executable column classifier matching `spec_classify_column` without u64 overflow via exact u128 cross-multiplication.

- **Guarantee:** Proved spec · **Source:** `verus/src/sparse_partition.rs:L131` · **Called from:** `rabbit_jax/_verified_dispatch.py`
- **Tested by:** tests/test_gpu_sparse_opt.py::test_verus_sparse_partition_and_cholesky_dispatch *(via `partition_columns`)*, tests/test_gpu_sparse_opt.py::test_verus_sparse_partition_and_cholesky_dispatch *(via `should_use_hybrid_logk`)*, tests/test_gpu_sparse_opt.py::test_hybrid_logk_exact_matvec_rmatvec_and_chunk_materialization *(via `materialize_hybrid_bin_chunk -> partition_columns`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn classify_column(
    col_nnz: u64,
    n_rows: u64,
    thresh_num: u64,
    thresh_den: u64,
) -> (kind: ColKind)
    requires
        n_rows > 0,
        thresh_den > 0,
        thresh_num <= thresh_den,
    ensures
        kind == spec_classify_column(
            col_nnz as int,
            n_rows as int,
            thresh_num as int,
            thresh_den as int,
        ),
```
**Helper specifications used above:**
```rust
// verus/src/sparse_partition.rs:L30
pub open spec fn spec_classify_column(
    col_nnz: int,
    n_rows: int,
    thresh_num: int,
    thresh_den: int,
) -> ColKind
{
    if col_nnz <= 0 {
        ColKind::Zero
    } else if col_nnz * thresh_den > n_rows * thresh_num {
        ColKind::Dense
    } else {
        ColKind::Sparse
    }
}
```
</details>

### `partition_columns`
Verified column tri-partition: splits `0..col_nnz.len()` into strictly sorted, pairwise disjoint `dense_cols` and `sparse_cols`, plus exact `zero_count`.

- **Guarantee:** Proved spec · **Source:** `verus/src/sparse_partition.rs:L168` · **Called from:** `rabbit_jax/_verified_dispatch.py`, `rabbit_jax/_verus_native.py`, `rabbit_jax/hybrid_logk.py`
- **Tested by:** `tests/test_gpu_sparse_opt.py::test_verus_sparse_partition_and_cholesky_dispatch`, tests/test_gpu_sparse_opt.py::test_hybrid_logk_exact_matvec_rmatvec_and_chunk_materialization *(via `materialize_hybrid_bin_chunk`)*, tests/test_gpu_sparse_opt.py::test_verus_sparse_partition_and_cholesky_dispatch *(via `should_use_hybrid_logk`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn partition_columns(
    col_nnz: &Vec<u64>,
    n_rows: u64,
    thresh_num: u64,
    thresh_den: u64,
) -> (res: (Vec<usize>, Vec<usize>, usize))
    requires
        n_rows > 0,
        thresh_den > 0,
        thresh_num <= thresh_den,
    ensures
        ({
            let (dense_cols, sparse_cols, zero_count) = res;
            &&& dense_cols@.len() + sparse_cols@.len() + zero_count == col_nnz@.len()
            &&& spec_strictly_sorted(dense_cols@)
            &&& spec_strictly_sorted(sparse_cols@)
            &&& (forall|a: int| 0 <= a < dense_cols@.len() ==>
                (dense_cols@[a] as int) < col_nnz@.len()
                && spec_classify_column(
                    col_nnz@[dense_cols@[a] as int] as int,
                    n_rows as int,
                    thresh_num as int,
                    thresh_den as int,
                ) == ColKind::Dense)
            &&& (forall|a: int| 0 <= a < sparse_cols@.len() ==>
                (sparse_cols@[a] as int) < col_nnz@.len()
                && spec_classify_column(
                    col_nnz@[sparse_cols@[a] as int] as int,
                    n_rows as int,
                    thresh_num as int,
                    thresh_den as int,
                ) == ColKind::Sparse)
            // Pairwise disjointness: no column is both dense and sparse
            &&& (forall|a: int, b: int|
                0 <= a < dense_cols@.len() && 0 <= b < sparse_cols@.len()
                    ==> dense_cols@[a] != sparse_cols@[b])
            // Completeness: every nonzero column appears in dense_cols or sparse_cols
            &&& (forall|j: int| 0 <= j < col_nnz@.len() && col_nnz@[j] > 0 ==>
                spec_contains(dense_cols@, j as usize) || spec_contains(sparse_cols@, j as usize))
        }),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L443
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
// verus/src/sparse_partition.rs:L30
pub open spec fn spec_classify_column(
    col_nnz: int,
    n_rows: int,
    thresh_num: int,
    thresh_den: int,
) -> ColKind
{
    if col_nnz <= 0 {
        ColKind::Zero
    } else if col_nnz * thresh_den > n_rows * thresh_num {
        ColKind::Dense
    } else {
        ColKind::Sparse
    }
}
// verus/src/sparse_partition.rs:L51
pub open spec fn spec_contains(s: Seq<usize>, val: usize) -> bool
{
    exists|idx: int| 0 <= idx < s.len() && s[idx] == val
}
// verus/src/sparse_partition.rs:L46
pub open spec fn spec_strictly_sorted(s: Seq<usize>) -> bool
{
    forall|a: int, b: int| 0 <= a < b < s.len() ==> s[a] < s[b]
}
```
</details>

### `should_use_hybrid_logk`
Verified memory-savings gate: enables hybrid dense+sparse `logk` only when `dense_bytes >= min_dense_bytes` and `hybrid_bytes * savings_den <= dense_bytes * savings_num`.

- **Guarantee:** Proved spec · **Source:** `verus/src/sparse_partition.rs:L316` · **Called from:** `rabbit_verus_should_use_hybrid_logk`, `rabbit_jax/_verified_dispatch.py`, `rabbit_jax/_verus_native.py`
- **Tested by:** `tests/test_gpu_sparse_opt.py::test_verus_sparse_partition_and_cholesky_dispatch`

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn should_use_hybrid_logk(
    dense_bytes: u64,
    hybrid_bytes: u64,
    min_dense_bytes: u64,
    savings_num: u64,
    savings_den: u64,
) -> (use_hybrid: bool)
    requires
        savings_den > 0,
        savings_num <= savings_den,
    ensures
        use_hybrid <==> (
            dense_bytes >= min_dense_bytes
            && (hybrid_bytes as int) * (savings_den as int) <= (dense_bytes as int) * (savings_num as int)
        ),
        use_hybrid ==> (hybrid_bytes <= dense_bytes),
```
</details>
