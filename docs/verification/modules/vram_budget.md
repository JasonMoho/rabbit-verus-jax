[← Back to Verification Summary](../README.md)

# Vram Budget

*Source:* `verus/src/vram_budget.rs`

> Verus-verified GPU VRAM Working-Set Budget Proofs & Chunk-Size Calculators.

**Status:** `243 / 244` Rust lines verified (99.6%) · `7` public function(s) · `0` skipped proofs.

| Function | What It Does | Guarantee |
| :--- | :--- | :--- |
| [`choose_chunk_within_budget`](#choose_chunk_within_budget) | Generic verified chunk-size solver shared by fold, Hessian, and global-impacts paths. | Proved spec |
| [`choose_fold_chunk_size`](#choose_fold_chunk_size) | Chunk size for host/GPU fold-template processing (`opt_out` & `share_noisy`). | Proved spec |
| [`choose_fold_chunk_size_safe`](#choose_fold_chunk_size_safe) | Safe total wrapper for fold chunking (degrades to 1 if budget < bytes_per_bin). | Proved spec |
| [`choose_hessian_batch_size`](#choose_hessian_batch_size) | HVP Hessian batch size bounded strictly by GPU VRAM working-set budget. | Proved spec |
| [`choose_hessian_batch_size_safe`](#choose_hessian_batch_size_safe) | Safe total wrapper when budget may fall below one direction (degrades to batch=1). | Proved spec |
| [`choose_global_impacts_chunk_size`](#choose_global_impacts_chunk_size) | Chunk size for JVP global-impacts target batching (`O(n_beta)` per target). | Proved spec |
| [`choose_global_impacts_chunk_size_safe`](#choose_global_impacts_chunk_size_safe) | Safe total wrapper for global-impacts target batching (degrades to 1 if budget < bytes_per_target). | Proved spec |

### `choose_chunk_within_budget`
Generic verified chunk-size solver shared by fold, Hessian, and global-impacts paths.

- **Guarantee:** Proved spec · **Source:** `verus/src/vram_budget.rs:L49` · **Called from:** `rabbit_verus_choose_chunk_within_budget`
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_fuzz_verus_vram_budget_calculators *(via `choose_fold_chunk_size`)*, tests/fuzz_rabbit_adversarial.py::test_fuzz_verus_vram_budget_calculators *(via `choose_global_impacts_chunk_size`)*, tests/fuzz_rabbit_adversarial.py::test_fuzz_verus_vram_budget_calculators *(via `choose_hessian_batch_size`)*, tests/test_gpu_sparse_opt.py::test_verus_sparse_partition_and_cholesky_dispatch *(via `should_use_hybrid_logk -> choose_fold_chunk_size`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn choose_chunk_within_budget(
    n_items: u64,
    bytes_per_item: u64,
    vram_budget_bytes: u64,
    max_chunk: u64,
) -> (chunk: u64)
    requires
        n_items > 0,
        bytes_per_item > 0,
        vram_budget_bytes >= bytes_per_item,
        max_chunk > 0,
    ensures
        chunk >= 1,
        chunk <= n_items,
        chunk <= max_chunk,
        (chunk as int) * (bytes_per_item as int) <= (vram_budget_bytes as int),
        (chunk < n_items && chunk < max_chunk)
            ==> ((chunk as int + 1) * (bytes_per_item as int) > (vram_budget_bytes as int)),
```
</details>

### `choose_fold_chunk_size`
Verified chunk size for host/GPU fold-template processing (`opt_out` & `share_noisy`).

- **Guarantee:** Proved spec · **Source:** `verus/src/vram_budget.rs:L90` · **Called from:** `rabbit_jax/__init__.py`, `rabbit_jax/_verified_dispatch.py`
- **Tested by:** `tests/fuzz_rabbit_adversarial.py::test_fuzz_verus_vram_budget_calculators`, tests/fuzz_rabbit_adversarial.py::test_fuzz_verus_vram_budget_calculators *(via `choose_fold_chunk_size_safe`)*, tests/test_gpu_sparse_opt.py::test_verus_sparse_partition_and_cholesky_dispatch *(via `should_use_hybrid_logk`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn choose_fold_chunk_size(
    total_bins: u64,
    bytes_per_bin: u64,
    vram_budget_bytes: u64,
    max_chunk: u64,
) -> (chunk: u64)
    requires
        total_bins > 0,
        bytes_per_bin > 0,
        vram_budget_bytes >= bytes_per_bin,
        max_chunk > 0,
    ensures
        chunk >= 1,
        chunk <= total_bins,
        chunk <= max_chunk,
        (chunk as int) * (bytes_per_bin as int) <= (vram_budget_bytes as int),
        (chunk < total_bins && chunk < max_chunk)
            ==> ((chunk as int + 1) * (bytes_per_bin as int) > (vram_budget_bytes as int)),
```
</details>

### `choose_fold_chunk_size_safe`
Safe total wrapper for fold chunking (degrades to 1 if budget < bytes_per_bin).

- **Guarantee:** Proved spec · **Source:** `verus/src/vram_budget.rs:L113` · **Called from:** `rabbit_jax/__init__.py`, `rabbit_jax/_verified_dispatch.py`, `rabbit_jax/fitter.py`
- **Tested by:** `tests/fuzz_rabbit_adversarial.py::test_fuzz_verus_vram_budget_calculators`, tests/test_gpu_sparse_opt.py::test_verus_sparse_partition_and_cholesky_dispatch *(via `should_use_hybrid_logk`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn choose_fold_chunk_size_safe(
    total_bins: u64,
    bytes_per_bin: u64,
    vram_budget_bytes: u64,
    max_chunk: u64,
) -> (chunk: u64)
    requires
        total_bins > 0,
        bytes_per_bin > 0,
        max_chunk > 0,
    ensures
        chunk >= 1,
        chunk <= total_bins,
        chunk <= max_chunk,
        (vram_budget_bytes >= bytes_per_bin)
            ==> ((chunk as int) * (bytes_per_bin as int) <= (vram_budget_bytes as int)),
```
</details>

### `choose_hessian_batch_size`
Verified HVP Hessian batch size bounded strictly by GPU VRAM working-set budget.

- **Guarantee:** Proved spec · **Source:** `verus/src/vram_budget.rs:L138` · **Called from:** `rabbit_jax/__init__.py`, `rabbit_jax/_verified_dispatch.py`
- **Tested by:** `tests/fuzz_rabbit_adversarial.py::test_fuzz_verus_vram_budget_calculators`, tests/fuzz_rabbit_adversarial.py::test_fuzz_verus_vram_budget_calculators *(via `choose_hessian_batch_size_safe`)*, tests/test_gpu_sparse_opt.py::test_verus_sparse_partition_and_cholesky_dispatch *(via `should_use_hybrid_logk`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn choose_hessian_batch_size(
    n_active: u64,
    bytes_per_dir: u64,
    vram_budget_bytes: u64,
    cap: u64,
) -> (batch: u64)
    requires
        n_active > 0,
        bytes_per_dir > 0,
        vram_budget_bytes >= bytes_per_dir,
        cap > 0,
    ensures
        batch >= 1,
        batch <= n_active,
        batch <= cap,
        (batch as int) * (bytes_per_dir as int) <= (vram_budget_bytes as int),
        (batch < n_active && batch < cap)
            ==> ((batch as int + 1) * (bytes_per_dir as int) > (vram_budget_bytes as int)),
```
</details>

### `choose_hessian_batch_size_safe`
Safe total wrapper when budget may fall below one direction (degrades to batch=1).

- **Guarantee:** Proved spec · **Source:** `verus/src/vram_budget.rs:L161` · **Called from:** `rabbit_jax/__init__.py`, `rabbit_jax/_verified_dispatch.py`, `rabbit_jax/fitter.py`
- **Tested by:** `tests/fuzz_rabbit_adversarial.py::test_fuzz_verus_vram_budget_calculators`, tests/test_gpu_sparse_opt.py::test_verus_sparse_partition_and_cholesky_dispatch *(via `should_use_hybrid_logk`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn choose_hessian_batch_size_safe(
    n_active: u64,
    bytes_per_dir: u64,
    vram_budget_bytes: u64,
    cap: u64,
) -> (batch: u64)
    requires
        n_active > 0,
        bytes_per_dir > 0,
        cap > 0,
    ensures
        batch >= 1,
        batch <= n_active,
        batch <= cap,
        (vram_budget_bytes >= bytes_per_dir)
            ==> ((batch as int) * (bytes_per_dir as int) <= (vram_budget_bytes as int)),
```
</details>

### `choose_global_impacts_chunk_size`
Verified chunk size for JVP global-impacts target batching (`O(n_beta)` per target).

- **Guarantee:** Proved spec · **Source:** `verus/src/vram_budget.rs:L186` · **Called from:** `rabbit_jax/__init__.py`, `rabbit_jax/_verified_dispatch.py`
- **Tested by:** `tests/fuzz_rabbit_adversarial.py::test_fuzz_verus_vram_budget_calculators`, tests/fuzz_rabbit_adversarial.py::test_fuzz_verus_vram_budget_calculators *(via `choose_global_impacts_chunk_size_safe`)*, tests/test_gpu_sparse_opt.py::test_verus_sparse_partition_and_cholesky_dispatch *(via `should_use_hybrid_logk`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `global_impacts_parms -> choose_global_impacts_chunk_size_safe`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn choose_global_impacts_chunk_size(
    n_targets: u64,
    bytes_per_target: u64,
    vram_budget_bytes: u64,
    max_chunk: u64,
) -> (chunk: u64)
    requires
        n_targets > 0,
        bytes_per_target > 0,
        vram_budget_bytes >= bytes_per_target,
        max_chunk > 0,
    ensures
        chunk >= 1,
        chunk <= n_targets,
        chunk <= max_chunk,
        (chunk as int) * (bytes_per_target as int) <= (vram_budget_bytes as int),
        (chunk < n_targets && chunk < max_chunk)
            ==> ((chunk as int + 1) * (bytes_per_target as int) > (vram_budget_bytes as int)),
```
</details>

### `choose_global_impacts_chunk_size_safe`
Safe total wrapper for global-impacts target batching (degrades to 1 if budget < bytes_per_target).

- **Guarantee:** Proved spec · **Source:** `verus/src/vram_budget.rs:L209` · **Called from:** `rabbit_jax/__init__.py`, `rabbit_jax/_verified_dispatch.py`, `rabbit_jax/fitter.py`
- **Tested by:** `tests/fuzz_rabbit_adversarial.py::test_fuzz_verus_vram_budget_calculators`, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `global_impacts_parms`)*, tests/test_gpu_sparse_opt.py::test_verus_sparse_partition_and_cholesky_dispatch *(via `should_use_hybrid_logk`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn choose_global_impacts_chunk_size_safe(
    n_targets: u64,
    bytes_per_target: u64,
    vram_budget_bytes: u64,
    max_chunk: u64,
) -> (chunk: u64)
    requires
        n_targets > 0,
        bytes_per_target > 0,
        max_chunk > 0,
    ensures
        chunk >= 1,
        chunk <= n_targets,
        chunk <= max_chunk,
        (vram_budget_bytes >= bytes_per_target)
            ==> ((chunk as int) * (bytes_per_target as int) <= (vram_budget_bytes as int)),
```
</details>
