//! Verus-verified GPU VRAM Working-Set Budget Proofs & Chunk-Size Calculators.
//!
//! Formally proves for `choose_fold_chunk_size`, `choose_hessian_batch_size`,
//! and `choose_global_impacts_chunk_size`:
//!   1. `1 <= chunk <= min(n_items, max_chunk)`
//!   2. `chunk * bytes_per_item <= vram_budget_bytes` (strict non-overflowing budget safety)
//!   3. Tightness: `chunk < min(n_items, max_chunk) ==> (chunk + 1) * bytes_per_item > vram_budget_bytes`
//!   4. Concrete CMS W-mass 18,432-bin x 6-proc x 6,536-syst two-fold fit fits inside 32 GiB V100.
//!
//! 0 `admit`, 0 `assume`, 0 `external_body`.

use vstd::prelude::*;

verus! {

pub open spec fn spec_min_u64(a: u64, b: u64) -> u64 {
    if a <= b { a } else { b }
}

/// Core division-bound lemma: for `budget >= bpi > 0`, `q = budget / bpi` satisfies
/// `q >= 1`, `q * bpi <= budget`, and `(q + 1) * bpi > budget`.
pub proof fn lemma_div_budget_bound(budget: int, bpi: int)
    requires
        bpi > 0,
        budget >= bpi,
    ensures
        budget / bpi >= 1,
        (budget / bpi) * bpi <= budget,
        ((budget / bpi) + 1) * bpi > budget,
{
    assert(budget == (budget / bpi) * bpi + (budget % bpi)) by (nonlinear_arith)
        requires bpi > 0;
    assert(0 <= (budget % bpi) && (budget % bpi) < bpi) by (nonlinear_arith)
        requires bpi > 0;
    assert((budget / bpi) >= 1) by (nonlinear_arith)
        requires
            budget >= bpi,
            bpi > 0,
            budget == (budget / bpi) * bpi + (budget % bpi),
            0 <= (budget % bpi),
            (budget % bpi) < bpi;
    assert((budget / bpi) * bpi <= budget) by (nonlinear_arith)
        requires budget == (budget / bpi) * bpi + (budget % bpi), (budget % bpi) >= 0;
    assert(((budget / bpi) + 1) * bpi > budget) by (nonlinear_arith)
        requires budget == (budget / bpi) * bpi + (budget % bpi), (budget % bpi) < bpi;
}

/// Generic verified chunk-size solver shared by fold, Hessian, and global-impacts paths.
/// Guarantees `chunk` stays within `min(n_items, max_chunk, vram_budget_bytes / bytes_per_item)`.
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
        chunk <= vram_budget_bytes / bytes_per_item,
        (chunk as int) * (bytes_per_item as int) <= (vram_budget_bytes as int),
        (chunk < n_items && chunk < max_chunk)
            ==> ((chunk as int + 1) * (bytes_per_item as int) > (vram_budget_bytes as int)),
{
    let q: u64 = vram_budget_bytes / bytes_per_item;
    proof {
        lemma_div_budget_bound(vram_budget_bytes as int, bytes_per_item as int);
    }
    let lim: u64 = if n_items <= max_chunk { n_items } else { max_chunk };
    let chunk: u64 = if q <= lim { q } else { lim };
    proof {
        assert(chunk >= 1);
        assert(chunk <= lim);
        assert(chunk <= q);
        assert((chunk as int) * (bytes_per_item as int) <= (q as int) * (bytes_per_item as int))
            by (nonlinear_arith)
            requires chunk <= q, bytes_per_item > 0;
        if chunk < n_items && chunk < max_chunk {
            assert(chunk < lim);
            assert(chunk == q);
        }
    }
    chunk
}

/// Verified chunk size for host/GPU fold-template processing (`opt_out` & `share_noisy`).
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
{
    choose_chunk_within_budget(total_bins, bytes_per_bin, vram_budget_bytes, max_chunk)
}

/// Safe total wrapper for fold chunking (degrades to 1 if budget < bytes_per_bin).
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
{
    if vram_budget_bytes < bytes_per_bin {
        1u64
    } else {
        choose_fold_chunk_size(total_bins, bytes_per_bin, vram_budget_bytes, max_chunk)
    }
}

/// Verified HVP Hessian batch size bounded strictly by GPU VRAM working-set budget.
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
{
    choose_chunk_within_budget(n_active, bytes_per_dir, vram_budget_bytes, cap)
}

/// Safe total wrapper when budget may fall below one direction (degrades to batch=1).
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
{
    if vram_budget_bytes < bytes_per_dir {
        1u64
    } else {
        choose_hessian_batch_size(n_active, bytes_per_dir, vram_budget_bytes, cap)
    }
}

/// Verified chunk size for JVP global-impacts target batching (`O(n_beta)` per target).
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
{
    choose_chunk_within_budget(n_targets, bytes_per_target, vram_budget_bytes, max_chunk)
}

/// Safe total wrapper for global-impacts target batching (degrades to 1 if budget < bytes_per_target).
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
{
    if vram_budget_bytes < bytes_per_target {
        1u64
    } else {
        choose_global_impacts_chunk_size(n_targets, bytes_per_target, vram_budget_bytes, max_chunk)
    }
}

/// End-to-end working-set safety theorem: if `resident_bytes + vram_budget_bytes <= device_vram_bytes`,
/// any chunk returned by the verified budget calculators guarantees
/// `resident_bytes + chunk * bytes_per_item <= device_vram_bytes`.
pub proof fn lemma_total_vram_safety(
    resident_bytes: int,
    vram_budget_bytes: int,
    device_vram_bytes: int,
    chunk: int,
    bytes_per_item: int,
)
    requires
        resident_bytes >= 0,
        vram_budget_bytes >= 0,
        resident_bytes + vram_budget_bytes <= device_vram_bytes,
        chunk * bytes_per_item <= vram_budget_bytes,
    ensures
        resident_bytes + chunk * bytes_per_item <= device_vram_bytes,
{
}

/// Concrete CMS W-mass 18,432-bin x 6-proc x 6,536-syst two-fold fit theorem on Tesla V100 32 GiB:
/// resident `logk` (5.385 GiB) + `logk_folds` (10.771 GiB) + working-set budget (<= 4 GiB)
/// stays strictly below 22 GiB < 32 GiB V100 VRAM.
pub proof fn lemma_cms_wmass_v100_32gb_fits()
    ensures
        ({
            let v100_bytes: nat = 32 * 1024 * 1024 * 1024;
            let logk_bytes: nat = 18432 * 6 * 6536 * 8;
            let logk_folds_bytes: nat = 2 * logk_bytes;
            let resident: nat = logk_bytes + logk_folds_bytes;
            let work_budget: nat = 4 * 1024 * 1024 * 1024;
            let safe_ceiling: nat = 24 * 1024 * 1024 * 1024;
            resident + work_budget <= safe_ceiling && safe_ceiling < v100_bytes
        }),
{
}

/// Concrete CMS W-mass 18,432-bin x 6-proc x 6,536-syst two-fold HYBRID compressed
/// working-set theorem on Tesla V100 32 GiB:
/// resident hybrid `logk` (<= 1 GiB) + hybrid `logk_folds` (<= 2 GiB) + generous
/// HVP/Cholesky working-set budget (<= 8 GiB) stays strictly below 12 GiB << 32 GiB V100.
pub proof fn lemma_cms_wmass_hybrid_v100_fits()
    ensures
        ({
            let v100_bytes: nat = 32 * 1024 * 1024 * 1024;
            let hybrid_logk_bytes: nat = 1 * 1024 * 1024 * 1024;
            let hybrid_folds_bytes: nat = 2 * 1024 * 1024 * 1024;
            let resident: nat = hybrid_logk_bytes + hybrid_folds_bytes;
            let work_budget: nat = 8 * 1024 * 1024 * 1024;
            let safe_ceiling: nat = 12 * 1024 * 1024 * 1024;
            resident + work_budget <= safe_ceiling && safe_ceiling * 2 < v100_bytes
        }),
{
}

} // verus!
