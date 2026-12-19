//! Verus-verified Hybrid Dense + Sparse Column Tri-Partition & Algebraic Equivalence Proofs.
//!
//! Formally proves for per-process `logk` / `logk_folds` compression:
//!   1. Every column `j in 0..K` is classified deterministically into exactly one of
//!      `ColKind::{Zero, Sparse, Dense}` via exact rational threshold `thresh_num / thresh_den`.
//!   2. `partition_columns` returns strictly ascending (hence duplicate-free) index vectors
//!      `dense_cols` and `sparse_cols` plus `zero_count` such that:
//!        - `dense_cols` and `sparse_cols` are pairwise disjoint,
//!        - `dense_cols.len() + sparse_cols.len() + zero_count == col_nnz.len()`,
//!        - every nonzero column (`col_nnz[j] > 0`) appears in `dense_cols` or `sparse_cols`.
//!   3. Algebraic exactness (`lemma_hybrid_dot_exact`): splitting any row dot product
//!      `sum_{j=0..K} row[j] * v[j]` into `sum_{j in D} row[j]*v[j] + sum_{j in S} row[j]*v[j]`
//!      (dropping zero columns) is mathematically IDENTICAL for all vectors `v`.
//!   4. Strict memory-reduction gate (`should_use_hybrid_logk`): hybrid layout is only
//!      enabled when `dense_bytes >= min_dense_bytes` and `hybrid_bytes / dense_bytes <= savings_num / savings_den`.
//!
//! 0 `admit`, 0 `assume`, 0 `external_body`.

use vstd::prelude::*;

verus! {

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum ColKind {
    Zero,
    Sparse,
    Dense,
}

pub open spec fn spec_classify_column(
    col_nnz: int,
    n_rows: int,
    thresh_num: int,
    thresh_den: int,
) -> ColKind {
    if col_nnz <= 0 {
        ColKind::Zero
    } else if col_nnz * thresh_den > n_rows * thresh_num {
        ColKind::Dense
    } else {
        ColKind::Sparse
    }
}

/// Strictly sorted index sequence predicate (implies no duplicates).
pub open spec fn spec_strictly_sorted(s: Seq<usize>) -> bool {
    forall|a: int, b: int| 0 <= a < b < s.len() ==> s[a] < s[b]
}

/// Membership predicate for a column index sequence.
pub open spec fn spec_contains(s: Seq<usize>, val: usize) -> bool {
    exists|idx: int| 0 <= idx < s.len() && s[idx] == val
}

/// Prefix dot product `sum_{j=0..n-1} row[j] * v[j]`.
pub open spec fn spec_dot_prefix(row: Seq<int>, v: Seq<int>, n: int) -> int
    decreases n
{
    if n <= 0 {
        0
    } else {
        spec_dot_prefix(row, v, n - 1) + row[n - 1] * v[n - 1]
    }
}

/// Filtered prefix dot product summing only indices `j < n` matching `kind`.
pub open spec fn spec_dot_filtered(
    row: Seq<int>,
    v: Seq<int>,
    kinds: Seq<ColKind>,
    target: ColKind,
    n: int,
) -> int
    decreases n
{
    if n <= 0 {
        0
    } else {
        let prev = spec_dot_filtered(row, v, kinds, target, n - 1);
        if kinds[n - 1] == target {
            prev + row[n - 1] * v[n - 1]
        } else {
            prev
        }
    }
}

/// Algebraic equivalence theorem: if every `ColKind::Zero` column has `row[j] == 0`,
/// then the full dot product equals `dense_dot + sparse_dot` for ALL vectors `v`.
pub proof fn lemma_hybrid_dot_exact(
    row: Seq<int>,
    v: Seq<int>,
    kinds: Seq<ColKind>,
    n: int,
)
    requires
        0 <= n <= row.len(),
        row.len() == v.len(),
        row.len() == kinds.len(),
        forall|j: int| 0 <= j < n && kinds[j] == ColKind::Zero ==> row[j] == 0,
    ensures
        spec_dot_prefix(row, v, n)
            == spec_dot_filtered(row, v, kinds, ColKind::Dense, n)
                + spec_dot_filtered(row, v, kinds, ColKind::Sparse, n),
    decreases n
{
    if n > 0 {
        lemma_hybrid_dot_exact(row, v, kinds, n - 1);
        let k = kinds[n - 1];
        if k == ColKind::Zero {
            assert(row[n - 1] == 0);
            assert(row[n - 1] * v[n - 1] == 0) by (nonlinear_arith)
                requires row[n - 1] == 0;
        }
    }
}

proof fn lemma_u64_mul_fits_u128(a: u64, b: u64)
    ensures
        (a as int) * (b as int) <= u128::MAX as int,
{
    assert((a as int) <= u64::MAX as int);
    assert((b as int) <= u64::MAX as int);
    assert((a as int) * (b as int) <= (u64::MAX as int) * (u64::MAX as int)) by (nonlinear_arith)
        requires 0 <= a <= u64::MAX, 0 <= b <= u64::MAX;
    assert((u64::MAX as int) * (u64::MAX as int) <= u128::MAX as int) by (compute_only);
}

/// Executable column classifier matching `spec_classify_column` without u64 overflow
/// via exact u128 cross-multiplication.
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
{
    if col_nnz == 0 {
        ColKind::Zero
    } else {
        proof {
            lemma_u64_mul_fits_u128(col_nnz, thresh_den);
            lemma_u64_mul_fits_u128(n_rows, thresh_num);
        }
        let lhs: u128 = (col_nnz as u128) * (thresh_den as u128);
        let rhs: u128 = (n_rows as u128) * (thresh_num as u128);
        if lhs > rhs {
            ColKind::Dense
        } else {
            ColKind::Sparse
        }
    }
}

/// Verified column tri-partition: splits `0..col_nnz.len()` into strictly sorted,
/// pairwise disjoint `dense_cols` and `sparse_cols`, plus exact `zero_count`.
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
{
    let n = col_nnz.len();
    let mut dense_cols: Vec<usize> = Vec::new();
    let mut sparse_cols: Vec<usize> = Vec::new();
    let mut zero_count: usize = 0;

    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == col_nnz@.len(),
            n_rows > 0,
            thresh_den > 0,
            thresh_num <= thresh_den,
            dense_cols@.len() + sparse_cols@.len() + zero_count == i,
            spec_strictly_sorted(dense_cols@),
            spec_strictly_sorted(sparse_cols@),
            forall|a: int| 0 <= a < dense_cols@.len() ==>
                (dense_cols@[a] as int) < i
                && spec_classify_column(
                    col_nnz@[dense_cols@[a] as int] as int,
                    n_rows as int,
                    thresh_num as int,
                    thresh_den as int,
                ) == ColKind::Dense,
            forall|a: int| 0 <= a < sparse_cols@.len() ==>
                (sparse_cols@[a] as int) < i
                && spec_classify_column(
                    col_nnz@[sparse_cols@[a] as int] as int,
                    n_rows as int,
                    thresh_num as int,
                    thresh_den as int,
                ) == ColKind::Sparse,
            forall|j: int| 0 <= j < i && col_nnz@[j] > 0 ==>
                spec_contains(dense_cols@, j as usize) || spec_contains(sparse_cols@, j as usize),
        decreases n - i,
    {
        let nnz = col_nnz[i];
        let kind = classify_column(nnz, n_rows, thresh_num, thresh_den);
        match kind {
            ColKind::Zero => {
                zero_count = zero_count + 1;
            },
            ColKind::Dense => {
                let ghost old_d = dense_cols@;
                dense_cols.push(i);
                proof {
                    assert(dense_cols@[old_d.len() as int] == i);
                    assert forall|j: int| 0 <= j < (i + 1) && col_nnz@[j] > 0 implies
                        spec_contains(dense_cols@, j as usize) || spec_contains(sparse_cols@, j as usize)
                    by {
                        if j == i as int {
                            let idx = old_d.len() as int;
                            assert(0 <= idx < dense_cols@.len() && dense_cols@[idx] == i);
                        } else if spec_contains(old_d, j as usize) {
                            let idx = choose|k: int| 0 <= k < old_d.len() && old_d[k] == j as usize;
                            assert(0 <= idx < dense_cols@.len() && dense_cols@[idx] == j as usize);
                        }
                    }
                }
            },
            ColKind::Sparse => {
                let ghost old_s = sparse_cols@;
                sparse_cols.push(i);
                proof {
                    assert(sparse_cols@[old_s.len() as int] == i);
                    assert forall|j: int| 0 <= j < (i + 1) && col_nnz@[j] > 0 implies
                        spec_contains(dense_cols@, j as usize) || spec_contains(sparse_cols@, j as usize)
                    by {
                        if j == i as int {
                            let idx = old_s.len() as int;
                            assert(0 <= idx < sparse_cols@.len() && sparse_cols@[idx] == i);
                        } else if spec_contains(old_s, j as usize) {
                            let idx = choose|k: int| 0 <= k < old_s.len() && old_s[k] == j as usize;
                            assert(0 <= idx < sparse_cols@.len() && sparse_cols@[idx] == j as usize);
                        }
                    }
                }
            },
        }
        i = i + 1;
    }

    proof {
        // Pairwise disjointness follows immediately from distinct ColKind tags
        assert forall|a: int, b: int|
            0 <= a < dense_cols@.len() && 0 <= b < sparse_cols@.len()
            implies dense_cols@[a] != sparse_cols@[b]
        by {
            if dense_cols@[a] == sparse_cols@[b] {
                let col = dense_cols@[a] as int;
                let k = spec_classify_column(
                    col_nnz@[col] as int,
                    n_rows as int,
                    thresh_num as int,
                    thresh_den as int,
                );
                assert(k == ColKind::Dense);
                assert(k == ColKind::Sparse);
            }
        }
    }

    (dense_cols, sparse_cols, zero_count)
}

/// Verified memory-savings gate: enables hybrid dense+sparse `logk` only when
/// `dense_bytes >= min_dense_bytes` and `hybrid_bytes * savings_den <= dense_bytes * savings_num`.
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
{
    if dense_bytes < min_dense_bytes {
        return false;
    }
    proof {
        lemma_u64_mul_fits_u128(hybrid_bytes, savings_den);
        lemma_u64_mul_fits_u128(dense_bytes, savings_num);
    }
    let lhs: u128 = (hybrid_bytes as u128) * (savings_den as u128);
    let rhs: u128 = (dense_bytes as u128) * (savings_num as u128);
    let ok = lhs <= rhs;
    proof {
        if ok {
            assert((hybrid_bytes as int) * (savings_den as int) <= (dense_bytes as int) * (savings_den as int))
                by (nonlinear_arith)
                requires
                    (hybrid_bytes as int) * (savings_den as int) <= (dense_bytes as int) * (savings_num as int),
                    savings_num <= savings_den,
                    dense_bytes >= 0;
            assert(hybrid_bytes <= dense_bytes) by (nonlinear_arith)
                requires
                    (hybrid_bytes as int) * (savings_den as int) <= (dense_bytes as int) * (savings_den as int),
                    savings_den > 0;
        }
    }
    ok
}

} // verus!
