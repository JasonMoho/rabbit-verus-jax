[← Back to Verification Summary](../README.md) · [Maintainer Internals](../internals.md)

# Kernels

*Source:* `verus/src/kernels.rs`

**Status:** `1,009 / 1,012` Rust lines verified (99.7%) · `1` public function(s) · `0` skipped proofs.

| Function | What It Does | Guarantee |
| :--- | :--- | :--- |
| [`build_all_verified_kernels`](#build_all_verified_kernels) | Collect all 27 Verus-verified Rabbit kernels in canonical order. | Proved spec |

### `build_all_verified_kernels`
Collect all 27 Verus-verified Rabbit kernels in canonical order.

- **Guarantee:** Proved spec · **Source:** `verus/src/kernels.rs:L1072` · **Called from:** `CLI `main()` (`verus/src/main.rs`)`
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `main`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `main`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn build_all_verified_kernels() -> (ks: Vec<Kernel>)
    ensures
        ks@.len() == 27,
        forall|i: int| 0 <= i < ks@.len() ==> {
            let k = #[trigger] ks@[i];
            spec_well_scoped_kernel(k)
                && spec_ad_safe_kernel(k)
                && k.name_id == (i as usize)
                && k.name_id < 27
                && k.n_params == spec_kernel_n_params(k.name_id)
        },
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L443
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
// verus/src/ir.rs:L176
pub open spec fn spec_ad_safe_expr(e: Expr) -> bool
{
    match e {
        Expr::Exp(_) => false,
        Expr::Const(c) => spec_const_ok(c),
        _ => true,
    }
}
// verus/src/ir.rs:L184
pub open spec fn spec_ad_safe_kernel(k: Kernel) -> bool
{
    forall|i: int| 0 <= i < k.stmts@.len() ==> spec_ad_safe_expr((#[trigger] k.stmts@[i]).rhs)
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// verus/src/ir.rs:L103
pub open spec fn spec_expr_scoped(e: Expr, bound: nat) -> bool
{
    match e {
        Expr::Const(c) => spec_const_ok(c),
        Expr::Var(a)
        | Expr::Neg(a)
        | Expr::Abs(a)
        | Expr::Square(a)
        | Expr::Exp(a)
        | Expr::ClippedExp(a)
        | Expr::DoubleWhereSqrt(a)
        | Expr::PosLog(a)
        | Expr::ZerosLike(a)
        | Expr::OnesLike(a)
        | Expr::Not(a)
        | Expr::SumAll(a)
        | Expr::SumLast(a)
        | Expr::ExpandLast(a) => (a as nat) < bound,
    
        Expr::SafeLog(a, b)
        | Expr::SafeLog1p(a, b)
        | Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Max(a, b)
        | Expr::Min(a, b)
        | Expr::Gt(a, b)
        | Expr::Ge(a, b)
        | Expr::Lt(a, b)
        | Expr::Le(a, b)
        | Expr::Eq(a, b)
        | Expr::Ne(a, b)
        | Expr::And(a, b)
        | Expr::Or(a, b)
        | Expr::MatMul(a, b)
        | Expr::EinsumQuad(a, b)
        | Expr::Concat0(a, b)
        | Expr::SliceHead(a, b)
        | Expr::Gather1D(a, b) => (a as nat) < bound && (b as nat) < bound,
    
        Expr::SafeDiv(a, b, c)
        | Expr::Where(a, b, c)
        | Expr::Clip(a, b, c)
        | Expr::Reshape2D(a, b, c)
        | Expr::ScatterAdd1D(a, b, c) => {
            (a as nat) < bound && (b as nat) < bound && (c as nat) < bound
        },
    
        Expr::ScatterAdd2D(a, b, c, d, e_idx) => {
            (a as nat) < bound
                && (b as nat) < bound
                && (c as nat) < bound
                && (d as nat) < bound
                && (e_idx as nat) < bound
        },
    }
}
// verus/src/kernels.rs:L1040
pub open spec fn spec_kernel_n_params(name_id: usize) -> usize
{
    if name_id == KID_RABBIT_HALF_MTHETAALPHA { 1 }
    else if name_id == KID_EXPECTED_NORM_DENSE_LOG_NORMAL { 6 }
    else if name_id == KID_EXPECTED_NORM_DENSE_NORMAL { 6 }
    else if name_id == KID_EXPECTED_NORM_SPARSE_LOG_NORMAL { 12 }
    else if name_id == KID_EXPECTED_NORM_SPARSE_NORMAL { 12 }
    else if name_id == KID_POISSON_SATURATED_NLL { 2 }
    else if name_id == KID_CHISQ_NLL { 3 }
    else if name_id == KID_COVARIANCE_NLL { 3 }
    else if name_id == KID_GAUSSIAN_CONSTRAINT_NLL { 3 }
    else if name_id == KID_GAUSSIAN_CONSTRAINT_FULL_OFFSET { 1 }
    else if name_id == KID_SOLVE_QUAD_EQ { 3 }
    else if name_id == KID_GAMMA_FULL_BETA { 3 }
    else if name_id == KID_BB_PROFILE_POISSON_GAMMA_LITE { 6 }
    else if name_id == KID_BB_PROFILE_POISSON_NORMAL_MULT_LITE { 6 }
    else if name_id == KID_BB_PROFILE_POISSON_NORMAL_MULT_FULL { 5 }
    else if name_id == KID_BB_PROFILE_POISSON_NORMAL_ADD_LITE { 5 }
    else if name_id == KID_BB_PROFILE_POISSON_NORMAL_ADD_FULL { 5 }
    else if name_id == KID_BB_PROFILE_CHISQ_GAMMA_LITE { 7 }
    else if name_id == KID_BB_PROFILE_CHISQ_NORMAL_MULT_LITE { 7 }
    else if name_id == KID_BB_PROFILE_CHISQ_NORMAL_MULT_FULL { 6 }
    else if name_id == KID_BB_PROFILE_CHISQ_NORMAL_ADD_LITE { 6 }
    else if name_id == KID_BB_PROFILE_CHISQ_NORMAL_ADD_FULL { 6 }
    else if name_id == KID_BB_LBETA_GAMMA_REDUCED { 4 }
    else if name_id == KID_BB_LBETA_NORMAL_MULT { 4 }
    else if name_id == KID_BB_LBETA_NORMAL_ADD_REDUCED { 2 }
    else if name_id == KID_GLOBAL_IMPACTS_X0 { 2 }
    else if name_id == KID_GLOBAL_IMPACTS_DATA_STAT_REM { 4 }
    else { 0 }
}
// ... +1 more helper specs
```
</details>

<details><summary>Internal module helpers (27 functions)</summary>

#### `build_rabbit_half_mthetaalpha`
0: `rabbit_half_mthetaalpha(theta)` — C^2 asymmetric RabbitHalf hinge.

- **Guarantee:** Proved spec · **Source:** `verus/src/kernels.rs:L120`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_all_verified_kernels`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_all_verified_kernels`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn build_rabbit_half_mthetaalpha() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id == KID_RABBIT_HALF_MTHETAALPHA,
        k.n_params == 1,
        k.ret_rank == Rank::Vec1D,
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L443
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
// verus/src/ir.rs:L176
pub open spec fn spec_ad_safe_expr(e: Expr) -> bool
{
    match e {
        Expr::Exp(_) => false,
        Expr::Const(c) => spec_const_ok(c),
        _ => true,
    }
}
// verus/src/ir.rs:L184
pub open spec fn spec_ad_safe_kernel(k: Kernel) -> bool
{
    forall|i: int| 0 <= i < k.stmts@.len() ==> spec_ad_safe_expr((#[trigger] k.stmts@[i]).rhs)
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// verus/src/ir.rs:L103
pub open spec fn spec_expr_scoped(e: Expr, bound: nat) -> bool
{
    match e {
        Expr::Const(c) => spec_const_ok(c),
        Expr::Var(a)
        | Expr::Neg(a)
        | Expr::Abs(a)
        | Expr::Square(a)
        | Expr::Exp(a)
        | Expr::ClippedExp(a)
        | Expr::DoubleWhereSqrt(a)
        | Expr::PosLog(a)
        | Expr::ZerosLike(a)
        | Expr::OnesLike(a)
        | Expr::Not(a)
        | Expr::SumAll(a)
        | Expr::SumLast(a)
        | Expr::ExpandLast(a) => (a as nat) < bound,
    
        Expr::SafeLog(a, b)
        | Expr::SafeLog1p(a, b)
        | Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Max(a, b)
        | Expr::Min(a, b)
        | Expr::Gt(a, b)
        | Expr::Ge(a, b)
        | Expr::Lt(a, b)
        | Expr::Le(a, b)
        | Expr::Eq(a, b)
        | Expr::Ne(a, b)
        | Expr::And(a, b)
        | Expr::Or(a, b)
        | Expr::MatMul(a, b)
        | Expr::EinsumQuad(a, b)
        | Expr::Concat0(a, b)
        | Expr::SliceHead(a, b)
        | Expr::Gather1D(a, b) => (a as nat) < bound && (b as nat) < bound,
    
        Expr::SafeDiv(a, b, c)
        | Expr::Where(a, b, c)
        | Expr::Clip(a, b, c)
        | Expr::Reshape2D(a, b, c)
        | Expr::ScatterAdd1D(a, b, c) => {
            (a as nat) < bound && (b as nat) < bound && (c as nat) < bound
        },
    
        Expr::ScatterAdd2D(a, b, c, d, e_idx) => {
            (a as nat) < bound
                && (b as nat) < bound
                && (c as nat) < bound
                && (d as nat) < bound
                && (e_idx as nat) < bound
        },
    }
}
// verus/src/ir.rs:L161
pub open spec fn spec_well_scoped_kernel(k: Kernel) -> bool
{
    k.param_ranks@.len() == k.n_params as nat
    && (k.ret_reg as nat) < (k.n_params as nat) + k.stmts@.len()
    && forall|i: int|
        0 <= i < k.stmts@.len() ==> {
            let st = #[trigger] k.stmts@[i];
            (st.dst as int) == (k.n_params as int) + i
                && spec_expr_scoped(st.rhs, ((k.n_params as int) + i) as nat)
        }
}
```
</details>

#### `build_expected_norm_dense_log_normal`
1: `expected_norm_dense_log_normal(norm_dense, logk_2d, mta, rnorm, nb, nproc)`

- **Guarantee:** Proved spec · **Source:** `verus/src/kernels.rs:L159`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_all_verified_kernels`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_all_verified_kernels`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn build_expected_norm_dense_log_normal() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id == KID_EXPECTED_NORM_DENSE_LOG_NORMAL,
        k.n_params == 6,
        k.ret_rank == Rank::Mat2D,
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L443
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
// verus/src/ir.rs:L176
pub open spec fn spec_ad_safe_expr(e: Expr) -> bool
{
    match e {
        Expr::Exp(_) => false,
        Expr::Const(c) => spec_const_ok(c),
        _ => true,
    }
}
// verus/src/ir.rs:L184
pub open spec fn spec_ad_safe_kernel(k: Kernel) -> bool
{
    forall|i: int| 0 <= i < k.stmts@.len() ==> spec_ad_safe_expr((#[trigger] k.stmts@[i]).rhs)
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// verus/src/ir.rs:L103
pub open spec fn spec_expr_scoped(e: Expr, bound: nat) -> bool
{
    match e {
        Expr::Const(c) => spec_const_ok(c),
        Expr::Var(a)
        | Expr::Neg(a)
        | Expr::Abs(a)
        | Expr::Square(a)
        | Expr::Exp(a)
        | Expr::ClippedExp(a)
        | Expr::DoubleWhereSqrt(a)
        | Expr::PosLog(a)
        | Expr::ZerosLike(a)
        | Expr::OnesLike(a)
        | Expr::Not(a)
        | Expr::SumAll(a)
        | Expr::SumLast(a)
        | Expr::ExpandLast(a) => (a as nat) < bound,
    
        Expr::SafeLog(a, b)
        | Expr::SafeLog1p(a, b)
        | Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Max(a, b)
        | Expr::Min(a, b)
        | Expr::Gt(a, b)
        | Expr::Ge(a, b)
        | Expr::Lt(a, b)
        | Expr::Le(a, b)
        | Expr::Eq(a, b)
        | Expr::Ne(a, b)
        | Expr::And(a, b)
        | Expr::Or(a, b)
        | Expr::MatMul(a, b)
        | Expr::EinsumQuad(a, b)
        | Expr::Concat0(a, b)
        | Expr::SliceHead(a, b)
        | Expr::Gather1D(a, b) => (a as nat) < bound && (b as nat) < bound,
    
        Expr::SafeDiv(a, b, c)
        | Expr::Where(a, b, c)
        | Expr::Clip(a, b, c)
        | Expr::Reshape2D(a, b, c)
        | Expr::ScatterAdd1D(a, b, c) => {
            (a as nat) < bound && (b as nat) < bound && (c as nat) < bound
        },
    
        Expr::ScatterAdd2D(a, b, c, d, e_idx) => {
            (a as nat) < bound
                && (b as nat) < bound
                && (c as nat) < bound
                && (d as nat) < bound
                && (e_idx as nat) < bound
        },
    }
}
// verus/src/ir.rs:L161
pub open spec fn spec_well_scoped_kernel(k: Kernel) -> bool
{
    k.param_ranks@.len() == k.n_params as nat
    && (k.ret_reg as nat) < (k.n_params as nat) + k.stmts@.len()
    && forall|i: int|
        0 <= i < k.stmts@.len() ==> {
            let st = #[trigger] k.stmts@[i];
            (st.dst as int) == (k.n_params as int) + i
                && spec_expr_scoped(st.rhs, ((k.n_params as int) + i) as nat)
        }
}
```
</details>

#### `build_expected_norm_dense_normal`
2: `expected_norm_dense_normal(norm_dense, logk_2d, mta, rnorm, nb, nproc)`

- **Guarantee:** Proved spec · **Source:** `verus/src/kernels.rs:L188`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_all_verified_kernels`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_all_verified_kernels`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn build_expected_norm_dense_normal() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id == KID_EXPECTED_NORM_DENSE_NORMAL,
        k.n_params == 6,
        k.ret_rank == Rank::Mat2D,
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L443
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
// verus/src/ir.rs:L176
pub open spec fn spec_ad_safe_expr(e: Expr) -> bool
{
    match e {
        Expr::Exp(_) => false,
        Expr::Const(c) => spec_const_ok(c),
        _ => true,
    }
}
// verus/src/ir.rs:L184
pub open spec fn spec_ad_safe_kernel(k: Kernel) -> bool
{
    forall|i: int| 0 <= i < k.stmts@.len() ==> spec_ad_safe_expr((#[trigger] k.stmts@[i]).rhs)
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// verus/src/ir.rs:L103
pub open spec fn spec_expr_scoped(e: Expr, bound: nat) -> bool
{
    match e {
        Expr::Const(c) => spec_const_ok(c),
        Expr::Var(a)
        | Expr::Neg(a)
        | Expr::Abs(a)
        | Expr::Square(a)
        | Expr::Exp(a)
        | Expr::ClippedExp(a)
        | Expr::DoubleWhereSqrt(a)
        | Expr::PosLog(a)
        | Expr::ZerosLike(a)
        | Expr::OnesLike(a)
        | Expr::Not(a)
        | Expr::SumAll(a)
        | Expr::SumLast(a)
        | Expr::ExpandLast(a) => (a as nat) < bound,
    
        Expr::SafeLog(a, b)
        | Expr::SafeLog1p(a, b)
        | Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Max(a, b)
        | Expr::Min(a, b)
        | Expr::Gt(a, b)
        | Expr::Ge(a, b)
        | Expr::Lt(a, b)
        | Expr::Le(a, b)
        | Expr::Eq(a, b)
        | Expr::Ne(a, b)
        | Expr::And(a, b)
        | Expr::Or(a, b)
        | Expr::MatMul(a, b)
        | Expr::EinsumQuad(a, b)
        | Expr::Concat0(a, b)
        | Expr::SliceHead(a, b)
        | Expr::Gather1D(a, b) => (a as nat) < bound && (b as nat) < bound,
    
        Expr::SafeDiv(a, b, c)
        | Expr::Where(a, b, c)
        | Expr::Clip(a, b, c)
        | Expr::Reshape2D(a, b, c)
        | Expr::ScatterAdd1D(a, b, c) => {
            (a as nat) < bound && (b as nat) < bound && (c as nat) < bound
        },
    
        Expr::ScatterAdd2D(a, b, c, d, e_idx) => {
            (a as nat) < bound
                && (b as nat) < bound
                && (c as nat) < bound
                && (d as nat) < bound
                && (e_idx as nat) < bound
        },
    }
}
// verus/src/ir.rs:L161
pub open spec fn spec_well_scoped_kernel(k: Kernel) -> bool
{
    k.param_ranks@.len() == k.n_params as nat
    && (k.ret_reg as nat) < (k.n_params as nat) + k.stmts@.len()
    && forall|i: int|
        0 <= i < k.stmts@.len() ==> {
            let st = #[trigger] k.stmts@[i];
            (st.dst as int) == (k.n_params as int) + i
                && spec_expr_scoped(st.rhs, ((k.n_params as int) + i) as nat)
        }
}
```
</details>

#### `build_expected_norm_sparse_log_normal`
3: `expected_norm_sparse_log_normal(...)`

- **Guarantee:** Proved spec · **Source:** `verus/src/kernels.rs:L216`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_all_verified_kernels`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_all_verified_kernels`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn build_expected_norm_sparse_log_normal() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id == KID_EXPECTED_NORM_SPARSE_LOG_NORMAL,
        k.n_params == 12,
        k.ret_rank == Rank::Mat2D,
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L443
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
// verus/src/ir.rs:L176
pub open spec fn spec_ad_safe_expr(e: Expr) -> bool
{
    match e {
        Expr::Exp(_) => false,
        Expr::Const(c) => spec_const_ok(c),
        _ => true,
    }
}
// verus/src/ir.rs:L184
pub open spec fn spec_ad_safe_kernel(k: Kernel) -> bool
{
    forall|i: int| 0 <= i < k.stmts@.len() ==> spec_ad_safe_expr((#[trigger] k.stmts@[i]).rhs)
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// verus/src/ir.rs:L103
pub open spec fn spec_expr_scoped(e: Expr, bound: nat) -> bool
{
    match e {
        Expr::Const(c) => spec_const_ok(c),
        Expr::Var(a)
        | Expr::Neg(a)
        | Expr::Abs(a)
        | Expr::Square(a)
        | Expr::Exp(a)
        | Expr::ClippedExp(a)
        | Expr::DoubleWhereSqrt(a)
        | Expr::PosLog(a)
        | Expr::ZerosLike(a)
        | Expr::OnesLike(a)
        | Expr::Not(a)
        | Expr::SumAll(a)
        | Expr::SumLast(a)
        | Expr::ExpandLast(a) => (a as nat) < bound,
    
        Expr::SafeLog(a, b)
        | Expr::SafeLog1p(a, b)
        | Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Max(a, b)
        | Expr::Min(a, b)
        | Expr::Gt(a, b)
        | Expr::Ge(a, b)
        | Expr::Lt(a, b)
        | Expr::Le(a, b)
        | Expr::Eq(a, b)
        | Expr::Ne(a, b)
        | Expr::And(a, b)
        | Expr::Or(a, b)
        | Expr::MatMul(a, b)
        | Expr::EinsumQuad(a, b)
        | Expr::Concat0(a, b)
        | Expr::SliceHead(a, b)
        | Expr::Gather1D(a, b) => (a as nat) < bound && (b as nat) < bound,
    
        Expr::SafeDiv(a, b, c)
        | Expr::Where(a, b, c)
        | Expr::Clip(a, b, c)
        | Expr::Reshape2D(a, b, c)
        | Expr::ScatterAdd1D(a, b, c) => {
            (a as nat) < bound && (b as nat) < bound && (c as nat) < bound
        },
    
        Expr::ScatterAdd2D(a, b, c, d, e_idx) => {
            (a as nat) < bound
                && (b as nat) < bound
                && (c as nat) < bound
                && (d as nat) < bound
                && (e_idx as nat) < bound
        },
    }
}
// verus/src/ir.rs:L161
pub open spec fn spec_well_scoped_kernel(k: Kernel) -> bool
{
    k.param_ranks@.len() == k.n_params as nat
    && (k.ret_reg as nat) < (k.n_params as nat) + k.stmts@.len()
    && forall|i: int|
        0 <= i < k.stmts@.len() ==> {
            let st = #[trigger] k.stmts@[i];
            (st.dst as int) == (k.n_params as int) + i
                && spec_expr_scoped(st.rhs, ((k.n_params as int) + i) as nat)
        }
}
```
</details>

#### `build_expected_norm_sparse_normal`
4: `expected_norm_sparse_normal(...)`

- **Guarantee:** Proved spec · **Source:** `verus/src/kernels.rs:L258`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_all_verified_kernels`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_all_verified_kernels`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn build_expected_norm_sparse_normal() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id == KID_EXPECTED_NORM_SPARSE_NORMAL,
        k.n_params == 12,
        k.ret_rank == Rank::Mat2D,
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L443
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
// verus/src/ir.rs:L176
pub open spec fn spec_ad_safe_expr(e: Expr) -> bool
{
    match e {
        Expr::Exp(_) => false,
        Expr::Const(c) => spec_const_ok(c),
        _ => true,
    }
}
// verus/src/ir.rs:L184
pub open spec fn spec_ad_safe_kernel(k: Kernel) -> bool
{
    forall|i: int| 0 <= i < k.stmts@.len() ==> spec_ad_safe_expr((#[trigger] k.stmts@[i]).rhs)
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// verus/src/ir.rs:L103
pub open spec fn spec_expr_scoped(e: Expr, bound: nat) -> bool
{
    match e {
        Expr::Const(c) => spec_const_ok(c),
        Expr::Var(a)
        | Expr::Neg(a)
        | Expr::Abs(a)
        | Expr::Square(a)
        | Expr::Exp(a)
        | Expr::ClippedExp(a)
        | Expr::DoubleWhereSqrt(a)
        | Expr::PosLog(a)
        | Expr::ZerosLike(a)
        | Expr::OnesLike(a)
        | Expr::Not(a)
        | Expr::SumAll(a)
        | Expr::SumLast(a)
        | Expr::ExpandLast(a) => (a as nat) < bound,
    
        Expr::SafeLog(a, b)
        | Expr::SafeLog1p(a, b)
        | Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Max(a, b)
        | Expr::Min(a, b)
        | Expr::Gt(a, b)
        | Expr::Ge(a, b)
        | Expr::Lt(a, b)
        | Expr::Le(a, b)
        | Expr::Eq(a, b)
        | Expr::Ne(a, b)
        | Expr::And(a, b)
        | Expr::Or(a, b)
        | Expr::MatMul(a, b)
        | Expr::EinsumQuad(a, b)
        | Expr::Concat0(a, b)
        | Expr::SliceHead(a, b)
        | Expr::Gather1D(a, b) => (a as nat) < bound && (b as nat) < bound,
    
        Expr::SafeDiv(a, b, c)
        | Expr::Where(a, b, c)
        | Expr::Clip(a, b, c)
        | Expr::Reshape2D(a, b, c)
        | Expr::ScatterAdd1D(a, b, c) => {
            (a as nat) < bound && (b as nat) < bound && (c as nat) < bound
        },
    
        Expr::ScatterAdd2D(a, b, c, d, e_idx) => {
            (a as nat) < bound
                && (b as nat) < bound
                && (c as nat) < bound
                && (d as nat) < bound
                && (e_idx as nat) < bound
        },
    }
}
// verus/src/ir.rs:L161
pub open spec fn spec_well_scoped_kernel(k: Kernel) -> bool
{
    k.param_ranks@.len() == k.n_params as nat
    && (k.ret_reg as nat) < (k.n_params as nat) + k.stmts@.len()
    && forall|i: int|
        0 <= i < k.stmts@.len() ==> {
            let st = #[trigger] k.stmts@[i];
            (st.dst as int) == (k.n_params as int) + i
                && spec_expr_scoped(st.rhs, ((k.n_params as int) + i) as nat)
        }
}
```
</details>

#### `build_poisson_saturated_nll`
5: `poisson_saturated_nll(nexp, nobs)` — Cancellation-free Baker-Cousins NLL / 2.

- **Guarantee:** Proved spec · **Source:** `verus/src/kernels.rs:L303`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_all_verified_kernels`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_all_verified_kernels`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn build_poisson_saturated_nll() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id == KID_POISSON_SATURATED_NLL,
        k.n_params == 2,
        k.ret_rank == Rank::Scalar,
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L443
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
// verus/src/ir.rs:L176
pub open spec fn spec_ad_safe_expr(e: Expr) -> bool
{
    match e {
        Expr::Exp(_) => false,
        Expr::Const(c) => spec_const_ok(c),
        _ => true,
    }
}
// verus/src/ir.rs:L184
pub open spec fn spec_ad_safe_kernel(k: Kernel) -> bool
{
    forall|i: int| 0 <= i < k.stmts@.len() ==> spec_ad_safe_expr((#[trigger] k.stmts@[i]).rhs)
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// verus/src/ir.rs:L103
pub open spec fn spec_expr_scoped(e: Expr, bound: nat) -> bool
{
    match e {
        Expr::Const(c) => spec_const_ok(c),
        Expr::Var(a)
        | Expr::Neg(a)
        | Expr::Abs(a)
        | Expr::Square(a)
        | Expr::Exp(a)
        | Expr::ClippedExp(a)
        | Expr::DoubleWhereSqrt(a)
        | Expr::PosLog(a)
        | Expr::ZerosLike(a)
        | Expr::OnesLike(a)
        | Expr::Not(a)
        | Expr::SumAll(a)
        | Expr::SumLast(a)
        | Expr::ExpandLast(a) => (a as nat) < bound,
    
        Expr::SafeLog(a, b)
        | Expr::SafeLog1p(a, b)
        | Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Max(a, b)
        | Expr::Min(a, b)
        | Expr::Gt(a, b)
        | Expr::Ge(a, b)
        | Expr::Lt(a, b)
        | Expr::Le(a, b)
        | Expr::Eq(a, b)
        | Expr::Ne(a, b)
        | Expr::And(a, b)
        | Expr::Or(a, b)
        | Expr::MatMul(a, b)
        | Expr::EinsumQuad(a, b)
        | Expr::Concat0(a, b)
        | Expr::SliceHead(a, b)
        | Expr::Gather1D(a, b) => (a as nat) < bound && (b as nat) < bound,
    
        Expr::SafeDiv(a, b, c)
        | Expr::Where(a, b, c)
        | Expr::Clip(a, b, c)
        | Expr::Reshape2D(a, b, c)
        | Expr::ScatterAdd1D(a, b, c) => {
            (a as nat) < bound && (b as nat) < bound && (c as nat) < bound
        },
    
        Expr::ScatterAdd2D(a, b, c, d, e_idx) => {
            (a as nat) < bound
                && (b as nat) < bound
                && (c as nat) < bound
                && (d as nat) < bound
                && (e_idx as nat) < bound
        },
    }
}
// verus/src/ir.rs:L161
pub open spec fn spec_well_scoped_kernel(k: Kernel) -> bool
{
    k.param_ranks@.len() == k.n_params as nat
    && (k.ret_reg as nat) < (k.n_params as nat) + k.stmts@.len()
    && forall|i: int|
        0 <= i < k.stmts@.len() ==> {
            let st = #[trigger] k.stmts@[i];
            (st.dst as int) == (k.n_params as int) + i
                && spec_expr_scoped(st.rhs, ((k.n_params as int) + i) as nat)
        }
}
```
</details>

#### `build_chisq_nll`
6: `chisq_nll(nexp, nobs, varnobs)`

- **Guarantee:** Proved spec · **Source:** `verus/src/kernels.rs:L347`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_all_verified_kernels`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_all_verified_kernels`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn build_chisq_nll() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id == KID_CHISQ_NLL,
        k.n_params == 3,
        k.ret_rank == Rank::Scalar,
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L443
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
// verus/src/ir.rs:L176
pub open spec fn spec_ad_safe_expr(e: Expr) -> bool
{
    match e {
        Expr::Exp(_) => false,
        Expr::Const(c) => spec_const_ok(c),
        _ => true,
    }
}
// verus/src/ir.rs:L184
pub open spec fn spec_ad_safe_kernel(k: Kernel) -> bool
{
    forall|i: int| 0 <= i < k.stmts@.len() ==> spec_ad_safe_expr((#[trigger] k.stmts@[i]).rhs)
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// verus/src/ir.rs:L103
pub open spec fn spec_expr_scoped(e: Expr, bound: nat) -> bool
{
    match e {
        Expr::Const(c) => spec_const_ok(c),
        Expr::Var(a)
        | Expr::Neg(a)
        | Expr::Abs(a)
        | Expr::Square(a)
        | Expr::Exp(a)
        | Expr::ClippedExp(a)
        | Expr::DoubleWhereSqrt(a)
        | Expr::PosLog(a)
        | Expr::ZerosLike(a)
        | Expr::OnesLike(a)
        | Expr::Not(a)
        | Expr::SumAll(a)
        | Expr::SumLast(a)
        | Expr::ExpandLast(a) => (a as nat) < bound,
    
        Expr::SafeLog(a, b)
        | Expr::SafeLog1p(a, b)
        | Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Max(a, b)
        | Expr::Min(a, b)
        | Expr::Gt(a, b)
        | Expr::Ge(a, b)
        | Expr::Lt(a, b)
        | Expr::Le(a, b)
        | Expr::Eq(a, b)
        | Expr::Ne(a, b)
        | Expr::And(a, b)
        | Expr::Or(a, b)
        | Expr::MatMul(a, b)
        | Expr::EinsumQuad(a, b)
        | Expr::Concat0(a, b)
        | Expr::SliceHead(a, b)
        | Expr::Gather1D(a, b) => (a as nat) < bound && (b as nat) < bound,
    
        Expr::SafeDiv(a, b, c)
        | Expr::Where(a, b, c)
        | Expr::Clip(a, b, c)
        | Expr::Reshape2D(a, b, c)
        | Expr::ScatterAdd1D(a, b, c) => {
            (a as nat) < bound && (b as nat) < bound && (c as nat) < bound
        },
    
        Expr::ScatterAdd2D(a, b, c, d, e_idx) => {
            (a as nat) < bound
                && (b as nat) < bound
                && (c as nat) < bound
                && (d as nat) < bound
                && (e_idx as nat) < bound
        },
    }
}
// verus/src/ir.rs:L161
pub open spec fn spec_well_scoped_kernel(k: Kernel) -> bool
{
    k.param_ranks@.len() == k.n_params as nat
    && (k.ret_reg as nat) < (k.n_params as nat) + k.stmts@.len()
    && forall|i: int|
        0 <= i < k.stmts@.len() ==> {
            let st = #[trigger] k.stmts@[i];
            (st.dst as int) == (k.n_params as int) + i
                && spec_expr_scoped(st.rhs, ((k.n_params as int) + i) as nat)
        }
}
```
</details>

#### `build_covariance_nll`
7: `covariance_nll(nexp, nobs, data_cov_inv)`

- **Guarantee:** Proved spec · **Source:** `verus/src/kernels.rs:L372`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_all_verified_kernels`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_all_verified_kernels`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn build_covariance_nll() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id == KID_COVARIANCE_NLL,
        k.n_params == 3,
        k.ret_rank == Rank::Scalar,
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L443
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
// verus/src/ir.rs:L176
pub open spec fn spec_ad_safe_expr(e: Expr) -> bool
{
    match e {
        Expr::Exp(_) => false,
        Expr::Const(c) => spec_const_ok(c),
        _ => true,
    }
}
// verus/src/ir.rs:L184
pub open spec fn spec_ad_safe_kernel(k: Kernel) -> bool
{
    forall|i: int| 0 <= i < k.stmts@.len() ==> spec_ad_safe_expr((#[trigger] k.stmts@[i]).rhs)
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// verus/src/ir.rs:L103
pub open spec fn spec_expr_scoped(e: Expr, bound: nat) -> bool
{
    match e {
        Expr::Const(c) => spec_const_ok(c),
        Expr::Var(a)
        | Expr::Neg(a)
        | Expr::Abs(a)
        | Expr::Square(a)
        | Expr::Exp(a)
        | Expr::ClippedExp(a)
        | Expr::DoubleWhereSqrt(a)
        | Expr::PosLog(a)
        | Expr::ZerosLike(a)
        | Expr::OnesLike(a)
        | Expr::Not(a)
        | Expr::SumAll(a)
        | Expr::SumLast(a)
        | Expr::ExpandLast(a) => (a as nat) < bound,
    
        Expr::SafeLog(a, b)
        | Expr::SafeLog1p(a, b)
        | Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Max(a, b)
        | Expr::Min(a, b)
        | Expr::Gt(a, b)
        | Expr::Ge(a, b)
        | Expr::Lt(a, b)
        | Expr::Le(a, b)
        | Expr::Eq(a, b)
        | Expr::Ne(a, b)
        | Expr::And(a, b)
        | Expr::Or(a, b)
        | Expr::MatMul(a, b)
        | Expr::EinsumQuad(a, b)
        | Expr::Concat0(a, b)
        | Expr::SliceHead(a, b)
        | Expr::Gather1D(a, b) => (a as nat) < bound && (b as nat) < bound,
    
        Expr::SafeDiv(a, b, c)
        | Expr::Where(a, b, c)
        | Expr::Clip(a, b, c)
        | Expr::Reshape2D(a, b, c)
        | Expr::ScatterAdd1D(a, b, c) => {
            (a as nat) < bound && (b as nat) < bound && (c as nat) < bound
        },
    
        Expr::ScatterAdd2D(a, b, c, d, e_idx) => {
            (a as nat) < bound
                && (b as nat) < bound
                && (c as nat) < bound
                && (d as nat) < bound
                && (e_idx as nat) < bound
        },
    }
}
// verus/src/ir.rs:L161
pub open spec fn spec_well_scoped_kernel(k: Kernel) -> bool
{
    k.param_ranks@.len() == k.n_params as nat
    && (k.ret_reg as nat) < (k.n_params as nat) + k.stmts@.len()
    && forall|i: int|
        0 <= i < k.stmts@.len() ==> {
            let st = #[trigger] k.stmts@[i];
            (st.dst as int) == (k.n_params as int) + i
                && spec_expr_scoped(st.rhs, ((k.n_params as int) + i) as nat)
        }
}
```
</details>

#### `build_gaussian_constraint_nll`
8: `gaussian_constraint_nll(x_phys, x0, cw)`

- **Guarantee:** Proved spec · **Source:** `verus/src/kernels.rs:L395`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_all_verified_kernels`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_all_verified_kernels`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn build_gaussian_constraint_nll() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id == KID_GAUSSIAN_CONSTRAINT_NLL,
        k.n_params == 3,
        k.ret_rank == Rank::Scalar,
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L443
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
// verus/src/ir.rs:L176
pub open spec fn spec_ad_safe_expr(e: Expr) -> bool
{
    match e {
        Expr::Exp(_) => false,
        Expr::Const(c) => spec_const_ok(c),
        _ => true,
    }
}
// verus/src/ir.rs:L184
pub open spec fn spec_ad_safe_kernel(k: Kernel) -> bool
{
    forall|i: int| 0 <= i < k.stmts@.len() ==> spec_ad_safe_expr((#[trigger] k.stmts@[i]).rhs)
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// verus/src/ir.rs:L103
pub open spec fn spec_expr_scoped(e: Expr, bound: nat) -> bool
{
    match e {
        Expr::Const(c) => spec_const_ok(c),
        Expr::Var(a)
        | Expr::Neg(a)
        | Expr::Abs(a)
        | Expr::Square(a)
        | Expr::Exp(a)
        | Expr::ClippedExp(a)
        | Expr::DoubleWhereSqrt(a)
        | Expr::PosLog(a)
        | Expr::ZerosLike(a)
        | Expr::OnesLike(a)
        | Expr::Not(a)
        | Expr::SumAll(a)
        | Expr::SumLast(a)
        | Expr::ExpandLast(a) => (a as nat) < bound,
    
        Expr::SafeLog(a, b)
        | Expr::SafeLog1p(a, b)
        | Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Max(a, b)
        | Expr::Min(a, b)
        | Expr::Gt(a, b)
        | Expr::Ge(a, b)
        | Expr::Lt(a, b)
        | Expr::Le(a, b)
        | Expr::Eq(a, b)
        | Expr::Ne(a, b)
        | Expr::And(a, b)
        | Expr::Or(a, b)
        | Expr::MatMul(a, b)
        | Expr::EinsumQuad(a, b)
        | Expr::Concat0(a, b)
        | Expr::SliceHead(a, b)
        | Expr::Gather1D(a, b) => (a as nat) < bound && (b as nat) < bound,
    
        Expr::SafeDiv(a, b, c)
        | Expr::Where(a, b, c)
        | Expr::Clip(a, b, c)
        | Expr::Reshape2D(a, b, c)
        | Expr::ScatterAdd1D(a, b, c) => {
            (a as nat) < bound && (b as nat) < bound && (c as nat) < bound
        },
    
        Expr::ScatterAdd2D(a, b, c, d, e_idx) => {
            (a as nat) < bound
                && (b as nat) < bound
                && (c as nat) < bound
                && (d as nat) < bound
                && (e_idx as nat) < bound
        },
    }
}
// verus/src/ir.rs:L161
pub open spec fn spec_well_scoped_kernel(k: Kernel) -> bool
{
    k.param_ranks@.len() == k.n_params as nat
    && (k.ret_reg as nat) < (k.n_params as nat) + k.stmts@.len()
    && forall|i: int|
        0 <= i < k.stmts@.len() ==> {
            let st = #[trigger] k.stmts@[i];
            (st.dst as int) == (k.n_params as int) + i
                && spec_expr_scoped(st.rhs, ((k.n_params as int) + i) as nat)
        }
}
```
</details>

#### `build_gaussian_constraint_full_offset`
9: `gaussian_constraint_full_offset(cw)`

- **Guarantee:** Proved spec · **Source:** `verus/src/kernels.rs:L423`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_all_verified_kernels`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_all_verified_kernels`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn build_gaussian_constraint_full_offset() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id == KID_GAUSSIAN_CONSTRAINT_FULL_OFFSET,
        k.n_params == 1,
        k.ret_rank == Rank::Scalar,
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L443
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
// verus/src/ir.rs:L176
pub open spec fn spec_ad_safe_expr(e: Expr) -> bool
{
    match e {
        Expr::Exp(_) => false,
        Expr::Const(c) => spec_const_ok(c),
        _ => true,
    }
}
// verus/src/ir.rs:L184
pub open spec fn spec_ad_safe_kernel(k: Kernel) -> bool
{
    forall|i: int| 0 <= i < k.stmts@.len() ==> spec_ad_safe_expr((#[trigger] k.stmts@[i]).rhs)
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// verus/src/ir.rs:L103
pub open spec fn spec_expr_scoped(e: Expr, bound: nat) -> bool
{
    match e {
        Expr::Const(c) => spec_const_ok(c),
        Expr::Var(a)
        | Expr::Neg(a)
        | Expr::Abs(a)
        | Expr::Square(a)
        | Expr::Exp(a)
        | Expr::ClippedExp(a)
        | Expr::DoubleWhereSqrt(a)
        | Expr::PosLog(a)
        | Expr::ZerosLike(a)
        | Expr::OnesLike(a)
        | Expr::Not(a)
        | Expr::SumAll(a)
        | Expr::SumLast(a)
        | Expr::ExpandLast(a) => (a as nat) < bound,
    
        Expr::SafeLog(a, b)
        | Expr::SafeLog1p(a, b)
        | Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Max(a, b)
        | Expr::Min(a, b)
        | Expr::Gt(a, b)
        | Expr::Ge(a, b)
        | Expr::Lt(a, b)
        | Expr::Le(a, b)
        | Expr::Eq(a, b)
        | Expr::Ne(a, b)
        | Expr::And(a, b)
        | Expr::Or(a, b)
        | Expr::MatMul(a, b)
        | Expr::EinsumQuad(a, b)
        | Expr::Concat0(a, b)
        | Expr::SliceHead(a, b)
        | Expr::Gather1D(a, b) => (a as nat) < bound && (b as nat) < bound,
    
        Expr::SafeDiv(a, b, c)
        | Expr::Where(a, b, c)
        | Expr::Clip(a, b, c)
        | Expr::Reshape2D(a, b, c)
        | Expr::ScatterAdd1D(a, b, c) => {
            (a as nat) < bound && (b as nat) < bound && (c as nat) < bound
        },
    
        Expr::ScatterAdd2D(a, b, c, d, e_idx) => {
            (a as nat) < bound
                && (b as nat) < bound
                && (c as nat) < bound
                && (d as nat) < bound
                && (e_idx as nat) < bound
        },
    }
}
// verus/src/ir.rs:L161
pub open spec fn spec_well_scoped_kernel(k: Kernel) -> bool
{
    k.param_ranks@.len() == k.n_params as nat
    && (k.ret_reg as nat) < (k.n_params as nat) + k.stmts@.len()
    && forall|i: int|
        0 <= i < k.stmts@.len() ==> {
            let st = #[trigger] k.stmts@[i];
            (st.dst as int) == (k.n_params as int) + i
                && spec_expr_scoped(st.rhs, ((k.n_params as int) + i) as nat)
        }
}
```
</details>

#### `build_solve_quad_eq`
10: `solve_quad_eq(a, b, c)`

- **Guarantee:** Proved spec · **Source:** `verus/src/kernels.rs:L450`
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_all_verified_kernels`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_all_verified_kernels`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn build_solve_quad_eq() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id == KID_SOLVE_QUAD_EQ,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L443
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
// verus/src/ir.rs:L176
pub open spec fn spec_ad_safe_expr(e: Expr) -> bool
{
    match e {
        Expr::Exp(_) => false,
        Expr::Const(c) => spec_const_ok(c),
        _ => true,
    }
}
// verus/src/ir.rs:L184
pub open spec fn spec_ad_safe_kernel(k: Kernel) -> bool
{
    forall|i: int| 0 <= i < k.stmts@.len() ==> spec_ad_safe_expr((#[trigger] k.stmts@[i]).rhs)
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// verus/src/ir.rs:L103
pub open spec fn spec_expr_scoped(e: Expr, bound: nat) -> bool
{
    match e {
        Expr::Const(c) => spec_const_ok(c),
        Expr::Var(a)
        | Expr::Neg(a)
        | Expr::Abs(a)
        | Expr::Square(a)
        | Expr::Exp(a)
        | Expr::ClippedExp(a)
        | Expr::DoubleWhereSqrt(a)
        | Expr::PosLog(a)
        | Expr::ZerosLike(a)
        | Expr::OnesLike(a)
        | Expr::Not(a)
        | Expr::SumAll(a)
        | Expr::SumLast(a)
        | Expr::ExpandLast(a) => (a as nat) < bound,
    
        Expr::SafeLog(a, b)
        | Expr::SafeLog1p(a, b)
        | Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Max(a, b)
        | Expr::Min(a, b)
        | Expr::Gt(a, b)
        | Expr::Ge(a, b)
        | Expr::Lt(a, b)
        | Expr::Le(a, b)
        | Expr::Eq(a, b)
        | Expr::Ne(a, b)
        | Expr::And(a, b)
        | Expr::Or(a, b)
        | Expr::MatMul(a, b)
        | Expr::EinsumQuad(a, b)
        | Expr::Concat0(a, b)
        | Expr::SliceHead(a, b)
        | Expr::Gather1D(a, b) => (a as nat) < bound && (b as nat) < bound,
    
        Expr::SafeDiv(a, b, c)
        | Expr::Where(a, b, c)
        | Expr::Clip(a, b, c)
        | Expr::Reshape2D(a, b, c)
        | Expr::ScatterAdd1D(a, b, c) => {
            (a as nat) < bound && (b as nat) < bound && (c as nat) < bound
        },
    
        Expr::ScatterAdd2D(a, b, c, d, e_idx) => {
            (a as nat) < bound
                && (b as nat) < bound
                && (c as nat) < bound
                && (d as nat) < bound
                && (e_idx as nat) < bound
        },
    }
}
// verus/src/ir.rs:L161
pub open spec fn spec_well_scoped_kernel(k: Kernel) -> bool
{
    k.param_ranks@.len() == k.n_params as nat
    && (k.ret_reg as nat) < (k.n_params as nat) + k.stmts@.len()
    && forall|i: int|
        0 <= i < k.stmts@.len() ==> {
            let st = #[trigger] k.stmts@[i];
            (st.dst as int) == (k.n_params as int) + i
                && spec_expr_scoped(st.rhs, ((k.n_params as int) + i) as nat)
        }
}
```
</details>

#### `build_gamma_full_beta`
11: `gamma_full_beta(kstat, beta0, den)`

- **Guarantee:** Proved spec · **Source:** `verus/src/kernels.rs:L471`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_all_verified_kernels`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_all_verified_kernels`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn build_gamma_full_beta() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id == KID_GAMMA_FULL_BETA,
        k.n_params == 3,
        k.ret_rank == Rank::Any,
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L443
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
// verus/src/ir.rs:L176
pub open spec fn spec_ad_safe_expr(e: Expr) -> bool
{
    match e {
        Expr::Exp(_) => false,
        Expr::Const(c) => spec_const_ok(c),
        _ => true,
    }
}
// verus/src/ir.rs:L184
pub open spec fn spec_ad_safe_kernel(k: Kernel) -> bool
{
    forall|i: int| 0 <= i < k.stmts@.len() ==> spec_ad_safe_expr((#[trigger] k.stmts@[i]).rhs)
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// verus/src/ir.rs:L103
pub open spec fn spec_expr_scoped(e: Expr, bound: nat) -> bool
{
    match e {
        Expr::Const(c) => spec_const_ok(c),
        Expr::Var(a)
        | Expr::Neg(a)
        | Expr::Abs(a)
        | Expr::Square(a)
        | Expr::Exp(a)
        | Expr::ClippedExp(a)
        | Expr::DoubleWhereSqrt(a)
        | Expr::PosLog(a)
        | Expr::ZerosLike(a)
        | Expr::OnesLike(a)
        | Expr::Not(a)
        | Expr::SumAll(a)
        | Expr::SumLast(a)
        | Expr::ExpandLast(a) => (a as nat) < bound,
    
        Expr::SafeLog(a, b)
        | Expr::SafeLog1p(a, b)
        | Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Max(a, b)
        | Expr::Min(a, b)
        | Expr::Gt(a, b)
        | Expr::Ge(a, b)
        | Expr::Lt(a, b)
        | Expr::Le(a, b)
        | Expr::Eq(a, b)
        | Expr::Ne(a, b)
        | Expr::And(a, b)
        | Expr::Or(a, b)
        | Expr::MatMul(a, b)
        | Expr::EinsumQuad(a, b)
        | Expr::Concat0(a, b)
        | Expr::SliceHead(a, b)
        | Expr::Gather1D(a, b) => (a as nat) < bound && (b as nat) < bound,
    
        Expr::SafeDiv(a, b, c)
        | Expr::Where(a, b, c)
        | Expr::Clip(a, b, c)
        | Expr::Reshape2D(a, b, c)
        | Expr::ScatterAdd1D(a, b, c) => {
            (a as nat) < bound && (b as nat) < bound && (c as nat) < bound
        },
    
        Expr::ScatterAdd2D(a, b, c, d, e_idx) => {
            (a as nat) < bound
                && (b as nat) < bound
                && (c as nat) < bound
                && (d as nat) < bound
                && (e_idx as nat) < bound
        },
    }
}
// verus/src/ir.rs:L161
pub open spec fn spec_well_scoped_kernel(k: Kernel) -> bool
{
    k.param_ranks@.len() == k.n_params as nat
    && (k.ret_reg as nat) < (k.n_params as nat) + k.stmts@.len()
    && forall|i: int|
        0 <= i < k.stmts@.len() ==> {
            let st = #[trigger] k.stmts@[i];
            (st.dst as int) == (k.n_params as int) + i
                && spec_expr_scoped(st.rhs, ((k.n_params as int) + i) as nat)
        }
}
```
</details>

#### `build_bb_profile_poisson_gamma_lite`
12: `bb_profile_poisson_gamma_lite(n_active_safe, n_zero_var, nobs, kstat, b0, betamask)`

- **Guarantee:** Proved spec · **Source:** `verus/src/kernels.rs:L491`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_all_verified_kernels`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_all_verified_kernels`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn build_bb_profile_poisson_gamma_lite() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id == KID_BB_PROFILE_POISSON_GAMMA_LITE,
        k.n_params == 6,
        k.ret_rank == Rank::Vec1D,
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L443
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
// verus/src/ir.rs:L176
pub open spec fn spec_ad_safe_expr(e: Expr) -> bool
{
    match e {
        Expr::Exp(_) => false,
        Expr::Const(c) => spec_const_ok(c),
        _ => true,
    }
}
// verus/src/ir.rs:L184
pub open spec fn spec_ad_safe_kernel(k: Kernel) -> bool
{
    forall|i: int| 0 <= i < k.stmts@.len() ==> spec_ad_safe_expr((#[trigger] k.stmts@[i]).rhs)
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// verus/src/ir.rs:L103
pub open spec fn spec_expr_scoped(e: Expr, bound: nat) -> bool
{
    match e {
        Expr::Const(c) => spec_const_ok(c),
        Expr::Var(a)
        | Expr::Neg(a)
        | Expr::Abs(a)
        | Expr::Square(a)
        | Expr::Exp(a)
        | Expr::ClippedExp(a)
        | Expr::DoubleWhereSqrt(a)
        | Expr::PosLog(a)
        | Expr::ZerosLike(a)
        | Expr::OnesLike(a)
        | Expr::Not(a)
        | Expr::SumAll(a)
        | Expr::SumLast(a)
        | Expr::ExpandLast(a) => (a as nat) < bound,
    
        Expr::SafeLog(a, b)
        | Expr::SafeLog1p(a, b)
        | Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Max(a, b)
        | Expr::Min(a, b)
        | Expr::Gt(a, b)
        | Expr::Ge(a, b)
        | Expr::Lt(a, b)
        | Expr::Le(a, b)
        | Expr::Eq(a, b)
        | Expr::Ne(a, b)
        | Expr::And(a, b)
        | Expr::Or(a, b)
        | Expr::MatMul(a, b)
        | Expr::EinsumQuad(a, b)
        | Expr::Concat0(a, b)
        | Expr::SliceHead(a, b)
        | Expr::Gather1D(a, b) => (a as nat) < bound && (b as nat) < bound,
    
        Expr::SafeDiv(a, b, c)
        | Expr::Where(a, b, c)
        | Expr::Clip(a, b, c)
        | Expr::Reshape2D(a, b, c)
        | Expr::ScatterAdd1D(a, b, c) => {
            (a as nat) < bound && (b as nat) < bound && (c as nat) < bound
        },
    
        Expr::ScatterAdd2D(a, b, c, d, e_idx) => {
            (a as nat) < bound
                && (b as nat) < bound
                && (c as nat) < bound
                && (d as nat) < bound
                && (e_idx as nat) < bound
        },
    }
}
// verus/src/ir.rs:L161
pub open spec fn spec_well_scoped_kernel(k: Kernel) -> bool
{
    k.param_ranks@.len() == k.n_params as nat
    && (k.ret_reg as nat) < (k.n_params as nat) + k.stmts@.len()
    && forall|i: int|
        0 <= i < k.stmts@.len() ==> {
            let st = #[trigger] k.stmts@[i];
            (st.dst as int) == (k.n_params as int) + i
                && spec_expr_scoped(st.rhs, ((k.n_params as int) + i) as nat)
        }
}
```
</details>

#### `build_bb_profile_poisson_normal_mult_lite`
13: `bb_profile_poisson_normal_mult_lite(...)`

- **Guarantee:** Proved spec · **Source:** `verus/src/kernels.rs:L530`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_all_verified_kernels`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_all_verified_kernels`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn build_bb_profile_poisson_normal_mult_lite() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id == KID_BB_PROFILE_POISSON_NORMAL_MULT_LITE,
        k.n_params == 6,
        k.ret_rank == Rank::Vec1D,
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L443
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
// verus/src/ir.rs:L176
pub open spec fn spec_ad_safe_expr(e: Expr) -> bool
{
    match e {
        Expr::Exp(_) => false,
        Expr::Const(c) => spec_const_ok(c),
        _ => true,
    }
}
// verus/src/ir.rs:L184
pub open spec fn spec_ad_safe_kernel(k: Kernel) -> bool
{
    forall|i: int| 0 <= i < k.stmts@.len() ==> spec_ad_safe_expr((#[trigger] k.stmts@[i]).rhs)
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// verus/src/ir.rs:L103
pub open spec fn spec_expr_scoped(e: Expr, bound: nat) -> bool
{
    match e {
        Expr::Const(c) => spec_const_ok(c),
        Expr::Var(a)
        | Expr::Neg(a)
        | Expr::Abs(a)
        | Expr::Square(a)
        | Expr::Exp(a)
        | Expr::ClippedExp(a)
        | Expr::DoubleWhereSqrt(a)
        | Expr::PosLog(a)
        | Expr::ZerosLike(a)
        | Expr::OnesLike(a)
        | Expr::Not(a)
        | Expr::SumAll(a)
        | Expr::SumLast(a)
        | Expr::ExpandLast(a) => (a as nat) < bound,
    
        Expr::SafeLog(a, b)
        | Expr::SafeLog1p(a, b)
        | Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Max(a, b)
        | Expr::Min(a, b)
        | Expr::Gt(a, b)
        | Expr::Ge(a, b)
        | Expr::Lt(a, b)
        | Expr::Le(a, b)
        | Expr::Eq(a, b)
        | Expr::Ne(a, b)
        | Expr::And(a, b)
        | Expr::Or(a, b)
        | Expr::MatMul(a, b)
        | Expr::EinsumQuad(a, b)
        | Expr::Concat0(a, b)
        | Expr::SliceHead(a, b)
        | Expr::Gather1D(a, b) => (a as nat) < bound && (b as nat) < bound,
    
        Expr::SafeDiv(a, b, c)
        | Expr::Where(a, b, c)
        | Expr::Clip(a, b, c)
        | Expr::Reshape2D(a, b, c)
        | Expr::ScatterAdd1D(a, b, c) => {
            (a as nat) < bound && (b as nat) < bound && (c as nat) < bound
        },
    
        Expr::ScatterAdd2D(a, b, c, d, e_idx) => {
            (a as nat) < bound
                && (b as nat) < bound
                && (c as nat) < bound
                && (d as nat) < bound
                && (e_idx as nat) < bound
        },
    }
}
// verus/src/ir.rs:L161
pub open spec fn spec_well_scoped_kernel(k: Kernel) -> bool
{
    k.param_ranks@.len() == k.n_params as nat
    && (k.ret_reg as nat) < (k.n_params as nat) + k.stmts@.len()
    && forall|i: int|
        0 <= i < k.stmts@.len() ==> {
            let st = #[trigger] k.stmts@[i];
            (st.dst as int) == (k.n_params as int) + i
                && spec_expr_scoped(st.rhs, ((k.n_params as int) + i) as nat)
        }
}
```
</details>

#### `build_bb_profile_poisson_normal_mult_full`
14: `bb_profile_poisson_normal_mult_full(...)`

- **Guarantee:** Proved spec · **Source:** `verus/src/kernels.rs:L570`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_all_verified_kernels`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_all_verified_kernels`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn build_bb_profile_poisson_normal_mult_full() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id == KID_BB_PROFILE_POISSON_NORMAL_MULT_FULL,
        k.n_params == 5,
        k.ret_rank == Rank::Mat2D,
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L443
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
// verus/src/ir.rs:L176
pub open spec fn spec_ad_safe_expr(e: Expr) -> bool
{
    match e {
        Expr::Exp(_) => false,
        Expr::Const(c) => spec_const_ok(c),
        _ => true,
    }
}
// verus/src/ir.rs:L184
pub open spec fn spec_ad_safe_kernel(k: Kernel) -> bool
{
    forall|i: int| 0 <= i < k.stmts@.len() ==> spec_ad_safe_expr((#[trigger] k.stmts@[i]).rhs)
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// verus/src/ir.rs:L103
pub open spec fn spec_expr_scoped(e: Expr, bound: nat) -> bool
{
    match e {
        Expr::Const(c) => spec_const_ok(c),
        Expr::Var(a)
        | Expr::Neg(a)
        | Expr::Abs(a)
        | Expr::Square(a)
        | Expr::Exp(a)
        | Expr::ClippedExp(a)
        | Expr::DoubleWhereSqrt(a)
        | Expr::PosLog(a)
        | Expr::ZerosLike(a)
        | Expr::OnesLike(a)
        | Expr::Not(a)
        | Expr::SumAll(a)
        | Expr::SumLast(a)
        | Expr::ExpandLast(a) => (a as nat) < bound,
    
        Expr::SafeLog(a, b)
        | Expr::SafeLog1p(a, b)
        | Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Max(a, b)
        | Expr::Min(a, b)
        | Expr::Gt(a, b)
        | Expr::Ge(a, b)
        | Expr::Lt(a, b)
        | Expr::Le(a, b)
        | Expr::Eq(a, b)
        | Expr::Ne(a, b)
        | Expr::And(a, b)
        | Expr::Or(a, b)
        | Expr::MatMul(a, b)
        | Expr::EinsumQuad(a, b)
        | Expr::Concat0(a, b)
        | Expr::SliceHead(a, b)
        | Expr::Gather1D(a, b) => (a as nat) < bound && (b as nat) < bound,
    
        Expr::SafeDiv(a, b, c)
        | Expr::Where(a, b, c)
        | Expr::Clip(a, b, c)
        | Expr::Reshape2D(a, b, c)
        | Expr::ScatterAdd1D(a, b, c) => {
            (a as nat) < bound && (b as nat) < bound && (c as nat) < bound
        },
    
        Expr::ScatterAdd2D(a, b, c, d, e_idx) => {
            (a as nat) < bound
                && (b as nat) < bound
                && (c as nat) < bound
                && (d as nat) < bound
                && (e_idx as nat) < bound
        },
    }
}
// verus/src/ir.rs:L161
pub open spec fn spec_well_scoped_kernel(k: Kernel) -> bool
{
    k.param_ranks@.len() == k.n_params as nat
    && (k.ret_reg as nat) < (k.n_params as nat) + k.stmts@.len()
    && forall|i: int|
        0 <= i < k.stmts@.len() ==> {
            let st = #[trigger] k.stmts@[i];
            (st.dst as int) == (k.n_params as int) + i
                && spec_expr_scoped(st.rhs, ((k.n_params as int) + i) as nat)
        }
}
```
</details>

#### `build_bb_profile_poisson_normal_add_lite`
15: `bb_profile_poisson_normal_add_lite(...)`

- **Guarantee:** Proved spec · **Source:** `verus/src/kernels.rs:L616`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_all_verified_kernels`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_all_verified_kernels`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn build_bb_profile_poisson_normal_add_lite() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id == KID_BB_PROFILE_POISSON_NORMAL_ADD_LITE,
        k.n_params == 5,
        k.ret_rank == Rank::Vec1D,
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L443
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
// verus/src/ir.rs:L176
pub open spec fn spec_ad_safe_expr(e: Expr) -> bool
{
    match e {
        Expr::Exp(_) => false,
        Expr::Const(c) => spec_const_ok(c),
        _ => true,
    }
}
// verus/src/ir.rs:L184
pub open spec fn spec_ad_safe_kernel(k: Kernel) -> bool
{
    forall|i: int| 0 <= i < k.stmts@.len() ==> spec_ad_safe_expr((#[trigger] k.stmts@[i]).rhs)
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// verus/src/ir.rs:L103
pub open spec fn spec_expr_scoped(e: Expr, bound: nat) -> bool
{
    match e {
        Expr::Const(c) => spec_const_ok(c),
        Expr::Var(a)
        | Expr::Neg(a)
        | Expr::Abs(a)
        | Expr::Square(a)
        | Expr::Exp(a)
        | Expr::ClippedExp(a)
        | Expr::DoubleWhereSqrt(a)
        | Expr::PosLog(a)
        | Expr::ZerosLike(a)
        | Expr::OnesLike(a)
        | Expr::Not(a)
        | Expr::SumAll(a)
        | Expr::SumLast(a)
        | Expr::ExpandLast(a) => (a as nat) < bound,
    
        Expr::SafeLog(a, b)
        | Expr::SafeLog1p(a, b)
        | Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Max(a, b)
        | Expr::Min(a, b)
        | Expr::Gt(a, b)
        | Expr::Ge(a, b)
        | Expr::Lt(a, b)
        | Expr::Le(a, b)
        | Expr::Eq(a, b)
        | Expr::Ne(a, b)
        | Expr::And(a, b)
        | Expr::Or(a, b)
        | Expr::MatMul(a, b)
        | Expr::EinsumQuad(a, b)
        | Expr::Concat0(a, b)
        | Expr::SliceHead(a, b)
        | Expr::Gather1D(a, b) => (a as nat) < bound && (b as nat) < bound,
    
        Expr::SafeDiv(a, b, c)
        | Expr::Where(a, b, c)
        | Expr::Clip(a, b, c)
        | Expr::Reshape2D(a, b, c)
        | Expr::ScatterAdd1D(a, b, c) => {
            (a as nat) < bound && (b as nat) < bound && (c as nat) < bound
        },
    
        Expr::ScatterAdd2D(a, b, c, d, e_idx) => {
            (a as nat) < bound
                && (b as nat) < bound
                && (c as nat) < bound
                && (d as nat) < bound
                && (e_idx as nat) < bound
        },
    }
}
// verus/src/ir.rs:L161
pub open spec fn spec_well_scoped_kernel(k: Kernel) -> bool
{
    k.param_ranks@.len() == k.n_params as nat
    && (k.ret_reg as nat) < (k.n_params as nat) + k.stmts@.len()
    && forall|i: int|
        0 <= i < k.stmts@.len() ==> {
            let st = #[trigger] k.stmts@[i];
            (st.dst as int) == (k.n_params as int) + i
                && spec_expr_scoped(st.rhs, ((k.n_params as int) + i) as nat)
        }
}
```
</details>

#### `build_bb_profile_poisson_normal_add_full`
16: `bb_profile_poisson_normal_add_full(...)`

- **Guarantee:** Proved spec · **Source:** `verus/src/kernels.rs:L655`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_all_verified_kernels`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_all_verified_kernels`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn build_bb_profile_poisson_normal_add_full() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id == KID_BB_PROFILE_POISSON_NORMAL_ADD_FULL,
        k.n_params == 5,
        k.ret_rank == Rank::Mat2D,
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L443
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
// verus/src/ir.rs:L176
pub open spec fn spec_ad_safe_expr(e: Expr) -> bool
{
    match e {
        Expr::Exp(_) => false,
        Expr::Const(c) => spec_const_ok(c),
        _ => true,
    }
}
// verus/src/ir.rs:L184
pub open spec fn spec_ad_safe_kernel(k: Kernel) -> bool
{
    forall|i: int| 0 <= i < k.stmts@.len() ==> spec_ad_safe_expr((#[trigger] k.stmts@[i]).rhs)
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// verus/src/ir.rs:L103
pub open spec fn spec_expr_scoped(e: Expr, bound: nat) -> bool
{
    match e {
        Expr::Const(c) => spec_const_ok(c),
        Expr::Var(a)
        | Expr::Neg(a)
        | Expr::Abs(a)
        | Expr::Square(a)
        | Expr::Exp(a)
        | Expr::ClippedExp(a)
        | Expr::DoubleWhereSqrt(a)
        | Expr::PosLog(a)
        | Expr::ZerosLike(a)
        | Expr::OnesLike(a)
        | Expr::Not(a)
        | Expr::SumAll(a)
        | Expr::SumLast(a)
        | Expr::ExpandLast(a) => (a as nat) < bound,
    
        Expr::SafeLog(a, b)
        | Expr::SafeLog1p(a, b)
        | Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Max(a, b)
        | Expr::Min(a, b)
        | Expr::Gt(a, b)
        | Expr::Ge(a, b)
        | Expr::Lt(a, b)
        | Expr::Le(a, b)
        | Expr::Eq(a, b)
        | Expr::Ne(a, b)
        | Expr::And(a, b)
        | Expr::Or(a, b)
        | Expr::MatMul(a, b)
        | Expr::EinsumQuad(a, b)
        | Expr::Concat0(a, b)
        | Expr::SliceHead(a, b)
        | Expr::Gather1D(a, b) => (a as nat) < bound && (b as nat) < bound,
    
        Expr::SafeDiv(a, b, c)
        | Expr::Where(a, b, c)
        | Expr::Clip(a, b, c)
        | Expr::Reshape2D(a, b, c)
        | Expr::ScatterAdd1D(a, b, c) => {
            (a as nat) < bound && (b as nat) < bound && (c as nat) < bound
        },
    
        Expr::ScatterAdd2D(a, b, c, d, e_idx) => {
            (a as nat) < bound
                && (b as nat) < bound
                && (c as nat) < bound
                && (d as nat) < bound
                && (e_idx as nat) < bound
        },
    }
}
// verus/src/ir.rs:L161
pub open spec fn spec_well_scoped_kernel(k: Kernel) -> bool
{
    k.param_ranks@.len() == k.n_params as nat
    && (k.ret_reg as nat) < (k.n_params as nat) + k.stmts@.len()
    && forall|i: int|
        0 <= i < k.stmts@.len() ==> {
            let st = #[trigger] k.stmts@[i];
            (st.dst as int) == (k.n_params as int) + i
                && spec_expr_scoped(st.rhs, ((k.n_params as int) + i) as nat)
        }
}
```
</details>

#### `build_bb_profile_chisq_gamma_lite`
17: `bb_profile_chisq_gamma_lite(...)`

- **Guarantee:** Proved spec · **Source:** `verus/src/kernels.rs:L696`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_all_verified_kernels`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_all_verified_kernels`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn build_bb_profile_chisq_gamma_lite() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id == KID_BB_PROFILE_CHISQ_GAMMA_LITE,
        k.n_params == 7,
        k.ret_rank == Rank::Vec1D,
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L443
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
// verus/src/ir.rs:L176
pub open spec fn spec_ad_safe_expr(e: Expr) -> bool
{
    match e {
        Expr::Exp(_) => false,
        Expr::Const(c) => spec_const_ok(c),
        _ => true,
    }
}
// verus/src/ir.rs:L184
pub open spec fn spec_ad_safe_kernel(k: Kernel) -> bool
{
    forall|i: int| 0 <= i < k.stmts@.len() ==> spec_ad_safe_expr((#[trigger] k.stmts@[i]).rhs)
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// verus/src/ir.rs:L103
pub open spec fn spec_expr_scoped(e: Expr, bound: nat) -> bool
{
    match e {
        Expr::Const(c) => spec_const_ok(c),
        Expr::Var(a)
        | Expr::Neg(a)
        | Expr::Abs(a)
        | Expr::Square(a)
        | Expr::Exp(a)
        | Expr::ClippedExp(a)
        | Expr::DoubleWhereSqrt(a)
        | Expr::PosLog(a)
        | Expr::ZerosLike(a)
        | Expr::OnesLike(a)
        | Expr::Not(a)
        | Expr::SumAll(a)
        | Expr::SumLast(a)
        | Expr::ExpandLast(a) => (a as nat) < bound,
    
        Expr::SafeLog(a, b)
        | Expr::SafeLog1p(a, b)
        | Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Max(a, b)
        | Expr::Min(a, b)
        | Expr::Gt(a, b)
        | Expr::Ge(a, b)
        | Expr::Lt(a, b)
        | Expr::Le(a, b)
        | Expr::Eq(a, b)
        | Expr::Ne(a, b)
        | Expr::And(a, b)
        | Expr::Or(a, b)
        | Expr::MatMul(a, b)
        | Expr::EinsumQuad(a, b)
        | Expr::Concat0(a, b)
        | Expr::SliceHead(a, b)
        | Expr::Gather1D(a, b) => (a as nat) < bound && (b as nat) < bound,
    
        Expr::SafeDiv(a, b, c)
        | Expr::Where(a, b, c)
        | Expr::Clip(a, b, c)
        | Expr::Reshape2D(a, b, c)
        | Expr::ScatterAdd1D(a, b, c) => {
            (a as nat) < bound && (b as nat) < bound && (c as nat) < bound
        },
    
        Expr::ScatterAdd2D(a, b, c, d, e_idx) => {
            (a as nat) < bound
                && (b as nat) < bound
                && (c as nat) < bound
                && (d as nat) < bound
                && (e_idx as nat) < bound
        },
    }
}
// verus/src/ir.rs:L161
pub open spec fn spec_well_scoped_kernel(k: Kernel) -> bool
{
    k.param_ranks@.len() == k.n_params as nat
    && (k.ret_reg as nat) < (k.n_params as nat) + k.stmts@.len()
    && forall|i: int|
        0 <= i < k.stmts@.len() ==> {
            let st = #[trigger] k.stmts@[i];
            (st.dst as int) == (k.n_params as int) + i
                && spec_expr_scoped(st.rhs, ((k.n_params as int) + i) as nat)
        }
}
```
</details>

#### `build_bb_profile_chisq_normal_mult_lite`
18: `bb_profile_chisq_normal_mult_lite(...)`

- **Guarantee:** Proved spec · **Source:** `verus/src/kernels.rs:L736`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_all_verified_kernels`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_all_verified_kernels`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn build_bb_profile_chisq_normal_mult_lite() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id == KID_BB_PROFILE_CHISQ_NORMAL_MULT_LITE,
        k.n_params == 7,
        k.ret_rank == Rank::Vec1D,
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L443
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
// verus/src/ir.rs:L176
pub open spec fn spec_ad_safe_expr(e: Expr) -> bool
{
    match e {
        Expr::Exp(_) => false,
        Expr::Const(c) => spec_const_ok(c),
        _ => true,
    }
}
// verus/src/ir.rs:L184
pub open spec fn spec_ad_safe_kernel(k: Kernel) -> bool
{
    forall|i: int| 0 <= i < k.stmts@.len() ==> spec_ad_safe_expr((#[trigger] k.stmts@[i]).rhs)
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// verus/src/ir.rs:L103
pub open spec fn spec_expr_scoped(e: Expr, bound: nat) -> bool
{
    match e {
        Expr::Const(c) => spec_const_ok(c),
        Expr::Var(a)
        | Expr::Neg(a)
        | Expr::Abs(a)
        | Expr::Square(a)
        | Expr::Exp(a)
        | Expr::ClippedExp(a)
        | Expr::DoubleWhereSqrt(a)
        | Expr::PosLog(a)
        | Expr::ZerosLike(a)
        | Expr::OnesLike(a)
        | Expr::Not(a)
        | Expr::SumAll(a)
        | Expr::SumLast(a)
        | Expr::ExpandLast(a) => (a as nat) < bound,
    
        Expr::SafeLog(a, b)
        | Expr::SafeLog1p(a, b)
        | Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Max(a, b)
        | Expr::Min(a, b)
        | Expr::Gt(a, b)
        | Expr::Ge(a, b)
        | Expr::Lt(a, b)
        | Expr::Le(a, b)
        | Expr::Eq(a, b)
        | Expr::Ne(a, b)
        | Expr::And(a, b)
        | Expr::Or(a, b)
        | Expr::MatMul(a, b)
        | Expr::EinsumQuad(a, b)
        | Expr::Concat0(a, b)
        | Expr::SliceHead(a, b)
        | Expr::Gather1D(a, b) => (a as nat) < bound && (b as nat) < bound,
    
        Expr::SafeDiv(a, b, c)
        | Expr::Where(a, b, c)
        | Expr::Clip(a, b, c)
        | Expr::Reshape2D(a, b, c)
        | Expr::ScatterAdd1D(a, b, c) => {
            (a as nat) < bound && (b as nat) < bound && (c as nat) < bound
        },
    
        Expr::ScatterAdd2D(a, b, c, d, e_idx) => {
            (a as nat) < bound
                && (b as nat) < bound
                && (c as nat) < bound
                && (d as nat) < bound
                && (e_idx as nat) < bound
        },
    }
}
// verus/src/ir.rs:L161
pub open spec fn spec_well_scoped_kernel(k: Kernel) -> bool
{
    k.param_ranks@.len() == k.n_params as nat
    && (k.ret_reg as nat) < (k.n_params as nat) + k.stmts@.len()
    && forall|i: int|
        0 <= i < k.stmts@.len() ==> {
            let st = #[trigger] k.stmts@[i];
            (st.dst as int) == (k.n_params as int) + i
                && spec_expr_scoped(st.rhs, ((k.n_params as int) + i) as nat)
        }
}
```
</details>

#### `build_bb_profile_chisq_normal_mult_full`
19: `bb_profile_chisq_normal_mult_full(...)`

- **Guarantee:** Proved spec · **Source:** `verus/src/kernels.rs:L777`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_all_verified_kernels`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_all_verified_kernels`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn build_bb_profile_chisq_normal_mult_full() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id == KID_BB_PROFILE_CHISQ_NORMAL_MULT_FULL,
        k.n_params == 6,
        k.ret_rank == Rank::Mat2D,
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L443
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
// verus/src/ir.rs:L176
pub open spec fn spec_ad_safe_expr(e: Expr) -> bool
{
    match e {
        Expr::Exp(_) => false,
        Expr::Const(c) => spec_const_ok(c),
        _ => true,
    }
}
// verus/src/ir.rs:L184
pub open spec fn spec_ad_safe_kernel(k: Kernel) -> bool
{
    forall|i: int| 0 <= i < k.stmts@.len() ==> spec_ad_safe_expr((#[trigger] k.stmts@[i]).rhs)
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// verus/src/ir.rs:L103
pub open spec fn spec_expr_scoped(e: Expr, bound: nat) -> bool
{
    match e {
        Expr::Const(c) => spec_const_ok(c),
        Expr::Var(a)
        | Expr::Neg(a)
        | Expr::Abs(a)
        | Expr::Square(a)
        | Expr::Exp(a)
        | Expr::ClippedExp(a)
        | Expr::DoubleWhereSqrt(a)
        | Expr::PosLog(a)
        | Expr::ZerosLike(a)
        | Expr::OnesLike(a)
        | Expr::Not(a)
        | Expr::SumAll(a)
        | Expr::SumLast(a)
        | Expr::ExpandLast(a) => (a as nat) < bound,
    
        Expr::SafeLog(a, b)
        | Expr::SafeLog1p(a, b)
        | Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Max(a, b)
        | Expr::Min(a, b)
        | Expr::Gt(a, b)
        | Expr::Ge(a, b)
        | Expr::Lt(a, b)
        | Expr::Le(a, b)
        | Expr::Eq(a, b)
        | Expr::Ne(a, b)
        | Expr::And(a, b)
        | Expr::Or(a, b)
        | Expr::MatMul(a, b)
        | Expr::EinsumQuad(a, b)
        | Expr::Concat0(a, b)
        | Expr::SliceHead(a, b)
        | Expr::Gather1D(a, b) => (a as nat) < bound && (b as nat) < bound,
    
        Expr::SafeDiv(a, b, c)
        | Expr::Where(a, b, c)
        | Expr::Clip(a, b, c)
        | Expr::Reshape2D(a, b, c)
        | Expr::ScatterAdd1D(a, b, c) => {
            (a as nat) < bound && (b as nat) < bound && (c as nat) < bound
        },
    
        Expr::ScatterAdd2D(a, b, c, d, e_idx) => {
            (a as nat) < bound
                && (b as nat) < bound
                && (c as nat) < bound
                && (d as nat) < bound
                && (e_idx as nat) < bound
        },
    }
}
// verus/src/ir.rs:L161
pub open spec fn spec_well_scoped_kernel(k: Kernel) -> bool
{
    k.param_ranks@.len() == k.n_params as nat
    && (k.ret_reg as nat) < (k.n_params as nat) + k.stmts@.len()
    && forall|i: int|
        0 <= i < k.stmts@.len() ==> {
            let st = #[trigger] k.stmts@[i];
            (st.dst as int) == (k.n_params as int) + i
                && spec_expr_scoped(st.rhs, ((k.n_params as int) + i) as nat)
        }
}
```
</details>

#### `build_bb_profile_chisq_normal_add_lite`
20: `bb_profile_chisq_normal_add_lite(...)`

- **Guarantee:** Proved spec · **Source:** `verus/src/kernels.rs:L824`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_all_verified_kernels`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_all_verified_kernels`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn build_bb_profile_chisq_normal_add_lite() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id == KID_BB_PROFILE_CHISQ_NORMAL_ADD_LITE,
        k.n_params == 6,
        k.ret_rank == Rank::Vec1D,
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L443
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
// verus/src/ir.rs:L176
pub open spec fn spec_ad_safe_expr(e: Expr) -> bool
{
    match e {
        Expr::Exp(_) => false,
        Expr::Const(c) => spec_const_ok(c),
        _ => true,
    }
}
// verus/src/ir.rs:L184
pub open spec fn spec_ad_safe_kernel(k: Kernel) -> bool
{
    forall|i: int| 0 <= i < k.stmts@.len() ==> spec_ad_safe_expr((#[trigger] k.stmts@[i]).rhs)
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// verus/src/ir.rs:L103
pub open spec fn spec_expr_scoped(e: Expr, bound: nat) -> bool
{
    match e {
        Expr::Const(c) => spec_const_ok(c),
        Expr::Var(a)
        | Expr::Neg(a)
        | Expr::Abs(a)
        | Expr::Square(a)
        | Expr::Exp(a)
        | Expr::ClippedExp(a)
        | Expr::DoubleWhereSqrt(a)
        | Expr::PosLog(a)
        | Expr::ZerosLike(a)
        | Expr::OnesLike(a)
        | Expr::Not(a)
        | Expr::SumAll(a)
        | Expr::SumLast(a)
        | Expr::ExpandLast(a) => (a as nat) < bound,
    
        Expr::SafeLog(a, b)
        | Expr::SafeLog1p(a, b)
        | Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Max(a, b)
        | Expr::Min(a, b)
        | Expr::Gt(a, b)
        | Expr::Ge(a, b)
        | Expr::Lt(a, b)
        | Expr::Le(a, b)
        | Expr::Eq(a, b)
        | Expr::Ne(a, b)
        | Expr::And(a, b)
        | Expr::Or(a, b)
        | Expr::MatMul(a, b)
        | Expr::EinsumQuad(a, b)
        | Expr::Concat0(a, b)
        | Expr::SliceHead(a, b)
        | Expr::Gather1D(a, b) => (a as nat) < bound && (b as nat) < bound,
    
        Expr::SafeDiv(a, b, c)
        | Expr::Where(a, b, c)
        | Expr::Clip(a, b, c)
        | Expr::Reshape2D(a, b, c)
        | Expr::ScatterAdd1D(a, b, c) => {
            (a as nat) < bound && (b as nat) < bound && (c as nat) < bound
        },
    
        Expr::ScatterAdd2D(a, b, c, d, e_idx) => {
            (a as nat) < bound
                && (b as nat) < bound
                && (c as nat) < bound
                && (d as nat) < bound
                && (e_idx as nat) < bound
        },
    }
}
// verus/src/ir.rs:L161
pub open spec fn spec_well_scoped_kernel(k: Kernel) -> bool
{
    k.param_ranks@.len() == k.n_params as nat
    && (k.ret_reg as nat) < (k.n_params as nat) + k.stmts@.len()
    && forall|i: int|
        0 <= i < k.stmts@.len() ==> {
            let st = #[trigger] k.stmts@[i];
            (st.dst as int) == (k.n_params as int) + i
                && spec_expr_scoped(st.rhs, ((k.n_params as int) + i) as nat)
        }
}
```
</details>

#### `build_bb_profile_chisq_normal_add_full`
21: `bb_profile_chisq_normal_add_full(...)`

- **Guarantee:** Proved spec · **Source:** `verus/src/kernels.rs:L857`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_all_verified_kernels`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_all_verified_kernels`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn build_bb_profile_chisq_normal_add_full() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id == KID_BB_PROFILE_CHISQ_NORMAL_ADD_FULL,
        k.n_params == 6,
        k.ret_rank == Rank::Mat2D,
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L443
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
// verus/src/ir.rs:L176
pub open spec fn spec_ad_safe_expr(e: Expr) -> bool
{
    match e {
        Expr::Exp(_) => false,
        Expr::Const(c) => spec_const_ok(c),
        _ => true,
    }
}
// verus/src/ir.rs:L184
pub open spec fn spec_ad_safe_kernel(k: Kernel) -> bool
{
    forall|i: int| 0 <= i < k.stmts@.len() ==> spec_ad_safe_expr((#[trigger] k.stmts@[i]).rhs)
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// verus/src/ir.rs:L103
pub open spec fn spec_expr_scoped(e: Expr, bound: nat) -> bool
{
    match e {
        Expr::Const(c) => spec_const_ok(c),
        Expr::Var(a)
        | Expr::Neg(a)
        | Expr::Abs(a)
        | Expr::Square(a)
        | Expr::Exp(a)
        | Expr::ClippedExp(a)
        | Expr::DoubleWhereSqrt(a)
        | Expr::PosLog(a)
        | Expr::ZerosLike(a)
        | Expr::OnesLike(a)
        | Expr::Not(a)
        | Expr::SumAll(a)
        | Expr::SumLast(a)
        | Expr::ExpandLast(a) => (a as nat) < bound,
    
        Expr::SafeLog(a, b)
        | Expr::SafeLog1p(a, b)
        | Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Max(a, b)
        | Expr::Min(a, b)
        | Expr::Gt(a, b)
        | Expr::Ge(a, b)
        | Expr::Lt(a, b)
        | Expr::Le(a, b)
        | Expr::Eq(a, b)
        | Expr::Ne(a, b)
        | Expr::And(a, b)
        | Expr::Or(a, b)
        | Expr::MatMul(a, b)
        | Expr::EinsumQuad(a, b)
        | Expr::Concat0(a, b)
        | Expr::SliceHead(a, b)
        | Expr::Gather1D(a, b) => (a as nat) < bound && (b as nat) < bound,
    
        Expr::SafeDiv(a, b, c)
        | Expr::Where(a, b, c)
        | Expr::Clip(a, b, c)
        | Expr::Reshape2D(a, b, c)
        | Expr::ScatterAdd1D(a, b, c) => {
            (a as nat) < bound && (b as nat) < bound && (c as nat) < bound
        },
    
        Expr::ScatterAdd2D(a, b, c, d, e_idx) => {
            (a as nat) < bound
                && (b as nat) < bound
                && (c as nat) < bound
                && (d as nat) < bound
                && (e_idx as nat) < bound
        },
    }
}
// verus/src/ir.rs:L161
pub open spec fn spec_well_scoped_kernel(k: Kernel) -> bool
{
    k.param_ranks@.len() == k.n_params as nat
    && (k.ret_reg as nat) < (k.n_params as nat) + k.stmts@.len()
    && forall|i: int|
        0 <= i < k.stmts@.len() ==> {
            let st = #[trigger] k.stmts@[i];
            (st.dst as int) == (k.n_params as int) + i
                && spec_expr_scoped(st.rhs, ((k.n_params as int) + i) as nat)
        }
}
```
</details>

#### `build_bb_lbeta_gamma_reduced`
22: `bb_lbeta_gamma_reduced(beta, b0, lb0, kstat)`

- **Guarantee:** Proved spec · **Source:** `verus/src/kernels.rs:L899`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_all_verified_kernels`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_all_verified_kernels`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn build_bb_lbeta_gamma_reduced() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id == KID_BB_LBETA_GAMMA_REDUCED,
        k.n_params == 4,
        k.ret_rank == Rank::Scalar,
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L443
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
// verus/src/ir.rs:L176
pub open spec fn spec_ad_safe_expr(e: Expr) -> bool
{
    match e {
        Expr::Exp(_) => false,
        Expr::Const(c) => spec_const_ok(c),
        _ => true,
    }
}
// verus/src/ir.rs:L184
pub open spec fn spec_ad_safe_kernel(k: Kernel) -> bool
{
    forall|i: int| 0 <= i < k.stmts@.len() ==> spec_ad_safe_expr((#[trigger] k.stmts@[i]).rhs)
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// verus/src/ir.rs:L103
pub open spec fn spec_expr_scoped(e: Expr, bound: nat) -> bool
{
    match e {
        Expr::Const(c) => spec_const_ok(c),
        Expr::Var(a)
        | Expr::Neg(a)
        | Expr::Abs(a)
        | Expr::Square(a)
        | Expr::Exp(a)
        | Expr::ClippedExp(a)
        | Expr::DoubleWhereSqrt(a)
        | Expr::PosLog(a)
        | Expr::ZerosLike(a)
        | Expr::OnesLike(a)
        | Expr::Not(a)
        | Expr::SumAll(a)
        | Expr::SumLast(a)
        | Expr::ExpandLast(a) => (a as nat) < bound,
    
        Expr::SafeLog(a, b)
        | Expr::SafeLog1p(a, b)
        | Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Max(a, b)
        | Expr::Min(a, b)
        | Expr::Gt(a, b)
        | Expr::Ge(a, b)
        | Expr::Lt(a, b)
        | Expr::Le(a, b)
        | Expr::Eq(a, b)
        | Expr::Ne(a, b)
        | Expr::And(a, b)
        | Expr::Or(a, b)
        | Expr::MatMul(a, b)
        | Expr::EinsumQuad(a, b)
        | Expr::Concat0(a, b)
        | Expr::SliceHead(a, b)
        | Expr::Gather1D(a, b) => (a as nat) < bound && (b as nat) < bound,
    
        Expr::SafeDiv(a, b, c)
        | Expr::Where(a, b, c)
        | Expr::Clip(a, b, c)
        | Expr::Reshape2D(a, b, c)
        | Expr::ScatterAdd1D(a, b, c) => {
            (a as nat) < bound && (b as nat) < bound && (c as nat) < bound
        },
    
        Expr::ScatterAdd2D(a, b, c, d, e_idx) => {
            (a as nat) < bound
                && (b as nat) < bound
                && (c as nat) < bound
                && (d as nat) < bound
                && (e_idx as nat) < bound
        },
    }
}
// verus/src/ir.rs:L161
pub open spec fn spec_well_scoped_kernel(k: Kernel) -> bool
{
    k.param_ranks@.len() == k.n_params as nat
    && (k.ret_reg as nat) < (k.n_params as nat) + k.stmts@.len()
    && forall|i: int|
        0 <= i < k.stmts@.len() ==> {
            let st = #[trigger] k.stmts@[i];
            (st.dst as int) == (k.n_params as int) + i
                && spec_expr_scoped(st.rhs, ((k.n_params as int) + i) as nat)
        }
}
```
</details>

#### `build_bb_lbeta_normal_mult`
23: `bb_lbeta_normal_mult(beta, b0, kstat, betamask)`

- **Guarantee:** Proved spec · **Source:** `verus/src/kernels.rs:L930`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_all_verified_kernels`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_all_verified_kernels`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn build_bb_lbeta_normal_mult() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id == KID_BB_LBETA_NORMAL_MULT,
        k.n_params == 4,
        k.ret_rank == Rank::Scalar,
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L443
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
// verus/src/ir.rs:L176
pub open spec fn spec_ad_safe_expr(e: Expr) -> bool
{
    match e {
        Expr::Exp(_) => false,
        Expr::Const(c) => spec_const_ok(c),
        _ => true,
    }
}
// verus/src/ir.rs:L184
pub open spec fn spec_ad_safe_kernel(k: Kernel) -> bool
{
    forall|i: int| 0 <= i < k.stmts@.len() ==> spec_ad_safe_expr((#[trigger] k.stmts@[i]).rhs)
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// verus/src/ir.rs:L103
pub open spec fn spec_expr_scoped(e: Expr, bound: nat) -> bool
{
    match e {
        Expr::Const(c) => spec_const_ok(c),
        Expr::Var(a)
        | Expr::Neg(a)
        | Expr::Abs(a)
        | Expr::Square(a)
        | Expr::Exp(a)
        | Expr::ClippedExp(a)
        | Expr::DoubleWhereSqrt(a)
        | Expr::PosLog(a)
        | Expr::ZerosLike(a)
        | Expr::OnesLike(a)
        | Expr::Not(a)
        | Expr::SumAll(a)
        | Expr::SumLast(a)
        | Expr::ExpandLast(a) => (a as nat) < bound,
    
        Expr::SafeLog(a, b)
        | Expr::SafeLog1p(a, b)
        | Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Max(a, b)
        | Expr::Min(a, b)
        | Expr::Gt(a, b)
        | Expr::Ge(a, b)
        | Expr::Lt(a, b)
        | Expr::Le(a, b)
        | Expr::Eq(a, b)
        | Expr::Ne(a, b)
        | Expr::And(a, b)
        | Expr::Or(a, b)
        | Expr::MatMul(a, b)
        | Expr::EinsumQuad(a, b)
        | Expr::Concat0(a, b)
        | Expr::SliceHead(a, b)
        | Expr::Gather1D(a, b) => (a as nat) < bound && (b as nat) < bound,
    
        Expr::SafeDiv(a, b, c)
        | Expr::Where(a, b, c)
        | Expr::Clip(a, b, c)
        | Expr::Reshape2D(a, b, c)
        | Expr::ScatterAdd1D(a, b, c) => {
            (a as nat) < bound && (b as nat) < bound && (c as nat) < bound
        },
    
        Expr::ScatterAdd2D(a, b, c, d, e_idx) => {
            (a as nat) < bound
                && (b as nat) < bound
                && (c as nat) < bound
                && (d as nat) < bound
                && (e_idx as nat) < bound
        },
    }
}
// verus/src/ir.rs:L161
pub open spec fn spec_well_scoped_kernel(k: Kernel) -> bool
{
    k.param_ranks@.len() == k.n_params as nat
    && (k.ret_reg as nat) < (k.n_params as nat) + k.stmts@.len()
    && forall|i: int|
        0 <= i < k.stmts@.len() ==> {
            let st = #[trigger] k.stmts@[i];
            (st.dst as int) == (k.n_params as int) + i
                && spec_expr_scoped(st.rhs, ((k.n_params as int) + i) as nat)
        }
}
```
</details>

#### `build_bb_lbeta_normal_add_reduced`
24: `bb_lbeta_normal_add_reduced(beta, b0)`

- **Guarantee:** Proved spec · **Source:** `verus/src/kernels.rs:L962`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_all_verified_kernels`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_all_verified_kernels`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn build_bb_lbeta_normal_add_reduced() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id == KID_BB_LBETA_NORMAL_ADD_REDUCED,
        k.n_params == 2,
        k.ret_rank == Rank::Scalar,
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L443
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
// verus/src/ir.rs:L176
pub open spec fn spec_ad_safe_expr(e: Expr) -> bool
{
    match e {
        Expr::Exp(_) => false,
        Expr::Const(c) => spec_const_ok(c),
        _ => true,
    }
}
// verus/src/ir.rs:L184
pub open spec fn spec_ad_safe_kernel(k: Kernel) -> bool
{
    forall|i: int| 0 <= i < k.stmts@.len() ==> spec_ad_safe_expr((#[trigger] k.stmts@[i]).rhs)
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// verus/src/ir.rs:L103
pub open spec fn spec_expr_scoped(e: Expr, bound: nat) -> bool
{
    match e {
        Expr::Const(c) => spec_const_ok(c),
        Expr::Var(a)
        | Expr::Neg(a)
        | Expr::Abs(a)
        | Expr::Square(a)
        | Expr::Exp(a)
        | Expr::ClippedExp(a)
        | Expr::DoubleWhereSqrt(a)
        | Expr::PosLog(a)
        | Expr::ZerosLike(a)
        | Expr::OnesLike(a)
        | Expr::Not(a)
        | Expr::SumAll(a)
        | Expr::SumLast(a)
        | Expr::ExpandLast(a) => (a as nat) < bound,
    
        Expr::SafeLog(a, b)
        | Expr::SafeLog1p(a, b)
        | Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Max(a, b)
        | Expr::Min(a, b)
        | Expr::Gt(a, b)
        | Expr::Ge(a, b)
        | Expr::Lt(a, b)
        | Expr::Le(a, b)
        | Expr::Eq(a, b)
        | Expr::Ne(a, b)
        | Expr::And(a, b)
        | Expr::Or(a, b)
        | Expr::MatMul(a, b)
        | Expr::EinsumQuad(a, b)
        | Expr::Concat0(a, b)
        | Expr::SliceHead(a, b)
        | Expr::Gather1D(a, b) => (a as nat) < bound && (b as nat) < bound,
    
        Expr::SafeDiv(a, b, c)
        | Expr::Where(a, b, c)
        | Expr::Clip(a, b, c)
        | Expr::Reshape2D(a, b, c)
        | Expr::ScatterAdd1D(a, b, c) => {
            (a as nat) < bound && (b as nat) < bound && (c as nat) < bound
        },
    
        Expr::ScatterAdd2D(a, b, c, d, e_idx) => {
            (a as nat) < bound
                && (b as nat) < bound
                && (c as nat) < bound
                && (d as nat) < bound
                && (e_idx as nat) < bound
        },
    }
}
// verus/src/ir.rs:L161
pub open spec fn spec_well_scoped_kernel(k: Kernel) -> bool
{
    k.param_ranks@.len() == k.n_params as nat
    && (k.ret_reg as nat) < (k.n_params as nat) + k.stmts@.len()
    && forall|i: int|
        0 <= i < k.stmts@.len() ==> {
            let st = #[trigger] k.stmts@[i];
            (st.dst as int) == (k.n_params as int) + i
                && spec_expr_scoped(st.rhs, ((k.n_params as int) + i) as nat)
        }
}
```
</details>

#### `build_global_impacts_x0`
25: `global_impacts_x0(cov_t_systs, cw_s)`

- **Guarantee:** Proved spec · **Source:** `verus/src/kernels.rs:L989`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_all_verified_kernels`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_all_verified_kernels`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn build_global_impacts_x0() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id == KID_GLOBAL_IMPACTS_X0,
        k.n_params == 2,
        k.ret_rank == Rank::Mat2D,
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L443
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
// verus/src/ir.rs:L176
pub open spec fn spec_ad_safe_expr(e: Expr) -> bool
{
    match e {
        Expr::Exp(_) => false,
        Expr::Const(c) => spec_const_ok(c),
        _ => true,
    }
}
// verus/src/ir.rs:L184
pub open spec fn spec_ad_safe_kernel(k: Kernel) -> bool
{
    forall|i: int| 0 <= i < k.stmts@.len() ==> spec_ad_safe_expr((#[trigger] k.stmts@[i]).rhs)
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// verus/src/ir.rs:L103
pub open spec fn spec_expr_scoped(e: Expr, bound: nat) -> bool
{
    match e {
        Expr::Const(c) => spec_const_ok(c),
        Expr::Var(a)
        | Expr::Neg(a)
        | Expr::Abs(a)
        | Expr::Square(a)
        | Expr::Exp(a)
        | Expr::ClippedExp(a)
        | Expr::DoubleWhereSqrt(a)
        | Expr::PosLog(a)
        | Expr::ZerosLike(a)
        | Expr::OnesLike(a)
        | Expr::Not(a)
        | Expr::SumAll(a)
        | Expr::SumLast(a)
        | Expr::ExpandLast(a) => (a as nat) < bound,
    
        Expr::SafeLog(a, b)
        | Expr::SafeLog1p(a, b)
        | Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Max(a, b)
        | Expr::Min(a, b)
        | Expr::Gt(a, b)
        | Expr::Ge(a, b)
        | Expr::Lt(a, b)
        | Expr::Le(a, b)
        | Expr::Eq(a, b)
        | Expr::Ne(a, b)
        | Expr::And(a, b)
        | Expr::Or(a, b)
        | Expr::MatMul(a, b)
        | Expr::EinsumQuad(a, b)
        | Expr::Concat0(a, b)
        | Expr::SliceHead(a, b)
        | Expr::Gather1D(a, b) => (a as nat) < bound && (b as nat) < bound,
    
        Expr::SafeDiv(a, b, c)
        | Expr::Where(a, b, c)
        | Expr::Clip(a, b, c)
        | Expr::Reshape2D(a, b, c)
        | Expr::ScatterAdd1D(a, b, c) => {
            (a as nat) < bound && (b as nat) < bound && (c as nat) < bound
        },
    
        Expr::ScatterAdd2D(a, b, c, d, e_idx) => {
            (a as nat) < bound
                && (b as nat) < bound
                && (c as nat) < bound
                && (d as nat) < bound
                && (e_idx as nat) < bound
        },
    }
}
// verus/src/ir.rs:L161
pub open spec fn spec_well_scoped_kernel(k: Kernel) -> bool
{
    k.param_ranks@.len() == k.n_params as nat
    && (k.ret_reg as nat) < (k.n_params as nat) + k.stmts@.len()
    && forall|i: int|
        0 <= i < k.stmts@.len() ==> {
            let st = #[trigger] k.stmts@[i];
            (st.dst as int) == (k.n_params as int) + i
                && spec_expr_scoped(st.rhs, ((k.n_params as int) + i) as nat)
        }
}
```
</details>

#### `build_global_impacts_data_stat_rem`
26: `global_impacts_data_stat_rem(var_tot, cov_t, cw, var_bb)`

- **Guarantee:** Proved spec · **Source:** `verus/src/kernels.rs:L1008`
- **Floating-point math:** Accuracy checked by differential tests against the original code.
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_all_verified_kernels`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_all_verified_kernels`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn build_global_impacts_data_stat_rem() -> (k: Kernel)
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id == KID_GLOBAL_IMPACTS_DATA_STAT_REM,
        k.n_params == 4,
        k.ret_rank == Rank::Vec1D,
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L443
pub open spec fn len(&self) -> nat
{
    self.reg_ranks@.len()
}
// verus/src/ir.rs:L176
pub open spec fn spec_ad_safe_expr(e: Expr) -> bool
{
    match e {
        Expr::Exp(_) => false,
        Expr::Const(c) => spec_const_ok(c),
        _ => true,
    }
}
// verus/src/ir.rs:L184
pub open spec fn spec_ad_safe_kernel(k: Kernel) -> bool
{
    forall|i: int| 0 <= i < k.stmts@.len() ==> spec_ad_safe_expr((#[trigger] k.stmts@[i]).rhs)
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// verus/src/ir.rs:L103
pub open spec fn spec_expr_scoped(e: Expr, bound: nat) -> bool
{
    match e {
        Expr::Const(c) => spec_const_ok(c),
        Expr::Var(a)
        | Expr::Neg(a)
        | Expr::Abs(a)
        | Expr::Square(a)
        | Expr::Exp(a)
        | Expr::ClippedExp(a)
        | Expr::DoubleWhereSqrt(a)
        | Expr::PosLog(a)
        | Expr::ZerosLike(a)
        | Expr::OnesLike(a)
        | Expr::Not(a)
        | Expr::SumAll(a)
        | Expr::SumLast(a)
        | Expr::ExpandLast(a) => (a as nat) < bound,
    
        Expr::SafeLog(a, b)
        | Expr::SafeLog1p(a, b)
        | Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Max(a, b)
        | Expr::Min(a, b)
        | Expr::Gt(a, b)
        | Expr::Ge(a, b)
        | Expr::Lt(a, b)
        | Expr::Le(a, b)
        | Expr::Eq(a, b)
        | Expr::Ne(a, b)
        | Expr::And(a, b)
        | Expr::Or(a, b)
        | Expr::MatMul(a, b)
        | Expr::EinsumQuad(a, b)
        | Expr::Concat0(a, b)
        | Expr::SliceHead(a, b)
        | Expr::Gather1D(a, b) => (a as nat) < bound && (b as nat) < bound,
    
        Expr::SafeDiv(a, b, c)
        | Expr::Where(a, b, c)
        | Expr::Clip(a, b, c)
        | Expr::Reshape2D(a, b, c)
        | Expr::ScatterAdd1D(a, b, c) => {
            (a as nat) < bound && (b as nat) < bound && (c as nat) < bound
        },
    
        Expr::ScatterAdd2D(a, b, c, d, e_idx) => {
            (a as nat) < bound
                && (b as nat) < bound
                && (c as nat) < bound
                && (d as nat) < bound
                && (e_idx as nat) < bound
        },
    }
}
// verus/src/ir.rs:L161
pub open spec fn spec_well_scoped_kernel(k: Kernel) -> bool
{
    k.param_ranks@.len() == k.n_params as nat
    && (k.ret_reg as nat) < (k.n_params as nat) + k.stmts@.len()
    && forall|i: int|
        0 <= i < k.stmts@.len() ==> {
            let st = #[trigger] k.stmts@[i];
            (st.dst as int) == (k.n_params as int) + i
                && spec_expr_scoped(st.rhs, ((k.n_params as int) + i) as nat)
        }
}
```
</details>

</details>
