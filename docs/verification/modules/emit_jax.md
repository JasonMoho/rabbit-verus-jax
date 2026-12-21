[← Back to Verification Summary](../README.md) · [Maintainer Internals](../internals.md)

# JAX Code Generator (Internal)

*Source:* `verus/src/emit_jax.rs`

> Verus-verified 1-to-1 AST pretty-printer from the Verus-verified

**Status:** `430 / 433` Rust lines verified (99.3%) · `2` public function(s) · `0` skipped proofs.

| Function | What It Does | Guarantee |
| :--- | :--- | :--- |
| [`emit_module`](#emit_module) | Panic-free JAX module emitter for all 28 Verus-verified Rabbit kernels. | Bounds & overflow safe |
| [`emit_dispatch_module`](#emit_dispatch_module) | Deterministic emitter for `_verified_dispatch.py`. | Bounds & overflow safe |

### `emit_module`
Verified panic-free JAX module emitter for all 28 Verus-verified Rabbit kernels.

- **Guarantee:** Bounds & overflow safe · **Source:** `verus/src/emit_jax.rs:L353` · **Called from:** `CLI `main()` (`verus/src/main.rs`)`
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `main`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `main`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn emit_module(kernels: &Vec<Kernel>) -> (out: Vec<u8>)
    requires
        forall|i: int| 0 <= i < kernels@.len() ==> {
            let k = #[trigger] kernels@[i];
            spec_well_scoped_kernel(k)
                && spec_ad_safe_kernel(k)
                && k.name_id < 28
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
// verus/src/kernels.rs:L1074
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
    else if name_id == KID_STUDENT_T_CONSTRAINT_NLL { 4 }
    else { 0 }
}
// ... +1 more helper specs
```
</details>

### `emit_dispatch_module`
Verified deterministic emitter for `_verified_dispatch.py`.

- **Guarantee:** Bounds & overflow safe · **Source:** `verus/src/emit_jax.rs:L457` · **Called from:** `CLI `main()` (`verus/src/main.rs`)`
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `main`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `main`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn emit_dispatch_module() -> (out: Vec<u8>)
```
</details>
