[← Back to Verification Summary](../README.md) · [Maintainer Internals](../internals.md)

# Formula IR (Internal)

*Source:* `verus/src/ir.rs`

> Typed expression IR for verified Rabbit likelihood, morphing, and Barlow-Beeston kernels.

**Status:** `777 / 778` Rust lines verified (99.9%) · `3` public function(s) · `0` skipped proofs.

| Function | What It Does | Guarantee |
| :--- | :--- | :--- |
| [`KernelBuilder::zeros_like`](#kernelbuilderzeros_like) | *(no summary comment yet)* | Proved spec |
| [`KernelBuilder::ones_like`](#kernelbuilderones_like) | *(no summary comment yet)* | Proved spec |
| [`KernelBuilder::where_`](#kernelbuilderwhere_) | *(no summary comment yet)* | Proved spec |

### `KernelBuilder::zeros_like`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L594` · **Called from:** `rabbit_jax/_verified_kernels.py`, `rabbit_jax/bbstat.py`, `rabbit_jax/constraints.py`
- **Tested by:** `tests/test_verus_jax_codegen.py::test_all_27_verified_kernels_jit_and_ad_edge_cases`, tests/test_verus_jax_codegen.py::test_all_27_verified_kernels_jit_and_ad_edge_cases *(via `bb_lbeta_normal_mult`)*, tests/test_verus_jax_codegen.py::test_all_27_verified_kernels_jit_and_ad_edge_cases *(via `bb_profile_chisq_normal_mult_full`)*, tests/fuzz_rabbit_adversarial.py::test_adversarial_ieee754_verus_kernel_ad_safety *(via `bb_profile_poisson_normal_mult_full`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn zeros_like(&mut self, a: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000, old(self).has(a),
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        final(self).reg_ranks@ == old(self).reg_ranks@.push(a.rank), r.rank == a.rank, final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

### `KernelBuilder::ones_like`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L601` · **Called from:** `rabbit_jax/_verified_kernels.py`, `rabbit_jax/bbstat.py`, `rabbit_jax/fitter.py`
- **Tested by:** tests/test_verus_jax_codegen.py::test_all_27_verified_kernels_jit_and_ad_edge_cases *(via `bb_profile_poisson_normal_add_lite`)*, tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_bb_profile_poisson_normal_add_lite`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_bb_profile_poisson_normal_add_lite`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn ones_like(&mut self, a: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000, old(self).has(a),
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        final(self).reg_ranks@ == old(self).reg_ranks@.push(a.rank), r.rank == a.rank, final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

### `KernelBuilder::where_`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L715` · **Called from:** `tools/verus_audit.py`
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_bb_lbeta_normal_mult`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_bb_lbeta_normal_mult`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn where_(&mut self, c: Reg, t: Reg, f: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000, old(self).has(c), old(self).has(t), old(self).has(f),
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        Some(r.rank) == spec_broadcast_rank3(c.rank, t.rank, f.rank),
        final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

<details><summary>Internal module helpers (35 functions)</summary>

#### `broadcast_rank`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L390`
- **Tested by:** tests/test_rabbit_dropin.py::test_dropin_rabbit_python_imports_zero_tensorflow *(via `centred_barrier -> clip`)*, tests/test_verus_jax_codegen.py::test_all_27_verified_kernels_jit_and_ad_edge_cases *(via `expected_norm_dense_log_normal -> clip`)*, tests/test_verus_jax_codegen.py::test_all_27_verified_kernels_jit_and_ad_edge_cases *(via `expected_norm_sparse_log_normal -> clip`)*, tests/test_verus_jax_codegen.py::test_all_27_verified_kernels_jit_and_ad_edge_cases *(via `rabbit_half_mthetaalpha -> clip`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn broadcast_rank(r1: Rank, r2: Rank) -> (res: Rank)
    ensures
        Some(res) == spec_broadcast_rank(r1, r2),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
```
</details>

#### `KernelBuilder::new`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L451`
- **Tested by:** *covered by downstream integration tests (no direct unit test match)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn new(name_id: usize, param_ranks: Vec<Rank>) -> (b: Self)
    requires
        param_ranks@.len() < 1000,
    ensures
        b.wf(),
        b.name_id == name_id,
        b.n_params == param_ranks@.len(),
        b.reg_ranks@ == param_ranks@,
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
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
// ... +2 more helper specs
```
</details>

#### `KernelBuilder::param`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L483`
- **Tested by:** `tests/test_issue1_constrained_external.py::test_trust_constr_skips_dense_hessian_with_no_hessian_no_edm`, tests/test_issue1_constrained_external.py::test_trust_constr_skips_dense_hessian_with_no_hessian_no_edm *(via `compute`)*, tests/test_issue1_constrained_external.py::test_external_callback_constrained_cli_hdf5_minimizer_record_and_two_pass *(via `compute_batched`)*, tests/test_rabbit_dropin.py::test_dropin_rabbit_python_imports_zero_tensorflow *(via `load_model`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn param(&self, idx: usize) -> (r: Reg)
    requires
        self.wf(),
        (idx as nat) < self.n_params as nat,
    ensures
        r.id == idx,
        r.rank == self.reg_ranks@[idx as int],
        self.has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::c`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L543`
- **Tested by:** *covered by downstream integration tests (no direct unit test match)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn c(&mut self, val: ConstVal) -> (r: Reg)
    requires
        old(self).wf(),
        old(self).len() < 10000,
        spec_const_ok(val),
    ensures
        final(self).wf(),
        final(self).name_id == old(self).name_id,
        final(self).n_params == old(self).n_params,
        final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Scalar),
        r.rank == Rank::Scalar,
        final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::neg`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L559`
- **Tested by:** *covered by downstream integration tests (no direct unit test match)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn neg(&mut self, a: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000, old(self).has(a),
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        final(self).reg_ranks@ == old(self).reg_ranks@.push(a.rank), r.rank == a.rank, final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::abs`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L566`
- **Tested by:** *covered by downstream integration tests (no direct unit test match)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn abs(&mut self, a: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000, old(self).has(a),
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        final(self).reg_ranks@ == old(self).reg_ranks@.push(a.rank), r.rank == a.rank, final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::sq`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L573`
- **Tested by:** *covered by downstream integration tests (no direct unit test match)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn sq(&mut self, a: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000, old(self).has(a),
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        final(self).reg_ranks@ == old(self).reg_ranks@.push(a.rank), r.rank == a.rank, final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::clipped_exp`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L580`
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_expected_norm_dense_log_normal`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_expected_norm_dense_log_normal`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn clipped_exp(&mut self, a: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000, old(self).has(a),
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        final(self).reg_ranks@ == old(self).reg_ranks@.push(a.rank), r.rank == a.rank, final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::sqrt_safe`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L587`
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_global_impacts_data_stat_rem`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_global_impacts_data_stat_rem`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn sqrt_safe(&mut self, a: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000, old(self).has(a),
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        final(self).reg_ranks@ == old(self).reg_ranks@.push(a.rank), r.rank == a.rank, final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::not_`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L608`
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_poisson_saturated_nll`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_poisson_saturated_nll`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn not_(&mut self, a: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000, old(self).has(a),
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        final(self).reg_ranks@ == old(self).reg_ranks@.push(a.rank), r.rank == a.rank, final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::add`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L615`
- **Tested by:** *covered by downstream integration tests (no direct unit test match)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn add(&mut self, a: Reg, b: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000, old(self).has(a), old(self).has(b),
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        Some(r.rank) == spec_broadcast_rank(a.rank, b.rank),
        final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::sub`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L623`
- **Tested by:** *covered by downstream integration tests (no direct unit test match)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn sub(&mut self, a: Reg, b: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000, old(self).has(a), old(self).has(b),
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        Some(r.rank) == spec_broadcast_rank(a.rank, b.rank),
        final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::mul`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L631`
- **Tested by:** *covered by downstream integration tests (no direct unit test match)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn mul(&mut self, a: Reg, b: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000, old(self).has(a), old(self).has(b),
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        Some(r.rank) == spec_broadcast_rank(a.rank, b.rank),
        final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::div`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L639`
- **Tested by:** *covered by downstream integration tests (no direct unit test match)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn div(&mut self, a: Reg, b: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000, old(self).has(a), old(self).has(b),
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        Some(r.rank) == spec_broadcast_rank(a.rank, b.rank),
        final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::max`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L647`
- **Tested by:** *covered by downstream integration tests (no direct unit test match)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn max(&mut self, a: Reg, b: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000, old(self).has(a), old(self).has(b),
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        Some(r.rank) == spec_broadcast_rank(a.rank, b.rank),
        final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::gt`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L655`
- **Tested by:** *covered by downstream integration tests (no direct unit test match)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn gt(&mut self, a: Reg, b: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000, old(self).has(a), old(self).has(b),
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        Some(r.rank) == spec_broadcast_rank(a.rank, b.rank),
        final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::lt`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L663`
- **Tested by:** *covered by downstream integration tests (no direct unit test match)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn lt(&mut self, a: Reg, b: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000, old(self).has(a), old(self).has(b),
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        Some(r.rank) == spec_broadcast_rank(a.rank, b.rank),
        final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::eq_`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L671`
- **Tested by:** *covered by downstream integration tests (no direct unit test match)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn eq_(&mut self, a: Reg, b: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000, old(self).has(a), old(self).has(b),
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        Some(r.rank) == spec_broadcast_rank(a.rank, b.rank),
        final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::ne_`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L679`
- **Tested by:** *covered by downstream integration tests (no direct unit test match)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn ne_(&mut self, a: Reg, b: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000, old(self).has(a), old(self).has(b),
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        Some(r.rank) == spec_broadcast_rank(a.rank, b.rank),
        final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::safe_log`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L687`
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_bb_lbeta_gamma_reduced`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_bb_lbeta_gamma_reduced`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn safe_log(&mut self, a: Reg, g: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000, old(self).has(a), old(self).has(g),
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        Some(r.rank) == spec_broadcast_rank(a.rank, g.rank),
        final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::safe_log1p`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L695`
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_student_t_constraint_nll`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_student_t_constraint_nll`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn safe_log1p(&mut self, a: Reg, g: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000, old(self).has(a), old(self).has(g),
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        Some(r.rank) == spec_broadcast_rank(a.rank, g.rank),
        final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::safe_div`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L703`
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_bb_profile_poisson_normal_add_full`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_bb_profile_poisson_normal_add_full`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn safe_div(&mut self, a: Reg, b: Reg, g: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000, old(self).has(a), old(self).has(b), old(self).has(g),
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        Some(r.rank) == spec_broadcast_rank3(a.rank, b.rank, g.rank),
        final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::clip`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L727`
- **Tested by:** tests/test_rabbit_dropin.py::test_dropin_rabbit_python_imports_zero_tensorflow *(via `centred_barrier`)*, tests/test_verus_jax_codegen.py::test_all_27_verified_kernels_jit_and_ad_edge_cases *(via `expected_norm_dense_log_normal`)*, tests/test_verus_jax_codegen.py::test_all_27_verified_kernels_jit_and_ad_edge_cases *(via `expected_norm_sparse_log_normal`)*, tests/test_verus_jax_codegen.py::test_all_27_verified_kernels_jit_and_ad_edge_cases *(via `rabbit_half_mthetaalpha`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn clip(&mut self, x: Reg, lo: Reg, hi: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000, old(self).has(x), old(self).has(lo), old(self).has(hi),
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        Some(r.rank) == spec_broadcast_rank3(x.rank, lo.rank, hi.rank),
        final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::matmul_mv`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L739`
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_expected_norm_dense_log_normal`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_expected_norm_dense_log_normal`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn matmul_mv(&mut self, m: Reg, v: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000,
        old(self).has(m), old(self).has(v),
        m.rank == Rank::Mat2D, v.rank == Rank::Vec1D,
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Vec1D), r.rank == Rank::Vec1D, final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::einsum_quad`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L749`
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_covariance_nll`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_covariance_nll`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn einsum_quad(&mut self, v: Reg, m: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000,
        old(self).has(v), old(self).has(m),
        v.rank == Rank::Vec1D, m.rank == Rank::Mat2D,
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Scalar), r.rank == Rank::Scalar, final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::sum_all`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L759`
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_bb_lbeta_gamma_reduced`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_bb_lbeta_gamma_reduced`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn sum_all(&mut self, a: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000, old(self).has(a),
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Scalar), r.rank == Rank::Scalar, final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::sum_last_2d`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L766`
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_bb_profile_chisq_normal_add_full`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_bb_profile_chisq_normal_add_full`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn sum_last_2d(&mut self, a: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000, old(self).has(a), a.rank == Rank::Mat2D,
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Vec1D), r.rank == Rank::Vec1D, final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::concat0`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L773`
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_rabbit_half_mthetaalpha`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_rabbit_half_mthetaalpha`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn concat0(&mut self, a: Reg, b: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000,
        old(self).has(a), old(self).has(b),
        a.rank == Rank::Vec1D, b.rank == Rank::Vec1D,
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Vec1D), r.rank == Rank::Vec1D, final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::expand_last_1d`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L783`
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_bb_profile_chisq_normal_add_full`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_bb_profile_chisq_normal_add_full`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn expand_last_1d(&mut self, a: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000, old(self).has(a), a.rank == Rank::Vec1D,
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Mat2D), r.rank == Rank::Mat2D, final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::reshape2d`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L790`
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_expected_norm_dense_log_normal`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_expected_norm_dense_log_normal`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn reshape2d(&mut self, x: Reg, nb: Reg, np: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000,
        old(self).has(x), old(self).has(nb), old(self).has(np),
        x.rank == Rank::Vec1D, nb.rank == Rank::Scalar, np.rank == Rank::Scalar,
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Mat2D), r.rank == Rank::Mat2D, final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::slice_head_2d`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L800`
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_expected_norm_dense_log_normal`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_expected_norm_dense_log_normal`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn slice_head_2d(&mut self, x: Reg, nb: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000,
        old(self).has(x), old(self).has(nb),
        x.rank == Rank::Mat2D, nb.rank == Rank::Scalar,
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Mat2D), r.rank == Rank::Mat2D, final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::gather1d`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L810`
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_expected_norm_sparse_log_normal`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_expected_norm_sparse_log_normal`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn gather1d(&mut self, v: Reg, idx: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000,
        old(self).has(v), old(self).has(idx),
        v.rank == Rank::Vec1D, idx.rank == Rank::Vec1D,
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Vec1D), r.rank == Rank::Vec1D, final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::scatter_add1d`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L820`
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_expected_norm_sparse_log_normal`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_expected_norm_sparse_log_normal`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn scatter_add1d(&mut self, len_r: Reg, idx: Reg, vals: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000,
        old(self).has(len_r), old(self).has(idx), old(self).has(vals),
        len_r.rank == Rank::Scalar, idx.rank == Rank::Vec1D, vals.rank == Rank::Vec1D,
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Vec1D), r.rank == Rank::Vec1D, final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::scatter_add2d`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L830`
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_expected_norm_sparse_log_normal`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_expected_norm_sparse_log_normal`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn scatter_add2d(&mut self, rows: Reg, cols: Reg, ri: Reg, ci: Reg, vals: Reg) -> (r: Reg)
    requires
        old(self).wf(), old(self).len() < 10000,
        old(self).has(rows), old(self).has(cols), old(self).has(ri), old(self).has(ci), old(self).has(vals),
        rows.rank == Rank::Scalar, cols.rank == Rank::Scalar,
        ri.rank == Rank::Vec1D, ci.rank == Rank::Vec1D, vals.rank == Rank::Vec1D,
    ensures
        final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
        final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Mat2D), r.rank == Rank::Mat2D, final(self).has(r),
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// verus/src/ir.rs:L96
pub open spec fn spec_const_ok(c: ConstVal) -> bool
{
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}
// ... +3 more helper specs
```
</details>

#### `KernelBuilder::finish`
*No summary comment yet — add a 1-sentence `///` doc comment.*

- **Guarantee:** Proved spec · **Source:** `verus/src/ir.rs:L841`
- **Tested by:** tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts *(via `build_bb_lbeta_gamma_reduced`)*, tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback *(via `build_bb_lbeta_gamma_reduced`)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn finish(self, ret: Reg, expected_rank: Rank) -> (k: Kernel)
    requires
        self.wf(),
        self.has(ret),
        ret.rank == expected_rank,
    ensures
        spec_well_scoped_kernel(k),
        spec_ad_safe_kernel(k),
        k.name_id == self.name_id,
        k.n_params == self.n_params,
        k.ret_reg == ret.id,
        k.ret_rank == expected_rank,
```
**Helper specifications used above:**
```rust
// verus/src/ir.rs:L447
pub open spec fn has(&self, r: Reg) -> bool
{
    (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
}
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
// verus/src/ir.rs:L192
pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank>
{
    match (r1, r2) {
        (Rank::Scalar, r) => Some(r),
        (r, Rank::Scalar) => Some(r),
        (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
        (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Mat2D),
        (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Mat2D),
        (Rank::Any, _) => Some(Rank::Any),
        (_, Rank::Any) => Some(Rank::Any),
    }
}
// verus/src/ir.rs:L205
pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank>
{
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}
// ... +5 more helper specs
```
</details>

</details>
