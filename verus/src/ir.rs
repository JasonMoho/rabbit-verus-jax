//! Typed expression IR for verified Rabbit likelihood, morphing, and Barlow-Beeston kernels.

use vstd::prelude::*;

verus! {

/// Exact symbolic constant in the Verus-verified Array-Expression IR.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ConstVal {
    Int(i64),
    Rat(i64, i64),
    HalfLog2Pi,
    Log2Pi,
    MinPos1e300,
    TaylorThresh1e4,
    ExpClip500,
    NegExpClip500,
    Floor1e10,
    Floor1e8,
    Floor1e6,
}

/// Static tensor rank (`Rank::Any` is polymorphic across 0D/1D/2D arrays).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Rank {
    Scalar,
    Vec1D,
    Mat2D,
    Any,
}

/// Expression node in the Verus-verified SSA Array-Expression IR.
/// Each variant maps 1-to-1 to a trusted JAX/XLA FP64 primitive in `emit_jax.rs`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Expr {
    Const(ConstVal),
    Var(usize),
    Neg(usize),
    Abs(usize),
    Square(usize),
    Exp(usize),
    ClippedExp(usize),
    DoubleWhereSqrt(usize),
    Softplus(usize),
    Tanh(usize),
    Transpose(usize),
    SafeLog(usize, usize),
    SafeLog1p(usize, usize),
    PosLog(usize),
    ZerosLike(usize),
    OnesLike(usize),
    Not(usize),
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    Div(usize, usize),
    SafeDiv(usize, usize, usize),
    Max(usize, usize),
    Min(usize, usize),
    Gt(usize, usize),
    Ge(usize, usize),
    Lt(usize, usize),
    Le(usize, usize),
    Eq(usize, usize),
    Ne(usize, usize),
    And(usize, usize),
    Or(usize, usize),
    Where(usize, usize, usize),
    Clip(usize, usize, usize),
    MatMul(usize, usize),
    EinsumQuad(usize, usize),
    SumAll(usize),
    SumLast(usize),
    AnyLast(usize),
    Diag(usize),
    Concat0(usize, usize),
    ExpandLast(usize),
    ExpandFirst(usize),
    Reshape2D(usize, usize, usize),
    SliceHead(usize, usize),
    Gather1D(usize, usize),
    ScatterAdd1D(usize, usize, usize),
    ScatterAdd2D(usize, usize, usize, usize, usize),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Stmt {
    pub dst: usize,
    pub rhs: Expr,
}

pub struct Kernel {
    pub name_id: usize,
    pub n_params: usize,
    pub param_ranks: Vec<Rank>,
    pub stmts: Vec<Stmt>,
    pub ret_reg: usize,
    pub ret_rank: Rank,
}

// ============================================================================
// Spec 1: Well-Scoped SSA
// ============================================================================

pub open spec fn spec_const_ok(c: ConstVal) -> bool {
    match c {
        ConstVal::Rat(_, d) => d > 0,
        _ => true,
    }
}

pub open spec fn spec_expr_scoped(e: Expr, bound: nat) -> bool {
    match e {
        Expr::Const(c) => spec_const_ok(c),
        Expr::Var(a)
        | Expr::Neg(a)
        | Expr::Abs(a)
        | Expr::Square(a)
        | Expr::Exp(a)
        | Expr::ClippedExp(a)
        | Expr::DoubleWhereSqrt(a)
        | Expr::Softplus(a)
        | Expr::Tanh(a)
        | Expr::Transpose(a)
        | Expr::PosLog(a)
        | Expr::ZerosLike(a)
        | Expr::OnesLike(a)
        | Expr::Not(a)
        | Expr::SumAll(a)
        | Expr::SumLast(a)
        | Expr::AnyLast(a)
        | Expr::Diag(a)
        | Expr::ExpandLast(a)
        | Expr::ExpandFirst(a) => (a as nat) < bound,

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

pub open spec fn spec_well_scoped_kernel(k: Kernel) -> bool {
    k.param_ranks@.len() == k.n_params as nat
        && (k.ret_reg as nat) < (k.n_params as nat) + k.stmts@.len()
        && forall|i: int|
            0 <= i < k.stmts@.len() ==> {
                let st = #[trigger] k.stmts@[i];
                (st.dst as int) == (k.n_params as int) + i
                    && spec_expr_scoped(st.rhs, ((k.n_params as int) + i) as nat)
            }
}

// ============================================================================
// Spec 2: AD & Numerical Safety Guard Invariant
// ============================================================================

pub open spec fn spec_ad_safe_expr(e: Expr) -> bool {
    match e {
        Expr::Exp(_) => false,
        Expr::Const(c) => spec_const_ok(c),
        _ => true,
    }
}

pub open spec fn spec_ad_safe_kernel(k: Kernel) -> bool {
    forall|i: int| 0 <= i < k.stmts@.len() ==> spec_ad_safe_expr((#[trigger] k.stmts@[i]).rhs)
}

// ============================================================================
// Spec 3: Static Rank & Broadcast Soundness
// ============================================================================

pub open spec fn spec_broadcast_rank(r1: Rank, r2: Rank) -> Option<Rank> {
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

pub open spec fn spec_broadcast_rank3(r1: Rank, r2: Rank, r3: Rank) -> Option<Rank> {
    match spec_broadcast_rank(r1, r2) {
        Some(r12) => spec_broadcast_rank(r12, r3),
        None => None,
    }
}

pub open spec fn spec_infer_expr_rank(e: Expr, ranks: Seq<Rank>) -> Option<Rank> {
    match e {
        Expr::Const(_) => Some(Rank::Scalar),
        Expr::Var(a)
        | Expr::Neg(a)
        | Expr::Abs(a)
        | Expr::Square(a)
        | Expr::Exp(a)
        | Expr::ClippedExp(a)
        | Expr::DoubleWhereSqrt(a)
        | Expr::Softplus(a)
        | Expr::Tanh(a)
        | Expr::PosLog(a)
        | Expr::ZerosLike(a)
        | Expr::OnesLike(a)
        | Expr::Not(a) => {
            if (a as int) < ranks.len() { Some(ranks[a as int]) } else { None }
        },
        Expr::Transpose(a) => {
            if (a as int) < ranks.len() {
                match ranks[a as int] {
                    Rank::Mat2D => Some(Rank::Mat2D),
                    Rank::Any => Some(Rank::Any),
                    _ => None,
                }
            } else {
                None
            }
        },
        Expr::SafeLog(a, g) | Expr::SafeLog1p(a, g) => {
            if (a as int) < ranks.len() && (g as int) < ranks.len() {
                spec_broadcast_rank(ranks[a as int], ranks[g as int])
            } else {
                None
            }
        },
        Expr::Add(a, b)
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
        | Expr::Or(a, b) => {
            if (a as int) < ranks.len() && (b as int) < ranks.len() {
                spec_broadcast_rank(ranks[a as int], ranks[b as int])
            } else {
                None
            }
        },
        Expr::SafeDiv(a, b, g) | Expr::Where(a, b, g) | Expr::Clip(a, b, g) => {
            if (a as int) < ranks.len() && (b as int) < ranks.len() && (g as int) < ranks.len() {
                spec_broadcast_rank3(ranks[a as int], ranks[b as int], ranks[g as int])
            } else {
                None
            }
        },
        Expr::MatMul(a, b) => {
            if (a as int) < ranks.len() && (b as int) < ranks.len() {
                match (ranks[a as int], ranks[b as int]) {
                    (Rank::Mat2D, Rank::Vec1D) => Some(Rank::Vec1D),
                    (Rank::Mat2D, Rank::Mat2D) => Some(Rank::Mat2D),
                    (Rank::Any, Rank::Any) => Some(Rank::Any),
                    (Rank::Any, Rank::Vec1D) => Some(Rank::Any),
                    (Rank::Mat2D, Rank::Any) => Some(Rank::Any),
                    _ => None,
                }
            } else {
                None
            }
        },
        Expr::EinsumQuad(r, m) => {
            if (r as int) < ranks.len() && (m as int) < ranks.len() {
                match (ranks[r as int], ranks[m as int]) {
                    (Rank::Vec1D, Rank::Mat2D) => Some(Rank::Scalar),
                    _ => None,
                }
            } else {
                None
            }
        },
        Expr::SumAll(a) => {
            if (a as int) < ranks.len() { Some(Rank::Scalar) } else { None }
        },
        Expr::SumLast(a) | Expr::AnyLast(a) => {
            if (a as int) < ranks.len() {
                match ranks[a as int] {
                    Rank::Mat2D => Some(Rank::Vec1D),
                    Rank::Vec1D => Some(Rank::Scalar),
                    Rank::Any => Some(Rank::Any),
                    Rank::Scalar => None,
                }
            } else {
                None
            }
        },
        Expr::Diag(a) => {
            if (a as int) < ranks.len() {
                match ranks[a as int] {
                    Rank::Vec1D => Some(Rank::Mat2D),
                    Rank::Mat2D => Some(Rank::Vec1D),
                    Rank::Any => Some(Rank::Any),
                    Rank::Scalar => None,
                }
            } else {
                None
            }
        },
        Expr::Concat0(a, b) => {
            if (a as int) < ranks.len() && (b as int) < ranks.len() {
                match (ranks[a as int], ranks[b as int]) {
                    (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
                    _ => None,
                }
            } else {
                None
            }
        },
        Expr::ExpandLast(a) | Expr::ExpandFirst(a) => {
            if (a as int) < ranks.len() {
                match ranks[a as int] {
                    Rank::Vec1D => Some(Rank::Mat2D),
                    Rank::Scalar => Some(Rank::Vec1D),
                    Rank::Any => Some(Rank::Any),
                    Rank::Mat2D => None,
                }
            } else {
                None
            }
        },
        Expr::Reshape2D(x, nb, np) => {
            if (x as int) < ranks.len() && (nb as int) < ranks.len() && (np as int) < ranks.len() {
                match (ranks[x as int], ranks[nb as int], ranks[np as int]) {
                    (Rank::Vec1D, Rank::Scalar, Rank::Scalar) => Some(Rank::Mat2D),
                    _ => None,
                }
            } else {
                None
            }
        },
        Expr::SliceHead(x, nb) => {
            if (x as int) < ranks.len() && (nb as int) < ranks.len() {
                match (ranks[x as int], ranks[nb as int]) {
                    (Rank::Mat2D, Rank::Scalar) => Some(Rank::Mat2D),
                    (Rank::Vec1D, Rank::Scalar) => Some(Rank::Vec1D),
                    _ => None,
                }
            } else {
                None
            }
        },
        Expr::Gather1D(vec, idx) => {
            if (vec as int) < ranks.len() && (idx as int) < ranks.len() {
                match (ranks[vec as int], ranks[idx as int]) {
                    (Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
                    _ => None,
                }
            } else {
                None
            }
        },
        Expr::ScatterAdd1D(len_r, idx, vals) => {
            if (len_r as int) < ranks.len()
                && (idx as int) < ranks.len()
                && (vals as int) < ranks.len()
            {
                match (ranks[len_r as int], ranks[idx as int], ranks[vals as int]) {
                    (Rank::Scalar, Rank::Vec1D, Rank::Vec1D) => Some(Rank::Vec1D),
                    _ => None,
                }
            } else {
                None
            }
        },
        Expr::ScatterAdd2D(rows, cols, r_idx, c_idx, vals) => {
            if (rows as int) < ranks.len()
                && (cols as int) < ranks.len()
                && (r_idx as int) < ranks.len()
                && (c_idx as int) < ranks.len()
                && (vals as int) < ranks.len()
            {
                match (
                    ranks[rows as int],
                    ranks[cols as int],
                    ranks[r_idx as int],
                    ranks[c_idx as int],
                    ranks[vals as int],
                ) {
                    (Rank::Scalar, Rank::Scalar, Rank::Vec1D, Rank::Vec1D, Rank::Vec1D) => {
                        Some(Rank::Mat2D)
                    },
                    _ => None,
                }
            } else {
                None
            }
        },
    }
}

pub fn broadcast_rank(r1: Rank, r2: Rank) -> (res: Rank)
    ensures
        Some(res) == spec_broadcast_rank(r1, r2),
{
    match (r1, r2) {
        (Rank::Scalar, r) => r,
        (r, Rank::Scalar) => r,
        (Rank::Vec1D, Rank::Vec1D) => Rank::Vec1D,
        (Rank::Mat2D, Rank::Mat2D) => Rank::Mat2D,
        (Rank::Vec1D, Rank::Mat2D) => Rank::Mat2D,
        (Rank::Mat2D, Rank::Vec1D) => Rank::Mat2D,
        (Rank::Any, _) => Rank::Any,
        (_, Rank::Any) => Rank::Any,
    }
}

/// Statically typed SSA register handle.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Reg {
    pub id: usize,
    pub rank: Rank,
}

/// Verified SSA builder with O(1) typed combinators.
/// Every combinator verifies scoping, AD-safety, and rank soundness inside `ir.rs`,
/// so kernel builders in `kernels.rs` verify in milliseconds!
pub struct KernelBuilder {
    pub name_id: usize,
    pub n_params: usize,
    pub param_ranks: Vec<Rank>,
    pub stmts: Vec<Stmt>,
    pub reg_ranks: Vec<Rank>,
}

impl KernelBuilder {
    pub closed spec fn wf(&self) -> bool {
        self.param_ranks@.len() == self.n_params as nat
            && self.reg_ranks@.len() == (self.n_params as nat) + self.stmts@.len()
            && (forall|p: int|
                0 <= p < self.n_params as int ==> self.reg_ranks@[p] == self.param_ranks@[p])
            && (forall|i: int|
                0 <= i < self.stmts@.len() ==> {
                    let st = #[trigger] self.stmts@[i];
                    (st.dst as int) == (self.n_params as int) + i
                        && spec_expr_scoped(st.rhs, ((self.n_params as int) + i) as nat)
                        && spec_ad_safe_expr(st.rhs)
                        && spec_infer_expr_rank(
                            st.rhs,
                            self.reg_ranks@.subrange(0, (self.n_params as int) + i),
                        ) == Some(self.reg_ranks@[(self.n_params as int) + i])
                })
    }

    pub open spec fn len(&self) -> nat {
        self.reg_ranks@.len()
    }

    pub open spec fn has(&self, r: Reg) -> bool {
        (r.id as nat) < self.reg_ranks@.len() && self.reg_ranks@[r.id as int] == r.rank
    }

    pub fn new(name_id: usize, param_ranks: Vec<Rank>) -> (b: Self)
        requires
            param_ranks@.len() < 1000,
        ensures
            b.wf(),
            b.name_id == name_id,
            b.n_params == param_ranks@.len(),
            b.reg_ranks@ == param_ranks@,
    {
        let n_params = param_ranks.len();
        let mut reg_ranks: Vec<Rank> = Vec::new();
        let mut i: usize = 0;
        while i < n_params
            invariant
                0 <= i <= n_params,
                n_params == param_ranks@.len(),
                reg_ranks@.len() == i,
                forall|j: int| 0 <= j < i ==> reg_ranks@[j] == param_ranks@[j],
            decreases n_params - i,
        {
            reg_ranks.push(param_ranks[i]);
            i = i + 1;
        }
        KernelBuilder {
            name_id,
            n_params,
            param_ranks,
            stmts: Vec::new(),
            reg_ranks,
        }
    }

    pub fn param(&self, idx: usize) -> (r: Reg)
        requires
            self.wf(),
            (idx as nat) < self.n_params as nat,
        ensures
            r.id == idx,
            r.rank == self.reg_ranks@[idx as int],
            self.has(r),
    {
        Reg { id: idx, rank: self.reg_ranks[idx] }
    }

    /// Core verified instruction appender (internal to `ir.rs`).
    fn emit_raw(&mut self, rhs: Expr, rk: Rank) -> (reg: Reg)
        requires
            old(self).wf(),
            old(self).reg_ranks@.len() < 10000,
            spec_expr_scoped(rhs, old(self).reg_ranks@.len()),
            spec_ad_safe_expr(rhs),
            spec_infer_expr_rank(rhs, old(self).reg_ranks@) == Some(rk),
        ensures
            final(self).wf(),
            final(self).name_id == old(self).name_id,
            final(self).n_params == old(self).n_params,
            reg.id == old(self).reg_ranks@.len(),
            reg.rank == rk,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(rk),
            final(self).has(reg),
    {
        let dst = self.reg_ranks.len();
        let ghost old_ranks = self.reg_ranks@;
        self.stmts.push(Stmt { dst, rhs });
        self.reg_ranks.push(rk);
        proof {
            assert(self.reg_ranks@.subrange(0, dst as int) =~= old_ranks);
            assert forall|i: int| 0 <= i < self.stmts@.len() implies {
                let st = #[trigger] self.stmts@[i];
                (st.dst as int) == (self.n_params as int) + i
                    && spec_expr_scoped(st.rhs, ((self.n_params as int) + i) as nat)
                    && spec_ad_safe_expr(st.rhs)
                    && spec_infer_expr_rank(
                        st.rhs,
                        self.reg_ranks@.subrange(0, (self.n_params as int) + i),
                    ) == Some(self.reg_ranks@[(self.n_params as int) + i])
            } by {
                if i < old(self).stmts@.len() {
                    let prefix_len = (self.n_params as int) + i;
                    assert(self.reg_ranks@.subrange(0, prefix_len) =~= old_ranks.subrange(0, prefix_len));
                } else {
                    assert(i == old(self).stmts@.len());
                    assert((self.n_params as int) + i == dst as int);
                    assert(self.reg_ranks@.subrange(0, dst as int) =~= old_ranks);
                }
            };
        }
        Reg { id: dst, rank: rk }
    }

    // --- Typed O(1) Combinators (zero spec_infer_expr_rank exposure!) -------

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
    {
        self.emit_raw(Expr::Const(val), Rank::Scalar)
    }

    pub fn neg(&mut self, a: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a),
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(a.rank), r.rank == a.rank, final(self).has(r),
    { self.emit_raw(Expr::Neg(a.id), a.rank) }

    pub fn abs(&mut self, a: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a),
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(a.rank), r.rank == a.rank, final(self).has(r),
    { self.emit_raw(Expr::Abs(a.id), a.rank) }

    pub fn sq(&mut self, a: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a),
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(a.rank), r.rank == a.rank, final(self).has(r),
    { self.emit_raw(Expr::Square(a.id), a.rank) }

    pub fn clipped_exp(&mut self, a: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a),
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(a.rank), r.rank == a.rank, final(self).has(r),
    { self.emit_raw(Expr::ClippedExp(a.id), a.rank) }

    pub fn sqrt_safe(&mut self, a: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a),
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(a.rank), r.rank == a.rank, final(self).has(r),
    { self.emit_raw(Expr::DoubleWhereSqrt(a.id), a.rank) }

    pub fn softplus(&mut self, a: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a),
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(a.rank), r.rank == a.rank, final(self).has(r),
    { self.emit_raw(Expr::Softplus(a.id), a.rank) }

    pub fn tanh(&mut self, a: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a),
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(a.rank), r.rank == a.rank, final(self).has(r),
    { self.emit_raw(Expr::Tanh(a.id), a.rank) }

    pub fn transpose_2d(&mut self, a: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a), a.rank == Rank::Mat2D,
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Mat2D), r.rank == Rank::Mat2D, final(self).has(r),
    { self.emit_raw(Expr::Transpose(a.id), Rank::Mat2D) }

    pub fn zeros_like(&mut self, a: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a),
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(a.rank), r.rank == a.rank, final(self).has(r),
    { self.emit_raw(Expr::ZerosLike(a.id), a.rank) }

    pub fn ones_like(&mut self, a: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a),
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(a.rank), r.rank == a.rank, final(self).has(r),
    { self.emit_raw(Expr::OnesLike(a.id), a.rank) }

    pub fn not_(&mut self, a: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a),
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(a.rank), r.rank == a.rank, final(self).has(r),
    { self.emit_raw(Expr::Not(a.id), a.rank) }

    pub fn add(&mut self, a: Reg, b: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a), old(self).has(b),
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            Some(r.rank) == spec_broadcast_rank(a.rank, b.rank),
            final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
    { let rk = broadcast_rank(a.rank, b.rank); self.emit_raw(Expr::Add(a.id, b.id), rk) }

    pub fn sub(&mut self, a: Reg, b: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a), old(self).has(b),
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            Some(r.rank) == spec_broadcast_rank(a.rank, b.rank),
            final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
    { let rk = broadcast_rank(a.rank, b.rank); self.emit_raw(Expr::Sub(a.id, b.id), rk) }

    pub fn mul(&mut self, a: Reg, b: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a), old(self).has(b),
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            Some(r.rank) == spec_broadcast_rank(a.rank, b.rank),
            final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
    { let rk = broadcast_rank(a.rank, b.rank); self.emit_raw(Expr::Mul(a.id, b.id), rk) }

    pub fn div(&mut self, a: Reg, b: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a), old(self).has(b),
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            Some(r.rank) == spec_broadcast_rank(a.rank, b.rank),
            final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
    { let rk = broadcast_rank(a.rank, b.rank); self.emit_raw(Expr::Div(a.id, b.id), rk) }

    pub fn max(&mut self, a: Reg, b: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a), old(self).has(b),
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            Some(r.rank) == spec_broadcast_rank(a.rank, b.rank),
            final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
    { let rk = broadcast_rank(a.rank, b.rank); self.emit_raw(Expr::Max(a.id, b.id), rk) }

    pub fn min(&mut self, a: Reg, b: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a), old(self).has(b),
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            Some(r.rank) == spec_broadcast_rank(a.rank, b.rank),
            final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
    { let rk = broadcast_rank(a.rank, b.rank); self.emit_raw(Expr::Min(a.id, b.id), rk) }

    pub fn gt(&mut self, a: Reg, b: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a), old(self).has(b),
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            Some(r.rank) == spec_broadcast_rank(a.rank, b.rank),
            final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
    { let rk = broadcast_rank(a.rank, b.rank); self.emit_raw(Expr::Gt(a.id, b.id), rk) }

    pub fn ge(&mut self, a: Reg, b: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a), old(self).has(b),
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            Some(r.rank) == spec_broadcast_rank(a.rank, b.rank),
            final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
    { let rk = broadcast_rank(a.rank, b.rank); self.emit_raw(Expr::Ge(a.id, b.id), rk) }

    pub fn lt(&mut self, a: Reg, b: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a), old(self).has(b),
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            Some(r.rank) == spec_broadcast_rank(a.rank, b.rank),
            final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
    { let rk = broadcast_rank(a.rank, b.rank); self.emit_raw(Expr::Lt(a.id, b.id), rk) }

    pub fn le(&mut self, a: Reg, b: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a), old(self).has(b),
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            Some(r.rank) == spec_broadcast_rank(a.rank, b.rank),
            final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
    { let rk = broadcast_rank(a.rank, b.rank); self.emit_raw(Expr::Le(a.id, b.id), rk) }

    pub fn eq_(&mut self, a: Reg, b: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a), old(self).has(b),
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            Some(r.rank) == spec_broadcast_rank(a.rank, b.rank),
            final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
    { let rk = broadcast_rank(a.rank, b.rank); self.emit_raw(Expr::Eq(a.id, b.id), rk) }

    pub fn ne_(&mut self, a: Reg, b: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a), old(self).has(b),
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            Some(r.rank) == spec_broadcast_rank(a.rank, b.rank),
            final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
    { let rk = broadcast_rank(a.rank, b.rank); self.emit_raw(Expr::Ne(a.id, b.id), rk) }

    pub fn and_(&mut self, a: Reg, b: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a), old(self).has(b),
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            Some(r.rank) == spec_broadcast_rank(a.rank, b.rank),
            final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
    { let rk = broadcast_rank(a.rank, b.rank); self.emit_raw(Expr::And(a.id, b.id), rk) }

    pub fn or_(&mut self, a: Reg, b: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a), old(self).has(b),
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            Some(r.rank) == spec_broadcast_rank(a.rank, b.rank),
            final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
    { let rk = broadcast_rank(a.rank, b.rank); self.emit_raw(Expr::Or(a.id, b.id), rk) }

    pub fn safe_log(&mut self, a: Reg, g: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a), old(self).has(g),
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            Some(r.rank) == spec_broadcast_rank(a.rank, g.rank),
            final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
    { let rk = broadcast_rank(a.rank, g.rank); self.emit_raw(Expr::SafeLog(a.id, g.id), rk) }

    pub fn safe_log1p(&mut self, a: Reg, g: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a), old(self).has(g),
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            Some(r.rank) == spec_broadcast_rank(a.rank, g.rank),
            final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
    { let rk = broadcast_rank(a.rank, g.rank); self.emit_raw(Expr::SafeLog1p(a.id, g.id), rk) }

    pub fn safe_div(&mut self, a: Reg, b: Reg, g: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a), old(self).has(b), old(self).has(g),
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            Some(r.rank) == spec_broadcast_rank3(a.rank, b.rank, g.rank),
            final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
    {
        let r12 = broadcast_rank(a.rank, b.rank);
        let rk = broadcast_rank(r12, g.rank);
        self.emit_raw(Expr::SafeDiv(a.id, b.id, g.id), rk)
    }

    pub fn where_(&mut self, c: Reg, t: Reg, f: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(c), old(self).has(t), old(self).has(f),
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            Some(r.rank) == spec_broadcast_rank3(c.rank, t.rank, f.rank),
            final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
    {
        let r12 = broadcast_rank(c.rank, t.rank);
        let rk = broadcast_rank(r12, f.rank);
        self.emit_raw(Expr::Where(c.id, t.id, f.id), rk)
    }

    pub fn clip(&mut self, x: Reg, lo: Reg, hi: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(x), old(self).has(lo), old(self).has(hi),
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            Some(r.rank) == spec_broadcast_rank3(x.rank, lo.rank, hi.rank),
            final(self).reg_ranks@ == old(self).reg_ranks@.push(r.rank), final(self).has(r),
    {
        let r12 = broadcast_rank(x.rank, lo.rank);
        let rk = broadcast_rank(r12, hi.rank);
        self.emit_raw(Expr::Clip(x.id, lo.id, hi.id), rk)
    }

    pub fn matmul_mv(&mut self, m: Reg, v: Reg) -> (r: Reg)
        requires
            old(self).wf(), old(self).len() < 10000,
            old(self).has(m), old(self).has(v),
            m.rank == Rank::Mat2D, v.rank == Rank::Vec1D,
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Vec1D), r.rank == Rank::Vec1D, final(self).has(r),
    { self.emit_raw(Expr::MatMul(m.id, v.id), Rank::Vec1D) }

    pub fn matmul_mm(&mut self, a: Reg, b: Reg) -> (r: Reg)
        requires
            old(self).wf(), old(self).len() < 10000,
            old(self).has(a), old(self).has(b),
            a.rank == Rank::Mat2D, b.rank == Rank::Mat2D,
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Mat2D), r.rank == Rank::Mat2D, final(self).has(r),
    { self.emit_raw(Expr::MatMul(a.id, b.id), Rank::Mat2D) }

    pub fn matmul_any(&mut self, a: Reg, b: Reg) -> (r: Reg)
        requires
            old(self).wf(), old(self).len() < 10000,
            old(self).has(a), old(self).has(b),
            a.rank == Rank::Any, b.rank == Rank::Any || b.rank == Rank::Vec1D,
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Any), r.rank == Rank::Any, final(self).has(r),
    { self.emit_raw(Expr::MatMul(a.id, b.id), Rank::Any) }

    pub fn diag_1d_to_2d(&mut self, a: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a), a.rank == Rank::Vec1D,
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Mat2D), r.rank == Rank::Mat2D, final(self).has(r),
    { self.emit_raw(Expr::Diag(a.id), Rank::Mat2D) }

    pub fn diag_2d_to_1d(&mut self, a: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a), a.rank == Rank::Mat2D,
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Vec1D), r.rank == Rank::Vec1D, final(self).has(r),
    { self.emit_raw(Expr::Diag(a.id), Rank::Vec1D) }

    pub fn any_last_any(&mut self, a: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a), a.rank == Rank::Any,
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Any), r.rank == Rank::Any, final(self).has(r),
    { self.emit_raw(Expr::AnyLast(a.id), Rank::Any) }

    pub fn einsum_quad(&mut self, v: Reg, m: Reg) -> (r: Reg)
        requires
            old(self).wf(), old(self).len() < 10000,
            old(self).has(v), old(self).has(m),
            v.rank == Rank::Vec1D, m.rank == Rank::Mat2D,
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Scalar), r.rank == Rank::Scalar, final(self).has(r),
    { self.emit_raw(Expr::EinsumQuad(v.id, m.id), Rank::Scalar) }

    pub fn sum_all(&mut self, a: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a),
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Scalar), r.rank == Rank::Scalar, final(self).has(r),
    { self.emit_raw(Expr::SumAll(a.id), Rank::Scalar) }

    pub fn sum_last_2d(&mut self, a: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a), a.rank == Rank::Mat2D,
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Vec1D), r.rank == Rank::Vec1D, final(self).has(r),
    { self.emit_raw(Expr::SumLast(a.id), Rank::Vec1D) }

    pub fn sum_last_any(&mut self, a: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a), a.rank == Rank::Any,
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Any), r.rank == Rank::Any, final(self).has(r),
    { self.emit_raw(Expr::SumLast(a.id), Rank::Any) }

    pub fn concat0(&mut self, a: Reg, b: Reg) -> (r: Reg)
        requires
            old(self).wf(), old(self).len() < 10000,
            old(self).has(a), old(self).has(b),
            a.rank == Rank::Vec1D, b.rank == Rank::Vec1D,
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Vec1D), r.rank == Rank::Vec1D, final(self).has(r),
    { self.emit_raw(Expr::Concat0(a.id, b.id), Rank::Vec1D) }

    pub fn expand_last_1d(&mut self, a: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a), a.rank == Rank::Vec1D,
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Mat2D), r.rank == Rank::Mat2D, final(self).has(r),
    { self.emit_raw(Expr::ExpandLast(a.id), Rank::Mat2D) }

    pub fn expand_first_1d(&mut self, a: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a), a.rank == Rank::Vec1D,
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Mat2D), r.rank == Rank::Mat2D, final(self).has(r),
    { self.emit_raw(Expr::ExpandFirst(a.id), Rank::Mat2D) }

    pub fn expand_last_any(&mut self, a: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a), a.rank == Rank::Any,
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Any), r.rank == Rank::Any, final(self).has(r),
    { self.emit_raw(Expr::ExpandLast(a.id), Rank::Any) }

    pub fn expand_first_any(&mut self, a: Reg) -> (r: Reg)
        requires old(self).wf(), old(self).len() < 10000, old(self).has(a), a.rank == Rank::Any,
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Any), r.rank == Rank::Any, final(self).has(r),
    { self.emit_raw(Expr::ExpandFirst(a.id), Rank::Any) }

    pub fn reshape2d(&mut self, x: Reg, nb: Reg, np: Reg) -> (r: Reg)
        requires
            old(self).wf(), old(self).len() < 10000,
            old(self).has(x), old(self).has(nb), old(self).has(np),
            x.rank == Rank::Vec1D, nb.rank == Rank::Scalar, np.rank == Rank::Scalar,
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Mat2D), r.rank == Rank::Mat2D, final(self).has(r),
    { self.emit_raw(Expr::Reshape2D(x.id, nb.id, np.id), Rank::Mat2D) }

    pub fn slice_head_2d(&mut self, x: Reg, nb: Reg) -> (r: Reg)
        requires
            old(self).wf(), old(self).len() < 10000,
            old(self).has(x), old(self).has(nb),
            x.rank == Rank::Mat2D, nb.rank == Rank::Scalar,
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Mat2D), r.rank == Rank::Mat2D, final(self).has(r),
    { self.emit_raw(Expr::SliceHead(x.id, nb.id), Rank::Mat2D) }

    pub fn gather1d(&mut self, v: Reg, idx: Reg) -> (r: Reg)
        requires
            old(self).wf(), old(self).len() < 10000,
            old(self).has(v), old(self).has(idx),
            v.rank == Rank::Vec1D, idx.rank == Rank::Vec1D,
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Vec1D), r.rank == Rank::Vec1D, final(self).has(r),
    { self.emit_raw(Expr::Gather1D(v.id, idx.id), Rank::Vec1D) }

    pub fn scatter_add1d(&mut self, len_r: Reg, idx: Reg, vals: Reg) -> (r: Reg)
        requires
            old(self).wf(), old(self).len() < 10000,
            old(self).has(len_r), old(self).has(idx), old(self).has(vals),
            len_r.rank == Rank::Scalar, idx.rank == Rank::Vec1D, vals.rank == Rank::Vec1D,
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Vec1D), r.rank == Rank::Vec1D, final(self).has(r),
    { self.emit_raw(Expr::ScatterAdd1D(len_r.id, idx.id, vals.id), Rank::Vec1D) }

    pub fn scatter_add2d(&mut self, rows: Reg, cols: Reg, ri: Reg, ci: Reg, vals: Reg) -> (r: Reg)
        requires
            old(self).wf(), old(self).len() < 10000,
            old(self).has(rows), old(self).has(cols), old(self).has(ri), old(self).has(ci), old(self).has(vals),
            rows.rank == Rank::Scalar, cols.rank == Rank::Scalar,
            ri.rank == Rank::Vec1D, ci.rank == Rank::Vec1D, vals.rank == Rank::Vec1D,
        ensures
            final(self).wf(), final(self).name_id == old(self).name_id, final(self).n_params == old(self).n_params,
            final(self).reg_ranks@ == old(self).reg_ranks@.push(Rank::Mat2D), r.rank == Rank::Mat2D, final(self).has(r),
    { self.emit_raw(Expr::ScatterAdd2D(rows.id, cols.id, ri.id, ci.id, vals.id), Rank::Mat2D) }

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
    {
        Kernel {
            name_id: self.name_id,
            n_params: self.n_params,
            param_ranks: self.param_ranks,
            stmts: self.stmts,
            ret_reg: ret.id,
            ret_rank: expected_rank,
        }
    }
}

} // verus!
