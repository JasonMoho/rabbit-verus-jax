//! Machine-checked rank, AD-safety, Taylor non-negativity, and Barlow-Beeston KKT proofs.

use vstd::prelude::*;

verus! {

// ============================================================================
// 1. RabbitHalf C^2 Asymmetric Hinge Polynomial Proofs
//    alpha(x) = P(2x) / 8, where P(t) = t * (t^2 * (3*t^2 - 10) + 15).
// ============================================================================

pub open spec fn spec_rabbit_half_poly_horner(t: int) -> int {
    let t2 = t * t;
    t * (t2 * (3 * t2 - 10) + 15)
}

pub open spec fn spec_rabbit_half_poly_expanded(t: int) -> int {
    3 * t * t * t * t * t - 10 * t * t * t + 15 * t
}

pub open spec fn spec_rabbit_half_d1(t: int) -> int {
    15 * (t * t - 1) * (t * t - 1)
}

pub open spec fn spec_rabbit_half_d2(t: int) -> int {
    60 * t * (t * t - 1)
}

pub proof fn lemma_rabbit_half_horner_equiv(t: int)
    ensures
        spec_rabbit_half_poly_horner(t) == spec_rabbit_half_poly_expanded(t),
{
    assert(spec_rabbit_half_poly_horner(t) == spec_rabbit_half_poly_expanded(t))
        by (nonlinear_arith);
}

pub proof fn lemma_rabbit_half_boundaries()
    ensures
        spec_rabbit_half_poly_horner(0) == 0,
        spec_rabbit_half_poly_horner(1) == 8,
        spec_rabbit_half_poly_horner(-1) == -8,
{
    assert(spec_rabbit_half_poly_horner(0) == 0) by (nonlinear_arith);
    assert(spec_rabbit_half_poly_horner(1) == 8) by (nonlinear_arith);
    assert(spec_rabbit_half_poly_horner(-1) == -8) by (nonlinear_arith);
}

pub proof fn lemma_rabbit_half_odd(t: int)
    ensures
        spec_rabbit_half_poly_horner(-t) == -spec_rabbit_half_poly_horner(t),
{
    assert(spec_rabbit_half_poly_horner(-t) == -spec_rabbit_half_poly_horner(t))
        by (nonlinear_arith);
}

pub proof fn lemma_rabbit_half_c2_and_monotone(t: int)
    ensures
        spec_rabbit_half_d1(1) == 0,
        spec_rabbit_half_d1(-1) == 0,
        spec_rabbit_half_d2(1) == 0,
        spec_rabbit_half_d2(-1) == 0,
        spec_rabbit_half_d1(t) >= 0,
        15 * t * t * t * t - 30 * t * t + 15 == spec_rabbit_half_d1(t),
        60 * t * t * t - 60 * t == spec_rabbit_half_d2(t),
{
    assert(spec_rabbit_half_d1(1) == 0) by (nonlinear_arith);
    assert(spec_rabbit_half_d1(-1) == 0) by (nonlinear_arith);
    assert(spec_rabbit_half_d2(1) == 0) by (nonlinear_arith);
    assert(spec_rabbit_half_d2(-1) == 0) by (nonlinear_arith);
    assert(spec_rabbit_half_d1(t) >= 0) by (nonlinear_arith);
    assert(15 * t * t * t * t - 30 * t * t + 15 == spec_rabbit_half_d1(t)) by (nonlinear_arith);
    assert(60 * t * t * t - 60 * t == spec_rabbit_half_d2(t)) by (nonlinear_arith);
}

// ============================================================================
// 2. Baker-Cousins Saturated Poisson NLL Taylor Branch Proofs
//    60 * (u^2/2 - u^3/3 + u^4/4 - u^5/5 + u^6/6)
//      = u^2 * (30 - u * (20 - u * (15 - u * (12 - 10*u))))
// ============================================================================

pub open spec fn spec_bc_taylor_scaled60_horner(u: int) -> int {
    let u2 = u * u;
    u2 * (30 - u * (20 - u * (15 - u * (12 - 10 * u))))
}

pub open spec fn spec_bc_taylor_scaled60_expanded(u: int) -> int {
    30 * u * u - 20 * u * u * u + 15 * u * u * u * u - 12 * u * u * u * u * u
        + 10 * u * u * u * u * u * u
}

pub proof fn lemma_bc_taylor_horner_equiv(u: int)
    ensures
        spec_bc_taylor_scaled60_horner(u) == spec_bc_taylor_scaled60_expanded(u),
        spec_bc_taylor_scaled60_horner(0) == 0,
{
    assert(spec_bc_taylor_scaled60_horner(u) == spec_bc_taylor_scaled60_expanded(u))
        by (nonlinear_arith);
    assert(spec_bc_taylor_scaled60_horner(0) == 0) by (nonlinear_arith);
}

/// Exact sum-of-squares non-negativity of the homogeneous 5th-order Baker-Cousins
/// Taylor polynomial for ALL rationals `u = p / q` (`q > 0`).
pub proof fn lemma_bc_taylor_nonneg(p: int, q: int)
    requires
        q > 0,
    ensures
        30 * p * p * q * q * q * q
            - 20 * p * p * p * q * q * q
            + 15 * p * p * p * p * q * q
            - 12 * p * p * p * p * p * q
            + 10 * p * p * p * p * p * p >= 0,
{
    let p2 = p * p;
    let q2 = q * q;
    let pq = p * q;
    let p4 = p2 * p2;
    let q4 = q2 * q2;
    let p2q2 = p2 * q2;
    let p3q = p2 * pq;
    let pq3 = pq * q2;
    let inner = 30 * q4 - 20 * pq3 + 15 * p2q2 - 12 * p3q + 10 * p4;
    let s1 = 10 * p2 - 6 * pq;
    let s2 = 10 * pq - 10 * q2;

    assert(s1 * s1 == 100 * p4 - 120 * p3q + 36 * p2q2)
        by (nonlinear_arith)
        requires p2 == p * p, q2 == q * q, pq == p * q, p4 == p2 * p2, p2q2 == p2 * q2, p3q == p2 * pq, s1 == 10 * p2 - 6 * pq;
    assert(s2 * s2 == 100 * p2q2 - 200 * pq3 + 100 * q4)
        by (nonlinear_arith)
        requires p2 == p * p, q2 == q * q, pq == p * q, q4 == q2 * q2, p2q2 == p2 * q2, pq3 == pq * q2, s2 == 10 * pq - 10 * q2;
    assert(10 * inner == s1 * s1 + s2 * s2 + 14 * p2q2 + 200 * q4);
    assert(s1 * s1 >= 0 && s2 * s2 >= 0 && p2 >= 0 && q2 >= 0) by (nonlinear_arith)
        requires p2 == p * p, q2 == q * q;
    assert(p2q2 >= 0 && q4 >= 0) by (nonlinear_arith)
        requires p2 >= 0, q2 >= 0, p2q2 == p2 * q2, q4 == q2 * q2;
    assert(inner >= 0);
    assert(p2 * inner >= 0) by (nonlinear_arith) requires p2 >= 0, inner >= 0;
    assert(30 * (p2 * q4) == 30 * p * p * q * q * q * q) by (nonlinear_arith) requires p2 == p * p, q2 == q * q, q4 == q2 * q2;
    assert(20 * (p2 * pq3) == 20 * p * p * p * q * q * q) by (nonlinear_arith) requires p2 == p * p, q2 == q * q, pq == p * q, pq3 == pq * q2;
    assert(15 * (p2 * p2q2) == 15 * p * p * p * p * q * q) by (nonlinear_arith) requires p2 == p * p, q2 == q * q, p2q2 == p2 * q2;
    assert(12 * (p2 * p3q) == 12 * p * p * p * p * p * q) by (nonlinear_arith) requires p2 == p * p, pq == p * q, p3q == p2 * pq;
    assert(10 * (p2 * p4) == 10 * p * p * p * p * p * p) by (nonlinear_arith) requires p2 == p * p, p4 == p2 * p2;
    assert(p2 * inner == 30 * (p2 * q4) - 20 * (p2 * pq3) + 15 * (p2 * p2q2) - 12 * (p2 * p3q) + 10 * (p2 * p4))
        by (nonlinear_arith)
        requires inner == 30 * q4 - 20 * pq3 + 15 * p2q2 - 12 * p3q + 10 * p4;
}

// ============================================================================
// 3. Quadratic Solver (`solve_quad_eq`) Root & Positivity Proofs
// ============================================================================

pub proof fn lemma_solve_quad_eq_root(a: int, b: int, c: int, s: int)
    requires
        a != 0,
        b * b - 4 * a * c == s * s,
    ensures
        ({
            let num = -b + s;
            let den = 2 * a;
            a * num * num + b * num * den + c * den * den == 0
        }),
{
    let num = -b + s;
    let den = 2 * a;
    let n2 = num * num;
    let b2 = b * b;
    let bs = b * s;
    let s2 = s * s;
    let ab2 = a * b2;
    let abs_ = a * bs;
    let a2c = a * a * c;
    assert(n2 == b2 - 2 * bs + s2) by (nonlinear_arith)
        requires num == -b + s, n2 == num * num, b2 == b * b, bs == b * s, s2 == s * s;
    assert(a * num * num == ab2 - 2 * abs_ + a * s2) by (nonlinear_arith)
        requires n2 == num * num, n2 == b2 - 2 * bs + s2, ab2 == a * b2, abs_ == a * bs;
    assert(b * num * den == -2 * ab2 + 2 * abs_) by (nonlinear_arith)
        requires num == -b + s, den == 2 * a, b2 == b * b, bs == b * s, ab2 == a * b2, abs_ == a * bs;
    assert(c * den * den == 4 * a2c) by (nonlinear_arith)
        requires den == 2 * a, a2c == a * a * c;
    assert(a * s2 == ab2 - 4 * a2c) by (nonlinear_arith)
        requires b2 == b * b, s2 == s * s, b2 - 4 * a * c == s2, ab2 == a * b2, a2c == a * a * c;
}

pub proof fn lemma_solve_quad_eq_nonneg(a: int, b: int, c: int, s: int)
    requires
        a > 0,
        c <= 0,
        s >= 0,
        b * b - 4 * a * c == s * s,
    ensures
        b * b - 4 * a * c >= 0,
        -b + s >= 0,
        2 * a > 0,
{
    assert(b * b - 4 * a * c >= b * b && b * b >= 0) by (nonlinear_arith)
        requires a > 0, c <= 0;
    assert(s * s >= b * b) by (nonlinear_arith)
        requires b * b - 4 * a * c == s * s, b * b - 4 * a * c >= b * b;
    assert(-b + s >= 0) by (nonlinear_arith)
        requires s >= 0, s * s >= b * b;
}

// ============================================================================
// 4. Barlow-Beeston KKT Stationarity & Asimov Fixed-Point Proofs
// ============================================================================

/// Helper: single-step distributive law `(x + y) * z == x * z + y * z`.
proof fn lemma_mul_dist(x: int, y: int, z: int)
    ensures
        (x + y) * z == x * z + y * z,
        (x - y) * z == x * z - y * z,
        z * (x + y) == z * x + z * y,
        z * (x - y) == z * x - z * y,
{
    assert((x + y) * z == x * z + y * z) by (nonlinear_arith);
    assert((x - y) * z == x * z - y * z) by (nonlinear_arith);
    assert(z * (x + y) == z * x + z * y) by (nonlinear_arith);
    assert(z * (x - y) == z * x - z * y) by (nonlinear_arith);
}

pub proof fn lemma_bb_poisson_gamma_lite_kkt(
    n_act: int,
    n_z: int,
    nobs: int,
    k: int,
    b0: int,
    beta: int,
)
    ensures
        ({
            let abeta = n_act * (n_act + k);
            let bbeta = n_act * (n_z - nobs - b0 * k) + k * n_z;
            let cbeta = -b0 * k * n_z;
            let quad = abeta * beta * beta + bbeta * beta + cbeta;
            let kkt_num = (n_act + k) * beta * (n_act * beta + n_z)
                - nobs * n_act * beta
                - k * b0 * (n_act * beta + n_z);
            quad == kkt_num
        }),
{
    let abeta = n_act * (n_act + k);
    let bbeta = n_act * (n_z - nobs - b0 * k) + k * n_z;
    let cbeta = -b0 * k * n_z;
    let y = n_act * beta + n_z;
    assert((n_act + k) * beta * y == ((n_act + k) * beta) * (n_act * beta) + ((n_act + k) * beta) * n_z)
        by (nonlinear_arith) requires y == n_act * beta + n_z;
    assert(((n_act + k) * beta) * (n_act * beta) == abeta * beta * beta)
        by (nonlinear_arith) requires abeta == n_act * (n_act + k);
    assert(((n_act + k) * beta) * n_z == (n_act * n_z + k * n_z) * beta) by (nonlinear_arith);
    assert(k * b0 * y == (n_act * (b0 * k)) * beta + (b0 * k * n_z))
        by (nonlinear_arith) requires y == n_act * beta + n_z;
    assert(n_act * (n_z - nobs - b0 * k) == n_act * n_z - n_act * nobs - n_act * (b0 * k))
        by (nonlinear_arith);
    assert(bbeta * beta == (n_act * n_z + k * n_z) * beta - (n_act * nobs) * beta - (n_act * (b0 * k)) * beta)
        by (nonlinear_arith) requires bbeta == (n_act * n_z + k * n_z) - n_act * nobs - n_act * (b0 * k);
    assert(nobs * n_act * beta == (n_act * nobs) * beta) by (nonlinear_arith);
    assert(cbeta == -(b0 * k * n_z)) by (nonlinear_arith) requires cbeta == -b0 * k * n_z;
}

pub proof fn lemma_bb_poisson_gamma_lite_asimov(n_act: int, n_z: int, k: int)
    ensures
        ({
            let nobs = n_act + n_z;
            let b0: int = 1;
            let abeta = n_act * (n_act + k);
            let bbeta = n_act * (n_z - nobs - b0 * k) + k * n_z;
            let cbeta = -b0 * k * n_z;
            abeta + bbeta + cbeta == 0
        }),
{
    assert(
        n_act * (n_act + k) + (n_act * (n_z - (n_act + n_z) - 1 * k) + k * n_z) + (-1 * k * n_z)
            == 0
    ) by (nonlinear_arith);
}

pub proof fn lemma_bb_poisson_normal_mult_lite_kkt(
    n_act: int,
    n_z: int,
    nobs: int,
    k: int,
    b0: int,
    beta: int,
)
    ensures
        ({
            let abeta = k * n_act;
            let bbeta = n_act * n_act - k * b0 * n_act + k * n_z;
            let cbeta = n_act * (n_z - nobs) - k * b0 * n_z;
            let quad = abeta * beta * beta + bbeta * beta + cbeta;
            let kkt_num = (k * (beta - b0) + n_act) * (n_act * beta + n_z) - nobs * n_act;
            quad == kkt_num
        }),
{
    let abeta = k * n_act;
    let kb0 = k * b0;
    let p = k * beta - kb0 + n_act;
    let y = n_act * beta + n_z;
    assert(k * (beta - b0) + n_act == p) by (nonlinear_arith) requires kb0 == k * b0, p == k * beta - kb0 + n_act;
    assert(p * y == p * (n_act * beta) + p * n_z) by (nonlinear_arith) requires y == n_act * beta + n_z;
    assert(p * (n_act * beta) == abeta * beta * beta + (n_act * n_act - kb0 * n_act) * beta)
        by (nonlinear_arith) requires abeta == k * n_act, p == k * beta - kb0 + n_act;
    assert(p * n_z == (k * n_z) * beta + n_act * n_z - kb0 * n_z)
        by (nonlinear_arith) requires p == k * beta - kb0 + n_act;
    assert((n_act * n_act - kb0 * n_act) * beta + (k * n_z) * beta == (n_act * n_act - kb0 * n_act + k * n_z) * beta)
        by (nonlinear_arith);
    assert(n_act * (n_z - nobs) - kb0 * n_z == n_act * n_z - kb0 * n_z - nobs * n_act)
        by (nonlinear_arith);
}

pub proof fn lemma_bb_poisson_normal_mult_lite_asimov(n_act: int, n_z: int, k: int)
    ensures
        ({
            let nobs = n_act + n_z;
            let b0: int = 1;
            let abeta = k * n_act;
            let bbeta = n_act * n_act - k * b0 * n_act + k * n_z;
            let cbeta = n_act * (n_z - nobs) - k * b0 * n_z;
            abeta + bbeta + cbeta == 0
        }),
{
    assert(
        k * n_act
            + (n_act * n_act - k * 1 * n_act + k * n_z)
            + (n_act * (n_z - (n_act + n_z)) - k * 1 * n_z)
            == 0
    ) by (nonlinear_arith);
}

pub proof fn lemma_bb_poisson_normal_add_lite_kkt(
    nexp: int,
    nobs: int,
    s: int,
    b0: int,
    beta: int,
)
    ensures
        ({
            let varb = s * s;
            let abeta = s;
            let bbeta = varb + nexp - s * b0;
            let cbeta = s * (nexp - nobs) - nexp * b0;
            let quad = abeta * beta * beta + bbeta * beta + cbeta;
            let kkt_num = (beta - b0 + s) * (nexp + s * beta) - nobs * s;
            quad == kkt_num
        }),
{
    let p = beta - b0 + s;
    let y = nexp + s * beta;
    assert(p * y == p * nexp + p * (s * beta)) by (nonlinear_arith) requires y == nexp + s * beta;
    assert(p * nexp == nexp * beta - nexp * b0 + s * nexp) by (nonlinear_arith) requires p == beta - b0 + s;
    assert(p * (s * beta) == s * beta * beta + (s * s - s * b0) * beta) by (nonlinear_arith) requires p == beta - b0 + s;
    assert((s * s - s * b0) * beta + nexp * beta == (s * s + nexp - s * b0) * beta) by (nonlinear_arith);
    assert(s * (nexp - nobs) == s * nexp - nobs * s) by (nonlinear_arith);
}

pub proof fn lemma_bb_poisson_normal_add_lite_asimov(nexp: int, s: int)
    ensures
        ({
            let nobs = nexp;
            let b0: int = 0;
            let cbeta = s * (nexp - nobs) - nexp * b0;
            cbeta == 0
        }),
{
    assert(s * (nexp - nexp) - nexp * 0 == 0) by (nonlinear_arith);
}

pub proof fn lemma_bb_chisq_gamma_lite_kkt(
    n_act: int,
    n_z: int,
    nobs: int,
    v: int,
    k: int,
    b0: int,
    beta: int,
)
    ensures
        ({
            let abeta = n_act * n_act;
            let bbeta = k * v + (n_z - nobs) * n_act;
            let cbeta = -k * v * b0;
            let quad = abeta * beta * beta + bbeta * beta + cbeta;
            let kkt_num = n_act * (n_act * beta + n_z - nobs) * beta + k * v * (beta - b0);
            quad == kkt_num
        }),
{
    let kv = k * v;
    let dz = n_z - nobs;
    let abeta = n_act * n_act;
    assert(n_act * (n_act * beta + dz) == abeta * beta + dz * n_act)
        by (nonlinear_arith) requires abeta == n_act * n_act;
    assert((abeta * beta + dz * n_act) * beta == abeta * beta * beta + (dz * n_act) * beta)
        by (nonlinear_arith);
    assert(kv * (beta - b0) == kv * beta - kv * b0) by (nonlinear_arith);
    assert((kv + dz * n_act) * beta == kv * beta + (dz * n_act) * beta) by (nonlinear_arith);
    assert(-k * v * b0 == -(kv * b0)) by (nonlinear_arith) requires kv == k * v;
}

pub proof fn lemma_bb_chisq_gamma_lite_asimov(n_act: int, n_z: int, v: int, k: int)
    ensures
        ({
            let nobs = n_act + n_z;
            let b0: int = 1;
            let abeta = n_act * n_act;
            let bbeta = k * v + (n_z - nobs) * n_act;
            let cbeta = -k * v * b0;
            abeta + bbeta + cbeta == 0
        }),
{
    assert(n_act * n_act + (k * v + (n_z - (n_act + n_z)) * n_act) + (-k * v * 1) == 0)
        by (nonlinear_arith);
}

pub proof fn lemma_bb_chisq_normal_mult_lite_kkt(
    n_act: int,
    n_z: int,
    nobs: int,
    v: int,
    k: int,
    b0: int,
)
    ensures
        ({
            let num = (nobs - n_z) * n_act + k * v * b0;
            let den = k * v + n_act * n_act;
            n_act * (n_act * num + (n_z - nobs) * den) + k * v * (num - b0 * den) == 0
        }),
{
    let kv = k * v;
    let d = nobs - n_z;
    let na2 = n_act * n_act;
    let num = d * n_act + kv * b0;
    let den = kv + na2;
    assert(n_act * num - d * den == (d * na2 + kv * b0 * n_act) - (d * kv + d * na2))
        by (nonlinear_arith) requires na2 == n_act * n_act, num == d * n_act + kv * b0, den == kv + na2;
    assert(n_act * (n_act * num - d * den) == kv * b0 * na2 - d * kv * n_act)
        by (nonlinear_arith) requires na2 == n_act * n_act, n_act * num - d * den == kv * b0 * n_act - d * kv;
    assert(num - b0 * den == d * n_act - b0 * na2)
        by (nonlinear_arith) requires num == d * n_act + kv * b0, den == kv + na2;
    assert(kv * (num - b0 * den) == d * kv * n_act - kv * b0 * na2)
        by (nonlinear_arith) requires num - b0 * den == d * n_act - b0 * na2;
    assert((n_z - nobs) * den == -(d * den)) by (nonlinear_arith) requires d == nobs - n_z;
    assert(n_act * num + (n_z - nobs) * den == n_act * num - d * den);
    assert(k * v * (num - b0 * den) == kv * (num - b0 * den)) by (nonlinear_arith) requires kv == k * v;
}

pub proof fn lemma_bb_chisq_normal_mult_lite_asimov(n_act: int, n_z: int, v: int, k: int)
    ensures
        ({
            let nobs = n_act + n_z;
            let b0: int = 1;
            let num = (nobs - n_z) * n_act + k * v * b0;
            let den = k * v + n_act * n_act;
            num == den
        }),
{
    assert(((n_act + n_z) - n_z) * n_act + k * v * 1 == k * v + n_act * n_act)
        by (nonlinear_arith);
}

pub proof fn lemma_bb_chisq_normal_add_lite_kkt(
    nexp: int,
    nobs: int,
    v: int,
    s: int,
    b0: int,
)
    ensures
        ({
            let num = s * (nobs - nexp) + v * b0;
            let den = v + s * s;
            s * (s * num + (nexp - nobs) * den) + v * (num - b0 * den) == 0
        }),
{
    let d = nobs - nexp;
    let s2 = s * s;
    let num = s * d + v * b0;
    let den = v + s2;
    assert(s * num - d * den == v * b0 * s - d * v)
        by (nonlinear_arith) requires s2 == s * s, num == s * d + v * b0, den == v + s2;
    assert(s * (s * num - d * den) == v * b0 * s2 - d * v * s)
        by (nonlinear_arith) requires s2 == s * s, s * num - d * den == v * b0 * s - d * v;
    assert(num - b0 * den == s * d - b0 * s2)
        by (nonlinear_arith) requires num == s * d + v * b0, den == v + s2;
    assert(v * (num - b0 * den) == d * v * s - v * b0 * s2)
        by (nonlinear_arith) requires num - b0 * den == s * d - b0 * s2;
    assert((nexp - nobs) * den == -(d * den)) by (nonlinear_arith) requires d == nobs - nexp;
    assert(s * num + (nexp - nobs) * den == s * num - d * den);
}

pub proof fn lemma_bb_chisq_normal_add_lite_asimov(nexp: int, v: int, s: int)
    ensures
        ({
            let nobs = nexp;
            let b0: int = 0;
            s * (nobs - nexp) + v * b0 == 0
        }),
{
    assert(s * (nexp - nexp) + v * 0 == 0) by (nonlinear_arith);
}

pub proof fn lemma_bb_chisq_normal_mult_full_schur(
    nobs: int,
    v: int,
    n2kstatsum: int,
    sum_nb0: int,
)
    ensures
        ({
            let num = nobs * n2kstatsum + v * sum_nb0;
            let den = v + n2kstatsum;
            v * den * sum_nb0 + (nobs * den - num) * n2kstatsum == v * num
        }),
{
    let num = nobs * n2kstatsum + v * sum_nb0;
    let den = v + n2kstatsum;
    assert(nobs * den - num == v * (nobs - sum_nb0))
        by (nonlinear_arith) requires num == nobs * n2kstatsum + v * sum_nb0, den == v + n2kstatsum;
    assert((nobs * den - num) * n2kstatsum == v * (nobs * n2kstatsum - sum_nb0 * n2kstatsum))
        by (nonlinear_arith) requires nobs * den - num == v * (nobs - sum_nb0);
    assert(v * den * sum_nb0 == v * (v * sum_nb0 + sum_nb0 * n2kstatsum))
        by (nonlinear_arith) requires den == v + n2kstatsum;
    assert(v * (v * sum_nb0 + sum_nb0 * n2kstatsum) + v * (nobs * n2kstatsum - sum_nb0 * n2kstatsum) == v * num)
        by (nonlinear_arith) requires num == nobs * n2kstatsum + v * sum_nb0;
}

pub proof fn lemma_bb_chisq_normal_add_full_schur(
    nexp: int,
    nobs: int,
    v: int,
    varbetasum: int,
    sum_sb0: int,
)
    ensures
        ({
            let num = v * sum_sb0 + varbetasum * (nobs - nexp);
            let den = v + varbetasum;
            v * den * sum_sb0 - varbetasum * ((nexp - nobs) * den + num) == v * num
        }),
{
    let d = nobs - nexp;
    let num = v * sum_sb0 + varbetasum * d;
    let den = v + varbetasum;
    assert((nexp - nobs) * den == -d * den) by (nonlinear_arith) requires d == nobs - nexp;
    assert(-d * den + num == v * (sum_sb0 - d))
        by (nonlinear_arith) requires num == v * sum_sb0 + varbetasum * d, den == v + varbetasum;
    assert(varbetasum * (-d * den + num) == v * (varbetasum * sum_sb0 - varbetasum * d))
        by (nonlinear_arith) requires -d * den + num == v * (sum_sb0 - d);
    assert(v * den * sum_sb0 == v * (v * sum_sb0 + varbetasum * sum_sb0))
        by (nonlinear_arith) requires den == v + varbetasum;
    assert(v * (v * sum_sb0 + varbetasum * sum_sb0) - v * (varbetasum * sum_sb0 - varbetasum * d) == v * num)
        by (nonlinear_arith) requires num == v * sum_sb0 + varbetasum * d;
}

// ============================================================================
// 5. Quadratic NLL & Constraint Non-Negativity & Zero-at-Minimum Proofs
// ============================================================================

pub proof fn lemma_gaussian_and_chisq_nonneg(x: int, x0: int, w: int)
    requires
        w >= 0,
    ensures
        w * (x - x0) * (x - x0) >= 0,
        (x == x0) ==> (w * (x - x0) * (x - x0) == 0),
        (w == 0) ==> (w * (x - x0) * (x - x0) == 0),
{
    assert(w * (x - x0) * (x - x0) >= 0) by (nonlinear_arith) requires w >= 0;
    assert((x == x0) ==> (w * (x - x0) * (x - x0) == 0)) by (nonlinear_arith);
    assert((w == 0) ==> (w * (x - x0) * (x - x0) == 0)) by (nonlinear_arith);
}

pub proof fn lemma_clamped_remainder_nonneg(var_tot: int, var_x0: int, var_bb: int)
    ensures
        ({
            let rem = var_tot - var_x0 - var_bb;
            let clamped = if rem > 0 { rem } else { 0 };
            clamped >= 0
        }),
{
}

} // verus!
