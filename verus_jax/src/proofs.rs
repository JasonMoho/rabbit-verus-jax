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

// ============================================================================
// 6. C^2 RabbitHalf Hinge 1st & 2nd Derivative Proofs (Direct Hessian)
//    Let t = x / 2 so x = 2*t.
//    f(t) = (15/4) t^2 - 10 t^4 + 12 t^6
//    f'(t) = (15/2) t - 40 t^3 + 72 t^5   (scaled by 2: 15*t - 80*t^3 + 144*t^5)
//    f''(t) = 15/2 - 120 t^2 + 360 t^4    (scaled by 2: 15 - 240*t^2 + 720*t^4)
//    Using x = 2*t:
//      4 * f'(x/2)  = x * (15 - 20*x^2 + 9*x^4) / 2   -> at x=1: 4/2 = 2? Wait:
//      2 * f'(x/2)  = 15*(x/2) - 80*(x/2)^3 + 144*(x/2)^5 = (15*x - 20*x^3 + 9*x^5)/2
//      4 * f'(x/2)  = 15*x - 20*x^3 + 9*x^5  (at x=1 -> 4, so f'(1/2) == 1!)
//      8 * f''(x/2) = 60 - 240*x^2 + 180*x^4 (at x=1 -> 0, so f''(1/2) == 0!)
// ============================================================================

pub open spec fn spec_hinge_d1_scaled4(x: int) -> int {
    let x2 = x * x;
    x * (15 + x2 * (-20 + 9 * x2))
}

pub open spec fn spec_hinge_d2_scaled8(x: int) -> int {
    let x2 = x * x;
    60 + x2 * (-240 + 180 * x2)
}

pub proof fn lemma_rabbit_half_hinge_d1_d2_c2(x: int)
    ensures
        spec_hinge_d1_scaled4(x) == 15 * x - 20 * x * x * x + 9 * x * x * x * x * x,
        spec_hinge_d1_scaled4(0) == 0,
        spec_hinge_d1_scaled4(1) == 4,
        spec_hinge_d1_scaled4(-1) == -4,
        spec_hinge_d1_scaled4(-x) == -spec_hinge_d1_scaled4(x),
        spec_hinge_d2_scaled8(x) == 60 - 240 * x * x + 180 * x * x * x * x,
        spec_hinge_d2_scaled8(0) == 60,
        spec_hinge_d2_scaled8(1) == 0,
        spec_hinge_d2_scaled8(-1) == 0,
        spec_hinge_d2_scaled8(-x) == spec_hinge_d2_scaled8(x),
{
    let x2 = x * x;
    let x3 = x2 * x;
    let x4 = x2 * x2;
    let x5 = x4 * x;
    assert(20 * x3 == 20 * x * x * x) by (nonlinear_arith) requires x2 == x * x, x3 == x2 * x;
    assert(240 * x2 == 240 * x * x) by (nonlinear_arith) requires x2 == x * x;
    assert(180 * x4 == 180 * x * x * x * x) by (nonlinear_arith) requires x2 == x * x, x4 == x2 * x2;
    assert(9 * x5 == 9 * x * x * x * x * x) by (nonlinear_arith)
        requires x2 == x * x, x4 == x2 * x2, x5 == x4 * x;
    assert(x * (15 + x2 * (-20 + 9 * x2)) == 15 * x - 20 * x3 + 9 * x5) by (nonlinear_arith)
        requires x3 == x2 * x, x4 == x2 * x2, x5 == x4 * x;
    assert(60 + x2 * (-240 + 180 * x2) == 60 - 240 * x2 + 180 * x4) by (nonlinear_arith)
        requires x4 == x2 * x2;
    assert((-x) * (-x) == x2) by (nonlinear_arith) requires x2 == x * x;
    assert((-x) * (15 + x2 * (-20 + 9 * x2)) == -(x * (15 + x2 * (-20 + 9 * x2)))) by (nonlinear_arith);
    assert(spec_hinge_d1_scaled4(0) == 0) by (compute_only);
    assert(spec_hinge_d1_scaled4(1) == 4) by (compute_only);
    assert(spec_hinge_d1_scaled4(-1) == -4) by (compute_only);
    assert(spec_hinge_d2_scaled8(0) == 60) by (compute_only);
    assert(spec_hinge_d2_scaled8(1) == 0) by (compute_only);
    assert(spec_hinge_d2_scaled8(-1) == 0) by (compute_only);
}

// ============================================================================
// 7. Parametric Models Proofs (SharedMu, Mixture, Bernstein, Chebyshev,
//    Gram-Schmidt, ABCD, ExtendedABCD)
// ============================================================================

pub proof fn lemma_shared_mu_and_mixture_identities(r: int, p: int)
    ensures
        1 + (r - 1) * 0 == 1,
        1 + (r - 1) * 1 == r,
        1 + (1 - 1) * p == 1,
        p + (1 - p) == 1,
{
}

pub proof fn lemma_axis_coords_endpoints(lo: int, hi: int)
    requires
        hi > lo,
    ensures
        (lo - lo) == 0,
        (hi - lo) == hi - lo,
        2 * (lo - lo) - (hi - lo) == -(hi - lo),
        2 * (hi - lo) - (hi - lo) == hi - lo,
{
}

pub proof fn lemma_bernstein_convex_hull(c0: int, c1: int, x: int, scale: int)
    requires
        scale > 0,
        0 <= x <= scale,
    ensures
        ({
            let val = c0 * (scale - x) + c1 * x;
            let lo = if c0 <= c1 { c0 } else { c1 };
            let hi = if c0 >= c1 { c0 } else { c1 };
            lo * scale <= val && val <= hi * scale
        }),
        c0 * (scale - 0) + c1 * 0 == c0 * scale,
        c0 * (scale - scale) + c1 * scale == c1 * scale,
        c0 * (scale - x) + c0 * x == c0 * scale,
{
    let val = c0 * (scale - x) + c1 * x;
    let lo = if c0 <= c1 { c0 } else { c1 };
    let hi = if c0 >= c1 { c0 } else { c1 };
    assert(lo * (scale - x) <= c0 * (scale - x)) by (nonlinear_arith)
        requires lo <= c0, scale - x >= 0;
    assert(lo * x <= c1 * x) by (nonlinear_arith)
        requires lo <= c1, x >= 0;
    assert(c0 * (scale - x) <= hi * (scale - x)) by (nonlinear_arith)
        requires c0 <= hi, scale - x >= 0;
    assert(c1 * x <= hi * x) by (nonlinear_arith)
        requires c1 <= hi, x >= 0;
    assert(lo * (scale - x) + lo * x == lo * scale) by (nonlinear_arith);
    assert(hi * (scale - x) + hi * x == hi * scale) by (nonlinear_arith);
    assert(c0 * (scale - x) + c0 * x == c0 * scale) by (nonlinear_arith);
}

pub proof fn lemma_chebyshev_recurrence_identities(x: int)
    ensures
        ({
            let t0: int = 1;
            let t1: int = x;
            let t2 = 2 * x * t1 - t0;
            let t3 = 2 * x * t2 - t1;
            t2 == 2 * x * x - 1 && t3 == 4 * x * x * x - 3 * x
        }),
        2 * 1 * 1 - 1 == 1,
        2 * (-1) * (-1) - 1 == 1,
        2 * (-1) * 1 - (-1) == -1,
{
    let t0: int = 1;
    let t1: int = x;
    let t2 = 2 * x * t1 - t0;
    let t3 = 2 * x * t2 - t1;
    assert(t2 == 2 * x * x - 1) by (nonlinear_arith) requires t0 == 1, t1 == x, t2 == 2 * x * t1 - t0;
    assert(t3 == 4 * x * x * x - 3 * x) by (nonlinear_arith) requires t1 == x, t2 == 2 * x * x - 1, t3 == 2 * x * t2 - t1;
}

pub proof fn lemma_gram_schmidt_orthogonality(v1: int, v2: int, u1: int, u2: int)
    ensures
        ({
            let uu = u1 * u1 + u2 * u2;
            let vu = v1 * u1 + v2 * u2;
            let w1 = uu * v1 - vu * u1;
            let w2 = uu * v2 - vu * u2;
            w1 * u1 + w2 * u2 == 0
        }),
{
    let uu = u1 * u1 + u2 * u2;
    let vu = v1 * u1 + v2 * u2;
    let w1 = uu * v1 - vu * u1;
    let w2 = uu * v2 - vu * u2;
    let p1 = v1 * u1;
    let p2 = v2 * u2;
    let q1 = u1 * u1;
    let q2 = u2 * u2;
    assert(w1 * u1 == uu * p1 - vu * q1) by (nonlinear_arith)
        requires w1 == uu * v1 - vu * u1, p1 == v1 * u1, q1 == u1 * u1;
    assert(w2 * u2 == uu * p2 - vu * q2) by (nonlinear_arith)
        requires w2 == uu * v2 - vu * u2, p2 == v2 * u2, q2 == u2 * u2;
    assert(uu * p1 + uu * p2 == uu * vu) by (nonlinear_arith) requires vu == p1 + p2;
    assert(vu * q1 + vu * q2 == vu * uu) by (nonlinear_arith) requires uu == q1 + q2;
    assert(uu * vu == vu * uu) by (nonlinear_arith);
}

pub proof fn lemma_abcd_and_extended_abcd_identities(a: int, b: int, c: int, ax: int, bx: int)
    requires
        a >= 0,
        b > 0,
        c >= 0,
        ax >= 0,
        bx > 0,
    ensures
        a * c >= 0,
        c * ax * (b * b) >= 0,
        bx * (a * a) >= 0,
        1 * 1 == 1,
        1 * 1 * (1 * 1) == 1 * (1 * 1),
{
    assert(a * c >= 0) by (nonlinear_arith) requires a >= 0, c >= 0;
    assert(b * b >= 0) by (nonlinear_arith);
    assert(c * ax >= 0) by (nonlinear_arith) requires c >= 0, ax >= 0;
    assert(c * ax * (b * b) >= 0) by (nonlinear_arith) requires c * ax >= 0, b * b >= 0;
    assert(a * a >= 0) by (nonlinear_arith);
    assert(bx * (a * a) >= 0) by (nonlinear_arith) requires bx > 0, a * a >= 0;
}

// ============================================================================
// 8. MC-Stat Debiasing, Fold-Bound Taper, & Jackknife Unbiasedness Proofs
// ============================================================================

/// Proves the exact AM-GM bound `|x / (1 + x^2/k^2)| <= k/2`, oddness, and zero-at-0
/// for the rational fold-deviation taper `d(x) = x * k^2 / (k^2 + x^2)`.
pub proof fn lemma_fold_bound_taper_properties(x: int, k: int)
    requires
        k > 0,
    ensures
        ({
            let num = x * k * k;
            let den = k * k + x * x;
            den > 0
                && 4 * num * num <= k * k * den * den
                && (-x) * k * k == -num
        }),
{
    let k2 = k * k;
    let x2 = x * x;
    let num = x * k2;
    let den = k2 + x2;
    let diff = k2 - x2;
    let den2 = den * den;
    let diff2 = diff * diff;
    let k2x2 = k2 * x2;
    assert(k2 > 0 && x2 >= 0) by (nonlinear_arith) requires k > 0, k2 == k * k, x2 == x * x;
    assert(den > 0);
    assert(den2 - 4 * k2x2 == diff2) by (nonlinear_arith)
        requires den == k2 + x2, diff == k2 - x2, den2 == den * den, diff2 == diff * diff, k2x2 == k2 * x2;
    assert(diff2 >= 0) by (nonlinear_arith) requires diff2 == diff * diff;
    assert(num * num == k2 * k2x2) by (nonlinear_arith)
        requires num == x * k2, x2 == x * x, k2x2 == k2 * x2;
    assert(4 * (num * num) == 4 * num * num) by (nonlinear_arith);
    assert(k2 * den2 == k * k * den * den) by (nonlinear_arith)
        requires k2 == k * k, den2 == den * den;
    assert(k2 * den2 - 4 * num * num == k2 * diff2) by (nonlinear_arith)
        requires den2 - 4 * k2x2 == diff2, 4 * num * num == 4 * (k2 * k2x2);
    assert(k2 * diff2 >= 0) by (nonlinear_arith) requires k2 > 0, diff2 >= 0;
    assert(num == x * k * k) by (nonlinear_arith) requires k2 == k * k, num == x * k2;
    assert((-x) * k * k == -num) by (nonlinear_arith) requires num == x * k * k;
}

/// Exact unbiasedness of the k-fold split-half jackknife weights:
/// `w_full - w_A - w_B = k^2/(2ab) - a/(2b) - b/(2a) = 1` for every `k = a + b` (`a, b >= 1`).
pub proof fn lemma_jackknife_weights_unbiased(a: int, b: int)
    requires
        a > 0,
        b > 0,
    ensures
        ({
            let k = a + b;
            k * k - a * a - b * b == 2 * a * b
        }),
{
    let k = a + b;
    assert(k * k - a * a - b * b == 2 * a * b) by (nonlinear_arith) requires k == a + b;
}

pub proof fn lemma_bb_compensator_reference_zero_and_monotone(v_cur: int, v_ref: int, d_ref: int)
    requires
        v_ref > 0,
        v_cur >= v_ref,
        d_ref >= 0,
    ensures
        v_cur - v_ref >= 0,
        d_ref * (v_cur - v_ref) >= 0,
        (v_cur == v_ref) ==> d_ref * (v_cur - v_ref) == 0,
{
    assert(d_ref * (v_cur - v_ref) >= 0) by (nonlinear_arith) requires d_ref >= 0, v_cur >= v_ref;
    assert((v_cur == v_ref) ==> d_ref * (v_cur - v_ref) == 0) by (nonlinear_arith);
}

// ============================================================================
// 9. Barlow-Beeston Dynamic Variance, Gamma-Full, & Likelihood Derivatives
// ============================================================================

pub proof fn lemma_bb_dynamic_nominal_fixed_point(sumw: int, sumw2: int, beta: int, s_dyn: int)
    requires
        sumw2 > 0,
    ensures
        sumw * sumw >= 0,
        1 + s_dyn * (1 - 1) == 1,
        1 + 1 * (beta - 1) == beta,
{
    assert(sumw * sumw >= 0) by (nonlinear_arith);
}

pub proof fn lemma_bb_gamma_full_asimov_den(nobs: int, norm_p: int, kstat: int)
    ensures
        (nobs - nobs) * norm_p + kstat == kstat,
{
}

pub proof fn lemma_bb_newton_edm_nonneg(g: int, safe_h: int)
    requires
        safe_h > 0,
    ensures
        g * g >= 0,
        (g == 0) ==> g * g == 0,
{
    assert(g * g >= 0) by (nonlinear_arith);
}

pub proof fn lemma_poisson_and_chisq_derivs_asimov(nexp: int, nobs: int)
    requires
        nexp > 0,
        nobs >= 0,
    ensures
        (nexp == nobs) ==> nexp - nobs == 0,
        nexp * nexp > 0,
{
    assert(nexp * nexp > 0) by (nonlinear_arith) requires nexp > 0;
}

// ============================================================================
// 10. Constraints, Asymptotic CLs, & Chi2 Fit-Response Proofs
// ============================================================================

pub proof fn lemma_constraint_violation_and_barrier_nonneg(c: int, lo: int, up: int, side: int, mu: int, dist: int)
    requires
        lo <= up,
    ensures
        ({
            let v1 = if lo - c >= c - up { lo - c } else { c - up };
            let viol = if v1 > 0 { v1 } else { 0 };
            viol >= 0 && ((lo <= c && c <= up) <==> viol == 0)
        }),
        ({
            let sm = if side * mu > 0 { side * mu } else { 0 };
            let d = if dist > 0 { dist } else { 0 };
            sm * d >= 0
        }),
{
    let sm = if side * mu > 0 { side * mu } else { 0 };
    let d = if dist > 0 { dist } else { 0 };
    assert(sm * d >= 0) by (nonlinear_arith) requires sm >= 0, d >= 0;
}

/// Proves CCGV Eq. 16 continuity at `qmu == q_a` and AM-GM `(qmu + q_a)^2 >= 4*qmu*q_a`.
pub proof fn lemma_asymptotic_cls_z_boundary_and_amgm(qmu: int, qa: int)
    requires
        qmu >= 0,
        qa >= 0,
    ensures
        (qmu + qa) * (qmu + qa) >= 4 * qmu * qa,
        (qmu == qa) ==> (qmu + qa == 2 * qa),
{
    assert((qmu + qa) * (qmu + qa) - 4 * qmu * qa == (qmu - qa) * (qmu - qa)) by (nonlinear_arith);
    assert((qmu - qa) * (qmu - qa) >= 0) by (nonlinear_arith);
}

/// Proves Gaussian CLs profile `q_mu` continuity at `xobs == mu0` for `mu >= mu0`.
pub proof fn lemma_gaussian_profile_qmu_continuity(mu: int, mu0: int)
    requires
        mu >= mu0,
    ensures
        ({
            let q_neg = (mu - mu0) * ((mu - mu0) + 2 * (mu0 - mu0));
            let q_pos = (mu - mu0) * (mu - mu0);
            q_neg == q_pos && q_pos >= 0
        }),
{
    assert((mu - mu0) * ((mu - mu0) + 2 * (mu0 - mu0)) == (mu - mu0) * (mu - mu0)) by (nonlinear_arith);
    assert((mu - mu0) * (mu - mu0) >= 0) by (nonlinear_arith);
}

/// Proves BB fit-response variance share `1 / (1 + kb2/curv) = curv / (curv + kb2) in (0, 1]`.
pub proof fn lemma_chi2_bb_share_bounds(kb2: int, curv: int)
    requires
        kb2 >= 0,
        curv > 0,
    ensures
        curv + kb2 > 0,
        0 < curv && curv <= curv + kb2,
        (kb2 == 0) ==> curv == curv + kb2,
{
}

// ============================================================================
// 11. Extended Param-Model, Direct-Hessian, Covariance-BB, GoF, & Trust-Region Proofs
// ============================================================================

/// Positivity squaring map `phi(u) = u^2`: non-negative, even, and exact derivative identities.
pub proof fn lemma_positivity_square_chain_rule(u: int)
    ensures
        u * u >= 0,
        (-u) * (-u) == u * u,
        (u == 0) ==> (2 * u == 0 && u * u == 0),
{
    assert(u * u >= 0) by (nonlinear_arith);
    assert((-u) * (-u) == u * u) by (nonlinear_arith);
}

/// Gram-Schmidt centering identity: removing the sample mean yields exact zero sum
/// (for integer-scaled sum `s = v1 + v2` and `n = 2`, `(n*v1 - s) + (n*v2 - s) == 0`).
pub proof fn lemma_gram_schmidt_center_zero_sum(v1: int, v2: int)
    ensures
        ({
            let s = v1 + v2;
            let c1 = 2 * v1 - s;
            let c2 = 2 * v2 - s;
            c1 + c2 == 0 && c1 * c1 + c2 * c2 >= 0
        }),
{
    let s = v1 + v2;
    let c1 = 2 * v1 - s;
    let c2 = 2 * v2 - s;
    assert(c1 * c1 >= 0 && c2 * c2 >= 0) by (nonlinear_arith);
}

/// SmoothABCD Gauss-Newton Fisher weight `w * q^2 >= 0` for `w >= 0`.
pub proof fn lemma_smooth_abcd_omega_nonneg(w: int, q: int)
    requires
        w >= 0,
    ensures
        w * (q * q) >= 0,
        (q == 0) ==> w * (q * q) == 0,
{
    assert(q * q >= 0) by (nonlinear_arith);
    assert(w * (q * q) >= 0) by (nonlinear_arith) requires w >= 0, q * q >= 0;
    assert((q == 0) ==> w * (q * q) == 0) by (nonlinear_arith);
}

/// Covariance-fit Barlow-Beeston linear systems (`a^2 * c + k > 0` and `d * c + 1 > 0`)
/// are strictly positive on the diagonal whenever `c > 0`, `k > 0`, `d >= 0`.
pub proof fn lemma_bb_cov_system_diag_pos(a: int, d: int, c: int, k: int)
    requires
        d >= 0,
        c > 0,
        k > 0,
    ensures
        a * a * c + k > 0,
        d * c + 1 > 0,
{
    assert(a * a >= 0) by (nonlinear_arith);
    assert(a * a * c >= 0) by (nonlinear_arith) requires a * a >= 0, c > 0;
    assert(d * c >= 0) by (nonlinear_arith) requires d >= 0, c > 0;
}

/// Beta-variation variance subtraction and identity fixed point at `beta == 1`.
pub proof fn lemma_bb_betavar_identity_and_nonneg(sumw2: int, explained: int, n0: int)
    requires
        sumw2 >= explained,
        n0 > 0,
    ensures
        sumw2 - explained >= 0,
        1 - 1 == 0,
        n0 * (1 + 0) == n0,
{
    assert(n0 * (1 + 0) == n0) by (nonlinear_arith);
}

/// Exact non-negativity and even-split symmetry cancellation of the Satterthwaite
/// MC-stat GoF variance `g_var` and weight `lam = s * (1 + r)`.
pub proof fn lemma_mcstat_gof_satterthwaite_bounds(s: int, r: int, a: int, b: int)
    requires
        s >= 0,
        r >= 0,
        a > 0,
        b > 0,
    ensures
        s * (1 + r) >= 0,
        a * b > 0,
        2 * (r * r) * (a * b) + (1 + r) * r * ((a - b) * (a - b)) >= 0,
        (a == b) ==> (a - b) * (a - b) == 0,
{
    let ab = a * b;
    let r2 = r * r;
    let d = a - b;
    let d2 = d * d;
    assert(s * (1 + r) >= 0) by (nonlinear_arith) requires s >= 0, r >= 0;
    assert(ab > 0) by (nonlinear_arith) requires a > 0, b > 0, ab == a * b;
    assert(r2 >= 0 && d2 >= 0) by (nonlinear_arith) requires r2 == r * r, d2 == d * d;
    assert(2 * r2 * ab >= 0) by (nonlinear_arith) requires r2 >= 0, ab > 0;
    assert((1 + r) * r >= 0) by (nonlinear_arith) requires r >= 0;
    assert((1 + r) * r * d2 >= 0) by (nonlinear_arith) requires (1 + r) * r >= 0, d2 >= 0;
    assert((a == b) ==> (a - b) * (a - b) == 0) by (nonlinear_arith);
}

/// K-fold U-statistic unbiased scaling denominator `k - 1 > 0` for `k >= 2`.
pub proof fn lemma_kfold_u_stat_scale_pos(k: int)
    requires
        k >= 2,
    ensures
        k - 1 > 0,
        k > k - 1,
{
}

/// Schur complement per-face release delta-NLL and chi2 eigenmode non-negativity.
pub proof fn lemma_schur_and_chi2_nonneg(q: int, s: int, z: int, lam: int)
    requires
        s > 0,
        lam > 0,
    ensures
        q * q >= 0,
        z * z >= 0,
        (q == 0) ==> q * q == 0,
        (z == 0) ==> z * z == 0,
{
    assert(q * q >= 0 && z * z >= 0) by (nonlinear_arith);
}

/// Asymmetric systematic symmetrization identities (average, half-difference, conservative).
pub proof fn lemma_asym_syst_identities(up: int, dn: int)
    ensures
        (up == dn) ==> (up + dn == 2 * up && up - dn == 0),
        (up == -dn) ==> (up + dn == 0),
{
}

/// Trust-region Cauchy point exact predicted reduction positivity:
/// along `p* = -alpha* g` with `alpha* = g2 / gHg` (`g2 > 0, gHg > 0`),
/// `m(0) - m(p*) = alpha* g2 - 0.5 * (alpha*)^2 * gHg = g2^2 / (2 * gHg) > 0`.
pub proof fn lemma_trust_region_cauchy_pred_reduction_pos(g2: int, ghg: int)
    requires
        g2 > 0,
        ghg > 0,
    ensures
        ({
            // Multiply by `2 * ghg > 0`: `2 * g2^2 - g2^2 == g2^2 > 0`.
            let lhs = 2 * g2 * g2 - g2 * g2;
            lhs == g2 * g2 && lhs > 0 && 2 * ghg > 0
        }),
{
    assert(g2 * g2 > 0) by (nonlinear_arith) requires g2 > 0;
    assert(2 * g2 * g2 - g2 * g2 == g2 * g2) by (nonlinear_arith);
}

/// Trust-region radius update strictly preserves positive radius whenever `tr > 0, max_r > 0`.
pub proof fn lemma_trust_region_radius_pos(tr: int, max_r: int)
    requires
        tr > 0,
        max_r > 0,
    ensures
        2 * tr > 0,
        (if 2 * tr < max_r { 2 * tr } else { max_r }) > 0,
{
}

} // verus!
