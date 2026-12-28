"""Rigorous outward-rounded Interval-Taylor FP rounding verifier and static quantization guard.

Implements First-Order Taylor Error Form with rigorous Second-Order Remainder Bounds
(FPTaylor Theorem 1, Solovyev et al.) over outward-rounded arbitrary-precision
interval arithmetic (`mpmath.iv`, 50 decimal digits) with adaptive box subdivision.

Supports:
1. Direct verification of Verus-emitted Python SSA JAX kernels (`_verified_kernels.py`)
   via `ast.parse`.
2. Direct parsing & verification of standard FPTaylor `.txt` problem specifications
   emitted by `engine/verus_hep_ir/src/emit_fptaylor.rs` (`Variables`, `Definitions`,
   `Expressions` with `rnd64`/`rnd32`/`rnd16_affine`).
3. Static quantization sensitivity analysis (`check_quantization_sensitivity`) modeling
   SCETlib's multi-scale `muF` Chebyshev table contraction and `scale_kappa_F` HVP
   amplification under per-element IEEE `f32`/`f64` vs shared per-`(u,r)` `int16`
   affine quantization (`SCETLIB_DVAR_INT16`).
"""

from __future__ import annotations

import ast
import heapq
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import mpmath
from mpmath import iv, mp

from .contracts import CheckResult
from .paths import framework_config, framework_root, rabbit_python_root, repo_root

# Configure rigorous precision: 50 decimal digits for outward-rounded iv (~169 bits),
# and 65 decimal digits for high-precision monotone endpoint evaluation padded outward.
_IV_DPS = 50
_MP_DPS = 65
iv.dps = _IV_DPS
mp.dps = _MP_DPS

# Outward-rounding safety pad for monotone mp.mpf endpoint evaluations (>> 10^-64, << 2^-53)
_MONOTONE_PAD_REL = mp.mpf("1e-50")
_MONOTONE_PAD_ABS = mp.mpf("1e-55")


class DomainError(ValueError):
    """Fail-closed domain or finiteness error during rigorous interval evaluation."""


@dataclass(frozen=True)
class PrecisionSpec:
    name: str
    u: Any  # mp.mpf unit roundoff
    eta: Any  # mp.mpf subnormal underflow bound
    mantissa_bits: int
    affine_half_step: Optional[Any] = None


def get_precision_spec(name: str, *, affine_scale: Optional[float] = None) -> PrecisionSpec:
    low = name.strip().lower()
    if low in ("f64", "float64", "binary64", "rnd64"):
        return PrecisionSpec("f64", mp.ldexp(1, -53), mp.ldexp(1, -1075), 53)
    if low in ("f32", "float32", "binary32", "rnd32"):
        return PrecisionSpec("f32", mp.ldexp(1, -24), mp.ldexp(1, -150), 24)
    if low in ("int16_affine", "rnd16_affine", "i16"):
        if affine_scale is not None:
            half_step = mp.mpf(str(affine_scale)) / mp.mpf(2)
            return PrecisionSpec("int16_affine", mp.mpf(0), mp.mpf(0), 15, affine_half_step=half_step)
        # Relative quantization half-step when scale equals max magnitude: 1 / (2 * 32767)
        return PrecisionSpec("int16_affine", mp.mpf(1) / mp.mpf(65534), mp.mpf(0), 15)
    raise ValueError(f"Unsupported floating-point precision spec: {name!r}")


# ============================================================================
# 1. Outward-Rounded `mpmath.iv` Primitives
# ============================================================================

def _ensure_dps() -> None:
    if iv.dps < _IV_DPS:
        iv.dps = _IV_DPS
    if mp.dps < _MP_DPS:
        mp.dps = _MP_DPS


def _to_iv(val: Union[int, float, str, Any]) -> Any:
    _ensure_dps()
    if isinstance(val, iv.mpf):
        return val
    if isinstance(val, (int, float)):
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            raise DomainError(f"Non-finite constant: {val}")
        # Use exact decimal string representation to preserve exact float value in iv
        return iv.mpf(repr(float(val)))
    if isinstance(val, str):
        return iv.mpf(val.strip())
    return iv.mpf(val)


def _iv_from_bounds(lo: Union[int, float, str, Any], hi: Union[int, float, str, Any]) -> Any:
    _ensure_dps()
    lo_iv = _to_iv(lo)
    hi_iv = _to_iv(hi)
    a = mp.make_mpf(lo_iv._mpi_[0])
    b = mp.make_mpf(hi_iv._mpi_[1])
    if mp.isnan(a) or mp.isnan(b) or mp.isinf(a) or mp.isinf(b):
        raise DomainError(f"Non-finite interval bounds: [{lo}, {hi}]")
    if a > b:
        raise DomainError(f"Inverted interval bounds: [{lo}, {hi}]")
    return iv.mpf([a, b])


def _iv_lo(x: Any) -> Any:
    return mp.make_mpf(x._mpi_[0])


def _iv_hi(x: Any) -> Any:
    return mp.make_mpf(x._mpi_[1])


def _check_finite_iv(x: Any, ctx: str) -> Any:
    a = _iv_lo(x)
    b = _iv_hi(x)
    if mp.isnan(a) or mp.isnan(b) or mp.isinf(a) or mp.isinf(b):
        raise DomainError(f"Non-finite enclosure in {ctx}: [{a}, {b}]")
    return x


def _iv_mag(x: Any) -> Any:
    """Exact upper bound on max(|v| for v in x) as mp.mpf."""
    a = _iv_lo(x)
    b = _iv_hi(x)
    if mp.isnan(a) or mp.isnan(b) or mp.isinf(a) or mp.isinf(b):
        raise DomainError(f"Non-finite interval in magnitude: [{a}, {b}]")
    return max(abs(a), abs(b))


def _iv_mig(x: Any) -> Any:
    """Exact lower bound on min(|v| for v in x) as mp.mpf (0 if 0 in x)."""
    a = _iv_lo(x)
    b = _iv_hi(x)
    if a <= 0 <= b:
        return mp.mpf(0)
    return min(abs(a), abs(b))


def _iv_hull(x: Any, y: Any) -> Any:
    return iv.mpf([min(_iv_lo(x), _iv_lo(y)), max(_iv_hi(x), _iv_hi(y))])


def _iv_abs(x: Any) -> Any:
    a = _iv_lo(x)
    b = _iv_hi(x)
    if a >= 0:
        return x
    if b <= 0:
        return -x
    return iv.mpf([mp.mpf(0), max(-a, b)])


def _iv_square(x: Any) -> Any:
    a = _iv_lo(x)
    b = _iv_hi(x)
    if a >= 0:
        return x * x
    if b <= 0:
        return (-x) * (-x)
    m = max(-a, b)
    hi_sq = _iv_hi(iv.mpf(m) * iv.mpf(m))
    return iv.mpf([mp.mpf(0), hi_sq])


def _pad_monotone(
    val_lo: Any,
    val_hi: Any,
    *,
    clamp_lo: Optional[Any] = None,
    clamp_hi: Optional[Any] = None,
    ctx: str = "monotone",
) -> Any:
    if mp.isnan(val_lo) or mp.isnan(val_hi) or mp.isinf(val_lo) or mp.isinf(val_hi):
        raise DomainError(f"Non-finite value in {ctx}: [{val_lo}, {val_hi}]")
    pad_lo = max(abs(val_lo) * _MONOTONE_PAD_REL, _MONOTONE_PAD_ABS)
    pad_hi = max(abs(val_hi) * _MONOTONE_PAD_REL, _MONOTONE_PAD_ABS)
    lo = val_lo - pad_lo
    hi = val_hi + pad_hi
    if clamp_lo is not None and lo < clamp_lo:
        lo = clamp_lo
    if clamp_hi is not None and hi > clamp_hi:
        hi = clamp_hi
    return iv.mpf([lo, hi])


def _iv_monotone_inc(
    x: Any,
    fn: Callable[[Any], Any],
    *,
    clamp_lo: Optional[Any] = None,
    clamp_hi: Optional[Any] = None,
    ctx: str = "monotone_inc",
) -> Any:
    _ensure_dps()
    _check_finite_iv(x, ctx)
    a = _iv_lo(x)
    b = _iv_hi(x)
    return _pad_monotone(fn(a), fn(b), clamp_lo=clamp_lo, clamp_hi=clamp_hi, ctx=ctx)


def _iv_monotone_dec(
    x: Any,
    fn: Callable[[Any], Any],
    *,
    clamp_lo: Optional[Any] = None,
    clamp_hi: Optional[Any] = None,
    ctx: str = "monotone_dec",
) -> Any:
    _ensure_dps()
    _check_finite_iv(x, ctx)
    a = _iv_lo(x)
    b = _iv_hi(x)
    return _pad_monotone(fn(b), fn(a), clamp_lo=clamp_lo, clamp_hi=clamp_hi, ctx=ctx)


def _iv_exp(x: Any) -> Any:
    _check_finite_iv(x, "exp")
    if _iv_hi(x) > mp.mpf("709.78"):
        raise DomainError(f"exp overflow risk on enclosure [{_iv_lo(x)}, {_iv_hi(x)}]")
    return _check_finite_iv(iv.exp(x), "exp")


def _iv_expm1(x: Any) -> Any:
    _check_finite_iv(x, "expm1")
    if _iv_hi(x) > mp.mpf("709.78"):
        raise DomainError(f"expm1 overflow risk on enclosure [{_iv_lo(x)}, {_iv_hi(x)}]")
    return _iv_monotone_inc(x, mp.expm1, clamp_lo=mp.mpf(-1), ctx="expm1")


def _iv_log(x: Any) -> Any:
    _check_finite_iv(x, "log")
    if _iv_lo(x) <= 0:
        raise DomainError(f"log domain violation: enclosure [{_iv_lo(x)}, {_iv_hi(x)}] <= 0")
    return _check_finite_iv(iv.log(x), "log")


def _iv_log1p(x: Any) -> Any:
    _check_finite_iv(x, "log1p")
    if _iv_lo(x) <= mp.mpf(-1):
        raise DomainError(f"log1p domain violation: enclosure [{_iv_lo(x)}, {_iv_hi(x)}] <= -1")
    return _iv_monotone_inc(x, mp.log1p, ctx="log1p")


def _iv_sqrt(x: Any) -> Any:
    _check_finite_iv(x, "sqrt")
    if _iv_lo(x) <= 0:
        raise DomainError(f"sqrt domain violation (non-positive or singular derivative): [{_iv_lo(x)}, {_iv_hi(x)}]")
    return _check_finite_iv(iv.sqrt(x), "sqrt")


def _iv_tanh(x: Any) -> Any:
    return _iv_monotone_inc(x, mp.tanh, clamp_lo=mp.mpf(-1), clamp_hi=mp.mpf(1), ctx="tanh")


def _iv_sinh(x: Any) -> Any:
    _check_finite_iv(x, "sinh")
    if _iv_mag(x) > mp.mpf("709.0"):
        raise DomainError(f"sinh overflow risk on enclosure [{_iv_lo(x)}, {_iv_hi(x)}]")
    return _iv_monotone_inc(x, mp.sinh, ctx="sinh")


def _iv_cosh(x: Any) -> Any:
    _check_finite_iv(x, "cosh")
    if _iv_mag(x) > mp.mpf("709.0"):
        raise DomainError(f"cosh overflow risk on enclosure [{_iv_lo(x)}, {_iv_hi(x)}]")
    ax = _iv_abs(x)
    return _iv_monotone_inc(ax, mp.cosh, clamp_lo=mp.mpf(1), ctx="cosh")


def _iv_sin(x: Any) -> Any:
    _check_finite_iv(x, "sin")
    res = iv.sin(x)
    return iv.mpf([max(_iv_lo(res), mp.mpf(-1)), min(_iv_hi(res), mp.mpf(1))])


def _iv_cos(x: Any) -> Any:
    _check_finite_iv(x, "cos")
    res = iv.cos(x)
    return iv.mpf([max(_iv_lo(res), mp.mpf(-1)), min(_iv_hi(res), mp.mpf(1))])


def _iv_erf(x: Any) -> Any:
    return _iv_monotone_inc(x, mp.erf, clamp_lo=mp.mpf(-1), clamp_hi=mp.mpf(1), ctx="erf")


def _iv_erfc(x: Any) -> Any:
    return _iv_monotone_dec(x, mp.erfc, clamp_lo=mp.mpf(0), clamp_hi=mp.mpf(2), ctx="erfc")


def _mp_softplus(t: Any) -> Any:
    if t > mp.mpf(40):
        return t + mp.log1p(mp.exp(-t))
    if t < mp.mpf(-40):
        return mp.exp(t)
    return mp.log1p(mp.exp(t))


def _mp_sigmoid(t: Any) -> Any:
    if t >= 0:
        z = mp.exp(-t)
        return mp.mpf(1) / (mp.mpf(1) + z)
    z = mp.exp(t)
    return z / (mp.mpf(1) + z)


def _iv_softplus(x: Any) -> Any:
    return _iv_monotone_inc(x, _mp_softplus, clamp_lo=mp.mpf(0), ctx="softplus")


def _iv_sigmoid(x: Any) -> Any:
    return _iv_monotone_inc(x, _mp_sigmoid, clamp_lo=mp.mpf(0), clamp_hi=mp.mpf(1), ctx="sigmoid")


def _up_add(a: Any, b: Any) -> Any:
    return _iv_hi(iv.mpf(a) + iv.mpf(b))


def _up_mul(a: Any, b: Any) -> Any:
    return _iv_hi(iv.mpf(a) * iv.mpf(b))


def _up_div(a: Any, b: Any) -> Any:
    if b <= 0:
        raise DomainError(f"Non-positive divisor in upward bound: {b}")
    return _iv_hi(iv.mpf(a) / iv.mpf(b))


def _is_exact_dyadic(val: float, prec: PrecisionSpec) -> bool:
    """Return True if Python float `val` is exactly representable in `prec` without rounding."""
    if val == 0.0:
        return True
    if math.isnan(val) or math.isinf(val):
        return False
    m, e = math.frexp(abs(val))
    # m in [0.5, 1.0); exact in binary53 always for Python float, check if exact in prec.mantissa_bits
    scaled = math.ldexp(m, prec.mantissa_bits)
    if scaled != math.floor(scaled):
        return False
    # Check exponent range
    if prec.name == "f64":
        return -1021 <= e <= 1024
    if prec.name == "f32":
        return -125 <= e <= 128
    return False


# ============================================================================
# 2. FPTaylor Theorem 1: First-Order Taylor Form + Second-Order Remainder
# ============================================================================

class _BoolVal:
    TRUE = "TRUE"
    FALSE = "FALSE"
    MAYBE = "MAYBE"


class ErrorLedger:
    """Tracks independent rounding-error symbols e_k with bounds |e_k| <= u_k."""

    def __init__(self) -> None:
        self.u: List[Any] = []
        self.n_ops: int = 0

    def new_error(self, u_bound: Any, *, count_op: bool = True) -> int:
        idx = len(self.u)
        self.u.append(u_bound)
        if count_op:
            self.n_ops += 1
        return idx


@dataclass
class TaylorVal:
    """First-order Taylor rounding form: v_tilde = v + sum_k S_k * e_k + rho, |rho| <= rem."""

    val: Any  # iv.mpf enclosure of exact real value
    sens: Dict[int, Any] = field(default_factory=dict)  # err_id -> iv.mpf
    rem: Any = field(default_factory=lambda: mp.mpf(0))  # mp.mpf >= 0 upper bound on |rho|

    def first_order_err(self, ledger: ErrorLedger) -> Any:
        acc = iv.mpf(0)
        for k, s in self.sens.items():
            acc = acc + iv.mpf(_iv_mag(s)) * iv.mpf(ledger.u[k])
        return _iv_hi(acc)

    def total_abs_err(self, ledger: ErrorLedger) -> Any:
        return _up_add(self.first_order_err(ledger), self.rem)

    def fp_enclosure(self, ledger: ErrorLedger) -> Any:
        e = self.total_abs_err(ledger)
        return _check_finite_iv(self.val + iv.mpf([-e, e]), "fp_enclosure")


def _tv_exact_const(v: Any) -> TaylorVal:
    return TaylorVal(val=_check_finite_iv(_to_iv(v), "const"), sens={}, rem=mp.mpf(0))


def _tv_rounded_const(v_iv: Any, ledger: ErrorLedger, prec: PrecisionSpec, *, exact: bool = False) -> TaylorVal:
    v_iv = _check_finite_iv(v_iv, "const")
    if exact or prec.u == 0:
        return TaylorVal(val=v_iv, sens={}, rem=mp.mpf(0))
    if prec.affine_half_step is not None:
        k = ledger.new_error(prec.affine_half_step, count_op=False)
        return TaylorVal(val=v_iv, sens={k: iv.mpf(1)}, rem=mp.mpf(0))
    k = ledger.new_error(prec.u, count_op=False)
    return TaylorVal(val=v_iv, sens={k: v_iv}, rem=prec.eta)


def _apply_round(
    tv: TaylorVal,
    ledger: ErrorLedger,
    prec: PrecisionSpec,
    *,
    libm_ulps: float = 1.0,
) -> TaylorVal:
    """Apply rounding model: z_tilde = (z + dz)(1 + e_k) + d_k, |e_k| <= libm_ulps * u."""
    _check_finite_iv(tv.val, "round")
    if prec.affine_half_step is not None:
        k = ledger.new_error(prec.affine_half_step, count_op=True)
        ns = dict(tv.sens)
        ns[k] = iv.mpf(1)
        return TaylorVal(val=tv.val, sens=ns, rem=tv.rem)
    u_op = _up_mul(mp.mpf(str(libm_ulps)), prec.u)
    e_pre = tv.total_abs_err(ledger)
    k = ledger.new_error(u_op, count_op=True)
    ns = dict(tv.sens)
    ns[k] = tv.val
    # Higher-order cross term |dz * e_k| <= e_pre * u_op plus subnormal eta
    new_rem = _up_add(tv.rem, _up_add(_up_mul(e_pre, u_op), prec.eta))
    return TaylorVal(val=tv.val, sens=ns, rem=new_rem)


def _tv_neg(a: TaylorVal) -> TaylorVal:
    return TaylorVal(val=-a.val, sens={k: -s for k, s in a.sens.items()}, rem=a.rem)


def _tv_add(a: TaylorVal, b: TaylorVal, ledger: ErrorLedger, prec: Optional[PrecisionSpec]) -> TaylorVal:
    v = _check_finite_iv(a.val + b.val, "add")
    ns: Dict[int, Any] = dict(a.sens)
    for k, s in b.sens.items():
        ns[k] = (ns[k] + s) if k in ns else s
    rem = _up_add(a.rem, b.rem)
    out = TaylorVal(val=v, sens=ns, rem=rem)
    return _apply_round(out, ledger, prec) if prec is not None else out


def _tv_sub(a: TaylorVal, b: TaylorVal, ledger: ErrorLedger, prec: Optional[PrecisionSpec]) -> TaylorVal:
    v = _check_finite_iv(a.val - b.val, "sub")
    ns: Dict[int, Any] = dict(a.sens)
    for k, s in b.sens.items():
        ns[k] = (ns[k] - s) if k in ns else (-s)
    rem = _up_add(a.rem, b.rem)
    out = TaylorVal(val=v, sens=ns, rem=rem)
    return _apply_round(out, ledger, prec) if prec is not None else out


def _tv_mul(a: TaylorVal, b: TaylorVal, ledger: ErrorLedger, prec: Optional[PrecisionSpec]) -> TaylorVal:
    if a is b:
        return _tv_square(a, ledger, prec)
    v = _check_finite_iv(a.val * b.val, "mul")
    ns: Dict[int, Any] = {}
    keys = set(a.sens.keys()) | set(b.sens.keys())
    for k in keys:
        term = iv.mpf(0)
        if k in a.sens:
            term = term + b.val * a.sens[k]
        if k in b.sens:
            term = term + a.val * b.sens[k]
        ns[k] = term
    ea = a.total_abs_err(ledger)
    eb = b.total_abs_err(ledger)
    rem = _up_add(
        _up_add(_up_mul(_iv_mag(b.val), a.rem), _up_mul(_iv_mag(a.val), b.rem)),
        _up_mul(ea, eb),
    )
    out = TaylorVal(val=v, sens=ns, rem=rem)
    return _apply_round(out, ledger, prec) if prec is not None else out


def _tv_square(a: TaylorVal, ledger: ErrorLedger, prec: Optional[PrecisionSpec]) -> TaylorVal:
    v = _check_finite_iv(_iv_square(a.val), "square")
    two_a = iv.mpf(2) * a.val
    ns = {k: two_a * s for k, s in a.sens.items()}
    ea = a.total_abs_err(ledger)
    rem = _up_add(_up_mul(_iv_mag(two_a), a.rem), _up_mul(ea, ea))
    out = TaylorVal(val=v, sens=ns, rem=rem)
    return _apply_round(out, ledger, prec) if prec is not None else out


def _tv_div(a: TaylorVal, b: TaylorVal, ledger: ErrorLedger, prec: Optional[PrecisionSpec]) -> TaylorVal:
    b_fp = b.fp_enclosure(ledger)
    if (_iv_lo(b.val) <= 0 <= _iv_hi(b.val)) or (_iv_lo(b_fp) <= 0 <= _iv_hi(b_fp)):
        raise DomainError(
            f"Division by interval enclosing zero: exact=[{_iv_lo(b.val)}, {_iv_hi(b.val)}], "
            f"fp=[{_iv_lo(b_fp)}, {_iv_hi(b_fp)}]"
        )
    inv_b = iv.mpf(1) / b.val
    v = _check_finite_iv(a.val / b.val, "div")
    a_over_b2 = v / b.val
    ns: Dict[int, Any] = {}
    keys = set(a.sens.keys()) | set(b.sens.keys())
    for k in keys:
        term = iv.mpf(0)
        if k in a.sens:
            term = term + inv_b * a.sens[k]
        if k in b.sens:
            term = term - a_over_b2 * b.sens[k]
        ns[k] = term
    ea = a.total_abs_err(ledger)
    eb = b.total_abs_err(ledger)
    # Exact remainder: (-b*da*db + a*db^2) / (b^2 * (b + db))
    r1 = _up_add(_up_mul(_iv_mag(inv_b), a.rem), _up_mul(_iv_mag(a_over_b2), b.rem))
    inv_b_bfp = iv.mpf(1) / (b.val * b_fp)
    a_over_b2_bfp = a_over_b2 / b_fp
    r2 = _up_add(_up_mul(_iv_mag(inv_b_bfp), _up_mul(ea, eb)), _up_mul(_iv_mag(a_over_b2_bfp), _up_mul(eb, eb)))
    out = TaylorVal(val=v, sens=ns, rem=_up_add(r1, r2))
    return _apply_round(out, ledger, prec) if prec is not None else out


def _tv_unary_smooth(
    a: TaylorVal,
    ledger: ErrorLedger,
    prec: Optional[PrecisionSpec],
    *,
    f_iv: Callable[[Any], Any],
    df_iv: Callable[[Any], Any],
    d2f_iv: Callable[[Any], Any],
    domain_check: Optional[Callable[[Any], None]] = None,
    libm_ulps: float = 2.0,
    ctx: str = "unary",
) -> TaylorVal:
    a_fp = a.fp_enclosure(ledger)
    if domain_check is not None:
        domain_check(a.val)
        domain_check(a_fp)
    v = _check_finite_iv(f_iv(a.val), ctx)
    df_val = _check_finite_iv(df_iv(a.val), f"d({ctx})")
    d2f_fp = _check_finite_iv(d2f_iv(a_fp), f"d2({ctx})")
    ns = {k: df_val * s for k, s in a.sens.items()}
    ea = a.total_abs_err(ledger)
    half_d2_ea2 = _up_mul(mp.mpf("0.5"), _up_mul(_iv_mag(d2f_fp), _up_mul(ea, ea)))
    rem = _up_add(_up_mul(_iv_mag(df_val), a.rem), half_d2_ea2)
    out = TaylorVal(val=v, sens=ns, rem=rem)
    return _apply_round(out, ledger, prec, libm_ulps=libm_ulps) if prec is not None else out


def _tv_exp(a: TaylorVal, ledger: ErrorLedger, prec: Optional[PrecisionSpec]) -> TaylorVal:
    return _tv_unary_smooth(a, ledger, prec, f_iv=_iv_exp, df_iv=_iv_exp, d2f_iv=_iv_exp, libm_ulps=2.0, ctx="exp")


def _tv_expm1(a: TaylorVal, ledger: ErrorLedger, prec: Optional[PrecisionSpec]) -> TaylorVal:
    return _tv_unary_smooth(a, ledger, prec, f_iv=_iv_expm1, df_iv=_iv_exp, d2f_iv=_iv_exp, libm_ulps=2.0, ctx="expm1")


def _tv_log(a: TaylorVal, ledger: ErrorLedger, prec: Optional[PrecisionSpec]) -> TaylorVal:
    def _chk(iv_x: Any) -> None:
        if _iv_lo(iv_x) <= 0:
            raise DomainError(f"log domain violation: [{_iv_lo(iv_x)}, {_iv_hi(iv_x)}] <= 0")

    return _tv_unary_smooth(
        a,
        ledger,
        prec,
        f_iv=_iv_log,
        df_iv=lambda x: iv.mpf(1) / x,
        d2f_iv=lambda x: -(iv.mpf(1) / _iv_square(x)),
        domain_check=_chk,
        libm_ulps=2.0,
        ctx="log",
    )


def _tv_log1p(a: TaylorVal, ledger: ErrorLedger, prec: Optional[PrecisionSpec]) -> TaylorVal:
    def _chk(iv_x: Any) -> None:
        if _iv_lo(iv_x) <= mp.mpf(-1):
            raise DomainError(f"log1p domain violation: [{_iv_lo(iv_x)}, {_iv_hi(iv_x)}] <= -1")

    return _tv_unary_smooth(
        a,
        ledger,
        prec,
        f_iv=_iv_log1p,
        df_iv=lambda x: iv.mpf(1) / (iv.mpf(1) + x),
        d2f_iv=lambda x: -(iv.mpf(1) / _iv_square(iv.mpf(1) + x)),
        domain_check=_chk,
        libm_ulps=2.0,
        ctx="log1p",
    )


def _tv_sqrt(a: TaylorVal, ledger: ErrorLedger, prec: Optional[PrecisionSpec]) -> TaylorVal:
    def _chk(iv_x: Any) -> None:
        if _iv_lo(iv_x) <= 0:
            raise DomainError(f"sqrt domain violation: [{_iv_lo(iv_x)}, {_iv_hi(iv_x)}] <= 0")

    return _tv_unary_smooth(
        a,
        ledger,
        prec,
        f_iv=_iv_sqrt,
        df_iv=lambda x: iv.mpf("0.5") / _iv_sqrt(x),
        d2f_iv=lambda x: iv.mpf("-0.25") / (x * _iv_sqrt(x)),
        domain_check=_chk,
        libm_ulps=1.0,  # IEEE-754 sqrt is correctly rounded (0.5 ulp <= u)
        ctx="sqrt",
    )


def _tv_tanh(a: TaylorVal, ledger: ErrorLedger, prec: Optional[PrecisionSpec]) -> TaylorVal:
    def _df(x: Any) -> Any:
        t = _iv_tanh(x)
        return iv.mpf(1) - _iv_square(t)

    def _d2f(x: Any) -> Any:
        t = _iv_tanh(x)
        return iv.mpf(-2) * t * (iv.mpf(1) - _iv_square(t))

    return _tv_unary_smooth(a, ledger, prec, f_iv=_iv_tanh, df_iv=_df, d2f_iv=_d2f, libm_ulps=2.0, ctx="tanh")


def _tv_sinh(a: TaylorVal, ledger: ErrorLedger, prec: Optional[PrecisionSpec]) -> TaylorVal:
    return _tv_unary_smooth(a, ledger, prec, f_iv=_iv_sinh, df_iv=_iv_cosh, d2f_iv=_iv_sinh, libm_ulps=2.0, ctx="sinh")


def _tv_sin(a: TaylorVal, ledger: ErrorLedger, prec: Optional[PrecisionSpec]) -> TaylorVal:
    return _tv_unary_smooth(
        a, ledger, prec, f_iv=_iv_sin, df_iv=_iv_cos, d2f_iv=lambda x: -_iv_sin(x), libm_ulps=2.0, ctx="sin"
    )


def _tv_cos(a: TaylorVal, ledger: ErrorLedger, prec: Optional[PrecisionSpec]) -> TaylorVal:
    return _tv_unary_smooth(
        a, ledger, prec, f_iv=_iv_cos, df_iv=lambda x: -_iv_sin(x), d2f_iv=lambda x: -_iv_cos(x), libm_ulps=2.0, ctx="cos"
    )


def _tv_erf(a: TaylorVal, ledger: ErrorLedger, prec: Optional[PrecisionSpec]) -> TaylorVal:
    two_over_sqrt_pi = iv.mpf(2) / _iv_sqrt(iv.pi)
    four_over_sqrt_pi = iv.mpf(4) / _iv_sqrt(iv.pi)

    def _df(x: Any) -> Any:
        return two_over_sqrt_pi * _iv_exp(-_iv_square(x))

    def _d2f(x: Any) -> Any:
        return -four_over_sqrt_pi * x * _iv_exp(-_iv_square(x))

    return _tv_unary_smooth(a, ledger, prec, f_iv=_iv_erf, df_iv=_df, d2f_iv=_d2f, libm_ulps=2.0, ctx="erf")


def _tv_erfc(a: TaylorVal, ledger: ErrorLedger, prec: Optional[PrecisionSpec]) -> TaylorVal:
    two_over_sqrt_pi = iv.mpf(2) / _iv_sqrt(iv.pi)
    four_over_sqrt_pi = iv.mpf(4) / _iv_sqrt(iv.pi)

    def _df(x: Any) -> Any:
        return -two_over_sqrt_pi * _iv_exp(-_iv_square(x))

    def _d2f(x: Any) -> Any:
        return four_over_sqrt_pi * x * _iv_exp(-_iv_square(x))

    return _tv_unary_smooth(a, ledger, prec, f_iv=_iv_erfc, df_iv=_df, d2f_iv=_d2f, libm_ulps=2.0, ctx="erfc")


def _tv_softplus(a: TaylorVal, ledger: ErrorLedger, prec: Optional[PrecisionSpec]) -> TaylorVal:
    def _d2f(x: Any) -> Any:
        s = _iv_sigmoid(x)
        return s * (iv.mpf(1) - s)

    return _tv_unary_smooth(
        a, ledger, prec, f_iv=_iv_softplus, df_iv=_iv_sigmoid, d2f_iv=_d2f, libm_ulps=2.0, ctx="softplus"
    )


def _tv_abs(a: TaylorVal, ledger: ErrorLedger) -> TaylorVal:
    a_fp = a.fp_enclosure(ledger)
    if _iv_lo(a.val) >= 0 and _iv_lo(a_fp) >= 0:
        return a
    if _iv_hi(a.val) <= 0 and _iv_hi(a_fp) <= 0:
        return _tv_neg(a)
    ns = {k: _iv_hull(s, -s) for k, s in a.sens.items()}
    return TaylorVal(val=_iv_abs(a.val), sens=ns, rem=a.rem)


def _tv_power(a: TaylorVal, b: TaylorVal, ledger: ErrorLedger, prec: Optional[PrecisionSpec]) -> TaylorVal:
    # Fast exact integer power path (handles negative bases cleanly, e.g., pow(x, 6.0))
    if not b.sens and b.rem == 0 and _iv_lo(b.val) == _iv_hi(b.val):
        b_exact = _iv_lo(b.val)
        if b_exact == mp.floor(b_exact) and 0 <= b_exact <= 16:
            n = int(b_exact)
            if n == 0:
                return _tv_exact_const(1.0)
            if n == 1:
                return a
            if n == 2:
                return _tv_square(a, ledger, prec)
            res = a
            for _ in range(n - 1):
                res = _tv_mul(res, a, ledger, prec)
            return res
    # General positive-base power: exp(b * log(a))
    la = _tv_log(a, ledger, None)
    prod = _tv_mul(b, la, ledger, None)
    return _tv_exp(prod, ledger, prec)


def _tv_hypot(a: TaylorVal, b: TaylorVal, ledger: ErrorLedger, prec: Optional[PrecisionSpec]) -> TaylorVal:
    a2 = _tv_square(a, ledger, prec)
    b2 = _tv_square(b, ledger, prec)
    s = _tv_add(a2, b2, ledger, prec)
    return _tv_sqrt(s, ledger, prec)


def _tv_maximum(a: TaylorVal, b: TaylorVal, ledger: ErrorLedger) -> TaylorVal:
    a_fp = a.fp_enclosure(ledger)
    b_fp = b.fp_enclosure(ledger)
    if _iv_lo(a.val) >= _iv_hi(b.val) and _iv_lo(a_fp) >= _iv_hi(b_fp):
        return a
    if _iv_lo(b.val) >= _iv_hi(a.val) and _iv_lo(b_fp) >= _iv_hi(a_fp):
        return b
    val = iv.mpf([max(_iv_lo(a.val), _iv_lo(b.val)), max(_iv_hi(a.val), _iv_hi(b.val))])
    keys = set(a.sens.keys()) | set(b.sens.keys())
    ns = {k: _iv_hull(a.sens.get(k, iv.mpf(0)), b.sens.get(k, iv.mpf(0))) for k in keys}
    return TaylorVal(val=val, sens=ns, rem=max(a.rem, b.rem))


def _tv_minimum(a: TaylorVal, b: TaylorVal, ledger: ErrorLedger) -> TaylorVal:
    a_fp = a.fp_enclosure(ledger)
    b_fp = b.fp_enclosure(ledger)
    if _iv_hi(a.val) <= _iv_lo(b.val) and _iv_hi(a_fp) <= _iv_lo(b_fp):
        return a
    if _iv_hi(b.val) <= _iv_lo(a.val) and _iv_hi(b_fp) <= _iv_lo(a_fp):
        return b
    val = iv.mpf([min(_iv_lo(a.val), _iv_lo(b.val)), min(_iv_hi(a.val), _iv_hi(b.val))])
    keys = set(a.sens.keys()) | set(b.sens.keys())
    ns = {k: _iv_hull(a.sens.get(k, iv.mpf(0)), b.sens.get(k, iv.mpf(0))) for k in keys}
    return TaylorVal(val=val, sens=ns, rem=max(a.rem, b.rem))


def _tv_clip(x: TaylorVal, lo: TaylorVal, hi: TaylorVal, ledger: ErrorLedger) -> TaylorVal:
    return _tv_minimum(_tv_maximum(x, lo, ledger), hi, ledger)


def _cmp_iv(op: str, a_iv: Any, b_iv: Any) -> str:
    al, ah = _iv_lo(a_iv), _iv_hi(a_iv)
    bl, bh = _iv_lo(b_iv), _iv_hi(b_iv)
    if op == "<":
        if ah < bl:
            return _BoolVal.TRUE
        if al >= bh:
            return _BoolVal.FALSE
        return _BoolVal.MAYBE
    if op == "<=":
        if ah <= bl:
            return _BoolVal.TRUE
        if al > bh:
            return _BoolVal.FALSE
        return _BoolVal.MAYBE
    if op == ">":
        if al > bh:
            return _BoolVal.TRUE
        if ah <= bl:
            return _BoolVal.FALSE
        return _BoolVal.MAYBE
    if op == ">=":
        if al >= bh:
            return _BoolVal.TRUE
        if ah < bl:
            return _BoolVal.FALSE
        return _BoolVal.MAYBE
    if op == "==":
        if al == ah == bl == bh:
            return _BoolVal.TRUE
        if ah < bl or bh < al:
            return _BoolVal.FALSE
        return _BoolVal.MAYBE
    if op == "!=":
        eq = _cmp_iv("==", a_iv, b_iv)
        if eq == _BoolVal.TRUE:
            return _BoolVal.FALSE
        if eq == _BoolVal.FALSE:
            return _BoolVal.TRUE
        return _BoolVal.MAYBE
    raise DomainError(f"Unsupported comparison operator: {op}")


def _tv_compare(op: str, a: TaylorVal, b: TaylorVal, ledger: ErrorLedger) -> str:
    c_real = _cmp_iv(op, a.val, b.val)
    c_fp = _cmp_iv(op, a.fp_enclosure(ledger), b.fp_enclosure(ledger))
    if c_real == c_fp:
        return c_real
    return _BoolVal.MAYBE


def _bool_not(c: str) -> str:
    if c == _BoolVal.TRUE:
        return _BoolVal.FALSE
    if c == _BoolVal.FALSE:
        return _BoolVal.TRUE
    return _BoolVal.MAYBE


def _bool_and(a: str, b: str) -> str:
    if a == _BoolVal.FALSE or b == _BoolVal.FALSE:
        return _BoolVal.FALSE
    if a == _BoolVal.TRUE and b == _BoolVal.TRUE:
        return _BoolVal.TRUE
    return _BoolVal.MAYBE


def _bool_or(a: str, b: str) -> str:
    if a == _BoolVal.TRUE or b == _BoolVal.TRUE:
        return _BoolVal.TRUE
    if a == _BoolVal.FALSE and b == _BoolVal.FALSE:
        return _BoolVal.FALSE
    return _BoolVal.MAYBE


def _bool_xor(a: str, b: str) -> str:
    if a == _BoolVal.MAYBE or b == _BoolVal.MAYBE:
        return _BoolVal.MAYBE
    return _BoolVal.TRUE if a != b else _BoolVal.FALSE


def _tv_where(cond: str, a: TaylorVal, b: TaylorVal) -> TaylorVal:
    if cond == _BoolVal.TRUE:
        return a
    if cond == _BoolVal.FALSE:
        return b
    # Sound conservative enclosure when branch straddles the box:
    # rounding-induced branch flip can differ by at most max |V_a - V_b|.
    val = _iv_hull(a.val, b.val)
    keys = set(a.sens.keys()) | set(b.sens.keys())
    ns = {k: _iv_hull(a.sens.get(k, iv.mpf(0)), b.sens.get(k, iv.mpf(0))) for k in keys}
    flip_gap = _iv_mag(a.val - b.val)
    rem = _up_add(max(a.rem, b.rem), flip_gap)
    return TaylorVal(val=val, sens=ns, rem=rem)


# ============================================================================
# 3. Result Schema & Adaptive Box Subdivision Driver
# ============================================================================

@dataclass(frozen=True)
class KernelBoundResult:
    kernel: str
    precision: str
    max_abs_err: float
    max_rel_err: float
    rel_err_kind: str  # "true_relative" or "scaled_by_output_mag"
    value_interval: Tuple[float, float]
    n_ops: int
    n_boxes: int
    outputs: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _eval_box_summary(
    eval_fn: Callable[[Dict[str, Any]], Tuple[List[TaylorVal], ErrorLedger]],
    box: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], int]:
    tvs, ledger = eval_fn(box)
    comps: List[Dict[str, Any]] = []
    for tv in tvs:
        abs_e = tv.total_abs_err(ledger)
        val_iv = tv.val
        mig = _iv_mig(val_iv)
        mag = _iv_mag(val_iv)
        if mig > 0:
            rel_e = _up_div(abs_e, mig)
            kind = "true_relative"
        elif mag > 0:
            rel_e = _up_div(abs_e, mag)
            kind = "scaled_by_output_mag"
        else:
            rel_e = abs_e
            kind = "zero_output"
        comps.append(
            {
                "val": val_iv,
                "abs_err": abs_e,
                "rel_err": rel_e,
                "rel_err_kind": kind,
            }
        )
    return comps, ledger.n_ops


def _split_box(box: Dict[str, Any], param_order: Sequence[str]) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
    best_name: Optional[str] = None
    best_score = mp.mpf(-1)
    for name in param_order:
        x = box[name]
        lo, hi = _iv_lo(x), _iv_hi(x)
        w = hi - lo
        if w <= 0:
            continue
        scale = max(mp.mpf(1), _iv_mag(x))
        score = w / scale
        if score > best_score:
            best_score = score
            best_name = name
    if best_name is None:
        return None
    x = box[best_name]
    lo, hi = _iv_lo(x), _iv_hi(x)
    mid = (lo + hi) * mp.mpf("0.5")
    if mid <= lo or mid >= hi:
        return None
    left = dict(box)
    right = dict(box)
    left[best_name] = iv.mpf([lo, mid])
    right[best_name] = iv.mpf([mid, hi])
    return left, right


def _verify_with_subdivision(
    kernel_name: str,
    precision_name: str,
    param_intervals: Mapping[str, Tuple[Any, Any]],
    eval_fn: Callable[[Dict[str, Any]], Tuple[List[TaylorVal], ErrorLedger]],
    *,
    max_boxes: int = 32,
) -> KernelBoundResult:
    _ensure_dps()
    param_order = list(param_intervals.keys())
    root_box = {k: _iv_from_bounds(lo, hi) for k, (lo, hi) in param_intervals.items()}
    max_boxes = max(1, int(max_boxes))

    # Each heap entry: (-priority_err_float, tie_breaker, box, comps_or_None, n_ops, depth)
    leaves: List[Tuple[Dict[str, Any], List[Dict[str, Any]], int]] = []
    heap: List[Tuple[float, int, Dict[str, Any], Optional[List[Dict[str, Any]]], int, int]] = []
    counter = 0

    def _push_box(b: Dict[str, Any], depth: int) -> None:
        nonlocal counter
        counter += 1
        try:
            comps, n_ops = _eval_box_summary(eval_fn, b)
            worst_rel = max(float(c["rel_err"]) for c in comps)
            worst_abs = max(float(c["abs_err"]) for c in comps)
            prio = worst_rel if worst_rel > 0 else worst_abs
            heapq.heappush(heap, (-prio, counter, b, comps, n_ops, depth))
        except DomainError:
            # If coarse box failed only due to wrapping and budget remains, allow splitting
            if depth < 8 and (len(heap) + len(leaves) + 2) <= max_boxes:
                split = _split_box(b, param_order)
                if split is not None:
                    _push_box(split[0], depth + 1)
                    _push_box(split[1], depth + 1)
                    return
            raise

    _push_box(root_box, 0)

    while heap and (len(heap) + len(leaves)) < max_boxes:
        neg_prio, _tid, box, comps, n_ops, depth = heapq.heappop(heap)
        split = _split_box(box, param_order)
        if split is None:
            assert comps is not None
            leaves.append((box, comps, n_ops))
            continue
        _push_box(split[0], depth + 1)
        _push_box(split[1], depth + 1)

    while heap:
        _, _, box, comps, n_ops, _ = heapq.heappop(heap)
        assert comps is not None
        leaves.append((box, comps, n_ops))

    n_outputs = len(leaves[0][1])
    out_summaries: List[Dict[str, Any]] = []
    global_max_abs = mp.mpf(0)
    global_max_rel = mp.mpf(0)
    global_rel_kind = "true_relative"
    global_val_iv = leaves[0][1][0]["val"]
    max_n_ops = max(n_ops for _, _, n_ops in leaves)

    for oi in range(n_outputs):
        v_hull = leaves[0][1][oi]["val"]
        comp_max_abs = mp.mpf(0)
        all_exclude_zero = True
        comp_true_rel = mp.mpf(0)
        for _, comps, _ in leaves:
            c = comps[oi]
            v_hull = _iv_hull(v_hull, c["val"])
            if c["abs_err"] > comp_max_abs:
                comp_max_abs = c["abs_err"]
            if c["rel_err_kind"] == "true_relative":
                if c["rel_err"] > comp_true_rel:
                    comp_true_rel = c["rel_err"]
            else:
                all_exclude_zero = False

        if all_exclude_zero:
            comp_rel = comp_true_rel
            comp_kind = "true_relative"
        else:
            mag = _iv_mag(v_hull)
            comp_rel = _up_div(comp_max_abs, mag) if mag > 0 else comp_max_abs
            comp_kind = "scaled_by_output_mag"
            global_rel_kind = "scaled_by_output_mag"

        out_summaries.append(
            {
                "output_index": oi,
                "max_abs_err": float(comp_max_abs),
                "max_rel_err": float(comp_rel),
                "rel_err_kind": comp_kind,
                "value_interval": [float(_iv_lo(v_hull)), float(_iv_hi(v_hull))],
            }
        )
        if comp_max_abs > global_max_abs:
            global_max_abs = comp_max_abs
        if comp_rel > global_max_rel:
            global_max_rel = comp_rel
        global_val_iv = _iv_hull(global_val_iv, v_hull)

    return KernelBoundResult(
        kernel=kernel_name,
        precision=precision_name,
        max_abs_err=float(global_max_abs),
        max_rel_err=float(global_max_rel),
        rel_err_kind=global_rel_kind,
        value_interval=(float(_iv_lo(global_val_iv)), float(_iv_hi(global_val_iv))),
        n_ops=max_n_ops,
        n_boxes=len(leaves),
        outputs=out_summaries,
    )


# ============================================================================
# 4. Python SSA Kernel AST Parser & Evaluator (`_verified_kernels.py`)
# ============================================================================

def _call_dotted_name(node: ast.Call) -> str:
    fn = node.func
    parts: List[str] = []
    while isinstance(fn, ast.Attribute):
        parts.append(fn.attr)
        fn = fn.value
    if isinstance(fn, ast.Name):
        parts.append(fn.id)
    return ".".join(reversed(parts))


def _eval_module_const_expr(node: ast.AST, consts: Dict[str, Any]) -> Any:
    """Evaluate module-level math constant expression into high-precision `iv.mpf`."""
    _ensure_dps()
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return _to_iv(node.value)
    if isinstance(node, ast.Name):
        if node.id in consts:
            return consts[node.id]
        raise KeyError(node.id)
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "math":
        if node.attr == "pi":
            return iv.pi
        if node.attr == "e":
            return iv.e
        raise KeyError(f"math.{node.attr}")
    if isinstance(node, ast.UnaryOp):
        v = _eval_module_const_expr(node.operand, consts)
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.UAdd):
            return v
    if isinstance(node, ast.BinOp):
        l = _eval_module_const_expr(node.left, consts)
        r = _eval_module_const_expr(node.right, consts)
        if isinstance(node.op, ast.Add):
            return l + r
        if isinstance(node.op, ast.Sub):
            return l - r
        if isinstance(node.op, ast.Mult):
            return l * r
        if isinstance(node.op, ast.Div):
            return l / r
    if isinstance(node, ast.Call):
        cname = _call_dotted_name(node)
        args = [_eval_module_const_expr(a, consts) for a in node.args]
        if cname == "math.sqrt" and len(args) == 1:
            return _iv_sqrt(args[0])
        if cname == "math.exp" and len(args) == 1:
            return _iv_exp(args[0])
        if cname == "math.log" and len(args) == 1:
            return _iv_log(args[0])
    raise KeyError(ast.dump(node))


def _extract_module_constants(tree: ast.Module) -> Dict[str, Any]:
    _ensure_dps()
    # Built-in fallback constants matching verus_hep_ir
    consts: Dict[str, Any] = {
        "_PI": iv.pi,
        "_INV_2PI": iv.mpf("0.5") / iv.pi,
        "_INV_4PI": iv.mpf("0.25") / iv.pi,
        "_INV_16PI2": iv.mpf(1) / (iv.mpf(16) * iv.pi * iv.pi),
        "_INV_64PI3": iv.mpf(1) / (iv.mpf(64) * iv.pi * iv.pi * iv.pi),
        "_INV_256PI4": iv.mpf(1) / (iv.mpf(256) * iv.pi * iv.pi * iv.pi * iv.pi),
        "_SQRT_PI_BY_2": _iv_sqrt(iv.pi / iv.mpf(2)),
        "_INV_SQRT_2": iv.mpf(1) / _iv_sqrt(iv.mpf(2)),
        "_INV_SQRT_2PI": iv.mpf(1) / _iv_sqrt(iv.mpf(2) * iv.pi),
        "_LOG_MIN_REL_WIDTH": _iv_log(iv.mpf("1e-13")),
        "_EULER_GAMMA": _to_iv("0.57721566490153286060651209008240243104215933593992"),
        "_LN2": _iv_log(iv.mpf(2)),
        "_ZETA3": _to_iv("1.2020569031595942853997381615114499907649862923405"),
        "_ZETA5": _to_iv("1.03692775514336992633"),
    }
    consts["_B0CONST"] = iv.mpf(2) * _iv_exp(-consts["_EULER_GAMMA"])

    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            try:
                consts[name] = _eval_module_const_expr(stmt.value, consts)
            except Exception:
                pass
    return consts


def _eval_py_expr(
    node: ast.AST,
    env: Dict[str, Any],
    consts: Dict[str, Any],
    ledger: ErrorLedger,
    prec: PrecisionSpec,
) -> Any:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return _BoolVal.TRUE if node.value else _BoolVal.FALSE
        if isinstance(node.value, (int, float)):
            exact = _is_exact_dyadic(float(node.value), prec)
            return _tv_rounded_const(_to_iv(node.value), ledger, prec, exact=exact)
        raise DomainError(f"Unsupported constant type in kernel AST: {type(node.value).__name__}")

    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        if node.id in consts:
            return _tv_rounded_const(consts[node.id], ledger, prec, exact=False)
        raise DomainError(f"Unbound identifier in kernel AST: {node.id!r}")

    if isinstance(node, ast.UnaryOp):
        v = _eval_py_expr(node.operand, env, consts, ledger, prec)
        if isinstance(node.op, ast.USub):
            return _tv_neg(v)
        if isinstance(node.op, ast.UAdd):
            return v
        if isinstance(node.op, ast.Invert):
            return _bool_not(v)
        raise DomainError(f"Unsupported unary op: {type(node.op).__name__}")

    if isinstance(node, ast.BinOp):
        l = _eval_py_expr(node.left, env, consts, ledger, prec)
        r = _eval_py_expr(node.right, env, consts, ledger, prec)
        if isinstance(node.op, ast.Add):
            return _tv_add(l, r, ledger, prec)
        if isinstance(node.op, ast.Sub):
            return _tv_sub(l, r, ledger, prec)
        if isinstance(node.op, ast.Mult):
            return _tv_mul(l, r, ledger, prec)
        if isinstance(node.op, ast.Div):
            return _tv_div(l, r, ledger, prec)
        if isinstance(node.op, ast.Pow):
            return _tv_power(l, r, ledger, prec)
        if isinstance(node.op, ast.BitAnd):
            return _bool_and(l, r)
        if isinstance(node.op, ast.BitOr):
            return _bool_or(l, r)
        if isinstance(node.op, ast.BitXor):
            return _bool_xor(l, r)
        raise DomainError(f"Unsupported binary op: {type(node.op).__name__}")

    if isinstance(node, ast.Compare):
        if len(node.ops) != 1 or len(node.comparators) != 1:
            raise DomainError("Chained comparisons are unsupported in SSA kernels")
        l = _eval_py_expr(node.left, env, consts, ledger, prec)
        r = _eval_py_expr(node.comparators[0], env, consts, ledger, prec)
        op_map = {
            ast.Lt: "<",
            ast.LtE: "<=",
            ast.Gt: ">",
            ast.GtE: ">=",
            ast.Eq: "==",
            ast.NotEq: "!=",
        }
        op_str = op_map.get(type(node.ops[0]))
        if op_str is None:
            raise DomainError(f"Unsupported comparison op: {type(node.ops[0]).__name__}")
        return _tv_compare(op_str, l, r, ledger)

    if isinstance(node, ast.Tuple):
        return tuple(_eval_py_expr(e, env, consts, ledger, prec) for e in node.elts)

    if isinstance(node, ast.List):
        return [_eval_py_expr(e, env, consts, ledger, prec) for e in node.elts]

    if isinstance(node, ast.Call):
        cname = _call_dotted_name(node)

        # Lazy short-circuit evaluation for jnp.where(cond, a, b) avoids spurious domain errors on untaken branches
        if cname == "jnp.where":
            if len(node.args) != 3:
                raise DomainError(f"jnp.where expects 3 args, got {len(node.args)}")
            cond = _eval_py_expr(node.args[0], env, consts, ledger, prec)
            if cond == _BoolVal.TRUE:
                return _eval_py_expr(node.args[1], env, consts, ledger, prec)
            if cond == _BoolVal.FALSE:
                return _eval_py_expr(node.args[2], env, consts, ledger, prec)
            a = _eval_py_expr(node.args[1], env, consts, ledger, prec)
            b = _eval_py_expr(node.args[2], env, consts, ledger, prec)
            return _tv_where(cond, a, b)

        if cname == "jnp.concatenate":
            items = _eval_py_expr(node.args[0], env, consts, ledger, prec)
            flat: List[TaylorVal] = []
            for it in items:
                if isinstance(it, (list, tuple)):
                    flat.extend(it)
                else:
                    flat.append(it)
            return tuple(flat)

        args = [_eval_py_expr(a, env, consts, ledger, prec) for a in node.args]

        if cname in ("jnp.square",):
            return _tv_square(args[0], ledger, prec)
        if cname in ("jnp.exp",):
            return _tv_exp(args[0], ledger, prec)
        if cname in ("jnp.expm1",):
            return _tv_expm1(args[0], ledger, prec)
        if cname in ("jnp.log",):
            return _tv_log(args[0], ledger, prec)
        if cname in ("jnp.log1p",):
            return _tv_log1p(args[0], ledger, prec)
        if cname in ("jnp.sqrt",):
            return _tv_sqrt(args[0], ledger, prec)
        if cname in ("jnp.tanh",):
            return _tv_tanh(args[0], ledger, prec)
        if cname in ("jnp.sinh",):
            return _tv_sinh(args[0], ledger, prec)
        if cname in ("jnp.sin",):
            return _tv_sin(args[0], ledger, prec)
        if cname in ("jnp.cos",):
            return _tv_cos(args[0], ledger, prec)
        if cname in ("jax.scipy.special.erf",):
            return _tv_erf(args[0], ledger, prec)
        if cname in ("jax.scipy.special.erfc",):
            return _tv_erfc(args[0], ledger, prec)
        if cname in ("jax.nn.softplus",):
            return _tv_softplus(args[0], ledger, prec)
        if cname in ("jnp.abs", "abs"):
            return _tv_abs(args[0], ledger)
        if cname in ("jnp.maximum", "max"):
            return _tv_maximum(args[0], args[1], ledger)
        if cname in ("jnp.minimum", "min"):
            return _tv_minimum(args[0], args[1], ledger)
        if cname in ("jnp.clip",):
            return _tv_clip(args[0], args[1], args[2], ledger)
        if cname in ("jnp.power",):
            return _tv_power(args[0], args[1], ledger, prec)
        if cname in ("jnp.hypot",):
            return _tv_hypot(args[0], args[1], ledger, prec)
        if cname in ("jnp.sum",):
            # Scalar elementwise verification: sum of a single element is identity
            return args[0]
        if cname in ("jnp.ones_like",):
            return _tv_exact_const(1.0)
        if cname in ("jnp.zeros_like",):
            return _tv_exact_const(0.0)
        if cname == "float":
            return args[0]

        raise DomainError(f"Unsupported call in kernel AST: {cname!r}")

    raise DomainError(f"Unsupported AST node in kernel: {type(node).__name__}")


def _eval_python_fn_on_box(
    fn_node: ast.FunctionDef,
    consts: Dict[str, Any],
    box: Dict[str, Any],
    prec: PrecisionSpec,
) -> Tuple[List[TaylorVal], ErrorLedger]:
    ledger = ErrorLedger()
    env: Dict[str, Any] = {name: TaylorVal(val=iv_val, sens={}, rem=mp.mpf(0)) for name, iv_val in box.items()}
    ret_val: Any = None
    for stmt in fn_node.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue
        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                raise DomainError(f"Non-SSA assignment in {fn_node.name}")
            env[stmt.targets[0].id] = _eval_py_expr(stmt.value, env, consts, ledger, prec)
        elif isinstance(stmt, ast.Return):
            if stmt.value is None:
                raise DomainError(f"Empty return in {fn_node.name}")
            ret_val = _eval_py_expr(stmt.value, env, consts, ledger, prec)
            break
        else:
            raise DomainError(f"Unsupported statement {type(stmt).__name__} in {fn_node.name}")

    if ret_val is None:
        raise DomainError(f"Kernel {fn_node.name} did not return a value")
    if isinstance(ret_val, (tuple, list)):
        out = [x for x in ret_val if isinstance(x, TaylorVal)]
    elif isinstance(ret_val, TaylorVal):
        out = [ret_val]
    else:
        raise DomainError(f"Kernel {fn_node.name} returned non-numeric value: {type(ret_val).__name__}")
    return out, ledger


def verify_python_kernel_source(
    source: str,
    kernel_name: str,
    intervals: Mapping[str, Tuple[Any, Any]],
    *,
    precision: str = "f64",
    max_boxes: int = 32,
) -> KernelBoundResult:
    """Verify FP rounding bounds of a Python SSA kernel from source text."""
    tree = ast.parse(source)
    consts = _extract_module_constants(tree)
    fn_node: Optional[ast.FunctionDef] = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == kernel_name:
            fn_node = node
            break
    if fn_node is None:
        raise KeyError(f"Kernel function {kernel_name!r} not found in source")

    param_names = [a.arg for a in fn_node.args.args]
    missing = [p for p in param_names if p not in intervals]
    if missing:
        raise ValueError(f"Kernel {kernel_name!r} missing intervals for parameters: {missing}")

    ordered_intervals = {p: intervals[p] for p in param_names}
    prec = get_precision_spec(precision)

    return _verify_with_subdivision(
        kernel_name,
        prec.name,
        ordered_intervals,
        lambda box: _eval_python_fn_on_box(fn_node, consts, box, prec),
        max_boxes=max_boxes,
    )


def verify_python_kernel_file(
    kernel_path: Path,
    kernel_name: str,
    intervals: Mapping[str, Tuple[Any, Any]],
    *,
    precision: str = "f64",
    max_boxes: int = 32,
) -> KernelBoundResult:
    """Verify FP rounding bounds of a Python SSA kernel inside a `_verified_kernels.py` file."""
    src = Path(kernel_path).read_text(encoding="utf-8")
    return verify_python_kernel_source(
        src, kernel_name, intervals, precision=precision, max_boxes=max_boxes
    )


# ============================================================================
# 5. Standard FPTaylor `.txt` Spec Parser & Verifier (`emit_fptaylor.rs`)
# ============================================================================

@dataclass(frozen=True)
class FPTaylorVariable:
    name: str
    var_type: str  # "float64", "float32", "real", "int16_affine"
    lo: str
    hi: str


@dataclass(frozen=True)
class FPTaylorSpec:
    variables: List[FPTaylorVariable]
    constants: List[Tuple[str, str]]
    definitions: List[Tuple[str, str]]
    expressions: List[Tuple[str, str]]


_FP_TOKEN_RE = re.compile(
    r"""
    \s*(?:
        (?P<NUMBER>(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)
      | (?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)
      | (?P<OP>\*\*|[+\-*/^(),])
    )
    """,
    re.VERBOSE,
)


def _tokenize_fp_expr(expr: str) -> List[Tuple[str, str]]:
    tokens: List[Tuple[str, str]] = []
    pos = 0
    n = len(expr)
    while pos < n:
        if expr[pos].isspace():
            pos += 1
            continue
        m = _FP_TOKEN_RE.match(expr, pos)
        if not m or m.end() == pos:
            raise DomainError(f"Unexpected token in FPTaylor expression at col {pos}: {expr[pos:pos + 20]!r}")
        kind = m.lastgroup
        assert kind is not None
        tokens.append((kind, m.group(kind)))
        pos = m.end()
    tokens.append(("EOF", ""))
    return tokens


class _FPTaylorExprParser:
    """Recursive-descent evaluator for FPTaylor expressions with explicit rnd64/rnd32/rnd16_affine."""

    def __init__(
        self,
        tokens: List[Tuple[str, str]],
        env: Dict[str, TaylorVal],
        ledger: ErrorLedger,
        *,
        affine_scale: Optional[float] = None,
    ) -> None:
        self.tokens = tokens
        self.pos = 0
        self.env = env
        self.ledger = ledger
        self.affine_scale = affine_scale

    def _peek(self) -> Tuple[str, str]:
        return self.tokens[self.pos]

    def _eat(self, expected_kind: Optional[str] = None, expected_val: Optional[str] = None) -> Tuple[str, str]:
        tok = self.tokens[self.pos]
        if expected_kind is not None and tok[0] != expected_kind:
            raise DomainError(f"Expected {expected_kind}, got {tok}")
        if expected_val is not None and tok[1] != expected_val:
            raise DomainError(f"Expected {expected_val!r}, got {tok}")
        self.pos += 1
        return tok

    def parse(self) -> TaylorVal:
        val = self._parse_add()
        if self._peek()[0] != "EOF":
            raise DomainError(f"Trailing tokens in FPTaylor expression: {self._peek()}")
        return val

    def _parse_add(self) -> TaylorVal:
        lhs = self._parse_mul()
        while self._peek()[0] == "OP" and self._peek()[1] in ("+", "-"):
            op = self._eat()[1]
            rhs = self._parse_mul()
            lhs = _tv_add(lhs, rhs, self.ledger, None) if op == "+" else _tv_sub(lhs, rhs, self.ledger, None)
        return lhs

    def _parse_mul(self) -> TaylorVal:
        lhs = self._parse_pow()
        while self._peek()[0] == "OP" and self._peek()[1] in ("*", "/"):
            op = self._eat()[1]
            rhs = self._parse_pow()
            lhs = _tv_mul(lhs, rhs, self.ledger, None) if op == "*" else _tv_div(lhs, rhs, self.ledger, None)
        return lhs

    def _parse_pow(self) -> TaylorVal:
        lhs = self._parse_unary()
        if self._peek()[0] == "OP" and self._peek()[1] in ("^", "**"):
            self._eat()
            rhs = self._parse_pow()
            return _tv_power(lhs, rhs, self.ledger, None)
        return lhs

    def _parse_unary(self) -> TaylorVal:
        if self._peek()[0] == "OP" and self._peek()[1] == "-":
            self._eat()
            return _tv_neg(self._parse_unary())
        if self._peek()[0] == "OP" and self._peek()[1] == "+":
            self._eat()
            return self._parse_unary()
        return self._parse_primary()

    def _parse_primary(self) -> TaylorVal:
        kind, val = self._peek()
        if kind == "NUMBER":
            self._eat()
            return _tv_exact_const(val)
        if kind == "OP" and val == "(":
            self._eat("OP", "(")
            inner = self._parse_add()
            self._eat("OP", ")")
            return inner
        if kind == "IDENT":
            name = self._eat("IDENT")[1]
            if self._peek()[0] == "OP" and self._peek()[1] == "(":
                return self._parse_call(name)
            if name not in self.env:
                raise DomainError(f"Unbound identifier in FPTaylor expression: {name!r}")
            return self.env[name]
        raise DomainError(f"Unexpected token in FPTaylor expression: {kind}:{val!r}")

    def _parse_call(self, name: str) -> TaylorVal:
        self._eat("OP", "(")
        args: List[TaylorVal] = []
        # Look ahead for transcendental inside rnd*(...) to pick conservative libm_ulps
        inner_head = self._peek()[1] if self._peek()[0] == "IDENT" else ""
        if not (self._peek()[0] == "OP" and self._peek()[1] == ")"):
            args.append(self._parse_add())
            while self._peek()[0] == "OP" and self._peek()[1] == ",":
                self._eat("OP", ",")
                args.append(self._parse_add())
        self._eat("OP", ")")

        low = name.lower()
        if low in ("rnd64", "rnd64_ne", "rnd32", "rnd32_ne", "rnd16_affine"):
            if len(args) != 1:
                raise DomainError(f"{name} expects 1 argument, got {len(args)}")
            prec_key = "f64" if low.startswith("rnd64") else ("f32" if low.startswith("rnd32") else "int16_affine")
            prec = get_precision_spec(prec_key, affine_scale=self.affine_scale)
            is_trans = inner_head.lower() in ("exp", "expm1", "log", "log1p", "tanh", "sinh", "sin", "cos", "erf", "erfc", "pow")
            return _apply_round(args[0], self.ledger, prec, libm_ulps=2.0 if is_trans else 1.0)
        if low == "abs":
            return _tv_abs(args[0], self.ledger)
        if low == "exp":
            return _tv_exp(args[0], self.ledger, None)
        if low == "expm1":
            return _tv_expm1(args[0], self.ledger, None)
        if low == "log":
            return _tv_log(args[0], self.ledger, None)
        if low == "log1p":
            return _tv_log1p(args[0], self.ledger, None)
        if low == "sqrt":
            return _tv_sqrt(args[0], self.ledger, None)
        if low == "tanh":
            return _tv_tanh(args[0], self.ledger, None)
        if low == "sinh":
            return _tv_sinh(args[0], self.ledger, None)
        if low == "sin":
            return _tv_sin(args[0], self.ledger, None)
        if low == "cos":
            return _tv_cos(args[0], self.ledger, None)
        if low == "erf":
            return _tv_erf(args[0], self.ledger, None)
        if low == "erfc":
            return _tv_erfc(args[0], self.ledger, None)
        if low == "pow":
            return _tv_power(args[0], args[1], self.ledger, None)
        if low == "max":
            return _tv_maximum(args[0], args[1], self.ledger)
        if low == "min":
            return _tv_minimum(args[0], args[1], self.ledger)
        raise DomainError(f"Unsupported FPTaylor function: {name!r}")


_VAR_DECL_RE = re.compile(
    r"^(?P<ty>float64|float32|real|int16_affine)\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s+in\s*\[\s*(?P<lo>[^,\]]+?)\s*,\s*(?P<hi>[^\]]+?)\s*\]$"
)


def parse_fptaylor_spec(text: str) -> FPTaylorSpec:
    """Parse a standard FPTaylor `.txt` problem specification."""
    # Strip line comments (`// ...` and `# ...`)
    cleaned_lines: List[str] = []
    for raw_line in text.splitlines():
        line = re.sub(r"//.*$", "", raw_line)
        line = re.sub(r"#.*$", "", line).strip()
        if line:
            cleaned_lines.append(line)

    section: Optional[str] = None
    section_chunks: Dict[str, List[str]] = {
        "variables": [],
        "constants": [],
        "definitions": [],
        "expressions": [],
    }
    for line in cleaned_lines:
        low = line.lower().rstrip(":")
        if low in section_chunks:
            section = low
            continue
        if section is None:
            raise DomainError(f"FPTaylor text before any section header: {line!r}")
        section_chunks[section].append(line)

    def _split_stmts(lines: Sequence[str]) -> List[str]:
        joined = " ".join(lines)
        return [s.strip() for s in joined.split(";") if s.strip()]

    variables: List[FPTaylorVariable] = []
    for st in _split_stmts(section_chunks["variables"]):
        m = _VAR_DECL_RE.match(st)
        if not m:
            raise DomainError(f"Malformed FPTaylor Variables declaration: {st!r}")
        variables.append(FPTaylorVariable(m.group("name"), m.group("ty"), m.group("lo"), m.group("hi")))

    def _parse_eq_stmts(lines: Sequence[str], *, allow_bare: bool = False) -> List[Tuple[str, str]]:
        out: List[Tuple[str, str]] = []
        for idx, st in enumerate(_split_stmts(lines)):
            if "=" in st:
                lhs, rhs = st.split("=", 1)
                out.append((lhs.strip(), rhs.strip()))
            elif allow_bare:
                out.append((f"expr_{idx}", st))
            else:
                raise DomainError(f"Expected 'name = expr' in FPTaylor spec, got: {st!r}")
        return out

    constants = _parse_eq_stmts(section_chunks["constants"])
    definitions = _parse_eq_stmts(section_chunks["definitions"])
    expressions = _parse_eq_stmts(section_chunks["expressions"], allow_bare=True)

    if not expressions:
        raise DomainError("FPTaylor spec has no Expressions")

    return FPTaylorSpec(
        variables=variables,
        constants=constants,
        definitions=definitions,
        expressions=expressions,
    )


def verify_fptaylor_spec(
    text: str,
    *,
    max_boxes: int = 32,
    affine_scale: Optional[float] = None,
) -> Dict[str, KernelBoundResult]:
    """Parse and rigorously verify all Expressions in an FPTaylor `.txt` specification."""
    spec = parse_fptaylor_spec(text)
    param_intervals = {v.name: (v.lo, v.hi) for v in spec.variables}
    const_toks = [(n, _tokenize_fp_expr(e)) for n, e in spec.constants]
    def_toks = [(n, _tokenize_fp_expr(e)) for n, e in spec.definitions]
    expr_toks = [(n, _tokenize_fp_expr(e)) for n, e in spec.expressions]

    # Detect nominal precision label from definitions/expressions
    raw_low = text.lower()
    if "rnd16_affine" in raw_low:
        prec_label = "int16_affine"
    elif "rnd32" in raw_low and "rnd64" not in raw_low:
        prec_label = "f32"
    else:
        prec_label = "f64"

    results: Dict[str, KernelBoundResult] = {}
    for expr_name, toks in expr_toks:
        def _eval_box(box: Dict[str, Any], _toks: List[Tuple[str, str]] = toks) -> Tuple[List[TaylorVal], ErrorLedger]:
            ledger = ErrorLedger()
            env: Dict[str, TaylorVal] = {
                name: TaylorVal(val=iv_val, sens={}, rem=mp.mpf(0)) for name, iv_val in box.items()
            }
            for cname, ctoks in const_toks:
                env[cname] = _FPTaylorExprParser(ctoks, env, ledger, affine_scale=affine_scale).parse()
            for dname, dtoks in def_toks:
                env[dname] = _FPTaylorExprParser(dtoks, env, ledger, affine_scale=affine_scale).parse()
            val = _FPTaylorExprParser(_toks, env, ledger, affine_scale=affine_scale).parse()
            return [val], ledger

        results[expr_name] = _verify_with_subdivision(
            expr_name,
            prec_label,
            param_intervals,
            _eval_box,
            max_boxes=max_boxes,
        )
    return results


# ============================================================================
# 6. Static Quantization Sensitivity Guard (`SCETLIB_DVAR_INT16` vs `f32`)
# ============================================================================

@dataclass(frozen=True)
class QuantizationSensitivityReport:
    name: str
    storage_format: str
    verdict: str  # "PASS" or "FAIL"
    val_rel_err: float
    jac_rel_err: float
    hvp_rel_err: float
    hvp_abs_err: float
    hvp_value_interval: Tuple[float, float]
    shared_scale: Optional[float]
    amplification_factor: float
    ceiling_hvp_rel_err: float
    n_channels: int
    n_degrees: int
    diagnostic: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


DEFAULT_SCETLIB_MUF_QUANT_CONFIG: Dict[str, Any] = {
    "name": "scetlib_muf_cheb_scale_kappa_F",
    "framework": "scetlib",
    "storage_format": "f32_per_element",
    # Realistic CMS W/Z SCETlib `(u,r)` tile: 10 partonic channels sharing one per-(u,r) block
    # spanning ~3 orders of magnitude in channel weight, and degree 0..5 muF Horner coefficients
    # spanning 6 orders of magnitude (T_0 ~ 1.0 down to T_5 ~ 1e-6).
    "channel_scales": [1.0, 0.35, 0.15, 0.08, 0.04, 0.02, 0.01, 0.005, 0.002, 0.001],
    "degree_profile": [1.0, 0.025, 0.003, 0.0004, 5e-5, 1e-6],
    # Mapped muF domain coordinate u(theta) = u0 + alpha * ln(theta) for theta = scale_kappa_F
    # (span b - a = 2*ln(2) => alpha = 1/ln(2) ~= 1.442695; evaluated near upper bin edge u0 = 0.88)
    "u0": 0.88,
    "alpha": 1.4426950408889634,
    "theta_interval": [0.9, 1.1],
    "max_val_rel_err": 1e-5,
    "max_jac_rel_err": 1e-5,
    "max_hvp_rel_err": 1e-5,
    "subdivisions": 8,
}


def check_quantization_sensitivity(
    *,
    storage_format: str = "f32_per_element",
    name: str = "scetlib_muf_cheb_scale_kappa_F",
    channel_scales: Sequence[float] = DEFAULT_SCETLIB_MUF_QUANT_CONFIG["channel_scales"],
    degree_profile: Sequence[float] = DEFAULT_SCETLIB_MUF_QUANT_CONFIG["degree_profile"],
    u0: float = DEFAULT_SCETLIB_MUF_QUANT_CONFIG["u0"],
    alpha: float = DEFAULT_SCETLIB_MUF_QUANT_CONFIG["alpha"],
    theta_interval: Tuple[float, float] = (0.9, 1.1),
    max_val_rel_err: float = 1e-5,
    max_jac_rel_err: float = 1e-5,
    max_hvp_rel_err: float = 1e-5,
    subdivisions: int = 8,
) -> QuantizationSensitivityReport:
    """Statically prove value/Jacobian/HVP quantization error bounds for SCETlib muF contraction.

    Models `y(theta) = sum_c sum_d w_{c,d}(theta) * T_{u,r,c,d}` where:
      - `u(theta) = u0 + alpha * ln(theta)` (`theta = scale_kappa_F`)
      - `w_{c,d}(theta) = u(theta)^d`
      - `d(w_{c,d})/d(theta) = d * u^{d-1} * (alpha / theta)` (0 for d=0!)
      - `d^2(w_{c,d})/d(theta)^2 = d*(d-1) * u^{d-2} * (alpha/theta)^2 - d * u^{d-1} * (alpha/theta^2)` (0 for d=0!)

    Compares independent per-element IEEE storage (`f64_per_element`, `f32_per_element`)
    against shared per-`(u,r)` `int16` affine quantization (`int16_shared_affine` /
    `SCETLIB_DVAR_INT16`) using outward-rounded `mpmath.iv` arithmetic.
    """
    _ensure_dps()
    fmt = storage_format.strip().lower()
    if fmt in ("scetlib_dvar_int16", "int16", "int16_affine", "int16_shared_affine"):
        norm_fmt = "int16_shared_affine"
    elif fmt in ("f32", "float32", "f32_per_element"):
        norm_fmt = "f32_per_element"
    elif fmt in ("f64", "float64", "f64_per_element"):
        norm_fmt = "f64_per_element"
    else:
        raise ValueError(f"Unsupported storage_format for quantization guard: {storage_format!r}")

    c_scales = [_to_iv(c) for c in channel_scales]
    d_prof = [_to_iv(d) for d in degree_profile]
    n_c = len(c_scales)
    n_d = len(d_prof)
    if n_c == 0 or n_d < 3:
        raise ValueError("Quantization model requires at least 1 channel and degree >= 2 (n_degrees >= 3)")

    # Construct multi-scale table T_{c,d} = channel_scales[c] * degree_profile[d]
    table = [[c_scales[c] * d_prof[d] for d in range(n_d)] for c in range(n_c)]
    max_table_abs = max(_iv_mag(table[c][d]) for c in range(n_c) for d in range(n_d))

    shared_scale_mp: Optional[Any] = None
    if norm_fmt == "f64_per_element":
        u_rel = mp.ldexp(1, -53)
        delta_t = [[_up_mul(u_rel, _iv_mag(table[c][d])) for d in range(n_d)] for c in range(n_c)]
    elif norm_fmt == "f32_per_element":
        u_rel = mp.ldexp(1, -24)
        delta_t = [[_up_mul(u_rel, _iv_mag(table[c][d])) for d in range(n_d)] for c in range(n_c)]
    else:
        # Shared per-(u,r) int16 affine scale: S = max_{c,d} |T_{c,d}| / 32767, |delta T_{c,d}| <= S / 2
        shared_scale_mp = _up_div(max_table_abs, mp.mpf(32767))
        half_s = _up_div(shared_scale_mp, mp.mpf(2))
        delta_t = [[half_s for _ in range(n_d)] for _ in range(n_c)]

    # Pre-aggregate per-degree channel sums T_d = sum_c T_{c,d} and delta_T_d = sum_c |delta T_{c,d}|
    # (mathematically exact since w_{c,d}(theta) = u(theta)^d is shared across channels in the tile)
    t_sum_d = [iv.mpf(0) for _ in range(n_d)]
    dt_sum_d = [mp.mpf(0) for _ in range(n_d)]
    for d in range(n_d):
        s_t = iv.mpf(0)
        s_dt = mp.mpf(0)
        for c in range(n_c):
            s_t = s_t + table[c][d]
            s_dt = _up_add(s_dt, delta_t[c][d])
        t_sum_d[d] = s_t
        dt_sum_d[d] = s_dt

    u0_iv = _to_iv(u0)
    alpha_iv = _to_iv(alpha)
    th_lo, th_hi = _iv_lo(_to_iv(theta_interval[0])), _iv_hi(_to_iv(theta_interval[1]))
    if th_lo <= 0 or th_lo > th_hi:
        raise DomainError(f"Invalid positive theta_interval: {theta_interval}")

    n_sub = max(1, int(subdivisions))
    step = (th_hi - th_lo) / mp.mpf(n_sub)

    worst_val_rel = mp.mpf(0)
    worst_jac_rel = mp.mpf(0)
    worst_hvp_rel = mp.mpf(0)
    worst_hvp_abs = mp.mpf(0)
    hvp_hull: Optional[Any] = None

    for si in range(n_sub):
        a = th_lo + step * mp.mpf(si)
        b = th_hi if si == n_sub - 1 else (th_lo + step * mp.mpf(si + 1))
        th = iv.mpf([a, b])
        u = u0_iv + alpha_iv * _iv_log(th)
        du = alpha_iv / th
        d2u = -(alpha_iv / _iv_square(th))

        # Precompute u^k for k = 0..n_d-1
        u_pows = [iv.mpf(1)]
        for k in range(1, n_d):
            u_pows.append(u_pows[-1] * u)

        # Basis weights and exact 1st / 2nd derivatives wrt theta = scale_kappa_F
        y_val = iv.mpf(0)
        y_jac = iv.mpf(0)
        y_hvp = iv.mpf(0)
        err_val = mp.mpf(0)
        err_jac = mp.mpf(0)
        err_hvp = mp.mpf(0)
        for d in range(n_d):
            w0_d = u_pows[d]
            if d == 0:
                w1_d = iv.mpf(0)
                w2_d = iv.mpf(0)
            elif d == 1:
                w1_d = du
                w2_d = d2u
            else:
                d_iv = iv.mpf(d)
                w1_d = d_iv * u_pows[d - 1] * du
                w2_d = d_iv * iv.mpf(d - 1) * u_pows[d - 2] * _iv_square(du) + d_iv * u_pows[d - 1] * d2u

            t_d = t_sum_d[d]
            dt_d = dt_sum_d[d]
            y_val = y_val + w0_d * t_d
            y_jac = y_jac + w1_d * t_d
            y_hvp = y_hvp + w2_d * t_d
            err_val = _up_add(err_val, _up_mul(_iv_mag(w0_d), dt_d))
            err_jac = _up_add(err_jac, _up_mul(_iv_mag(w1_d), dt_d))
            err_hvp = _up_add(err_hvp, _up_mul(_iv_mag(w2_d), dt_d))

        hvp_hull = y_hvp if hvp_hull is None else _iv_hull(hvp_hull, y_hvp)
        if err_hvp > worst_hvp_abs:
            worst_hvp_abs = err_hvp

        val_denom = _iv_mig(y_val) if _iv_mig(y_val) > 0 else _iv_mag(y_val)
        jac_denom = _iv_mig(y_jac) if _iv_mig(y_jac) > 0 else _iv_mag(y_jac)
        hvp_denom = _iv_mig(y_hvp) if _iv_mig(y_hvp) > 0 else _iv_mag(y_hvp)

        v_rel = _up_div(err_val, val_denom) if val_denom > 0 else err_val
        j_rel = _up_div(err_jac, jac_denom) if jac_denom > 0 else err_jac
        h_rel = _up_div(err_hvp, hvp_denom) if hvp_denom > 0 else err_hvp

        if v_rel > worst_val_rel:
            worst_val_rel = v_rel
        if j_rel > worst_jac_rel:
            worst_jac_rel = j_rel
        if h_rel > worst_hvp_rel:
            worst_hvp_rel = h_rel

    assert hvp_hull is not None
    amp = float(_up_div(worst_hvp_rel, worst_val_rel)) if worst_val_rel > 0 else 1.0
    v_rel_f = float(worst_val_rel)
    j_rel_f = float(worst_jac_rel)
    h_rel_f = float(worst_hvp_rel)

    passed = (
        v_rel_f <= float(max_val_rel_err)
        and j_rel_f <= float(max_jac_rel_err)
        and h_rel_f <= float(max_hvp_rel_err)
    )
    verdict = "PASS" if passed else "FAIL"
    if passed:
        diag = (
            f"{norm_fmt} preserves independent per-element dynamic range: "
            f"val_rel={v_rel_f:.2e}, jac_rel={j_rel_f:.2e}, hvp_rel={h_rel_f:.2e} "
            f"(<= {max_hvp_rel_err:.1e}, HVP/val amp={amp:.1f}x)"
        )
    else:
        scale_note = f", shared S={float(shared_scale_mp):.2e}" if shared_scale_mp is not None else ""
        diag = (
            f"QUANTIZATION HAZARD ({norm_fmt}{scale_note}): dominant d=0 entry sets shared scale "
            f"while d^2(w)/d(theta)^2 vanishes at d=0 and amplifies d=2..{n_d - 1} across {n_c} channels -> "
            f"worst-case HVP rel err = {h_rel_f:.1%} ({h_rel_f:.2e}, ceiling {max_hvp_rel_err:.1e}, "
            f"HVP/val amplification {amp:.0f}x)"
        )

    return QuantizationSensitivityReport(
        name=name,
        storage_format=norm_fmt,
        verdict=verdict,
        val_rel_err=v_rel_f,
        jac_rel_err=j_rel_f,
        hvp_rel_err=h_rel_f,
        hvp_abs_err=float(worst_hvp_abs),
        hvp_value_interval=(float(_iv_lo(hvp_hull)), float(_iv_hi(hvp_hull))),
        shared_scale=float(shared_scale_mp) if shared_scale_mp is not None else None,
        amplification_factor=amp,
        ceiling_hvp_rel_err=float(max_hvp_rel_err),
        n_channels=n_c,
        n_degrees=n_d,
        diagnostic=diag,
    )


# ============================================================================
# 7. Policy Loader & `hepqual guard --fp-bounds` Orchestration
# ============================================================================

def default_fp_bounds_policy_path() -> Path:
    return Path(__file__).resolve().parent / "policies" / "fp_bounds.json"


def _resolve_framework_kernels_path(fw: str, root: Path) -> Optional[Path]:
    cfg = framework_config(fw, root=root)
    if cfg is not None:
        kp = cfg.kernels_path(root)
        if kp is not None and kp.is_file():
            return kp
    if fw == "scetlib":
        r = framework_root("scetlib", root=root)
        cand = (r / "scetlib_jax" / "_verified_kernels.py") if r else None
    elif fw == "rabbit":
        r = rabbit_python_root(root=root)
        cand = (r / "rabbit_jax" / "_verified_kernels.py") if r else None
    elif fw == "egm_tnp":
        r = framework_root("egm_tnp", root=root)
        cand = (r / "tnp_jax" / "_verified_kernels.py") if r else None
    elif fw == "recoil":
        r = framework_root("recoil", root=root)
        cand = (r / "recoil_cal" / "_verified_kernels.py") if r else None
    else:
        cand = None
    return cand if (cand is not None and cand.is_file()) else None


def run_fp_bounds_policy(
    *,
    framework: str = "all",
    policy_path: Optional[Path] = None,
    root: Optional[Path] = None,
) -> CheckResult:
    """Verify all locked FP64 kernel ceilings and quantization guards from `fp_bounds.json`."""
    r = root or repo_root()
    ppath = policy_path or default_fp_bounds_policy_path()
    if not ppath.is_file():
        return CheckResult("fp_bounds_and_quantization", "FAIL", f"Missing FP bounds policy file: {ppath}")

    policy = json.loads(ppath.read_text(encoding="utf-8"))
    kernel_entries = policy.get("kernels", [])
    quant_entries = policy.get("quantization_guards", [])

    # Cache parsed ASTs and constants per kernel file
    file_cache: Dict[Path, Tuple[ast.Module, Dict[str, Any], Dict[str, ast.FunctionDef]]] = {}

    checked_kernels: List[Dict[str, Any]] = []
    violations: List[str] = []
    worst_fp64_rel = 0.0
    worst_fp64_kernel = ""

    for entry in kernel_entries:
        fw = str(entry["framework"])
        if framework != "all" and fw != framework:
            continue
        kname = str(entry["kernel"])
        prec_name = str(entry.get("precision", "f64"))
        max_boxes = int(entry.get("max_boxes", 32))
        ceil_rel = float(entry["max_rel_err"])
        ceil_abs = float(entry["max_abs_err"]) if "max_abs_err" in entry and entry["max_abs_err"] is not None else None
        raw_intervals = entry["intervals"]
        intervals = {p: (bounds[0], bounds[1]) for p, bounds in raw_intervals.items()}

        kpath = _resolve_framework_kernels_path(fw, r)
        if kpath is None:
            violations.append(f"{fw}:{kname}: missing _verified_kernels.py for framework '{fw}'")
            continue
        if kpath not in file_cache:
            tree = ast.parse(kpath.read_text(encoding="utf-8"), filename=str(kpath))
            consts = _extract_module_constants(tree)
            fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
            file_cache[kpath] = (tree, consts, fns)
        _, consts, fns = file_cache[kpath]
        if kname not in fns:
            violations.append(f"{fw}:{kname}: kernel function not found in {kpath.name}")
            continue
        fn_node = fns[kname]
        param_names = [a.arg for a in fn_node.args.args]
        missing_p = [p for p in param_names if p not in intervals]
        if missing_p:
            violations.append(f"{fw}:{kname}: policy missing interval(s) for {missing_p}")
            continue

        ordered_iv = {p: intervals[p] for p in param_names}
        prec = get_precision_spec(prec_name)
        try:
            res = _verify_with_subdivision(
                kname,
                prec.name,
                ordered_iv,
                lambda box, _fn=fn_node, _c=consts, _p=prec: _eval_python_fn_on_box(_fn, _c, box, _p),
                max_boxes=max_boxes,
            )
        except DomainError as exc:
            violations.append(f"{fw}:{kname}: FAIL CLOSED ({exc})")
            continue

        row = {
            "framework": fw,
            "kernel": kname,
            "precision": res.precision,
            "max_abs_err": res.max_abs_err,
            "max_rel_err": res.max_rel_err,
            "rel_err_kind": res.rel_err_kind,
            "ceiling_rel_err": ceil_rel,
            "value_interval": list(res.value_interval),
            "n_ops": res.n_ops,
            "n_boxes": res.n_boxes,
        }
        checked_kernels.append(row)

        if res.precision == "f64" and res.max_rel_err > worst_fp64_rel:
            worst_fp64_rel = res.max_rel_err
            worst_fp64_kernel = f"{fw}:{kname}"

        if res.max_rel_err > ceil_rel:
            violations.append(
                f"{fw}:{kname}: max_rel_err={res.max_rel_err:.3e} exceeds ceiling {ceil_rel:.3e}"
            )
        if ceil_abs is not None and res.max_abs_err > ceil_abs:
            violations.append(
                f"{fw}:{kname}: max_abs_err={res.max_abs_err:.3e} exceeds ceiling {ceil_abs:.3e}"
            )

    quant_reports: List[Dict[str, Any]] = []
    for q in quant_entries:
        qfw = str(q.get("framework", "scetlib"))
        if framework != "all" and qfw != framework:
            continue
        qrep = check_quantization_sensitivity(
            storage_format=str(q.get("storage_format", "f32_per_element")),
            name=str(q.get("name", "quant_guard")),
            channel_scales=q.get("channel_scales", DEFAULT_SCETLIB_MUF_QUANT_CONFIG["channel_scales"]),
            degree_profile=q.get("degree_profile", DEFAULT_SCETLIB_MUF_QUANT_CONFIG["degree_profile"]),
            u0=float(q.get("u0", DEFAULT_SCETLIB_MUF_QUANT_CONFIG["u0"])),
            alpha=float(q.get("alpha", DEFAULT_SCETLIB_MUF_QUANT_CONFIG["alpha"])),
            theta_interval=(
                float(q.get("theta_interval", [0.9, 1.1])[0]),
                float(q.get("theta_interval", [0.9, 1.1])[1]),
            ),
            max_val_rel_err=float(q.get("max_val_rel_err", 1e-5)),
            max_jac_rel_err=float(q.get("max_jac_rel_err", 1e-5)),
            max_hvp_rel_err=float(q.get("max_hvp_rel_err", 1e-5)),
            subdivisions=int(q.get("subdivisions", 16)),
        )
        quant_reports.append(qrep.to_dict())
        if qrep.verdict != "PASS":
            violations.append(f"{qrep.name}: {qrep.diagnostic}")

    if not checked_kernels and not quant_reports and not violations:
        return CheckResult(
            "fp_bounds_and_quantization",
            "FAIL",
            f"No FP-bound kernels or quantization guards matched framework '{framework}' in {ppath.name}",
            {"policy": str(ppath.name), "checked_kernels": 0, "quantization_guards": 0},
        )

    metrics: Dict[str, Any] = {
        "policy": str(ppath.name),
        "checked_kernels": len(checked_kernels),
        "quantization_guards": len(quant_reports),
        "worst_fp64_rel_err": worst_fp64_rel,
        "worst_fp64_kernel": worst_fp64_kernel,
        "kernels": checked_kernels,
        "quantization": quant_reports,
    }

    if violations:
        metrics["violations"] = violations[:12]
        return CheckResult(
            "fp_bounds_and_quantization",
            "FAIL",
            f"{len(violations)} FP-bound/quantization violation(s); first: {violations[0]}",
            metrics,
        )

    return CheckResult(
        "fp_bounds_and_quantization",
        "PASS",
        (
            f"Verified {len(checked_kernels)} kernel(s) (worst FP64 rel={worst_fp64_rel:.2e} in {worst_fp64_kernel}) "
            f"+ {len(quant_reports)} quantization guard(s) clean"
        ),
        metrics,
    )
