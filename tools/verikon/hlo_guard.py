"""Static XLA HLO precision, cuBLAS mixed-dtype, and compiled VRAM temp-buffer audit for `hepqual`.

Fail-closed static compiler-IR qualification (Milestone M5.2):
1. Lowers & compiles JAX kernels with FP64 + `highest` matmul precision enabled, extracting
   both XLA HLO text (`lowered.compiler_ir(dialect="hlo").as_hlo_text()`) and compiled
   `memory_analysis()` buffer sizes (`temp_size_in_bytes`, `argument_size_in_bytes`,
   `output_size_in_bytes`, `generated_code_size_in_bytes`).
2. Audits HLO instructions statically for:
   - Precision regressions (`f32`, `bf16`, `f16`, `c64`, `f8*`) on arithmetic ops or downcasts,
     allowing `f32 -> f64` storage upcast `convert` ONLY when explicitly opted into via
     `allow_storage_upcast_dtypes`.
   - Quantized / mixed-dtype `dot` contractions (`f64 x s16`, `f64 x f32`, `f64 x s8`, or
     disallowed `s16/s8 -> f64` quantized upcasts), catching the `SCETLIB_DVAR_INT16`
     cuBLAS slow path and precision collapse statically.
   - Missing or non-`HIGHEST` `dot` `operand_precision={...}` attributes (catching TF32 /
     `DEFAULT` / `HIGH` / `BF16` silent precision truncation on Ampere/Hopper GPUs).
   - `custom-call` targeting `__cublas$lt$matmul` / `__cublas$*` with disallowed operand
     dtypes, mixed dtypes, non-highest precision, or excessive workspace buffer allocations.
3. Audits compiled `memory_analysis()["temp_size_in_bytes"]` against tight per-kernel
   `max_temp_bytes` ceilings, catching hidden full-table copies and 46 GiB cuBLAS workspace
   OOM regressions statically without needing GPU hardware.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

from .contracts import CheckResult
from .paths import framework_config, framework_root, rabbit_python_root, repo_root

# ---------------------------------------------------------------------------
# HLO Dtype & Opcode Classification
# ---------------------------------------------------------------------------

_ARITHMETIC_HLO_OPCODES: Set[str] = frozenset(
    {
        "add",
        "subtract",
        "multiply",
        "divide",
        "dot",
        "dot-general",
        "exponential",
        "log",
        "sqrt",
        "power",
        "tanh",
        "sine",
        "cosine",
        "rsqrt",
        "reduce",
        "maximum",
        "minimum",
        "abs",
        "negate",
        "select",
        "erf",
        "expm1",
        "log1p",
        "compare",
        # Additional numeric / linear-algebra / transcendental HLO opcodes
        "atan2",
        "cbrt",
        "ceil",
        "floor",
        "round-nearest-afz",
        "round-nearest-even",
        "remainder",
        "clamp",
        "fft",
        "triangular-solve",
        "cholesky",
        "convolution",
        "reduce-window",
        "tan",
        "logistic",
        "complex",
        "real",
        "imag",
    }
)

_LEAF_NO_SSA_OPERAND_OPCODES: Set[str] = frozenset(
    {
        "parameter",
        "constant",
        "iota",
        "rng-get-and-update-state",
        "after-all",
        "infeed",
        "partition-id",
        "replica-id",
    }
)

_LOW_PREC_FLOAT_DTYPES: Set[str] = frozenset({"f32", "bf16", "f16", "c64"})
_QUANTIZED_INT_DTYPES: Set[str] = frozenset({"s16", "u16", "s8", "u8", "s4", "u4"})
_HIGH_PREC_FLOAT_DTYPES: Set[str] = frozenset({"f64", "c128"})

_DTYPE_ALIAS_MAP: Dict[str, str] = {
    "float64": "f64",
    "double": "f64",
    "f64": "f64",
    "float32": "f32",
    "float": "f32",
    "f32": "f32",
    "float16": "f16",
    "half": "f16",
    "f16": "f16",
    "bfloat16": "bf16",
    "bf16": "bf16",
    "complex128": "c128",
    "c128": "c128",
    "complex64": "c64",
    "c64": "c64",
    "int64": "s64",
    "s64": "s64",
    "int32": "s32",
    "s32": "s32",
    "int16": "s16",
    "s16": "s16",
    "uint16": "u16",
    "u16": "u16",
    "int8": "s8",
    "s8": "s8",
    "uint8": "u8",
    "u8": "u8",
    "bool": "pred",
    "bool_": "pred",
    "pred": "pred",
}


def _norm_hlo_dtype(dt: str) -> str:
    low = dt.strip().lower()
    return _DTYPE_ALIAS_MAP.get(low, low)


def _is_low_precision_float(dt: str) -> bool:
    d = _norm_hlo_dtype(dt)
    return d in _LOW_PREC_FLOAT_DTYPES or d.startswith("f8") or d.startswith("f4")


def _is_quantized_int(dt: str) -> bool:
    return _norm_hlo_dtype(dt) in _QUANTIZED_INT_DTYPES


def _is_any_float(dt: str) -> bool:
    d = _norm_hlo_dtype(dt)
    return d in _HIGH_PREC_FLOAT_DTYPES or _is_low_precision_float(d)


# ---------------------------------------------------------------------------
# Lightweight Balanced HLO Type & Instruction Parser
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _TensorType:
    dtype: str
    dims: Tuple[int, ...] = ()

    @property
    def num_elements(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n


@dataclass(frozen=True)
class _TupleType:
    elements: Tuple[Union[_TensorType, "_TupleType"], ...]


_HloType = Union[_TensorType, _TupleType]


def _leaf_dtypes(tp: Optional[_HloType]) -> List[str]:
    if tp is None:
        return []
    if isinstance(tp, _TensorType):
        return [tp.dtype]
    out: List[str] = []
    for el in tp.elements:
        out.extend(_leaf_dtypes(el))
    return out


def _primary_dtype(tp: Optional[_HloType]) -> Optional[str]:
    if isinstance(tp, _TensorType):
        return tp.dtype
    leaves = _leaf_dtypes(tp)
    return leaves[0] if leaves else None


def _skip_ws(s: str, pos: int) -> int:
    n = len(s)
    while pos < n and s[pos].isspace():
        pos += 1
    return pos


def _parse_hlo_type(s: str, pos: int) -> Tuple[Optional[_HloType], int]:
    """Parse an HLO tensor type (`f64[64,16]{1,0}`) or nested tuple type `((...), ...)`."""
    pos = _skip_ws(s, pos)
    n = len(s)
    if pos >= n:
        return None, pos

    if s[pos] == "(":
        pos += 1
        elems: List[_HloType] = []
        while pos < n:
            pos = _skip_ws(s, pos)
            if pos < n and s[pos] == ")":
                return _TupleType(tuple(elems)), pos + 1
            el, pos = _parse_hlo_type(s, pos)
            if el is None:
                return None, pos
            elems.append(el)
            pos = _skip_ws(s, pos)
            if pos < n and s[pos] == ",":
                pos += 1
                continue
            if pos < n and s[pos] == ")":
                return _TupleType(tuple(elems)), pos + 1
            return None, pos
        return None, pos

    # Token type: e.g. `token[]` or `opaque`
    m_dt = re.match(r"([a-z][a-z0-9_]*)\[", s[pos:])
    if not m_dt:
        # Handle bare `token[]` or `token` without brackets
        m_tok = re.match(r"(token|opaque)\b", s[pos:])
        if m_tok:
            return _TensorType(dtype=m_tok.group(1)), pos + m_tok.end()
        return None, pos

    dtype = _norm_hlo_dtype(m_dt.group(1))
    pos += m_dt.end()
    close_br = s.find("]", pos)
    if close_br < 0:
        return None, pos
    dims_str = s[pos:close_br].strip()
    dims: List[int] = []
    if dims_str:
        for tok in dims_str.split(","):
            tok_clean = tok.strip().lstrip("<=").strip()
            if tok_clean.isdigit():
                dims.append(int(tok_clean))
    pos = close_br + 1

    # Optional layout `{1,0}` / `{1,0:T(8,128)}` / memory-space `S(1)` annotations
    while pos < n:
        if s[pos] == "{":
            depth = 1
            pos += 1
            while pos < n and depth > 0:
                if s[pos] == "{":
                    depth += 1
                elif s[pos] == "}":
                    depth -= 1
                pos += 1
        elif s[pos] == "S" and pos + 1 < n and s[pos + 1] == "(":
            depth = 1
            pos += 2
            while pos < n and depth > 0:
                if s[pos] == "(":
                    depth += 1
                elif s[pos] == ")":
                    depth -= 1
                pos += 1
        else:
            break

    return _TensorType(dtype=dtype, dims=tuple(dims)), pos


def _split_top_level_commas(s: str) -> List[str]:
    parts: List[str] = []
    cur: List[str] = []
    depth_p = 0
    depth_b = 0
    depth_c = 0
    in_str = False
    esc = False
    for ch in s:
        if in_str:
            cur.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            cur.append(ch)
        elif ch == "(":
            depth_p += 1
            cur.append(ch)
        elif ch == ")":
            depth_p = max(0, depth_p - 1)
            cur.append(ch)
        elif ch == "[":
            depth_b += 1
            cur.append(ch)
        elif ch == "]":
            depth_b = max(0, depth_b - 1)
            cur.append(ch)
        elif ch == "{":
            depth_c += 1
            cur.append(ch)
        elif ch == "}":
            depth_c = max(0, depth_c - 1)
            cur.append(ch)
        elif ch == "," and depth_p == 0 and depth_b == 0 and depth_c == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_instruction_line(line: str) -> Optional[Tuple[str, _HloType, str, List[str], str]]:
    """Parse one HLO instruction line into `(lhs, out_type, opcode, operand_names, attrs)`."""
    s = line.strip()
    if not s or s.startswith("//") or s.startswith("HloModule") or s == "}":
        return None
    if s.startswith("ROOT "):
        s = s[5:].strip()
    eq_idx = s.find("=")
    if eq_idx <= 0:
        return None
    lhs_raw = s[:eq_idx].strip()
    # Computation headers contain `{` before `=` or have spaces in lhs; reject those
    if not lhs_raw or " " in lhs_raw or "{" in lhs_raw:
        return None
    lhs = lhs_raw.lstrip("%")
    rhs = s[eq_idx + 1 :].strip()

    out_type, pos = _parse_hlo_type(rhs, 0)
    if out_type is None:
        return None
    pos = _skip_ws(rhs, pos)
    m_op = re.match(r"([a-zA-Z0-9_.-]+)\(", rhs[pos:])
    if not m_op:
        return None
    opcode = m_op.group(1).lower()
    arg_start = pos + m_op.end()

    # Find matching closing parenthesis for opcode(...)
    depth = 1
    i = arg_start
    n = len(rhs)
    in_str = False
    esc = False
    while i < n and depth > 0:
        ch = rhs[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    break
        i += 1
    if depth != 0:
        return None
    args_str = rhs[arg_start:i].strip()
    attrs = rhs[i + 1 :].strip()

    operands: List[str] = []
    if opcode not in _LEAF_NO_SSA_OPERAND_OPCODES and args_str:
        for tok in _split_top_level_commas(args_str):
            # Operand may be `%foo.1` or `f64[16] %foo.1` in some HLO print formats
            tok_parts = tok.split()
            if not tok_parts:
                continue
            cand = tok_parts[-1].lstrip("%").strip()
            if cand:
                operands.append(cand)
    return lhs, out_type, opcode, operands, attrs


def _normalize_mixed_dot_allowlist(
    allow_mixed_dot_dtypes: Sequence[Union[str, Tuple[str, str], Sequence[str]]],
) -> Set[Tuple[str, str]]:
    allowed: Set[Tuple[str, str]] = set()
    for item in allow_mixed_dot_dtypes:
        if isinstance(item, str):
            parts = [p.strip() for p in re.split(r"[xX,:;/\s]+", item.strip()) if p.strip()]
            if len(parts) == 2:
                a, b = _norm_hlo_dtype(parts[0]), _norm_hlo_dtype(parts[1])
                allowed.add((a, b))
                allowed.add((b, a))
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            a, b = _norm_hlo_dtype(str(item[0])), _norm_hlo_dtype(str(item[1]))
            allowed.add((a, b))
            allowed.add((b, a))
    return allowed


# ---------------------------------------------------------------------------
# 1. Lowering & Compilation Helper (NEVER silently overrides matmul precision!)
# ---------------------------------------------------------------------------

def _resolve_framework_init_path(fw: str, root: Path) -> Optional[Path]:
    cfg = framework_config(fw, root=root)
    if cfg is not None:
        init_p = cfg.jax_init_path(root)
        if init_p is not None and init_p.is_file():
            return init_p
    if fw == "scetlib":
        r = framework_root("scetlib", root=root)
        cand = (r / "scetlib_jax" / "__init__.py") if r else None
    elif fw == "rabbit":
        r = rabbit_python_root(root=root)
        cand = (r / "rabbit_jax" / "__init__.py") if r else None
    elif fw == "egm_tnp":
        r = framework_root("egm_tnp", root=root)
        cand = (r / "tnp_jax" / "__init__.py") if r else None
    elif fw == "recoil":
        r = framework_root("recoil", root=root)
        cand = (r / "recoil_cal" / "__init__.py") if r else None
    else:
        cand = None
    return cand if (cand is not None and cand.is_file()) else None


def _framework_pkg_name(fw: str, init_path: Optional[Path]) -> Optional[str]:
    if init_path is not None:
        return init_path.parent.name
    return {
        "scetlib": "scetlib_jax",
        "rabbit": "rabbit_jax",
        "egm_tnp": "tnp_jax",
        "recoil": "recoil_cal",
    }.get(fw)


def _check_init_enforces_fp64_highest(init_path: Path) -> Tuple[bool, bool]:
    """Statically verify via AST that a framework's `__init__.py` enforces x64 and matmul_precision='highest'."""
    try:
        tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
    except Exception:
        return False, False
    sets_x64 = False
    sets_highest = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Attribute) and func.attr == "update"):
            continue
        if len(node.args) < 2:
            continue
        k_arg, v_arg = node.args[0], node.args[1]
        if isinstance(k_arg, ast.Constant) and isinstance(k_arg.value, str):
            if k_arg.value == "jax_enable_x64" and isinstance(v_arg, ast.Constant) and v_arg.value is True:
                sets_x64 = True
            elif (
                k_arg.value == "jax_default_matmul_precision"
                and isinstance(v_arg, ast.Constant)
                and isinstance(v_arg.value, str)
                and v_arg.value.lower() == "highest"
            ):
                sets_highest = True
    return sets_x64, sets_highest


def _activate_framework_precision_contract(
    fw: str,
    root: Path,
    *,
    require_fp64: bool,
    require_highest: bool,
) -> List[str]:
    """Verify the framework's own package init enforces FP64 + highest precision without masking missing config."""
    import jax

    viols: List[str] = []
    init_p = _resolve_framework_init_path(fw, root)
    if init_p is None:
        if require_fp64 or require_highest:
            viols.append(
                f"[missing_framework_precision_init] {fw}: could not locate package __init__.py to verify precision contract"
            )
        return viols

    sets_x64, sets_highest = _check_init_enforces_fp64_highest(init_p)
    if require_fp64 and not sets_x64:
        viols.append(
            f"[missing_framework_precision_init] {fw}: {init_p.name} does not call jax.config.update('jax_enable_x64', True)"
        )
    if require_highest and not sets_highest:
        viols.append(
            f"[missing_framework_precision_init] {fw}: {init_p.name} does not call jax.config.update('jax_default_matmul_precision', 'highest')"
        )

    # Reset matmul precision before importing/applying ONLY what the framework itself declares
    jax.config.update("jax_default_matmul_precision", None)
    pkg_name = _framework_pkg_name(fw, init_p)
    py_root = _framework_python_root(fw, root)
    if py_root is not None and str(py_root) not in sys.path:
        sys.path.insert(0, str(py_root))
    if pkg_name and pkg_name not in sys.modules:
        try:
            importlib.import_module(pkg_name)
        except Exception:
            # Optional downstream deps (e.g. uproot) may fail after top-level jax.config.update ran
            pass
    elif sets_x64 or sets_highest:
        # Package was already cached in sys.modules in this process; re-apply ONLY what its AST declared
        if sets_x64:
            jax.config.update("jax_enable_x64", True)
        if sets_highest:
            jax.config.update("jax_default_matmul_precision", "highest")

    if require_fp64 and not bool(jax.config.jax_enable_x64):
        viols.append(f"[runtime_precision_not_enforced] {fw}: jax_enable_x64 is False after loading {pkg_name}")
    if require_highest and str(jax.config.jax_default_matmul_precision or "").lower() != "highest":
        viols.append(
            f"[runtime_precision_not_enforced] {fw}: jax_default_matmul_precision="
            f"{jax.config.jax_default_matmul_precision!r} (expected 'highest') after loading {pkg_name}"
        )
    return viols


def lower_and_compile_hlo(
    fn: Callable[..., Any],
    abstract_args: Sequence[Any],
    *,
    static_argnums: Union[int, Sequence[int]] = (),
    static_argnames: Optional[Union[str, Sequence[str]]] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Lower and compile `fn` using the active JAX precision config (never silently overriding matmul precision).

    Returns `(pre_opt_hlo_text, memory_stats)` where `memory_stats["compiled_hlo_text"]` holds
    the post-optimization compiled HLO text (`compiled.as_text()`) when available.
    """
    import jax

    jitted = jax.jit(fn, static_argnums=static_argnums, static_argnames=static_argnames)
    lowered = jitted.lower(*abstract_args)

    hlo_ir = lowered.compiler_ir(dialect="hlo")
    if hasattr(hlo_ir, "as_hlo_text"):
        hlo_text = str(hlo_ir.as_hlo_text())
    else:
        hlo_text = str(lowered.as_text(dialect="hlo"))

    compiled = lowered.compile()
    compiled_hlo_text: Optional[str] = None
    if hasattr(compiled, "as_text"):
        try:
            compiled_hlo_text = str(compiled.as_text())
        except Exception:
            compiled_hlo_text = None

    ma = compiled.memory_analysis()
    if ma is None:
        memory_stats: Dict[str, Any] = {
            "temp_size_in_bytes": None,
            "argument_size_in_bytes": None,
            "output_size_in_bytes": None,
            "generated_code_size_in_bytes": None,
            "alias_size_in_bytes": None,
            "compiled_hlo_text": compiled_hlo_text,
        }
    else:
        memory_stats = {
            "temp_size_in_bytes": int(ma.temp_size_in_bytes),
            "argument_size_in_bytes": int(ma.argument_size_in_bytes),
            "output_size_in_bytes": int(ma.output_size_in_bytes),
            "generated_code_size_in_bytes": int(ma.generated_code_size_in_bytes),
            "alias_size_in_bytes": int(getattr(ma, "alias_size_in_bytes", 0)),
            "compiled_hlo_text": compiled_hlo_text,
        }
    return hlo_text, memory_stats


# ---------------------------------------------------------------------------
# 2. Static HLO Text Auditor
# ---------------------------------------------------------------------------

def _extract_cublas_workspace_bytes(out_type: _HloType) -> int:
    """Extract cuBLASLt workspace buffer size in bytes from a tuple output `(out, s8[N])`."""
    if not isinstance(out_type, _TupleType) or len(out_type.elements) < 2:
        return 0
    total_ws = 0
    for el in out_type.elements[1:]:
        if isinstance(el, _TensorType) and el.dtype in ("s8", "u8"):
            total_ws += el.num_elements
    return total_ws


def audit_hlo_text(
    hlo_text: str,
    *,
    require_fp64: bool = True,
    allow_storage_upcast_dtypes: Sequence[str] = (),
    allow_mixed_dot_dtypes: Sequence[Union[str, Tuple[str, str]]] = (),
    require_highest_dot_precision: bool = True,
    max_cublas_workspace_bytes: Optional[int] = None,
) -> List[str]:
    """Statically audit an XLA HLO module text for precision, mixed-dtype dot, TF32, and cuBLAS hazards.

    Returns a list of structured violation strings (empty list means PASS).
    """
    violations: List[str] = []
    if not isinstance(hlo_text, str) or not hlo_text.strip():
        return ["[empty_hlo] HLO module text is empty"]

    allowed_upcasts: Set[str] = {_norm_hlo_dtype(d) for d in allow_storage_upcast_dtypes}
    allowed_mixed_dots: Set[Tuple[str, str]] = _normalize_mixed_dot_allowlist(allow_mixed_dot_dtypes)

    current_comp = "<module>"
    ssa_types: Dict[str, _HloType] = {}
    parsed_count = 0

    for raw_line in hlo_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("//") or line.startswith("HloModule"):
            continue

        # Detect computation header: e.g. `ENTRY main.4 {` or `ENTRY %main.5 (Arg_0.1: f64[16,8]) -> f64[16,4] {`
        if line.endswith("{") and "=" not in line.split("{", 1)[0]:
            header = line[:-1].strip()
            comp_tok = header.split("(", 1)[0].strip()
            current_comp = comp_tok
            ssa_types = {}
            # Parse optional inline parameter signature `(name: type, ...)`
            if "(" in header and ")" in header:
                p_start = header.find("(") + 1
                p_end = header.find(")", p_start)
                if p_end > p_start:
                    for p_entry in _split_top_level_commas(header[p_start:p_end]):
                        if ":" in p_entry:
                            pname, ptype_str = p_entry.split(":", 1)
                            pt, _ = _parse_hlo_type(ptype_str.strip(), 0)
                            if pt is not None:
                                ssa_types[pname.strip().lstrip("%")] = pt
            continue

        if line == "}":
            continue

        parsed = _parse_instruction_line(line)
        if parsed is None:
            continue
        parsed_count += 1
        lhs, out_type, opcode, operands, attrs = parsed

        # Record output type in current computation SSA scope
        ssa_types[lhs] = out_type
        out_dtypes = _leaf_dtypes(out_type)
        op_types = [ssa_types.get(op) for op in operands]
        op_primary_dtypes = [_primary_dtype(t) for t in op_types]
        op_all_dtypes: List[str] = []
        for t in op_types:
            op_all_dtypes.extend(_leaf_dtypes(t))

        # --- Check A: `convert` (precision downcast / storage upcast / quantized int16 upcast) ---
        if opcode == "convert" and require_fp64:
            dst_dt = _primary_dtype(out_type)
            src_dt = op_primary_dtypes[0] if op_primary_dtypes else None
            if dst_dt is not None and _is_low_precision_float(dst_dt):
                violations.append(
                    f"[fp64_downcast] {current_comp}:{lhs} convert({src_dt or '?'} -> {dst_dt}) "
                    f"downcasts into disallowed low-precision float {dst_dt}"
                )
            elif src_dt is not None and dst_dt is not None and _is_low_precision_float(src_dt) and _is_any_float(dst_dt):
                if src_dt not in allowed_upcasts:
                    violations.append(
                        f"[disallowed_storage_upcast] {current_comp}:{lhs} convert({src_dt} -> {dst_dt}) "
                        f"upcasts {src_dt} without explicit allow_storage_upcast_dtypes opt-in"
                    )
            elif src_dt is not None and dst_dt is not None and _is_quantized_int(src_dt) and _is_any_float(dst_dt):
                if src_dt not in allowed_upcasts:
                    violations.append(
                        f"[quantized_storage_upcast] {current_comp}:{lhs} convert({src_dt} -> {dst_dt}) "
                        f"converts quantized {src_dt} storage into float arithmetic (SCETLIB_DVAR_INT16 hazard)"
                    )

        # --- Check B: Arithmetic HLO instructions must not operate on f32 / bf16 / f16 / c64 / f8 ---
        if opcode in _ARITHMETIC_HLO_OPCODES and require_fp64:
            bad_out = sorted({d for d in out_dtypes if _is_low_precision_float(d)})
            bad_ops = sorted({d for d in op_all_dtypes if _is_low_precision_float(d)})
            if bad_out or bad_ops:
                violations.append(
                    f"[fp64_arithmetic_violation] {current_comp}:{lhs} opcode={opcode} "
                    f"operates on disallowed low-precision float(s): out={bad_out}, operands={bad_ops}"
                )

        # --- Check C: `dot` / `dot-general` mixed-dtype, quantized, and operand_precision / TF32 audit ---
        if opcode in ("dot", "dot-general"):
            if len(operands) < 2:
                violations.append(f"[dot_malformed] {current_comp}:{lhs} {opcode} has fewer than 2 operands")
            else:
                lhs_dt = op_primary_dtypes[0]
                rhs_dt = op_primary_dtypes[1]
                out_dt = _primary_dtype(out_type)
                if lhs_dt is None or rhs_dt is None:
                    violations.append(
                        f"[dot_unknown_dtype] {current_comp}:{lhs} {opcode}({operands[0]}:{lhs_dt}, {operands[1]}:{rhs_dt}) "
                        f"has unresolved SSA operand dtype"
                    )
                else:
                    if lhs_dt != rhs_dt and (lhs_dt, rhs_dt) not in allowed_mixed_dots:
                        violations.append(
                            f"[mixed_dtype_dot] {current_comp}:{lhs} {opcode}({lhs_dt}, {rhs_dt}) -> {out_dt} "
                            f"has mixed operand dtypes (triggers cuBLAS slow/emulated path)"
                        )
                    if require_fp64 and (_is_quantized_int(lhs_dt) or _is_quantized_int(rhs_dt)):
                        if (lhs_dt, rhs_dt) not in allowed_mixed_dots:
                            violations.append(
                                f"[quantized_dot] {current_comp}:{lhs} {opcode}({lhs_dt}, {rhs_dt}) -> {out_dt} "
                                f"uses quantized integer operand"
                            )

            if require_highest_dot_precision:
                m_prec = re.search(r"operand_precision=\{([^}]*)\}", attrs)
                if not m_prec:
                    violations.append(
                        f"[dot_precision_default] {current_comp}:{lhs} {opcode} omits operand_precision "
                        f"(defaults to DEFAULT/TF32; require operand_precision={{highest,highest}})"
                    )
                else:
                    raw_prec = m_prec.group(1)
                    tokens = [t.strip().lower() for t in raw_prec.split(",") if t.strip()]
                    if not tokens or any(tok != "highest" for tok in tokens):
                        violations.append(
                            f"[dot_precision_low] {current_comp}:{lhs} {opcode} has operand_precision={{{raw_prec}}} "
                            f"(disallowed: all operands must be highest)"
                        )
                m_alg = re.search(r"\balgorithm=([^\s,]+)", attrs)
                if m_alg:
                    alg = m_alg.group(1).strip().lower()
                    if alg != "dot_f64_f64_f64":
                        violations.append(
                            f"[dot_algorithm_low] {current_comp}:{lhs} {opcode} uses algorithm={alg} "
                            f"(disallowed under require_highest_dot_precision)"
                        )

        # --- Check D: `custom-call` targeting `__cublas$lt$matmul` / `__cublas$*` ---
        if opcode == "custom-call":
            m_tgt = re.search(r'custom_call_target="([^"]+)"', attrs)
            target = m_tgt.group(1) if m_tgt else ""
            if target.startswith("__cublas$"):
                if len(operands) >= 2:
                    lhs_dt = op_primary_dtypes[0]
                    rhs_dt = op_primary_dtypes[1]
                    if lhs_dt is None or rhs_dt is None:
                        violations.append(
                            f"[cublas_unknown_dtype] {current_comp}:{lhs} custom-call {target} "
                            f"has unresolved operand dtype(s)"
                        )
                    else:
                        if lhs_dt != rhs_dt and (lhs_dt, rhs_dt) not in allowed_mixed_dots:
                            violations.append(
                                f"[cublas_mixed_dtype] {current_comp}:{lhs} custom-call {target} "
                                f"has mixed operand dtypes ({lhs_dt}, {rhs_dt})"
                            )
                        if require_fp64:
                            bad_cublas = [
                                d
                                for d in (lhs_dt, rhs_dt)
                                if _is_low_precision_float(d) or _is_quantized_int(d)
                            ]
                            # Check primary output element (element 0 of tuple if tuple)
                            out_primary = _primary_dtype(out_type)
                            if out_primary and (_is_low_precision_float(out_primary) or _is_quantized_int(out_primary)):
                                bad_cublas.append(out_primary)
                            if bad_cublas:
                                violations.append(
                                    f"[cublas_disallowed_dtype] {current_comp}:{lhs} custom-call {target} "
                                    f"uses disallowed dtype(s) {sorted(set(bad_cublas))}"
                                )

                if require_highest_dot_precision:
                    m_prec = re.search(r"operand_precision=\{([^}]*)\}", attrs)
                    if m_prec:
                        tokens = [t.strip().lower() for t in m_prec.group(1).split(",") if t.strip()]
                        if not tokens or any(tok != "highest" for tok in tokens):
                            violations.append(
                                f"[cublas_precision_low] {current_comp}:{lhs} custom-call {target} "
                                f"has operand_precision={{{m_prec.group(1)}}}"
                            )
                    # Check backend_config JSON for non-HIGHEST precision / TF32 / BF16
                    if re.search(r'"(DEFAULT|HIGH|TF32|BF16|F16)"', attrs):
                        violations.append(
                            f"[cublas_precision_config_low] {current_comp}:{lhs} custom-call {target} "
                            f"backend_config specifies non-HIGHEST precision"
                        )

                ws_bytes = _extract_cublas_workspace_bytes(out_type)
                if max_cublas_workspace_bytes is not None and ws_bytes > max_cublas_workspace_bytes:
                    violations.append(
                        f"[cublas_workspace_bloat] {current_comp}:{lhs} custom-call {target} "
                        f"allocates {ws_bytes} B workspace (> ceiling {max_cublas_workspace_bytes} B)"
                    )

    if parsed_count == 0:
        return ["[unparseable_hlo] No HLO instructions parsed from module text"]
    return violations


def _count_hlo_dots(hlo_text: str) -> int:
    count = 0
    for line in hlo_text.splitlines():
        parsed = _parse_instruction_line(line)
        if parsed is not None and parsed[2] in ("dot", "dot-general"):
            count += 1
    return count


# ---------------------------------------------------------------------------
# 3. Compiled Memory Analysis Auditor
# ---------------------------------------------------------------------------

def audit_compiled_memory(
    memory_stats: Mapping[str, Any],
    *,
    max_temp_bytes: int,
) -> List[str]:
    """Fail-closed check on compiled `memory_analysis()` temporary buffer allocation."""
    violations: List[str] = []
    if not isinstance(memory_stats, Mapping):
        return ["[memory_missing] memory_stats is not a mapping"]
    if not isinstance(max_temp_bytes, int) or max_temp_bytes < 0:
        return [f"[memory_invalid_ceiling] max_temp_bytes={max_temp_bytes!r} must be a non-negative int"]

    temp = memory_stats.get("temp_size_in_bytes")
    if temp is None:
        violations.append("[memory_missing] compiled memory_analysis() missing temp_size_in_bytes")
        return violations
    if isinstance(temp, bool) or not isinstance(temp, int):
        violations.append(f"[memory_invalid] temp_size_in_bytes={temp!r} is not an integer")
        return violations
    if temp < 0:
        violations.append(f"[memory_negative] temp_size_in_bytes={temp} is negative")
        return violations
    if temp > max_temp_bytes:
        violations.append(
            f"[temp_buffer_bloat] compiled temp_size_in_bytes={temp} B exceeds ceiling max_temp_bytes={max_temp_bytes} B"
        )
    return violations


# ---------------------------------------------------------------------------
# 4. Policy Loading & Multi-Framework Audit Runner
# ---------------------------------------------------------------------------

def default_hlo_guard_policy_path() -> Path:
    return Path(__file__).resolve().parent / "policies" / "hlo_guard.json"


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


def _framework_python_root(fw: str, root: Path) -> Optional[Path]:
    if fw == "rabbit":
        return rabbit_python_root(root=root)
    return framework_root(fw, root=root)


def _load_kernel_callable(
    fw: str,
    kernel_name: str,
    module_spec: Optional[str],
    root: Path,
    module_cache: Dict[str, Any],
) -> Callable[..., Any]:
    """Load a kernel callable directly via file spec (avoiding optional __init__ deps like uproot) or dotted module."""
    if not module_spec or module_spec == "_verified_kernels.py":
        kpath = _resolve_framework_kernels_path(fw, root)
        if kpath is None:
            raise FileNotFoundError(f"Missing _verified_kernels.py for framework {fw!r}")
        cache_key = f"file:{kpath.resolve()}"
        mod = module_cache.get(cache_key)
        if mod is None:
            spec = importlib.util.spec_from_file_location(f"_hepqual_hlo_{fw}_vk", str(kpath))
            if spec is None or spec.loader is None:
                raise ImportError(f"Could not create module spec for {kpath}")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            module_cache[cache_key] = mod
    else:
        cache_key = f"mod:{fw}:{module_spec}"
        mod = module_cache.get(cache_key)
        if mod is None:
            py_root = _framework_python_root(fw, root)
            if py_root is not None and str(py_root) not in sys.path:
                sys.path.insert(0, str(py_root))
            mod = importlib.import_module(module_spec)
            module_cache[cache_key] = mod

    fn = getattr(mod, kernel_name, None)
    if not callable(fn):
        raise AttributeError(f"Kernel {kernel_name!r} not found or not callable in {module_spec or '_verified_kernels.py'}")
    return fn


def _resolve_jax_dtype(dtype_name: str) -> Any:
    import jax.numpy as jnp

    low = dtype_name.strip().lower()
    mapping = {
        "float64": jnp.float64,
        "f64": jnp.float64,
        "float32": jnp.float32,
        "f32": jnp.float32,
        "float16": jnp.float16,
        "f16": jnp.float16,
        "bfloat16": jnp.bfloat16,
        "bf16": jnp.bfloat16,
        "int64": jnp.int64,
        "s64": jnp.int64,
        "int32": jnp.int32,
        "s32": jnp.int32,
        "int16": jnp.int16,
        "s16": jnp.int16,
        "uint16": jnp.uint16,
        "u16": jnp.uint16,
        "int8": jnp.int8,
        "s8": jnp.int8,
        "uint8": jnp.uint8,
        "u8": jnp.uint8,
        "bool": jnp.bool_,
        "pred": jnp.bool_,
        "complex128": jnp.complex128,
        "c128": jnp.complex128,
        "complex64": jnp.complex64,
        "c64": jnp.complex64,
    }
    if low not in mapping:
        raise ValueError(f"Unsupported policy arg dtype: {dtype_name!r}")
    return mapping[low]


def _build_wrapped_kernel_and_args(
    fn: Callable[..., Any],
    arg_specs: Sequence[Mapping[str, Any]],
) -> Tuple[Callable[..., Any], List[Any]]:
    """Bind any static scalar args in a wrapper and build `jax.ShapeDtypeStruct` abstract args for array inputs."""
    import jax

    abstract_args: List[Any] = []
    plan: List[Tuple[bool, Any]] = []  # (is_static, value_or_dyn_index)
    for spec in arg_specs:
        if "static" in spec:
            plan.append((True, spec["static"]))
        else:
            shape = tuple(int(d) for d in spec["shape"])
            dt = _resolve_jax_dtype(str(spec.get("dtype", "float64")))
            dyn_idx = len(abstract_args)
            abstract_args.append(jax.ShapeDtypeStruct(shape, dt))
            plan.append((False, dyn_idx))

    has_static = any(is_s for is_s, _ in plan)
    if not has_static:
        return fn, abstract_args

    def _wrapped(*dyn_args: Any) -> Any:
        full_args = [val if is_s else dyn_args[val] for is_s, val in plan]
        return fn(*full_args)

    _wrapped.__name__ = getattr(fn, "__name__", "wrapped_kernel")
    return _wrapped, abstract_args


def _normalize_framework_filter(
    frameworks: Optional[Union[str, Iterable[str]]],
) -> Optional[Set[str]]:
    if frameworks is None:
        return None
    if isinstance(frameworks, str):
        s = frameworks.strip()
        if not s or s.lower() == "all":
            return None
        return {tok.strip() for tok in s.split(",") if tok.strip()}
    fset = {str(fw).strip() for fw in frameworks if str(fw).strip()}
    if not fset or "all" in {f.lower() for f in fset}:
        return None
    return fset


def run_hlo_guard(
    policy_path: Optional[Union[str, Path]] = None,
    frameworks: Optional[Union[str, Iterable[str]]] = None,
    *,
    root: Optional[Path] = None,
) -> CheckResult:
    """Run static XLA HLO precision, mixed-dtype, TF32, and compiled temp-buffer audit across locked kernels."""
    import jax

    r = root or repo_root()
    ppath = Path(policy_path) if policy_path is not None else default_hlo_guard_policy_path()
    if not ppath.is_file():
        return CheckResult("xla_hlo_guard", "FAIL", f"Missing HLO guard policy file: {ppath}")

    try:
        policy = json.loads(ppath.read_text(encoding="utf-8"))
    except Exception as exc:
        return CheckResult("xla_hlo_guard", "FAIL", f"Failed to parse HLO guard policy {ppath}: {exc}")

    entries = policy.get("kernels", [])
    if not isinstance(entries, list) or not entries:
        return CheckResult("xla_hlo_guard", "FAIL", f"HLO guard policy {ppath} defines no kernels")

    fw_filter = _normalize_framework_filter(frameworks)
    module_cache: Dict[str, Any] = {}
    fw_init_cache: Dict[str, List[str]] = {}
    prev_matmul_prec = jax.config.jax_default_matmul_precision
    prev_x64 = jax.config.jax_enable_x64

    checked: List[Dict[str, Any]] = []
    violations: List[str] = []
    total_dots = 0
    worst_temp_bytes = -1
    worst_temp_kernel = ""
    seen_frameworks: Set[str] = set()

    try:
        for entry in entries:
            fw = str(entry["framework"])
            if fw_filter is not None and fw not in fw_filter:
                continue
            kname = str(entry["kernel"])
            kid = str(entry.get("id", f"{fw}:{kname}"))
            mod_spec = entry.get("module")
            max_temp = int(entry["max_temp_bytes"])
            req_fp64 = bool(entry.get("require_fp64", True))
            req_highest = bool(entry.get("require_highest_dot_precision", True))
            allow_upcast = tuple(str(x) for x in entry.get("allow_storage_upcast_dtypes", ()))
            allow_mixed = tuple(entry.get("allow_mixed_dot_dtypes", ()))
            expect_dots = bool(entry.get("expect_dot_ops", False))
            arg_specs = entry.get("args", [])

            seen_frameworks.add(fw)

            if fw not in fw_init_cache:
                fw_init_cache[fw] = _activate_framework_precision_contract(
                    fw,
                    r,
                    require_fp64=req_fp64,
                    require_highest=req_highest,
                )
            init_viols = list(fw_init_cache[fw])

            try:
                fn = _load_kernel_callable(fw, kname, mod_spec, r, module_cache)
                wrapped_fn, abstract_args = _build_wrapped_kernel_and_args(fn, arg_specs)
                hlo_text, mem_stats = lower_and_compile_hlo(wrapped_fn, abstract_args)
            except Exception as exc:
                err_msg = f"{kid}: lowering/compilation failed ({type(exc).__name__}: {exc})"
                k_all = init_viols + [err_msg]
                violations.extend(f"{kid}: {v}" if not v.startswith(f"{kid}:") else v for v in k_all)
                checked.append(
                    {
                        "id": kid,
                        "framework": fw,
                        "kernel": kname,
                        "module": mod_spec or "_verified_kernels.py",
                        "verdict": "FAIL",
                        "violations": k_all,
                    }
                )
                continue

            hlo_viols = audit_hlo_text(
                hlo_text,
                require_fp64=req_fp64,
                allow_storage_upcast_dtypes=allow_upcast,
                allow_mixed_dot_dtypes=allow_mixed,
                require_highest_dot_precision=req_highest,
                max_cublas_workspace_bytes=max_temp,
            )
            post_hlo_text = mem_stats.get("compiled_hlo_text")
            post_hlo_viols: List[str] = []
            if isinstance(post_hlo_text, str) and post_hlo_text.strip():
                post_raw = audit_hlo_text(
                    post_hlo_text,
                    require_fp64=req_fp64,
                    allow_storage_upcast_dtypes=allow_upcast,
                    allow_mixed_dot_dtypes=allow_mixed,
                    require_highest_dot_precision=req_highest,
                    max_cublas_workspace_bytes=max_temp,
                )
                post_hlo_viols = [f"[post_opt_hlo] {v}" for v in post_raw]

            mem_viols = audit_compiled_memory(mem_stats, max_temp_bytes=max_temp)
            dot_count = _count_hlo_dots(hlo_text)
            total_dots += dot_count

            k_viols = init_viols + list(hlo_viols) + post_hlo_viols + list(mem_viols)
            if expect_dots and dot_count == 0:
                k_viols.append(f"[missing_expected_dot] {kid}: policy expects HLO dot op(s) but lowered HLO emitted 0")

            temp_b = mem_stats.get("temp_size_in_bytes")
            if isinstance(temp_b, int) and temp_b > worst_temp_bytes:
                worst_temp_bytes = temp_b
                worst_temp_kernel = kid

            if k_viols:
                for v in k_viols:
                    violations.append(f"{kid}: {v}")

            checked.append(
                {
                    "id": kid,
                    "framework": fw,
                    "kernel": kname,
                    "module": mod_spec or "_verified_kernels.py",
                    "verdict": "FAIL" if k_viols else "PASS",
                    "dot_count": dot_count,
                    "post_opt_audited": bool(isinstance(post_hlo_text, str) and post_hlo_text.strip()),
                    "temp_size_in_bytes": temp_b,
                    "max_temp_bytes": max_temp,
                    "argument_size_in_bytes": mem_stats.get("argument_size_in_bytes"),
                    "output_size_in_bytes": mem_stats.get("output_size_in_bytes"),
                    "generated_code_size_in_bytes": mem_stats.get("generated_code_size_in_bytes"),
                    "violations": k_viols,
                }
            )
    finally:
        jax.config.update("jax_enable_x64", prev_x64)
        jax.config.update("jax_default_matmul_precision", prev_matmul_prec)

    if not checked:
        return CheckResult(
            "xla_hlo_guard",
            "FAIL",
            f"No HLO guard kernels matched frameworks={frameworks!r} in {ppath.name}",
            {"policy": ppath.name, "checked_kernels": 0},
        )

    details: Dict[str, Any] = {
        "policy": ppath.name,
        "checked_kernels": len(checked),
        "frameworks": sorted(seen_frameworks),
        "total_dot_ops": total_dots,
        "worst_temp_bytes": worst_temp_bytes,
        "worst_temp_kernel": worst_temp_kernel,
        "kernels": checked,
    }

    if violations:
        details["violations"] = violations[:20]
        return CheckResult(
            "xla_hlo_guard",
            "FAIL",
            f"{len(violations)} XLA HLO/memory violation(s) across {len(checked)} kernel(s); first: {violations[0]}",
            details,
        )

    return CheckResult(
        "xla_hlo_guard",
        "PASS",
        (
            f"Audited {len(checked)} XLA HLO kernel(s) across {len(seen_frameworks)} framework(s) "
            f"({total_dots} dot ops, worst temp={worst_temp_bytes} B in {worst_temp_kernel})"
        ),
        details,
    )
