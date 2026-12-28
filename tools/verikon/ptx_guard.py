"""Static NVIDIA PTX precision, fast-math, register-spill, and barrier-divergence guard.

Mirrors `hlo_guard.py` for compiled GPU kernels (emitted by `verus_hep_ir::emit_cuda` /
`verikon_ir::emit_cuda` or hand-written CUDA/Rust-CUDA compiled to `.ptx` via `nvcc -ptx`).

Mechanically tokenizes `.ptx` assembly (independent of physical line breaks, handling
`.entry` with any linkage including `.weak .entry`, `.func` device helper bodies,
semicolon-separated multi-statement lines, inline `label: stmt;` syntax, and non-nesting
PTX/C comments) and fails closed on:
1. **Structural truncation / malformed PTX** (unclosed `{`, unmatched `}`, unterminated
   `/*` comment, or truncated `.entry` missing its body).
2. **Silent FP32 / FP16 / BF16 / FP8 / TF32 precision downgrades** in FP64 kernels/helpers
   (`cvt.*.(f32|f16|bf16|e4m3|e5m2).f64`, arithmetic/min/max/atom/mma on sub-FP64 floats,
   `mma.sync.*.tf32`).
3. **Fast-math / approximate GPU instructions** (`*.approx.*`, `.ftz` flush-to-zero)
   that indicate `--use_fast_math`, `-ftz=true`, or unsafe intrinsics (`__expf`, `__fdividef`).
4. **Register spills to local memory** (`.local` frame declarations, `ld.local`, `st.local`)
   exceeding configurable byte/op budgets.
5. **Potentially divergent barriers** (predicated `@%p bar.sync` / `barrier.sync`,
   barriers after predicated `@%p ret;` / `@%p exit;` or `@%p bra <exit_label>`, or
   barriers inside a conditionally skipped forward-branch block).
6. **Unguarded global/generic stores** (`st.global.*` or generic `st.<type>` appearing in
   an `.entry` kernel without an active thread-bounds guard `setp.*` + `@%p bra`/predication).
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .contracts import CheckResult


_VERSION_RE = re.compile(r"(?m)^\s*\.version\s+([0-9.]+)")
_TARGET_RE = re.compile(r"(?m)^\s*\.target\s+([A-Za-z0-9_]+)")
_CALLABLE_START_RE = re.compile(
    r"(?<![A-Za-z0-9_$.])(?:(?:\.visible|\.weak|\.extern)\s+)*\.(entry|func)\b"
)
_IDENT_RE = re.compile(r"[A-Za-z0-9_$.]+")
_LEADING_LABEL_RE = re.compile(r"([A-Za-z0-9_$.]+)\s*:")
_LINE_DIRECTIVE_RE = re.compile(r"\.(?:loc|file|section|pragma)(?=\s|;|$)")
_LOCAL_DECL_RE = re.compile(r"\.local\s+[^;]*?\[(\d+)\]\s*;")
# Allow optional whitespace after `@` and optional `!`, and registers with or without `%`
_PRED_PREFIX_RE = re.compile(
    r"^@\s*(!?)\s*([%A-Za-z_$.][A-Za-z0-9_$.]*)\s+(.+)$", flags=re.DOTALL
)
# PTX opcodes consist exclusively of `[A-Za-z0-9_.]` (ends at `%`, `,`, `[`, `{`, whitespace, etc.)
_OPCODE_RE = re.compile(r"^([A-Za-z0-9_.]+)(.*)$", flags=re.DOTALL)

# Numeric literal patterns (anything else outside `[...]` is treated conservatively as a register!)
_NUMERIC_LITERAL_RE = re.compile(
    r"^(?:"
    r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?[UuLlFf]?"
    r"|0[xX][0-9A-Fa-f]+[UuLl]?"
    r"|0[bB][01]+[UuLl]?"
    r"|0[fFdD][0-9A-Fa-f]+"
    r")$"
)

# Opcode-anchored classifiers (evaluated strictly on the instruction opcode token)
_SUB_F64_TYPES = r"(?:f32|f32x2|f16|f16x2|bf16|bf16x2|e4m3|e5m2|e4m3x2|e5m2x2)"
# Catch ALL non-cvt sub-FP64 opcodes (including packed `f32x2` and unrecognized mnemonics like `frobnicate.f32`)
_F32_ARITH_OP_RE = re.compile(
    rf"^(?!cvt\.)[a-z][a-z0-9_]*(?:\.[a-z0-9_]+)*\.{_SUB_F64_TYPES}(?:\.[a-z0-9_]+)*$"
)
# Catch ALL sub-FP64 conversions (including `cvt.rn.f32.u32`, `cvt.rn.f32.s32`, `cvt.rn.f16.f64`, `cvt.rni.f32.f32`),
# excluding only widening `cvt.*.f64.<sub_f64>` (which is validated via producer/ldexp checks).
_CVT_DOWNCAST_OP_RE = re.compile(
    rf"^cvt(?:\.[a-z0-9_]+)*\.{_SUB_F64_TYPES}(?:\.[a-z0-9_]+)*$"
)
_CVT_WIDEN_TO_F64_RE = re.compile(
    rf"^cvt(?:\.[a-z0-9_]+)*\.f64\.{_SUB_F64_TYPES}$"
)
_TF32_OP_RE = re.compile(r"^(?:mma|cvt)(?:\.[a-z0-9_]+)*\.tf32(?:\.[a-z0-9_]+)*$")
_APPROX_OP_RE = re.compile(r"^[a-z][a-z0-9_]*(?:\.[a-z0-9_]+)*\.approx(?:\.[a-z0-9_]+)*$")
_FTZ_OP_RE = re.compile(r"^[a-z][a-z0-9_]*(?:\.[a-z0-9_]+)*\.ftz(?:\.[a-z0-9_]+)*$")
_LOCAL_MEM_OP_RE = re.compile(r"^(?:ld|st)\.local(?:\.[a-z0-9_]+)*$")
_BARRIER_OP_RE = re.compile(r"^(?!bar\.warp\.sync$)(?:bar|barrier)\.[a-z0-9_.]+$")
# Global stores include explicit `st.global.*`, generic-space `st.<type>` (not shared/local/param/const),
# and global atomic/reduction memory mutations (`atom.global.*`, `red.global.*`).
_GLOBAL_STORE_OP_RE = re.compile(
    r"^(?:st\.(?!shared\b|local\b|param\b|const\b)|(?:atom|red)\.global\.)[a-z0-9_.]+$"
)
_GLOBAL_LOAD_OP_RE = re.compile(r"^ld\.global(?:\.[a-z0-9_]+)*$")
_SETP_OP_RE = re.compile(r"^setp\.[a-z0-9_.]+$")
_BRA_OP_RE = re.compile(r"^bra(?:\.uni)?$")
_BRX_OP_RE = re.compile(r"^brx(?:\.[a-z0-9_]+)*$")
_RET_OR_EXIT_OP_RE = re.compile(r"^(?:ret|exit)(?:\.uni)?$")
_F64_OP_RE = re.compile(
    r"^(?:add|sub|mul|mad|fma|div|sqrt|rcp|rsqrt|min|max|abs|neg|atom|red)(?:\.[a-z0-9_]+)*\.f64$"
)

# Narrow NVIDIA libdevice IEEE-754 exact-refinement recognizers
_RCP_APPROX_F64_OP_RE = re.compile(r"^rcp\.approx(?:\.ftz)?\.f64$")
_EX2_APPROX_F32_OP_RE = re.compile(r"^ex2\.approx(?:\.ftz)?\.f32$")
_F32_CONST_RE = re.compile(r"^(?:0[fF][0-9A-Fa-f]{8}|[-+]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)$")
# Exact IEEE-754 FP32 ±log2(e) constants used by NVIDIA libdevice (`+log2(e) = 0f3FB8AA3B`, `-log2(e) = 0fBFB8AA3B`)
_LDEXP_LOG2E_CONSTS = frozenset({
    "0f3fb8aa3b",
    "0fbfb8aa3b",
})
_F64_DEC_ONE_RE = re.compile(r"^[+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


def _is_f64_one_literal(tok: str) -> bool:
    """Return True iff `tok` is an exact FP64 `1.0` immediate (`0d3FF0000000000000` or `1.0`)."""
    t = tok.strip()
    if t.upper() == "0D3FF0000000000000":
        return True
    if _F64_DEC_ONE_RE.match(t):
        try:
            return float(t) == 1.0
        except ValueError:
            return False
    return False

# Non-writing PTX instructions (do not define operand 0 as a destination register)
_NO_DST_OP_PREFIXES = (
    "st.", "red.", "bra", "brx.", "ret", "exit", "bar.", "barrier.",
    "membar.", "fence.", "prefetch.", "prefetchu.", "trap",
    "brkpt", "nanosleep.", "pmevent.", "discard.",
)

# Pure ALU instructions whose output is CTA-uniform iff ALL source operands are CTA-uniform
_PURE_UNIFORM_OPS = (
    "mov.", "cvt.", "setp.", "selp.", "add.", "sub.", "mul.", "mad.",
    "div.", "rem.", "and.", "or.", "xor.", "not.", "shl.", "shr.",
    "neg.", "abs.", "min.", "max.", "fma.", "bfi.", "bfe.", "prmt.",
)

_BUILTIN_UNIFORM_REGS = frozenset({
    "%ctaid", "%ctaid.x", "%ctaid.y", "%ctaid.z",
    "%ntid", "%ntid.x", "%ntid.y", "%ntid.z",
    "%nctaid", "%nctaid.x", "%nctaid.y", "%nctaid.z",
})


@dataclass(frozen=True)
class PtxPolicy:
    """Configurable static audit policy for compiled NVIDIA PTX kernels and device helpers."""

    require_fp64: bool = True
    forbid_approx: bool = True
    forbid_ftz: bool = True
    forbid_tf32: bool = True
    forbid_predicated_barriers: bool = True
    forbid_barrier_after_early_exit: bool = True
    require_bounds_guard_before_store: bool = True
    max_local_bytes: int = 0
    max_local_ops: int = 0
    allow_f32_kernels: Sequence[str] = ()


@dataclass
class PtxKernelAudit:
    name: str
    kind: str = "entry"  # "entry" | "func"
    f64_ops: int = 0
    f32_ops: int = 0
    cvt_f32_f64_ops: int = 0
    tf32_ops: int = 0
    approx_ops: int = 0
    refined_f64_rcp_seeds: int = 0
    refined_f64_int_ldexp_scales: int = 0
    ftz_ops: int = 0
    local_bytes: int = 0
    local_mem_ops: int = 0
    barrier_ops: int = 0
    predicated_barrier_ops: int = 0
    barrier_after_early_exit_ops: int = 0
    global_loads: int = 0
    global_stores: int = 0
    unguarded_global_stores: int = 0
    has_bounds_guard_before_first_store: bool = True
    violations: List[str] = field(default_factory=list)
    sample_hits: Dict[str, List[str]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "f64_ops": self.f64_ops,
            "f32_ops": self.f32_ops,
            "cvt_f32_f64_ops": self.cvt_f32_f64_ops,
            "tf32_ops": self.tf32_ops,
            "approx_ops": self.approx_ops,
            "refined_f64_rcp_seeds": self.refined_f64_rcp_seeds,
            "refined_f64_int_ldexp_scales": self.refined_f64_int_ldexp_scales,
            "ftz_ops": self.ftz_ops,
            "local_bytes": self.local_bytes,
            "local_mem_ops": self.local_mem_ops,
            "barrier_ops": self.barrier_ops,
            "predicated_barrier_ops": self.predicated_barrier_ops,
            "barrier_after_early_exit_ops": self.barrier_after_early_exit_ops,
            "global_loads": self.global_loads,
            "global_stores": self.global_stores,
            "unguarded_global_stores": self.unguarded_global_stores,
            "has_bounds_guard_before_first_store": self.has_bounds_guard_before_first_store,
            "violations": list(self.violations),
            "sample_hits": {k: list(v) for k, v in self.sample_hits.items()},
        }


def _strip_ptx_comments(text: str) -> Tuple[str, bool]:
    """Strip PTX `//` and non-nesting `/* ... */` comments in one pass, preserving string literals.

    Returns `(cleaned_text, unterminated_block_comment)`.
    """
    out: List[str] = []
    i = 0
    n = len(text)
    unterminated = False
    while i < n:
        ch = text[i]
        if ch == '"':
            out.append(ch)
            i += 1
            while i < n:
                c = text[i]
                out.append(c)
                i += 1
                if c == "\\" and i < n:
                    out.append(text[i])
                    i += 1
                elif c == '"':
                    break
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            end_idx = text.find("*/", i + 2)
            if end_idx < 0:
                unterminated = True
                break
            out.append(" ")
            i = end_idx + 2
            continue
        out.append(ch)
        i += 1
    return "".join(out), unterminated


def _skip_ws(text: str, pos: int) -> int:
    n = len(text)
    while pos < n and text[pos].isspace():
        pos += 1
    return pos


def _skip_balanced_parens(text: str, pos: int) -> Tuple[int, bool]:
    """Given `text[pos] == '('`, return `(index_after_matching_close, ok)`."""
    n = len(text)
    depth = 0
    in_str = False
    while pos < n:
        ch = text[pos]
        if in_str:
            if ch == "\\" and pos + 1 < n:
                pos += 2
                continue
            if ch == '"':
                in_str = False
            pos += 1
            continue
        if ch == '"':
            in_str = True
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return pos + 1, True
        pos += 1
    return pos, False


def _extract_brace_body(text: str, open_pos: int) -> Tuple[str, int, bool]:
    """Given `text[open_pos] == '{'`, return `(body_text, next_pos, balanced)`."""
    n = len(text)
    depth = 0
    pos = open_pos
    in_str = False
    while pos < n:
        ch = text[pos]
        if in_str:
            if ch == "\\" and pos + 1 < n:
                pos += 2
                continue
            if ch == '"':
                in_str = False
            pos += 1
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_pos + 1 : pos], pos + 1, True
        pos += 1
    return text[open_pos + 1 :], n, False


def _split_body_items(body_text: str) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Tokenize a PTX function/kernel body into ordered `('label', name)` / `('stmt', text)` items.

    - Recognizes line-oriented PTX directives (`.loc`, `.file`, `.section`, `.pragma`) terminated
      at `\\n` or `;` so debug directives can NEVER swallow a subsequent instruction.
    - Rejects any non-empty unterminated statement (missing `;` before `}` or EOF) as a structural
      error while still surfacing its text for inner opcode checks.
    - Independent of physical line breaks for normal instructions: handles semicolon-separated
      multi-statement lines, `label: stmt;` on one line, nested `{ ... }` scope blocks, and
      `{ %r1, %r2 }` vector operands.
    """
    items: List[Tuple[str, str]] = []
    structural_errors: List[str] = []
    i = 0
    n = len(body_text)
    while i < n:
        i = _skip_ws(body_text, i)
        if i >= n:
            break
        ch = body_text[i]
        if ch in "{};":
            i += 1
            continue

        # Leading label at statement boundary: `L_EXIT:` or `$L__BB0_2: ret;`
        mlab = _LEADING_LABEL_RE.match(body_text, i)
        if mlab:
            items.append(("label", mlab.group(1)))
            i = mlab.end()
            continue

        # Line-oriented PTX directives (`.loc`, `.file`, `.section`, `.pragma`):
        # terminate at `\n` or `;` (outside string literals) so they never hide the next instruction.
        if _LINE_DIRECTIVE_RE.match(body_text, i):
            start = i
            in_str = False
            while i < n:
                c = body_text[i]
                if in_str:
                    if c == "\\" and i + 1 < n:
                        i += 2
                        continue
                    if c == '"':
                        in_str = False
                    i += 1
                    continue
                if c == '"':
                    in_str = True
                    i += 1
                    continue
                if c == "\n":
                    stmt = body_text[start:i].strip()
                    i += 1
                    if stmt:
                        items.append(("stmt", stmt))
                    break
                if c == ";":
                    stmt = body_text[start : i + 1].strip()
                    i += 1
                    if stmt:
                        items.append(("stmt", stmt))
                    break
                i += 1
            else:
                if in_str:
                    structural_errors.append("structural: unterminated string literal in PTX directive")
                stmt = body_text[start:i].strip()
                if stmt:
                    items.append(("stmt", stmt))
            continue

        # Scan normal instruction/declaration until `;` (at vector brace depth 0) or enclosing `}`
        start = i
        vec_depth = 0
        in_str = False
        terminated = False
        while i < n:
            c = body_text[i]
            if in_str:
                if c == "\\" and i + 1 < n:
                    i += 2
                    continue
                if c == '"':
                    in_str = False
                i += 1
                continue
            if c == '"':
                in_str = True
                i += 1
                continue
            if c == "{":
                vec_depth += 1
                i += 1
                continue
            if c == "}":
                if vec_depth > 0:
                    vec_depth -= 1
                    i += 1
                    continue
                break
            if c == ";" and vec_depth == 0:
                stmt = body_text[start : i + 1].strip()
                i += 1
                terminated = True
                if stmt:
                    items.append(("stmt", stmt))
                break
            i += 1

        if not terminated:
            frag = body_text[start:i].strip()
            if in_str:
                structural_errors.append("structural: unterminated string literal in PTX statement")
            if vec_depth > 0:
                structural_errors.append(
                    f"structural: unclosed '{{' vector operand in statement: {frag[:60]!r}"
                )
            if frag:
                structural_errors.append(
                    f"structural: unterminated PTX statement missing ';': {frag[:60]!r}"
                )
                items.append(("stmt", frag))
    return items, structural_errors


def _record_hit(audit: PtxKernelAudit, category: str, stmt: str) -> None:
    bucket = audit.sample_hits.setdefault(category, [])
    if len(bucket) < 5:
        bucket.append(stmt.strip())


def _extract_opcode_and_rest(core: str) -> Tuple[str, str]:
    """Extract the leading PTX opcode (chars in `[A-Za-z0-9_.]`) and remaining operand text."""
    s = core.strip()
    if not s:
        return "", ""
    m = _OPCODE_RE.match(s)
    if not m:
        return "", s
    return m.group(1), m.group(2).strip()


def _split_top_level_commas(text: str) -> List[str]:
    """Split operand text on top-level commas (outside `{...}`, `[...]`, `(...)`, `"..."`)."""
    out: List[str] = []
    buf: List[str] = []
    depth_brace = 0
    depth_brack = 0
    depth_paren = 0
    in_str = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_str:
            buf.append(ch)
            if ch == "\\" and i + 1 < n:
                i += 1
                buf.append(text[i])
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            buf.append(ch)
        elif ch == "{":
            depth_brace += 1
            buf.append(ch)
        elif ch == "}":
            depth_brace = max(0, depth_brace - 1)
            buf.append(ch)
        elif ch == "[":
            depth_brack += 1
            buf.append(ch)
        elif ch == "]":
            depth_brack = max(0, depth_brack - 1)
            buf.append(ch)
        elif ch == "(":
            depth_paren += 1
            buf.append(ch)
        elif ch == ")":
            depth_paren = max(0, depth_paren - 1)
            buf.append(ch)
        elif ch == "," and depth_brace == 0 and depth_brack == 0 and depth_paren == 0:
            tok = "".join(buf).strip()
            if tok:
                out.append(tok)
            buf = []
        else:
            buf.append(ch)
        i += 1
    tok = "".join(buf).strip()
    if tok:
        out.append(tok)
    return out


def _is_numeric_literal(tok: str) -> bool:
    return bool(_NUMERIC_LITERAL_RE.match(tok))


def _normalize_reg_atom(tok: str) -> Optional[str]:
    """Return a normalized register name if `tok` is a non-numeric, non-bracket identifier."""
    t = tok.strip()
    while t and t[0] in "!-~+":
        t = t[1:].strip()
    if not t or t == "_" or t.startswith('"') or t.startswith("["):
        return None
    if _is_numeric_literal(t):
        return None
    if re.match(r"^[%A-Za-z_$.][A-Za-z0-9_$.]*$", t):
        return t
    return None


def _extract_regs_from_expr(expr: str) -> Tuple[List[str], List[str]]:
    """Extract `(direct_regs, bracket_symbols)` from one PTX operand expression.

    - Handles vector operands `{ %r1, %r2 }` and multi-predicate targets `%p2|%p1`.
    - Recognizes register names WITH OR WITHOUT `%` prefix (e.g. `r`, `%r1`, `%tid.x`).
    - Records non-numeric identifiers inside `[...]` in `bracket_symbols` AND promotes any
      `%`-prefixed register inside `[...]` directly into `direct_regs`.
    """
    s = expr.strip()
    if not s:
        return [], []
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        direct: List[str] = []
        brack: List[str] = []
        for piece in re.split(r"[\s,+]+", inner):
            piece = piece.strip()
            if not piece:
                continue
            # Split negative offsets like `%rd1-8` while preserving identifiers
            subparts = re.split(r"(?<=[A-Za-z0-9_$.])-(?=\d)", piece)
            for sp in subparts:
                atom = _normalize_reg_atom(sp)
                if atom is not None:
                    brack.append(atom)
                    if atom.startswith("%"):
                        direct.append(atom)
        return direct, brack

    if (s.startswith("{") and s.endswith("}")) or (s.startswith("(") and s.endswith(")")):
        inner = s[1:-1].strip()
        direct = []
        brack = []
        for part in _split_top_level_commas(inner):
            d, b = _extract_regs_from_expr(part)
            direct.extend(d)
            brack.extend(b)
        return direct, brack

    direct = []
    brack = []
    for part in s.split("|"):
        atom = _normalize_reg_atom(part)
        if atom is not None:
            direct.append(atom)
    return direct, brack


@dataclass(frozen=True)
class _ParsedStmt:
    raw: str
    is_predicated: bool
    pred_negated: bool
    pred_reg: str
    core: str
    opcode: str
    raw_operands: Tuple[str, ...]
    dst_regs: Tuple[str, ...]
    src_regs: Tuple[str, ...]
    bracket_syms: Tuple[str, ...]
    is_directive: bool
    structural_error: Optional[str] = None


def _parse_statement(stmt: str) -> _ParsedStmt:
    """Parse one tokenized PTX statement into structured predicate, opcode, defs, and uses."""
    s = stmt.strip()
    is_predicated = False
    pred_negated = False
    pred_reg = ""
    core = s
    if s.startswith("@"):
        pm = _PRED_PREFIX_RE.match(s)
        if not pm:
            return _ParsedStmt(
                raw=s,
                is_predicated=True,
                pred_negated=False,
                pred_reg="",
                core=s,
                opcode="",
                raw_operands=(),
                dst_regs=(),
                src_regs=(),
                bracket_syms=(),
                is_directive=False,
                structural_error=f"structural: malformed predicate prefix: {s[:60]!r}",
            )
        is_predicated = True
        pred_negated = bool(pm.group(1))
        pred_reg = pm.group(2)
        core = pm.group(3).strip()

    opcode, rest = _extract_opcode_and_rest(core)
    if not opcode:
        return _ParsedStmt(
            raw=s,
            is_predicated=is_predicated,
            pred_negated=pred_negated,
            pred_reg=pred_reg,
            core=core,
            opcode="",
            raw_operands=(),
            dst_regs=(),
            src_regs=(),
            bracket_syms=(),
            is_directive=False,
            structural_error=f"structural: missing or invalid opcode in statement: {s[:60]!r}",
        )

    if opcode.startswith("."):
        return _ParsedStmt(
            raw=s,
            is_predicated=is_predicated,
            pred_negated=pred_negated,
            pred_reg=pred_reg,
            core=core,
            opcode=opcode,
            raw_operands=(),
            dst_regs=(),
            src_regs=(),
            bracket_syms=(),
            is_directive=True,
        )

    rest_no_semi = rest.rstrip(";").strip()
    raw_ops = tuple(_split_top_level_commas(rest_no_semi)) if rest_no_semi else ()

    dst_regs: List[str] = []
    src_regs: List[str] = []
    bracket_syms: List[str] = []

    if opcode == "call" or opcode.startswith("call."):
        # `call (ret0, ret1), func, (arg0, arg1);` or `call func, (arg0);`
        if raw_ops and raw_ops[0].startswith("("):
            d, b = _extract_regs_from_expr(raw_ops[0])
            dst_regs.extend(d)
            bracket_syms.extend(b)
            arg_ops = raw_ops[2:]
        else:
            arg_ops = raw_ops[1:]
        for op in arg_ops:
            d, b = _extract_regs_from_expr(op)
            src_regs.extend(d)
            bracket_syms.extend(b)
    elif _BRA_OP_RE.match(opcode):
        # Operand 0 of `bra`/`bra.uni` is a branch label, not a register.
        pass
    elif _BARRIER_OP_RE.match(opcode) and (".red." in opcode or opcode.endswith(".red")) and raw_ops:
        # `bar.red.*` / `barrier.red.*` writes its destination predicate in operand 0.
        d0, b0 = _extract_regs_from_expr(raw_ops[0])
        dst_regs.extend(d0)
        bracket_syms.extend(b0)
        for op in raw_ops[1:]:
            d, b = _extract_regs_from_expr(op)
            src_regs.extend(d)
            bracket_syms.extend(b)
    elif opcode.startswith(_NO_DST_OP_PREFIXES):
        for op in raw_ops:
            d, b = _extract_regs_from_expr(op)
            src_regs.extend(d)
            bracket_syms.extend(b)
    elif raw_ops:
        d0, b0 = _extract_regs_from_expr(raw_ops[0])
        dst_regs.extend(d0)
        bracket_syms.extend(b0)
        for op in raw_ops[1:]:
            d, b = _extract_regs_from_expr(op)
            src_regs.extend(d)
            bracket_syms.extend(b)

    return _ParsedStmt(
        raw=s,
        is_predicated=is_predicated,
        pred_negated=pred_negated,
        pred_reg=pred_reg,
        core=core,
        opcode=opcode,
        raw_operands=raw_ops,
        dst_regs=tuple(dst_regs),
        src_regs=tuple(src_regs),
        bracket_syms=tuple(bracket_syms),
        is_directive=False,
    )


def _parse_entry_param_names(param_text: str) -> Set[str]:
    """Extract parameter symbol names declared in an `.entry name(...)` parameter list."""
    names: Set[str] = set()
    inner = param_text.strip()
    if inner.startswith("(") and inner.endswith(")"):
        inner = inner[1:-1]
    for decl in _split_top_level_commas(inner):
        d = decl.strip()
        if not d:
            continue
        # Strip trailing array dimension suffix like `[16]`
        d = re.sub(r"\[[^\]]*\]\s*$", "", d).strip()
        tokens = d.split()
        if not tokens:
            continue
        cand = tokens[-1].strip()
        if cand and not cand.startswith(".") and re.match(r"^[%A-Za-z_$.][A-Za-z0-9_$.]*$", cand):
            names.add(cand)
    return names


def _is_call_stmt(ps: _ParsedStmt) -> bool:
    return (not ps.is_directive) and (ps.opcode == "call" or ps.opcode.startswith("call."))


def _extract_call_target(ps: _ParsedStmt) -> Optional[str]:
    """Return direct callee symbol name for `call`/`call.uni`, or None if indirect/malformed."""
    if not _is_call_stmt(ps) or not ps.raw_operands:
        return None
    if ps.raw_operands[0].startswith("("):
        if len(ps.raw_operands) < 2:
            return None
        callee = ps.raw_operands[1].strip()
    else:
        callee = ps.raw_operands[0].strip()
    if not callee or callee.startswith(("%", "[", "(", "{")):
        return None
    if _is_numeric_literal(callee):
        return None
    if re.match(r"^[A-Za-z_$.][A-Za-z0-9_$.]*$", callee):
        return callee
    return None


def _audit_callable_body(
    name: str,
    kind: str,
    body_text: str,
    pol: PtxPolicy,
    *,
    entry_params: Optional[Set[str]] = None,
    defined_func_names: Optional[Set[str]] = None,
    sync_funcs: Optional[Set[str]] = None,
) -> PtxKernelAudit:
    """Audit a single `.entry` kernel or `.func` helper body against `pol`."""
    audit = PtxKernelAudit(name=name, kind=kind)
    allow_f32 = name in set(pol.allow_f32_kernels)
    items, split_errors = _split_body_items(body_text)
    for serr in split_errors:
        audit.violations.append(serr)
        _record_hit(audit, "structural", serr)

    # Build linear statement list, parsed statements, label positions, and early-exit labels.
    clean_stmts: List[str] = []
    parsed: List[_ParsedStmt] = []
    labels_before_stmt: Dict[int, List[str]] = {}
    label_positions: Dict[str, int] = {}
    exit_labels: Set[str] = set()
    pending_labels: List[str] = []

    for item_kind, item_val in items:
        if item_kind == "label":
            pending_labels.append(item_val)
            continue
        stmt_idx = len(clean_stmts)
        if pending_labels:
            labels_before_stmt[stmt_idx] = list(pending_labels)
            for lab in pending_labels:
                label_positions[lab] = stmt_idx
        ps = _parse_statement(item_val)
        if ps.structural_error:
            audit.violations.append(ps.structural_error)
            _record_hit(audit, "structural", item_val)
        if (not ps.is_predicated) and _RET_OR_EXIT_OP_RE.match(ps.opcode) and pending_labels:
            exit_labels.update(pending_labels)
        pending_labels = []
        clean_stmts.append(item_val)
        parsed.append(ps)

    n_stmts = len(parsed)
    exit_node = n_stmts
    if pending_labels:
        labels_before_stmt[exit_node] = list(pending_labels)
        for lab in pending_labels:
            label_positions[lab] = exit_node

    # ------------------------------------------------------------------
    # 1. Build real CFG successor edges (`0..n_stmts-1` + `exit_node`)
    # ------------------------------------------------------------------
    succ: List[List[int]] = [[] for _ in range(n_stmts + 1)]
    has_indirect_branch = False
    for idx, ps in enumerate(parsed):
        fallthrough = idx + 1
        if ps.is_directive:
            succ[idx] = [fallthrough]
        elif _RET_OR_EXIT_OP_RE.match(ps.opcode):
            succ[idx] = [exit_node, fallthrough] if ps.is_predicated else [exit_node]
        elif _BRA_OP_RE.match(ps.opcode):
            tgt_label = ps.raw_operands[0] if ps.raw_operands else ""
            tgt = label_positions.get(tgt_label, exit_node) if tgt_label else exit_node
            if ps.is_predicated:
                succ[idx] = [tgt, fallthrough] if tgt != fallthrough else [tgt]
            else:
                succ[idx] = [tgt]
        elif _BRX_OP_RE.match(ps.opcode):
            has_indirect_branch = True
            succ[idx] = [exit_node, fallthrough]
        else:
            succ[idx] = [fallthrough]

    # ------------------------------------------------------------------
    # 2. Compute reverse CFG & post-dominators FIRST so CTA-uniformity
    #    iterates jointly with control-dependent register divergence!
    # ------------------------------------------------------------------
    rev_edges: List[List[int]] = [[] for _ in range(n_stmts + 1)]
    for u in range(n_stmts):
        for v in succ[u]:
            rev_edges[v].append(u)

    can_reach_exit: Set[int] = {exit_node}
    rq: deque[int] = deque([exit_node])
    while rq:
        cur = rq.popleft()
        for prev_u in rev_edges[cur]:
            if prev_u not in can_reach_exit:
                can_reach_exit.add(prev_u)
                rq.append(prev_u)

    # Partition 0..n_stmts into basic blocks for fast exact post-dominance on large kernels
    stmt_to_bb: List[int] = [0] * (n_stmts + 1)
    bb_stmts: List[List[int]] = []
    for si in range(n_stmts):
        is_leader = (
            si == 0
            or bool(labels_before_stmt.get(si))
            or len(succ[si - 1]) != 1
            or succ[si - 1][0] != si
        )
        if is_leader:
            bb_stmts.append([si])
        else:
            bb_stmts[-1].append(si)
        stmt_to_bb[si] = len(bb_stmts) - 1
    bb_exit = len(bb_stmts)
    stmt_to_bb[exit_node] = bb_exit
    bb_succ: List[List[int]] = [
        [stmt_to_bb[v] for v in succ[blk[-1]]] for blk in bb_stmts
    ]
    bb_can_reach = {stmt_to_bb[u] for u in can_reach_exit}
    bb_pdom: Dict[int, Set[int]] = {bb_exit: {bb_exit}}
    for b in bb_can_reach:
        if b != bb_exit:
            bb_pdom[b] = set(bb_can_reach)
    pdom_changed = True
    while pdom_changed:
        pdom_changed = False
        for b in bb_can_reach:
            if b == bb_exit:
                continue
            ex_s = [v for v in bb_succ[b] if v in bb_can_reach]
            if not ex_s:
                continue
            new_set = {b} | set.intersection(*(bb_pdom[v] for v in ex_s))
            if new_set != bb_pdom[b]:
                bb_pdom[b] = new_set
                pdom_changed = True

    def _reconv_and_stop(s: int) -> Tuple[Set[int], Set[int]]:
        bs = stmt_to_bb[s]
        if bs not in bb_pdom or not all(v in can_reach_exit for v in succ[s]):
            return set(), {exit_node}
        reconv: Set[int] = set()
        for b in bb_pdom[bs]:
            if b == bs:
                continue
            if b == bb_exit:
                reconv.add(exit_node)
            else:
                reconv.update(bb_stmts[b])
        return reconv, reconv | {exit_node}

    # ------------------------------------------------------------------
    # 3. Whole-body fixpoint CTA-uniformity analysis JOINT with control
    #    dependence (sound over if/else joins, divergent loop counters,
    #    predicated writes, multi-predicate defs, non-% regs, `.func`,
    #    and `.entry` own-parameter `ld.param`)
    # ------------------------------------------------------------------
    own_entry_params: Set[str] = set(entry_params or ())
    written_regs: Set[str] = {
        r for ps in parsed if not ps.is_directive for r in ps.dst_regs
    }
    divergent_regs: Set[str] = set()
    processed_div_branches: Set[int] = set()

    def _is_reg_uniform_cur(r: str) -> bool:
        return (r in _BUILTIN_UNIFORM_REGS) or (
            r in written_regs and r not in divergent_regs
        )

    def _pred_is_uniform_cur(ps: _ParsedStmt) -> bool:
        if not ps.is_predicated:
            return True
        return bool(ps.pred_reg) and _is_reg_uniform_cur(ps.pred_reg)

    changed = True
    while changed:
        changed = False
        # 3a. Data-flow uniformity propagation
        for ps in parsed:
            if ps.is_directive or not ps.dst_regs:
                continue
            write_is_clean = False
            if not ps.is_predicated:
                if kind == "entry" and ps.opcode.startswith("ld.param."):
                    # Only treat `ld.param.*` as CTA-uniform inside `.entry` for
                    # the `.entry`'s own declared parameters (NEVER `.func` return
                    # `.param` slots), and only if any index register is CTA-uniform.
                    addr_regs = [
                        b for b in ps.bracket_syms
                        if b.startswith("%") or b in written_regs
                    ]
                    param_syms = [
                        b for b in ps.bracket_syms
                        if not b.startswith("%") and b not in written_regs
                    ]
                    all_src = list(ps.src_regs) + addr_regs
                    write_is_clean = (
                        bool(param_syms)
                        and all(p in own_entry_params for p in param_syms)
                        and all(_is_reg_uniform_cur(r) for r in all_src)
                    )
                elif ps.opcode.startswith(_PURE_UNIFORM_OPS):
                    addr_regs = [
                        b for b in ps.bracket_syms
                        if b.startswith("%") or b in written_regs
                    ]
                    all_src = list(ps.src_regs) + addr_regs
                    write_is_clean = all(_is_reg_uniform_cur(r) for r in all_src)
            if not write_is_clean:
                for d in ps.dst_regs:
                    if d not in divergent_regs:
                        divergent_regs.add(d)
                        changed = True

        # 3b. Control-dependence propagation: every register written in a statement
        # reachable from a divergent branch `s` before `stop = (pdom[s] - {s}) | {exit_node}`
        # becomes divergent (kills both if/else flag joins and divergent loop counters!).
        for s, ps in enumerate(parsed):
            if s in processed_div_branches or ps.is_directive:
                continue
            is_div_ctrl = False
            if _BRX_OP_RE.match(ps.opcode):
                is_div_ctrl = True
            elif (
                ps.is_predicated
                and (_BRA_OP_RE.match(ps.opcode) or _RET_OR_EXIT_OP_RE.match(ps.opcode))
                and not _pred_is_uniform_cur(ps)
                and len(succ[s]) >= 2
            ):
                is_div_ctrl = True
            if not is_div_ctrl:
                continue
            processed_div_branches.add(s)
            _reconv, stop_nodes = _reconv_and_stop(s)
            vis_cd: Set[int] = set()
            q_cd: deque[int] = deque()
            for y in succ[s]:
                if y not in stop_nodes and y not in vis_cd:
                    vis_cd.add(y)
                    q_cd.append(y)
            while q_cd:
                u = q_cd.popleft()
                if not parsed[u].is_directive:
                    for d in parsed[u].dst_regs:
                        if d not in divergent_regs:
                            divergent_regs.add(d)
                            changed = True
                for nxt in succ[u]:
                    if nxt not in stop_nodes and nxt not in vis_cd:
                        vis_cd.add(nxt)
                        q_cd.append(nxt)

    uniform_regs: Set[str] = written_regs - divergent_regs

    def _pred_is_uniform(ps: _ParsedStmt) -> bool:
        if not ps.is_predicated:
            return True
        return bool(ps.pred_reg) and (ps.pred_reg in uniform_regs)

    def _is_sync_call(ps: _ParsedStmt) -> bool:
        if not _is_call_stmt(ps):
            return False
        tgt = _extract_call_target(ps)
        if tgt is None or tgt in written_regs:
            return True
        if defined_func_names is None or tgt not in defined_func_names:
            return True
        return tgt in (sync_funcs or set())

    def _barrier_operands_uniform(ps: _ParsedStmt) -> bool:
        """Require barrier ID (and optional thread count) to be numeric literal or CTA-uniform reg."""
        if not ps.raw_operands:
            return False
        is_red = ".red." in ps.opcode or ps.opcode.endswith(".red")
        if is_red:
            if len(ps.raw_operands) < 3:
                return False
            check_ops = [ps.raw_operands[1]]
            if len(ps.raw_operands) >= 4:
                check_ops.append(ps.raw_operands[2])
        else:
            check_ops = list(ps.raw_operands[:2])
        for op in check_ops:
            tok = op.strip()
            if not tok:
                return False
            if _is_numeric_literal(tok):
                continue
            regs, bracks = _extract_regs_from_expr(tok)
            if bracks or not regs:
                return False
            if not all((r in _BUILTIN_UNIFORM_REGS) or (r in uniform_regs) for r in regs):
                return False
        return True

    # ------------------------------------------------------------------
    # 4. CFG-based use-def helper (`find_uses_before_overwrite`)
    # ------------------------------------------------------------------
    stmt_uses: List[Set[str]] = []
    stmt_defs: List[Set[str]] = []
    for ps in parsed:
        if ps.is_directive:
            stmt_uses.append(set())
            stmt_defs.append(set())
            continue
        u_set = set(ps.src_regs)
        if ps.is_predicated and ps.pred_reg:
            u_set.add(ps.pred_reg)
        for b in ps.bracket_syms:
            if b.startswith("%") or b in written_regs:
                u_set.add(b)
        stmt_uses.append(u_set)
        stmt_defs.append(set(ps.dst_regs))

    def _find_uses_before_overwrite(def_idx: int, reg: str) -> Set[int]:
        """Return every CFG-reachable statement index after `def_idx` that reads `reg` before unconditional overwrite."""
        uses: Set[int] = set()
        visited: Set[int] = set()
        q: deque[int] = deque()
        for nxt in succ[def_idx]:
            if nxt != exit_node and nxt not in visited:
                visited.add(nxt)
                q.append(nxt)
        while q:
            u = q.popleft()
            if reg in stmt_uses[u]:
                uses.add(u)
            # An unconditional write to `reg` kills the live range after `u` reads its inputs.
            if reg in stmt_defs[u] and not parsed[u].is_predicated:
                continue
            for nxt in succ[u]:
                if nxt != exit_node and nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)
        return uses

    # ------------------------------------------------------------------
    # 5. Real CFG barrier post-dominance / reachability vs bypass check
    #    (treats direct/transitive synchronizing `.func` calls and unknown/
    #    indirect calls as barrier nodes!)
    # ------------------------------------------------------------------
    barrier_indices = [
        i
        for i, ps in enumerate(parsed)
        if not ps.is_directive and (_BARRIER_OP_RE.match(ps.opcode) or _is_sync_call(ps))
    ]
    divergent_barrier_indices: Set[int] = set()
    if barrier_indices:
        if has_indirect_branch:
            divergent_barrier_indices.update(barrier_indices)
        else:
            div_branches = [
                s
                for s, ps in enumerate(parsed)
                if not ps.is_directive
                and ps.is_predicated
                and (_BRA_OP_RE.match(ps.opcode) or _RET_OR_EXIT_OP_RE.match(ps.opcode))
                and not _pred_is_uniform(ps)
                and len(succ[s]) >= 2
            ]

            for b in barrier_indices:
                for s in div_branches:
                    reconv, stop_nodes = _reconv_and_stop(s)
                    if b in reconv:
                        continue

                    any_reaches_b = False
                    any_bypasses_b = False
                    for y in succ[s]:
                        # Can `y` reach barrier `b` before reconvergence/exit?
                        vis_r: Set[int] = set()
                        qr: deque[int] = deque()
                        reaches_b = False
                        if y not in stop_nodes:
                            vis_r.add(y)
                            qr.append(y)
                        while qr:
                            cur = qr.popleft()
                            if cur == b:
                                reaches_b = True
                                break
                            for nxt in succ[cur]:
                                if nxt not in stop_nodes and nxt not in vis_r:
                                    vis_r.add(nxt)
                                    qr.append(nxt)

                        # Can `y` bypass `b` to reconvergence/exit (or never reach `b`)?
                        bypasses_b = not reaches_b
                        if not bypasses_b:
                            vis_bp: Set[int] = set()
                            qbp: deque[int] = deque()
                            if y != b:
                                vis_bp.add(y)
                                qbp.append(y)
                            while qbp:
                                cur = qbp.popleft()
                                if cur in stop_nodes:
                                    bypasses_b = True
                                    break
                                for nxt in succ[cur]:
                                    if nxt != b and nxt not in vis_bp:
                                        vis_bp.add(nxt)
                                        qbp.append(nxt)

                        if reaches_b:
                            any_reaches_b = True
                        if bypasses_b:
                            any_bypasses_b = True
                        if any_reaches_b and any_bypasses_b:
                            break

                    if any_reaches_b and any_bypasses_b:
                        divergent_barrier_indices.add(b)
                        break

    # ------------------------------------------------------------------
    # 5. Pre-scan tightened NVIDIA libdevice `erf` exact-integer `2^k` ldexp idiom
    #    requiring exclusive use of `%fA`, `%fB`, `%fK`, and `%fS` before overwrite!
    # ------------------------------------------------------------------
    ldexp_exempt_indices: Set[int] = set()
    for idx0, ps0 in enumerate(parsed):
        if ps0.is_directive or ps0.is_predicated or ps0.opcode != "cvt.rn.f32.f64":
            continue
        if len(ps0.dst_regs) != 1:
            continue
        f_a = ps0.dst_regs[0]
        idx1 = None
        f_b = None
        for j in range(idx0 + 1, min(n_stmts, idx0 + 4)):
            ps1 = parsed[j]
            if (
                not ps1.is_predicated
                and ps1.opcode == "mul.f32"
                and len(ps1.dst_regs) == 1
                and len(ps1.raw_operands) == 3
                and ps1.raw_operands[1] == f_a
                and ps1.raw_operands[2].strip().lower() in _LDEXP_LOG2E_CONSTS
            ):
                idx1, f_b = j, ps1.dst_regs[0]
                break
        if idx1 is None or f_b is None:
            continue
        idx2 = None
        f_k = None
        for j in range(idx1 + 1, min(n_stmts, idx1 + 4)):
            ps2 = parsed[j]
            if (
                not ps2.is_predicated
                and ps2.opcode == "cvt.rni.f32.f32"
                and len(ps2.dst_regs) == 1
                and len(ps2.raw_operands) == 2
                and ps2.raw_operands[1] == f_b
            ):
                idx2, f_k = j, ps2.dst_regs[0]
                break
        if idx2 is None or f_k is None:
            continue
        idx3 = None
        for j in range(idx2 + 1, min(n_stmts, idx2 + 5)):
            ps3 = parsed[j]
            if (
                not ps3.is_predicated
                and ps3.opcode == "cvt.f64.f32"
                and len(ps3.raw_operands) == 2
                and ps3.raw_operands[1] == f_k
            ):
                idx3 = j
                break
        if idx3 is None:
            continue
        for j in range(idx3 + 1, min(n_stmts, idx3 + 60)):
            ps4 = parsed[j]
            if (
                not ps4.is_predicated
                and _EX2_APPROX_F32_OP_RE.match(ps4.opcode)
                and len(ps4.dst_regs) == 1
                and len(ps4.raw_operands) == 2
                and ps4.raw_operands[1] == f_k
            ):
                f_s = ps4.dst_regs[0]
                fma_between = sum(
                    1
                    for w in parsed[idx3 + 1 : j]
                    if (not w.is_predicated) and w.opcode == "fma.rn.f64"
                )
                widen_idx = None
                for k in range(j + 1, min(n_stmts, j + 4)):
                    psk = parsed[k]
                    if (
                        not psk.is_predicated
                        and psk.opcode == "cvt.f64.f32"
                        and len(psk.raw_operands) == 2
                        and psk.raw_operands[1] == f_s
                    ):
                        widen_idx = k
                        break
                if fma_between >= 6 and widen_idx is not None:
                    # Enforce exclusive use: `%fA`, `%fB`, `%fK`, and `%fS` must NEVER escape the idiom!
                    uses_fa = _find_uses_before_overwrite(idx0, f_a)
                    uses_fb = _find_uses_before_overwrite(idx1, f_b)
                    uses_fk = _find_uses_before_overwrite(idx2, f_k)
                    uses_fs = _find_uses_before_overwrite(j, f_s)
                    if (
                        uses_fa == {idx1}
                        and uses_fb == {idx2}
                        and uses_fk == {idx3, j}
                        and uses_fs == {widen_idx}
                    ):
                        ldexp_exempt_indices.update({idx0, idx1, idx2, j})
                        audit.refined_f64_int_ldexp_scales += 1
                break

    # ------------------------------------------------------------------
    # 5b. Pre-scan NVIDIA `libdevice::exp(double)` high-word FP32 range-check idiom:
    #   mov.b64 {%lo, %hi}, %fd; mov.b32 %f_raw, %hi; abs.f32 %f_abs, %f_raw;
    #   setp.lt.f32 %p1, %f_abs, 0f4086232B; @%p1 bra ...;
    #   setp.geu.f32 %p2, %f_abs, 0f40874800; @%p2 bra ...;
    # ------------------------------------------------------------------
    exp_range_exempt_indices: Set[int] = set()

    def _is_exp_range_cmp(u: int, expected_op: str, f_abs: str, expected_const: str) -> bool:
        if u < 0 or u + 1 >= n_stmts:
            return False
        pu = parsed[u]
        if (
            pu.is_directive
            or pu.is_predicated
            or pu.opcode != expected_op
            or len(pu.dst_regs) != 1
            or len(pu.raw_operands) != 3
            or pu.raw_operands[1].strip() != f_abs
            or pu.raw_operands[2].strip().lower() != expected_const
        ):
            return False
        p_dst = pu.dst_regs[0]
        pbr = parsed[u + 1]
        if (
            pbr.is_directive
            or not pbr.is_predicated
            or pbr.pred_negated
            or pbr.pred_reg != p_dst
            or not _BRA_OP_RE.match(pbr.opcode)
        ):
            return False
        return _find_uses_before_overwrite(u, p_dst) == {u + 1}

    for s_abs in range(2, n_stmts):
        pa = parsed[s_abs]
        if (
            pa.is_directive
            or pa.is_predicated
            or pa.opcode != "abs.f32"
            or labels_before_stmt.get(s_abs)
            or len(pa.dst_regs) != 1
            or len(pa.raw_operands) != 2
        ):
            continue
        f_abs = pa.dst_regs[0]
        f_raw = pa.raw_operands[1].strip()
        pm = parsed[s_abs - 1]
        if (
            pm.is_directive
            or pm.is_predicated
            or pm.opcode != "mov.b32"
            or pm.dst_regs != (f_raw,)
            or len(pm.src_regs) != 1
            or _find_uses_before_overwrite(s_abs - 1, f_raw) != {s_abs}
        ):
            continue
        r_hi = pm.src_regs[0]
        has_b64 = False
        for k in range(s_abs - 2, max(-1, s_abs - 6), -1):
            if labels_before_stmt.get(k + 1):
                break
            pk = parsed[k]
            if pk.is_directive:
                continue
            if _BRA_OP_RE.match(pk.opcode) or _BRX_OP_RE.match(pk.opcode) or _RET_OR_EXIT_OP_RE.match(pk.opcode) or _is_call_stmt(pk):
                break
            if (
                not pk.is_predicated
                and pk.opcode == "mov.b64"
                and len(pk.dst_regs) == 2
                and pk.dst_regs[1] == r_hi
                and pk.raw_operands
                and pk.raw_operands[0].startswith("{")
            ):
                has_b64 = True
                break
            if r_hi in stmt_defs[k]:
                break
        if not has_b64:
            continue
        f_uses = sorted(_find_uses_before_overwrite(s_abs, f_abs))
        if len(f_uses) == 2:
            u0, u1 = f_uses[0], f_uses[1]
            ok_01 = _is_exp_range_cmp(u0, "setp.lt.f32", f_abs, "0f4086232b") and _is_exp_range_cmp(u1, "setp.geu.f32", f_abs, "0f40874800")
            ok_10 = (not ok_01) and _is_exp_range_cmp(u1, "setp.lt.f32", f_abs, "0f4086232b") and _is_exp_range_cmp(u0, "setp.geu.f32", f_abs, "0f40874800")
            if ok_01 or ok_10:
                exp_range_exempt_indices.update({s_abs, u0, u1})

    # ------------------------------------------------------------------
    # 5c. Forward must-intersection CFG dataflow pass for store-guard predicates
    #     (`valid_skip_preds` / `valid_direct_store_preds`) over basic blocks.
    #     - Unpredicated (`not ps.is_predicated`) instructions only may insert into
    #       valid predicate sets; predicated writes invalidate their destinations.
    #     - Exact De Morgan polarity on `!`-negated operands in `setp`, `or.pred`,
    #       `and.pred`, `not.pred`, and `mov.pred` (matching `ptx_guard.rs`).
    #     - Must-intersection across incoming CFG edges prevents jumping over
    #       `setp` from smuggling a predicate from an unexecuted block.
    # ------------------------------------------------------------------
    def _op_pred_membership(
        raw_op: str,
        skip_set: Set[str],
        direct_set: Set[str],
    ) -> Tuple[bool, bool]:
        """Return `(in_skip_polarity, in_direct_polarity)` respecting leading `!` negation."""
        s = raw_op.strip()
        neg = False
        while s.startswith("!"):
            neg = not neg
            s = s[1:].strip()
        ra = _normalize_reg_atom(s)
        if ra is None:
            return False, False
        in_skip = ra in skip_set
        in_direct = ra in direct_set
        return (in_direct, in_skip) if neg else (in_skip, in_direct)

    def _transfer_pred_sets(
        ps: _ParsedStmt,
        skip_set: Set[str],
        direct_set: Set[str],
    ) -> None:
        if ps.is_directive or not ps.opcode:
            return
        opcode = ps.opcode
        # Predicated writes to predicate registers NEVER establish a valid guard;
        # they invalidate their destination registers in both sets.
        if ps.is_predicated:
            if ps.dst_regs:
                skip_set.difference_update(ps.dst_regs)
                direct_set.difference_update(ps.dst_regs)
            return

        if _SETP_OP_RE.match(opcode):
            op1 = ps.raw_operands[1].strip() if len(ps.raw_operands) >= 3 else ""
            op2 = ps.raw_operands[2].strip() if len(ps.raw_operands) >= 3 else ""
            is_tautological = (not op1) or (op1 == op2) or (
                _is_numeric_literal(op1) and _is_numeric_literal(op2)
            )
            if is_tautological:
                skip_set.difference_update(ps.dst_regs)
                direct_set.difference_update(ps.dst_regs)
            elif len(ps.raw_operands) >= 4:
                p4_skip_ok, p4_direct_ok = _op_pred_membership(
                    ps.raw_operands[3], skip_set, direct_set
                )
                if ".and." in opcode or opcode.endswith(".and"):
                    if p4_direct_ok:
                        direct_set.update(ps.dst_regs)
                    else:
                        direct_set.difference_update(ps.dst_regs)
                    skip_set.difference_update(ps.dst_regs)
                elif ".or." in opcode or opcode.endswith(".or"):
                    if p4_skip_ok:
                        skip_set.update(ps.dst_regs)
                    else:
                        skip_set.difference_update(ps.dst_regs)
                    direct_set.difference_update(ps.dst_regs)
                else:
                    skip_set.difference_update(ps.dst_regs)
                    direct_set.difference_update(ps.dst_regs)
            else:
                skip_set.update(ps.dst_regs)
                direct_set.update(ps.dst_regs)
        elif opcode == "or.pred":
            src_ok = len(ps.raw_operands) >= 3 and all(
                _op_pred_membership(op, skip_set, direct_set)[0]
                for op in ps.raw_operands[1:]
            )
            if src_ok:
                skip_set.update(ps.dst_regs)
            else:
                skip_set.difference_update(ps.dst_regs)
            direct_set.difference_update(ps.dst_regs)
        elif opcode == "and.pred":
            src_ok = len(ps.raw_operands) >= 3 and all(
                _op_pred_membership(op, skip_set, direct_set)[1]
                for op in ps.raw_operands[1:]
            )
            if src_ok:
                direct_set.update(ps.dst_regs)
            else:
                direct_set.difference_update(ps.dst_regs)
            skip_set.difference_update(ps.dst_regs)
        elif opcode == "xor.pred":
            skip_set.difference_update(ps.dst_regs)
            direct_set.difference_update(ps.dst_regs)
        elif opcode == "not.pred":
            if len(ps.raw_operands) == 2:
                in_skip, in_direct = _op_pred_membership(
                    ps.raw_operands[1], skip_set, direct_set
                )
            else:
                in_skip, in_direct = False, False
            if in_direct:
                skip_set.update(ps.dst_regs)
            else:
                skip_set.difference_update(ps.dst_regs)
            if in_skip:
                direct_set.update(ps.dst_regs)
            else:
                direct_set.difference_update(ps.dst_regs)
        elif opcode == "mov.pred":
            if len(ps.raw_operands) == 2:
                in_skip, in_direct = _op_pred_membership(
                    ps.raw_operands[1], skip_set, direct_set
                )
            else:
                in_skip, in_direct = False, False
            if in_skip:
                skip_set.update(ps.dst_regs)
            else:
                skip_set.difference_update(ps.dst_regs)
            if in_direct:
                direct_set.update(ps.dst_regs)
            else:
                direct_set.difference_update(ps.dst_regs)
        elif ps.dst_regs:
            skip_set.difference_update(ps.dst_regs)
            direct_set.difference_update(ps.dst_regs)

    stmt_valid_skip_in: List[Set[str]] = [set() for _ in range(n_stmts)]
    stmt_valid_direct_in: List[Set[str]] = [set() for _ in range(n_stmts)]
    if bb_stmts:
        reachable_bbs: List[int] = []
        seen_bb: Set[int] = {0}
        q_bb: deque[int] = deque([0])
        while q_bb:
            b = q_bb.popleft()
            reachable_bbs.append(b)
            for nb in bb_succ[b]:
                if nb != bb_exit and nb not in seen_bb:
                    seen_bb.add(nb)
                    q_bb.append(nb)

        bb_preds: Dict[int, List[int]] = {b: [] for b in reachable_bbs}
        for b in reachable_bbs:
            for nb in bb_succ[b]:
                if nb in bb_preds:
                    bb_preds[nb].append(b)

        bb_in_skip: Dict[int, Set[str]] = {b: set() for b in reachable_bbs}
        bb_in_direct: Dict[int, Set[str]] = {b: set() for b in reachable_bbs}
        bb_out_skip: Dict[int, Optional[Set[str]]] = {b: None for b in reachable_bbs}
        bb_out_direct: Dict[int, Optional[Set[str]]] = {b: None for b in reachable_bbs}

        df_changed = True
        while df_changed:
            df_changed = False
            for b in reachable_bbs:
                if b == 0:
                    in_s: Set[str] = set()
                    in_d: Set[str] = set()
                else:
                    pred_s = [bb_out_skip[p] for p in bb_preds[b] if bb_out_skip[p] is not None]
                    pred_d = [bb_out_direct[p] for p in bb_preds[b] if bb_out_direct[p] is not None]
                    if not pred_s or not pred_d:
                        continue
                    in_s = set.intersection(*pred_s)
                    in_d = set.intersection(*pred_d)
                bb_in_skip[b] = in_s
                bb_in_direct[b] = in_d
                cur_s = set(in_s)
                cur_d = set(in_d)
                for si in bb_stmts[b]:
                    _transfer_pred_sets(parsed[si], cur_s, cur_d)
                if cur_s != bb_out_skip[b] or cur_d != bb_out_direct[b]:
                    bb_out_skip[b] = cur_s
                    bb_out_direct[b] = cur_d
                    df_changed = True

        for b in reachable_bbs:
            cur_s = set(bb_in_skip[b])
            cur_d = set(bb_in_direct[b])
            for si in bb_stmts[b]:
                stmt_valid_skip_in[si] = set(cur_s)
                stmt_valid_direct_in[si] = set(cur_d)
                _transfer_pred_sets(parsed[si], cur_s, cur_d)

    # ------------------------------------------------------------------
    # 6. Statement-level precision, fast-math, spill, barrier, and store audit
    # ------------------------------------------------------------------
    guard_taken: List[bool] = [False] * n_stmts
    guard_fallthrough: List[bool] = [False] * n_stmts
    candidate_unguarded_stores: List[Tuple[int, str]] = []
    non_uniform_barrier_id_ops = 0

    def _has_pos_one_provenance(fma1_idx: int, tok: str) -> bool:
        """Verify `tok` is either exact FP64 `1.0` literal or hoisted `mov.f64 tok, 0d3FF0000000000000` in same BB."""
        if _is_f64_one_literal(tok):
            return True
        reg = _normalize_reg_atom(tok)
        if reg is None or reg != tok.strip():
            return False
        k = fma1_idx - 1
        lo = max(0, fma1_idx - 32)
        while k >= lo:
            if len(rev_edges[k + 1]) != 1 or rev_edges[k + 1][0] != k:
                return False
            pk = parsed[k]
            if not pk.is_directive:
                if (
                    not pk.is_predicated
                    and pk.opcode == "mov.f64"
                    and pk.dst_regs == (reg,)
                    and len(pk.raw_operands) == 2
                ):
                    return _is_f64_one_literal(pk.raw_operands[1])
                if reg in stmt_defs[k]:
                    return False
            k -= 1
        return False

    def _has_neg_provenance(rcp_idx: int, fma1_idx: int, nx_reg: str, x_reg: str) -> bool:
        """Verify `nx_reg` comes from an earlier unpredicated `neg.f64 nx_reg, x_reg` dominating `fma1_idx`."""
        if nx_reg == x_reg:
            return False
        k = fma1_idx - 1
        while k >= 0:
            # Straight-line single-predecessor dominance check: no incoming branch/join at `k + 1`
            if len(rev_edges[k + 1]) != 1 or rev_edges[k + 1][0] != k:
                return False
            pk = parsed[k]
            if not pk.is_directive:
                if (
                    not pk.is_predicated
                    and pk.opcode == "neg.f64"
                    and pk.dst_regs == (nx_reg,)
                    and len(pk.raw_operands) == 2
                    and pk.raw_operands[1].strip() == x_reg
                ):
                    # Verify `x_reg` was NOT overwritten between `neg.f64` and `rcp`!
                    if k < rcp_idx:
                        if any(x_reg in stmt_defs[m] for m in range(k + 1, rcp_idx)):
                            return False
                    else:
                        # `neg.f64` appeared between `rcp` and `fma1`; `rcp` itself must not overwrite `x_reg`
                        if any(x_reg in stmt_defs[m] for m in range(rcp_idx, k)):
                            return False
                    return True
                # Any write to `nx_reg` before finding `neg.f64` kills provenance (rejects `mov %nx, 0.0`!)
                if nx_reg in stmt_defs[k]:
                    return False
            k -= 1
        return False

    for stmt_idx, (stmt, ps) in enumerate(zip(clean_stmts, parsed)):
        mloc = _LOCAL_DECL_RE.search(stmt)
        if mloc:
            audit.local_bytes += int(mloc.group(1))
            _record_hit(audit, "local_decl", stmt)

        if ps.is_directive or not ps.opcode:
            continue

        opcode = ps.opcode
        is_predicated = ps.is_predicated
        cur_valid_skip = stmt_valid_skip_in[stmt_idx]
        cur_valid_direct = stmt_valid_direct_in[stmt_idx]
        # De Morgan duality: `@!%t bra` needs conjunction (`valid_direct_store_preds`),
        # `@%t bra` needs `valid_skip_preds`; `@%t st.global` needs `valid_direct_store_preds`,
        # `@!%t st.global` needs `valid_skip_preds`.
        pred_is_valid_skip = (
            is_predicated
            and bool(ps.pred_reg)
            and (
                (ps.pred_reg in cur_valid_direct)
                if ps.pred_negated
                else (ps.pred_reg in cur_valid_skip)
            )
        )
        pred_is_valid_direct_store = (
            is_predicated
            and bool(ps.pred_reg)
            and (
                (ps.pred_reg in cur_valid_skip)
                if ps.pred_negated
                else (ps.pred_reg in cur_valid_direct)
            )
        )

        # Track CFG guard edges for global stores (evaluated via forward reachability after loop)
        if pred_is_valid_skip and _RET_OR_EXIT_OP_RE.match(opcode):
            guard_fallthrough[stmt_idx] = True
        elif _BRA_OP_RE.match(opcode):
            target_label = ps.raw_operands[0] if ps.raw_operands else None
            if pred_is_valid_skip and (
                target_label is None
                or target_label in exit_labels
                or label_positions.get(target_label, -1) > stmt_idx
            ):
                guard_fallthrough[stmt_idx] = True
            elif pred_is_valid_direct_store and stmt_idx + 1 < n_stmts:
                nxt_ps = parsed[stmt_idx + 1]
                if (not nxt_ps.is_directive) and (not nxt_ps.is_predicated):
                    nxt_exits = bool(_RET_OR_EXIT_OP_RE.match(nxt_ps.opcode)) or (
                        bool(_BRA_OP_RE.match(nxt_ps.opcode))
                        and bool(nxt_ps.raw_operands)
                        and nxt_ps.raw_operands[0] in exit_labels
                    )
                    if nxt_exits:
                        guard_taken[stmt_idx] = True

        # Tightened NVIDIA libdevice IEEE-754 Newton-Raphson FP64 reciprocal seed:
        # `rcp.approx[.ftz].f64 %d, %x` where:
        #   - EVERY CFG-reachable use of `%d` before overwrite is strictly `{fma1, fma2}`
        #     (rejecting any extra 3rd FMA leaking `%d`!).
        #   - `fma1`: `%e = fma.rn.f64 %nx, %d, 0d3FF0000000000000` where `%nx` comes from
        #     an earlier unpredicated `neg.f64 %nx, %x` (exact same `%x` as `rcp`!).
        #   - Supports BOTH 2-step Newton (`%r = fma(%d, %e, %d)`) AND genuine NVIDIA
        #     `libdevice` cubic refinement (`%e2 = fma(%e, %e, %e); %r = fma(%d, %e2, %d)`).
        is_refined_rcp_seed = False
        if (
            (not is_predicated)
            and _RCP_APPROX_F64_OP_RE.match(opcode)
            and len(ps.dst_regs) == 1
            and len(ps.raw_operands) == 2
        ):
            dst_reg = ps.dst_regs[0]
            x_raw = ps.raw_operands[1].strip()
            x_reg = _normalize_reg_atom(x_raw)
            rcp_uses = _find_uses_before_overwrite(stmt_idx, dst_reg)
            if (
                x_reg is not None
                and x_reg == x_raw
                and len(rcp_uses) == 2
                and all(
                    (not parsed[u].is_predicated) and parsed[u].opcode == "fma.rn.f64"
                    for u in rcp_uses
                )
            ):
                u_list = sorted(rcp_uses)
                has_newton_chain = False
                for u1, u2 in ((u_list[0], u_list[1]), (u_list[1], u_list[0])):
                    ps1 = parsed[u1]
                    ps2 = parsed[u2]
                    if len(ps1.dst_regs) != 1 or len(ps1.raw_operands) != 4 or len(ps2.raw_operands) != 4:
                        continue
                    e_reg = ps1.dst_regs[0]
                    if e_reg == dst_reg:
                        continue
                    if not _has_pos_one_provenance(u1, ps1.raw_operands[3]):
                        continue
                    m1a = ps1.raw_operands[1].strip()
                    m1b = ps1.raw_operands[2].strip()
                    if m1a == dst_reg and m1b != dst_reg:
                        nx_raw = m1b
                    elif m1b == dst_reg and m1a != dst_reg:
                        nx_raw = m1a
                    else:
                        continue
                    nx_reg = _normalize_reg_atom(nx_raw)
                    if nx_reg is None or nx_reg != nx_raw:
                        continue
                    if not _has_neg_provenance(stmt_idx, u1, nx_reg, x_reg):
                        continue

                    e_uses = _find_uses_before_overwrite(u1, e_reg)
                    m2a = ps2.raw_operands[1].strip()
                    m2b = ps2.raw_operands[2].strip()
                    c2 = ps2.raw_operands[3].strip()

                    # Case 1: 2-step quadratic Newton (`%r = fma(%d, %e, %d)`)
                    if e_uses == {u2} and {m2a, m2b} == {dst_reg, e_reg} and c2 == dst_reg:
                        has_newton_chain = True
                        break

                    # Case 2: 3-step cubic Newton (`%e2 = fma(%e, %e, %e); %r = fma(%d, %e2, %d)`)
                    if len(e_uses) == 1:
                        u_mid = next(iter(e_uses))
                        if u_mid not in (u1, u2):
                            ps_mid = parsed[u_mid]
                            if (
                                (not ps_mid.is_predicated)
                                and ps_mid.opcode == "fma.rn.f64"
                                and len(ps_mid.dst_regs) == 1
                                and len(ps_mid.raw_operands) == 4
                                and ps_mid.raw_operands[1].strip() == e_reg
                                and ps_mid.raw_operands[2].strip() == e_reg
                                and ps_mid.raw_operands[3].strip() == e_reg
                            ):
                                e2_reg = ps_mid.dst_regs[0]
                                if e2_reg != dst_reg:
                                    e2_uses = _find_uses_before_overwrite(u_mid, e2_reg)
                                    if (
                                        e2_uses == {u2}
                                        and {m2a, m2b} == {dst_reg, e2_reg}
                                        and c2 == dst_reg
                                    ):
                                        has_newton_chain = True
                                        break
                if has_newton_chain:
                    is_refined_rcp_seed = True
                    audit.refined_f64_rcp_seeds += 1

        is_libdevice_ldexp = stmt_idx in ldexp_exempt_indices
        is_libdevice_exp_range = stmt_idx in exp_range_exempt_indices

        # Tightened NVIDIA libdevice `log(±0.0) == -Inf` sign-ignoring zero-bit test:
        #   mov.b64 {%lo, %hi}, %fd;    (within 2 statements before `mov.b32`; MUST select `%hi`!)
        #   mov.b32 %f, %hi;            (`%f` used ONLY by this `setp.eq.f32`)
        #   setp.eq.f32 %p, %f, 0f00000000;
        #   selp.f64 %fd_out, 0dFFF0000000000000, %fd_other, %p;  (`%p` used ONLY here)
        is_libdevice_log_zero_test = False
        if (
            (not is_predicated)
            and opcode == "setp.eq.f32"
            and 0 < stmt_idx < n_stmts - 1
            and len(ps.dst_regs) == 1
            and len(ps.raw_operands) == 3
            and ps.raw_operands[2].lower() == "0f00000000"
        ):
            p_dst = ps.dst_regs[0]
            f_src = ps.raw_operands[1]
            prev_ps = parsed[stmt_idx - 1]
            next_ps = parsed[stmt_idx + 1]
            if (
                (not prev_ps.is_predicated)
                and prev_ps.opcode == "mov.b32"
                and prev_ps.dst_regs == (f_src,)
                and len(prev_ps.src_regs) == 1
                and (not next_ps.is_predicated)
                and next_ps.opcode == "selp.f64"
                and len(next_ps.raw_operands) == 4
                and next_ps.raw_operands[1].upper() == "0DFFF0000000000000"
                and next_ps.raw_operands[3] == p_dst
            ):
                r_src = prev_ps.src_regs[0]
                has_bit_unpack = False
                for k in range(max(0, stmt_idx - 3), stmt_idx - 1):
                    pk = parsed[k]
                    if (
                        (not pk.is_predicated)
                        and pk.opcode == "mov.b64"
                        and len(pk.dst_regs) == 2
                        and pk.dst_regs[1] == r_src
                        and len(pk.src_regs) == 1
                        and pk.raw_operands
                        and pk.raw_operands[0].startswith("{")
                    ):
                        # Ensure `r_src` is not overwritten between `k` and `stmt_idx - 1`
                        overwritten = any(
                            r_src in parsed[m].dst_regs for m in range(k + 1, stmt_idx - 1)
                        )
                        if not overwritten:
                            has_bit_unpack = True
                            break
                if (
                    has_bit_unpack
                    and _find_uses_before_overwrite(stmt_idx - 1, f_src) == {stmt_idx}
                    and _find_uses_before_overwrite(stmt_idx, p_dst) == {stmt_idx + 1}
                ):
                    is_libdevice_log_zero_test = True

        if _F64_OP_RE.match(opcode):
            audit.f64_ops += 1
        if (
            _CVT_DOWNCAST_OP_RE.match(opcode)
            and not _CVT_WIDEN_TO_F64_RE.match(opcode)
            and not is_libdevice_ldexp
        ):
            audit.cvt_f32_f64_ops += 1
            _record_hit(audit, "cvt_f32_f64", stmt)
        if (
            _F32_ARITH_OP_RE.match(opcode)
            and not is_libdevice_ldexp
            and not is_libdevice_log_zero_test
            and not is_libdevice_exp_range
        ):
            audit.f32_ops += 1
            _record_hit(audit, "f32_arith", stmt)
        if _TF32_OP_RE.match(opcode):
            audit.tf32_ops += 1
            _record_hit(audit, "tf32", stmt)
        if _APPROX_OP_RE.match(opcode) and not is_refined_rcp_seed and not is_libdevice_ldexp:
            audit.approx_ops += 1
            _record_hit(audit, "approx", stmt)
        if _FTZ_OP_RE.match(opcode) and not is_refined_rcp_seed and not is_libdevice_ldexp:
            audit.ftz_ops += 1
            _record_hit(audit, "ftz", stmt)
        if _LOCAL_MEM_OP_RE.match(opcode):
            audit.local_mem_ops += 1
            _record_hit(audit, "local_mem_op", stmt)
        is_explicit_barrier = bool(_BARRIER_OP_RE.match(opcode))
        is_sync_call_stmt = (not is_explicit_barrier) and _is_sync_call(ps)
        if is_explicit_barrier or is_sync_call_stmt:
            audit.barrier_ops += 1
            if is_predicated:
                audit.predicated_barrier_ops += 1
                _record_hit(audit, "predicated_barrier", stmt)
            if is_explicit_barrier and not _barrier_operands_uniform(ps):
                non_uniform_barrier_id_ops += 1
                divergent_barrier_indices.add(stmt_idx)
                _record_hit(audit, "divergent_barrier_id", stmt)
            if stmt_idx in divergent_barrier_indices:
                audit.barrier_after_early_exit_ops += 1
                _record_hit(audit, "barrier_after_early_exit", stmt)
        if _GLOBAL_LOAD_OP_RE.match(opcode):
            audit.global_loads += 1
        if _GLOBAL_STORE_OP_RE.match(opcode):
            audit.global_stores += 1
            if kind == "entry" and not pred_is_valid_direct_store:
                candidate_unguarded_stores.append((stmt_idx, stmt))

    # Evaluate CFG store-guard dominance from entry (handles sm_100 mid-function exit layouts!)
    if kind == "entry" and candidate_unguarded_stores and n_stmts > 0:
        reachable_unguarded: Set[int] = {0}
        q_ug: deque[int] = deque([0])
        while q_ug:
            u = q_ug.popleft()
            edges = succ[u]
            if len(edges) == 1:
                if not guard_taken[u]:
                    nxt = edges[0]
                    if nxt != exit_node and nxt not in reachable_unguarded:
                        reachable_unguarded.add(nxt)
                        q_ug.append(nxt)
            elif len(edges) >= 2:
                # edges[0] = taken/exit, edges[1] = fall-through
                if not guard_taken[u]:
                    nxt0 = edges[0]
                    if nxt0 != exit_node and nxt0 not in reachable_unguarded:
                        reachable_unguarded.add(nxt0)
                        q_ug.append(nxt0)
                if not guard_fallthrough[u]:
                    nxt1 = edges[1]
                    if nxt1 != exit_node and nxt1 not in reachable_unguarded:
                        reachable_unguarded.add(nxt1)
                        q_ug.append(nxt1)
        for st_i, st_txt in candidate_unguarded_stores:
            if st_i in reachable_unguarded:
                audit.unguarded_global_stores += 1
                audit.has_bounds_guard_before_first_store = False
                _record_hit(audit, "unguarded_store", st_txt)

    # Evaluate policy rules (fail closed!)
    if pol.require_fp64 and not allow_f32:
        if audit.cvt_f32_f64_ops > 0:
            audit.violations.append(
                f"silent FP64->sub-FP64 downcast ({audit.cvt_f32_f64_ops} cvt.*.(f32|f16|bf16).f64 ops)"
            )
        if audit.f32_ops > 0:
            audit.violations.append(
                f"unexpected FP32 arithmetic / sub-FP64 op in FP64 {kind} ({audit.f32_ops} ops)"
            )
    if pol.forbid_tf32 and audit.tf32_ops > 0:
        audit.violations.append(f"forbidden TF32 lowering ({audit.tf32_ops} tf32 ops)")
    if pol.forbid_approx and audit.approx_ops > 0:
        audit.violations.append(
            f"forbidden fast-math/approximate GPU instruction ({audit.approx_ops} *.approx ops)"
        )
    if pol.forbid_ftz and audit.ftz_ops > 0:
        audit.violations.append(f"forbidden flush-to-zero (.ftz) instruction ({audit.ftz_ops} ops)")
    if audit.local_bytes > pol.max_local_bytes:
        audit.violations.append(
            f"local-memory register spill {audit.local_bytes} B > budget {pol.max_local_bytes} B"
        )
    if audit.local_mem_ops > pol.max_local_ops:
        audit.violations.append(
            f"local-memory spill ops {audit.local_mem_ops} > budget {pol.max_local_ops}"
        )
    if pol.forbid_predicated_barriers and audit.predicated_barrier_ops > 0:
        audit.violations.append(
            f"divergent predicated barrier ({audit.predicated_barrier_ops} predicated bar.sync ops)"
        )
    if pol.forbid_barrier_after_early_exit and non_uniform_barrier_id_ops > 0:
        audit.violations.append(
            f"non-uniform barrier identifier/count ({non_uniform_barrier_id_ops} bar.sync ops — deadlock hazard)"
        )
    if pol.forbid_barrier_after_early_exit and audit.barrier_after_early_exit_ops > 0:
        audit.violations.append(
            f"barrier after thread-divergent early exit or skipped branch ({audit.barrier_after_early_exit_ops} bar.sync ops — deadlock hazard)"
        )
    if (
        kind == "entry"
        and pol.require_bounds_guard_before_store
        and audit.global_stores > 0
        and audit.unguarded_global_stores > 0
    ):
        audit.violations.append(
            f"global/generic store without preceding thread-bounds guard ({audit.unguarded_global_stores} unguarded store(s))"
        )

    return audit


def parse_and_audit_ptx(
    ptx_text: str,
    *,
    policy: Optional[PtxPolicy] = None,
    source_label: str = "<memory>",
) -> Dict[str, Any]:
    """Parse PTX assembly text and audit every `.entry` kernel and `.func` body against `policy`."""
    pol = policy or PtxPolicy()
    clean, unterminated_comment = _strip_ptx_comments(ptx_text)

    mv = _VERSION_RE.search(clean)
    ptx_version: Optional[str] = mv.group(1) if mv else None
    mt = _TARGET_RE.search(clean)
    ptx_target: Optional[str] = mt.group(1) if mt else None

    kernels: List[PtxKernelAudit] = []
    functions: List[PtxKernelAudit] = []
    structural_violations: List[str] = []

    if unterminated_comment:
        structural_violations.append("structural: unterminated '/*' block comment in PTX")

    def _has_stray_top_level_close_brace(seg: str) -> bool:
        """Return True iff `seg` contains a `}` outside balanced `= { ... }` data initializers."""
        i = 0
        slen = len(seg)
        while i < slen:
            ch = seg[i]
            if ch == "}":
                return True
            if ch == "{":
                prev = i - 1
                while prev >= 0 and seg[prev].isspace():
                    prev -= 1
                if prev >= 0 and seg[prev] == "=":
                    _, nxt_i, ok_b = _extract_brace_body(seg, i)
                    if not ok_b:
                        return True
                    i = nxt_i
                    continue
            i += 1
        return False

    parsed_callables: List[Tuple[str, str, Set[str], str, bool]] = []
    pos = 0
    n = len(clean)
    while pos < n:
        m = _CALLABLE_START_RE.search(clean, pos)
        if not m:
            if _has_stray_top_level_close_brace(clean[pos:]):
                structural_violations.append("structural: unmatched '}' outside kernel/function body")
            break

        if _has_stray_top_level_close_brace(clean[pos : m.start()]):
            structural_violations.append("structural: unmatched '}' before callable declaration")

        decl_prefix = clean[m.start() : m.end()]
        is_extern = ".extern" in decl_prefix
        kind = m.group(1)  # "entry" or "func"
        scan = _skip_ws(clean, m.end())

        # Optional `.func (.param ...) name (...)` return-parameter list
        if kind == "func" and scan < n and clean[scan] == "(":
            scan, ok_ret = _skip_balanced_parens(clean, scan)
            if not ok_ret:
                structural_violations.append("structural: unclosed return-parameter list in .func")
                break
            scan = _skip_ws(clean, scan)

        m_name = _IDENT_RE.match(clean, scan)
        if not m_name:
            structural_violations.append(f"structural: missing identifier after .{kind}")
            pos = scan + 1
            continue

        cname = m_name.group(0)
        scan = m_name.end()

        # Advance past parameter list `(...)` and optional directives until `{` or `;` or EOF
        found_open_brace = False
        found_semicolon = False
        in_str = False
        entry_params: Set[str] = set()
        captured_entry_params = False
        while scan < n:
            ch = clean[scan]
            if in_str:
                if ch == "\\" and scan + 1 < n:
                    scan += 2
                    continue
                if ch == '"':
                    in_str = False
                scan += 1
                continue
            if ch == '"':
                in_str = True
                scan += 1
                continue
            if ch == "(":
                p_start = scan
                scan, ok_p = _skip_balanced_parens(clean, scan)
                if not ok_p:
                    structural_violations.append(
                        f"structural: unclosed parameter list in .{kind} '{cname}'"
                    )
                    scan = n
                    break
                if kind == "entry" and not captured_entry_params:
                    entry_params = _parse_entry_param_names(clean[p_start:scan])
                    captured_entry_params = True
                continue
            if ch == "{":
                found_open_brace = True
                break
            if ch == ";":
                found_semicolon = True
                break
            if ch == "}":
                structural_violations.append(
                    f"structural: unexpected '}}' in .{kind} '{cname}' header"
                )
                break
            scan += 1

        if found_semicolon:
            pos = scan + 1
            if kind == "entry" and not is_extern:
                structural_violations.append(
                    f"structural: .entry '{cname}' declaration has no body (missing '{{ ... }}')"
                )
            continue

        if not found_open_brace:
            structural_violations.append(
                f"structural: truncated .{kind} '{cname}' missing body '{{ ... }}'"
            )
            pos = scan if scan > m.end() else m.end()
            continue

        body_text, next_pos, balanced = _extract_brace_body(clean, scan)
        pos = next_pos
        parsed_callables.append((cname, kind, entry_params, body_text, balanced))

    # Pre-scan all `.func` callables to compute `sync_funcs` via call-graph fixpoint:
    # any `.func` containing a barrier, unknown/indirect call, or call to a `sync_funcs` callee.
    defined_funcs: Dict[str, List[_ParsedStmt]] = {}
    for cname, kind, _eparams, body_text, _balanced in parsed_callables:
        if kind == "func":
            f_items, _ = _split_body_items(body_text)
            defined_funcs[cname] = [
                _parse_statement(val) for ik, val in f_items if ik == "stmt"
            ]

    defined_func_names: Set[str] = set(defined_funcs.keys())
    sync_funcs: Set[str] = set()
    sync_changed = True
    while sync_changed:
        sync_changed = False
        for fname, f_stmts in defined_funcs.items():
            if fname in sync_funcs:
                continue
            f_written: Set[str] = {
                r for ps in f_stmts if not ps.is_directive for r in ps.dst_regs
            }
            for ps in f_stmts:
                if ps.is_directive:
                    continue
                if _BARRIER_OP_RE.match(ps.opcode):
                    sync_funcs.add(fname)
                    sync_changed = True
                    break
                if _is_call_stmt(ps):
                    tgt = _extract_call_target(ps)
                    if (
                        tgt is None
                        or tgt in f_written
                        or tgt not in defined_func_names
                        or tgt in sync_funcs
                    ):
                        sync_funcs.add(fname)
                        sync_changed = True
                        break

    for cname, kind, entry_params, body_text, balanced in parsed_callables:
        audit = _audit_callable_body(
            cname,
            kind,
            body_text,
            pol,
            entry_params=entry_params,
            defined_func_names=defined_func_names,
            sync_funcs=sync_funcs,
        )
        if not balanced:
            audit.violations.append(f"structural: unclosed '{{' in .{kind} '{cname}' body")
        else:
            if kind == "entry":
                kernels.append(audit)
            else:
                functions.append(audit)
            continue

        # Even if unbalanced, surface any inner violations AND structural failure,
        # without counting a truncated kernel as a valid complete `.entry`.
        for v in audit.violations:
            structural_violations.append(f"{cname}: {v}")

    all_violations = list(structural_violations)
    all_violations.extend(f"{k.name}: {v}" for k in kernels for v in k.violations)
    all_violations.extend(f"{f.name}: {v}" for f in functions for v in f.violations)

    return {
        "source": source_label,
        "ptx_version": ptx_version,
        "ptx_target": ptx_target,
        "n_kernels": len(kernels),
        "n_functions": len(functions),
        "n_violations": len(all_violations),
        "violations": all_violations,
        "kernels": [k.to_dict() for k in kernels],
        "functions": [f.to_dict() for f in functions],
    }


def audit_ptx_files(
    paths: Sequence[Path],
    *,
    policy: Optional[PtxPolicy] = None,
    require_native: bool = False,
) -> CheckResult:
    """Audit one or more compiled `.ptx` files and return a Verikon `CheckResult`."""
    resolved: List[Path] = []
    for p in paths:
        path = Path(p)
        if path.is_dir():
            resolved.extend(
                sorted(
                    cand
                    for cand in path.rglob("*")
                    if cand.is_file() and cand.suffix.lower() == ".ptx"
                )
            )
        elif path.is_file():
            resolved.append(path)
        else:
            return CheckResult(
                "ptx_guard",
                "FAIL",
                f"PTX path not found: {path}",
                {"missing_path": str(path)},
            )

    if not resolved:
        return CheckResult(
            "ptx_guard",
            "FAIL",
            "No .ptx files found to audit (fail closed)",
            {"files_audited": 0},
        )

    reports: List[Dict[str, Any]] = []
    total_kernels = 0
    total_functions = 0
    total_violations: List[str] = []
    for p in resolved:
        rep = parse_and_audit_ptx(
            p.read_text(encoding="utf-8", errors="replace"),
            policy=policy,
            source_label=str(p),
        )
        reports.append(rep)
        total_kernels += rep["n_kernels"]
        total_functions += rep["n_functions"]
        if rep["n_kernels"] == 0:
            total_violations.append(f"{p.name}: zero complete .entry kernels found in PTX")
        for v in rep["violations"]:
            total_violations.append(f"{p.name}::{v}")

    # When running with the default strict policy and the formally verified Verus
    # native CLI binary is available, cross-verify via the proved `ptx_guard.rs` core.
    # Fail closed: if the native binary rejects input OR crashes/times out/emits malformed JSON,
    # NEVER silently fall back to Python!
    native_verified = False
    native_status = "skipped"
    native_error = ""
    if policy is None or policy == PtxPolicy():
        from .native_bridge import native_audit_ptx_files_checked

        native_res = native_audit_ptx_files_checked(resolved)
        native_status = native_res.status
        native_error = native_res.error
        if native_res.status == "ok":
            native_verified = True
        elif native_res.status == "rejected":
            native_verified = True
            verdict_str = (native_res.data or {}).get("verdict", "FAIL")
            total_violations.append(f"verus-native ptx_guard FAILED ({verdict_str})")
        elif native_res.status == "error":
            total_violations.append(
                f"verus-native ptx_guard ERROR (fail-closed): {native_res.error}"
            )
        elif native_res.status == "unavailable" and require_native:
            total_violations.append(
                "verus-native ptx_guard UNAVAILABLE (fail-closed: require_native=True)"
            )
    elif require_native:
        native_status = "unsupported_policy"
        native_error = (
            "verus-native ptx_guard only supports the default strict PtxPolicy(); "
            "refusing to silently skip native verification when require_native=True"
        )
        total_violations.append(
            f"verus-native ptx_guard UNSUPPORTED_POLICY (fail-closed: require_native=True): {native_error}"
        )

    metrics: Dict[str, Any] = {
        "files": reports,
        "audited_paths": [str(p.resolve()) for p in resolved],
        "total_kernels": total_kernels,
        "total_functions": total_functions,
        "violations": total_violations,
        "verus_native_verified": native_verified,
        "verus_native_status": native_status,
    }
    if native_error:
        metrics["verus_native_error"] = native_error

    if total_violations:
        return CheckResult(
            "ptx_guard",
            "FAIL",
            f"PTX audit FAILED ({len(total_violations)} violation(s) across {total_kernels} kernel(s) in {len(resolved)} file(s)): {'; '.join(total_violations[:4])}",
            metrics,
        )
    return CheckResult(
        "ptx_guard",
        "PASS",
        f"PTX audit clean ({total_kernels} kernel(s), {total_functions} helper(s) across {len(resolved)} file(s), 0 precision/approx/spill/barrier violations)",
        metrics,
    )
