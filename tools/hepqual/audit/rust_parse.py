"""Balanced Rust/Verus tokenizer, contract extractor, numeric IR fingerprinter, and repo auditor."""

from __future__ import annotations

import dataclasses
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

@dataclasses.dataclass(frozen=True)
class Tok:
    kind: str   # IDENT, NUM, STR, CHAR, LIFETIME, PUNCT, DOC
    text: str
    line: int
    start: int
    end: int


_KEYWORDS = {
    "fn", "pub", "spec", "proof", "exec", "open", "closed", "uninterp", "broadcast",
    "requires", "ensures", "recommends", "decreases", "opens_invariants", "returns",
    "where", "struct", "enum", "impl", "trait", "const", "type", "mod", "use",
    "unsafe", "extern", "async", "ref", "mut", "for", "if", "else", "match",
    "while", "loop", "return", "let", "in", "as", "assume_specification",
}

_CLAUSE_KEYWORDS = {
    "requires", "ensures", "recommends", "decreases", "opens_invariants", "returns",
}

_FLOAT_MATH_CALLS = {
    "sqrt", "exp", "exp2", "expm1", "ln", "log", "log2", "log10", "log1p",
    "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh",
    "asinh", "acosh", "atanh", "powf", "powi", "pow", "hypot", "cbrt",
    "abs", "fabs", "floor", "ceil", "round", "trunc", "fract", "signum",
    "min", "max", "clamp", "mul_add", "recip", "copysign", "to_bits", "from_bits",
    "is_finite", "is_nan", "is_infinite",
    # Common Verus/SCETlib/Rabbit SSA IR expression builder ops
    "add", "sub", "mul", "div", "neg", "sq", "cube", "where_", "eq_", "ge_", "gt_",
    "le_", "lt_", "ne_", "emit_scale_int", "emit_scale_rat", "conj", "real", "imag",
    "complex", "c_add", "c_sub", "c_mul", "c_div", "c_exp", "c_log", "c_sqrt",
}

_NUMERIC_OPS = {"+", "-", "*", "/", "%", "+=", "-=", "*=", "/="}

_STD_AXIOM_PREFIXES = (
    "f64::", "f32::", "core::", "std::", "alloc::", "vstd::",
    "u8::", "u16::", "u32::", "u64::", "u128::", "usize::",
    "i8::", "i16::", "i32::", "i64::", "i128::", "isize::",
    "bool::", "char::", "str::", "Vec::", "slice::", "Option::", "Result::",
    "erf", "erfc", "lgamma", "tgamma",
)


def tokenize_rust(src: str) -> List[Tok]:
    """Tokenize Rust/Verus source preserving doc comments and exact line numbers."""
    n = len(src)
    i = 0
    line = 1
    out: List[Tok] = []

    while i < n:
        ch = src[i]
        # Whitespace
        if ch in " \t\r\n":
            if ch == "\n":
                line += 1
            i += 1
            continue

        # Line comments (including /// doc comments)
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            start = i
            start_line = line
            j = src.find("\n", i)
            if j == -1:
                j = n
            text = src[start:j]
            if text.startswith("///") and not text.startswith("////"):
                out.append(Tok("DOC", text[3:].strip(), start_line, start, j))
            elif text.startswith("//!") and not text.startswith("//!"):
                pass
            i = j
            continue

        # Nested block comments /* ... */
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if src[i] == "\n":
                    line += 1
                    i += 1
                elif src[i] == "/" and i + 1 < n and src[i + 1] == "*":
                    depth += 1
                    i += 2
                elif src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            continue

        # Raw strings r#"..."# / br#"..."#
        if (ch == "r" or (ch == "b" and i + 1 < n and src[i + 1] == "r")) and i + 1 < n:
            start = i
            start_line = line
            k = i + (2 if ch == "b" else 1)
            hashes = 0
            while k < n and src[k] == "#":
                hashes += 1
                k += 1
            if k < n and src[k] == '"':
                k += 1
                delim = '"' + ("#" * hashes)
                end_pos = src.find(delim, k)
                if end_pos == -1:
                    end_pos = n
                else:
                    end_pos += len(delim)
                line += src[start:end_pos].count("\n")
                out.append(Tok("STR", src[start:end_pos], start_line, start, end_pos))
                i = end_pos
                continue

        # Byte string b"..." or normal string "..."
        if ch == '"' or (ch == "b" and i + 1 < n and src[i + 1] == '"'):
            start = i
            start_line = line
            i += 2 if ch == "b" else 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if src[i] == "\n":
                    line += 1
                if src[i] == '"':
                    i += 1
                    break
                i += 1
            out.append(Tok("STR", src[start:i], start_line, start, i))
            continue

        # Char literal vs lifetime ('a vs 'a' vs '\n' vs b'x')
        if ch == "'" or (ch == "b" and i + 1 < n and src[i + 1] == "'"):
            start = i
            start_line = line
            off = 2 if ch == "b" else 1
            if i + off < n and src[i + off] == "\\":
                k = i + off + 1
                while k < n and src[k] != "'" and src[k] != "\n":
                    k += 1
                if k < n and src[k] == "'":
                    k += 1
                out.append(Tok("CHAR", src[start:k], start_line, start, k))
                i = k
                continue
            if i + off + 1 < n and src[i + off + 1] == "'":
                k = i + off + 2
                out.append(Tok("CHAR", src[start:k], start_line, start, k))
                i = k
                continue
            # Lifetime 'a
            k = i + off
            while k < n and (src[k].isalnum() or src[k] == "_"):
                k += 1
            out.append(Tok("LIFETIME", src[start:k], start_line, start, k))
            i = k
            continue

        # Identifiers
        if ch.isalpha() or ch == "_":
            start = i
            while i < n and (src[i].isalnum() or src[i] == "_"):
                i += 1
            out.append(Tok("IDENT", src[start:i], line, start, i))
            continue

        # Numbers (int / hex / float including 1.0e-5)
        if ch.isdigit():
            start = i
            if ch == "0" and i + 1 < n and src[i + 1] in "xXbBoO":
                i += 2
                while i < n and (src[i].isalnum() or src[i] == "_"):
                    i += 1
            else:
                while i < n and (src[i].isdigit() or src[i] == "_"):
                    i += 1
                if i + 1 < n and src[i] == "." and src[i + 1].isdigit():
                    i += 1
                    while i < n and (src[i].isdigit() or src[i] == "_"):
                        i += 1
                if i < n and src[i] in "eE":
                    j = i + 1
                    if j < n and src[j] in "+-":
                        j += 1
                    if j < n and src[j].isdigit():
                        i = j
                        while i < n and (src[i].isdigit() or src[i] == "_"):
                            i += 1
                # Type suffix like f64 / usize
                while i < n and (src[i].isalnum() or src[i] == "_"):
                    i += 1
            out.append(Tok("NUM", src[start:i], line, start, i))
            continue

        # Multi-char punctuation
        three = src[i:i + 3]
        two = src[i:i + 2]
        if three in ("==>", "<==", "..=", "<<=", ">>=", "&&&", "|||"):
            out.append(Tok("PUNCT", three, line, i, i + 3))
            i += 3
            continue
        if two in ("::", "->", "=>", "==", "!=", "<=", ">=", "&&", "||", "..", "<<", ">>",
                   "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "#[", "#!"):
            out.append(Tok("PUNCT", two, line, i, i + 2))
            i += 2
            continue

        out.append(Tok("PUNCT", ch, line, i, i + 1))
        i += 1

    return out


def _match_delim(toks: List[Tok], idx: int, open_ch: str, close_ch: str) -> int:
    """Given toks[idx].text == open_ch, return index of matching close_ch (or len-1)."""
    depth = 0
    n = len(toks)
    i = idx
    while i < n:
        t = toks[i].text
        if t == open_ch:
            depth += 1
        elif t == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return n - 1


def _strip_doc(toks: Sequence[Tok]) -> List[Tok]:
    return [t for t in toks if t.kind != "DOC"]


def _canon_tokens(toks: Sequence[Tok]) -> str:
    """Canonical token string (immune to whitespace & comment formatting diffs)."""
    return " ".join(t.text for t in toks if t.kind != "DOC")


def _pretty_slice(src: str, toks: Sequence[Tok]) -> str:
    """Extract readable source slice spanned by non-empty token slice."""
    real = [t for t in toks if t.kind != "DOC"]
    if not real:
        return ""
    raw = src[real[0].start:real[-1].end].strip()
    # Normalize leading indentation cleanly
    lines = raw.splitlines()
    if len(lines) <= 1:
        return raw
    indents = [len(ln) - len(ln.lstrip()) for ln in lines[1:] if ln.strip()]
    min_ind = min(indents) if indents else 0
    cleaned = [lines[0].strip()]
    for ln in lines[1:]:
        cleaned.append(ln[min_ind:].rstrip() if len(ln) >= min_ind else ln.rstrip())
    return "\n".join(cleaned)


def _extract_idents(toks: Sequence[Tok]) -> Set[str]:
    return {t.text for t in toks if t.kind == "IDENT" and t.text not in _KEYWORDS}


def _extract_body_calls(body_toks: Sequence[Tok]) -> Set[str]:
    """Extract all function/method call names (`ident(`) in an exec body, skipping proof blocks."""
    toks = _strip_doc(body_toks)
    n = len(toks)
    i = 0
    calls: Set[str] = set()
    while i < n:
        t = toks[i]
        if t.kind == "IDENT" and t.text == "proof" and i + 1 < n and toks[i + 1].text == "{":
            i = _match_delim(toks, i + 1, "{", "}") + 1
            continue
        if t.kind == "IDENT" and t.text in ("assert", "assert_by", "assert_forall_by", "assert_nonlinear_by"):
            j = i + 1
            while j < n and toks[j].text not in (";", "{"):
                if toks[j].text == "(":
                    j = _match_delim(toks, j, "(", ")") + 1
                else:
                    j += 1
            if j < n and toks[j].text == "{":
                j = _match_delim(toks, j, "{", "}") + 1
            elif j < n and toks[j].text == ";":
                j += 1
            i = j
            continue
        if t.kind == "IDENT" and t.text not in _KEYWORDS and i + 1 < n and toks[i + 1].text == "(":
            calls.add(t.text)
        elif t.kind == "IDENT" and t.text not in _KEYWORDS and i + 2 < n and toks[i + 1].text == "::" and toks[i + 2].text == "<":
            # Turbofish call `foo::<T>(...)`
            calls.add(t.text)
        i += 1
    return calls


def _numeric_ir_fingerprint(body_toks: Sequence[Tok]) -> Tuple[bool, str]:
    """Extract a deterministic fingerprint of floating-point / IR math inside a function body.

    Strips `proof { ... }`, `assert(...)`, `invariant ...`, and `decreases ...` blocks so
    pure proof edits do not register as numeric changes, while any change to f64 ops,
    float literals, transcendental math calls, or SSA builder calls IS captured.
    """
    toks = _strip_doc(body_toks)
    n = len(toks)
    i = 0
    sig_parts: List[str] = []
    has_numeric = False

    while i < n:
        t = toks[i]
        # Skip proof { ... } blocks
        if t.kind == "IDENT" and t.text == "proof" and i + 1 < n and toks[i + 1].text == "{":
            i = _match_delim(toks, i + 1, "{", "}") + 1
            continue
        # Skip assert(...) / assert_by(...) / assert_forall_by(...)
        if t.kind == "IDENT" and t.text in ("assert", "assert_by", "assert_forall_by", "assert_nonlinear_by"):
            j = i + 1
            while j < n and toks[j].text not in (";", "{"):
                if toks[j].text == "(":
                    j = _match_delim(toks, j, "(", ")") + 1
                else:
                    j += 1
            if j < n and toks[j].text == "{":
                j = _match_delim(toks, j, "{", "}") + 1
            elif j < n and toks[j].text == ";":
                j += 1
            i = j
            continue
        # Skip loop invariant / decreases clauses up to `{`
        if t.kind == "IDENT" and t.text in ("invariant", "invariant_except_break", "decreases"):
            j = i + 1
            while j < n and toks[j].text != "{":
                if toks[j].text == "(":
                    j = _match_delim(toks, j, "(", ")") + 1
                elif toks[j].text == "[":
                    j = _match_delim(toks, j, "[", "]") + 1
                else:
                    j += 1
            i = j
            continue

        # Detect float literals (e.g. 1.0, 1e-5, 0.5_f64) — never integer suffixes like 0usize!
        if t.kind == "NUM" and (
            "." in t.text
            or "f64" in t.text
            or "f32" in t.text
            or (not t.text.startswith("0x") and bool(re.search(r"[0-9][eE][+-]?[0-9]", t.text)))
        ):
            has_numeric = True
            sig_parts.append(f"FNUM:{t.text}")
            i += 1
            continue

        # Detect math/IR method calls `.sqrt(`, `.exp(`, `b.add(`, `b.sub(`, `ConstVal::Rat(...)`, etc.
        if t.kind == "IDENT" and t.text in _FLOAT_MATH_CALLS:
            if i + 1 < n and toks[i + 1].text == "(":
                has_numeric = True
                end_p = _match_delim(toks, i + 1, "(", ")")
                args_str = " ".join(x.text for x in toks[i + 1:end_p + 1])
                sig_parts.append(f"CALL:{t.text}{args_str}")
                i = end_p + 1
                continue

        # Detect `as f64` / `as f32` casts or `ConstVal::` IR constants
        if t.kind == "IDENT" and t.text in ("f64", "f32", "ConstVal"):
            has_numeric = True
            sig_parts.append(f"TY:{t.text}")
            i += 1
            continue

        # Record arithmetic operators in expressions when floating-point context exists
        if t.kind == "PUNCT" and t.text in _NUMERIC_OPS:
            prev_t = toks[i - 1].text if i > 0 else ""
            next_t = toks[i + 1].text if i + 1 < n else ""
            sig_parts.append(f"OP:{prev_t}{t.text}{next_t}")
            i += 1
            continue

        i += 1

    if not has_numeric:
        return False, ""
    return True, "|".join(sig_parts)


# ---------------------------------------------------------------------------
# Parsed Data Structures
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class FnDecl:
    file: str
    qual_name: str
    short_name: str
    impl_type: Optional[str]
    line: int
    end_line: int
    visibility: str       # "pub", "pub(crate)", "pub(super)", "priv"
    mode: str             # "spec", "proof", "exec"
    spec_open: str        # "open", "closed", "uninterp", ""
    in_verus: bool
    is_extern_c: bool
    is_unsafe: bool
    has_external_body: bool
    doc: str
    sig_pretty: str
    sig_canon: str
    requires_pretty: str
    requires_canon: str
    ensures_pretty: str
    ensures_canon: str
    spec_body_pretty: str
    spec_body_canon: str
    contract_idents: Set[str]
    body_calls: Set[str]
    has_numeric_ops: bool
    numeric_fp: str

    @property
    def is_public_api(self) -> bool:
        return self.visibility == "pub"

    @property
    def contract_kind(self) -> str:
        if self.mode == "spec":
            return "spec"
        if self.mode == "proof":
            return "proof"
        if not self.in_verus or self.has_external_body:
            return "unverified"
        if self.ensures_canon:
            return "functional"
        return "safety_only"

    @property
    def contract_lines(self) -> int:
        if self.mode == "proof":
            return 0
        parts = [self.sig_pretty]
        if self.requires_pretty:
            parts.append(self.requires_pretty)
        if self.ensures_pretty:
            parts.append(self.ensures_pretty)
        if self.mode == "spec" and self.spec_body_pretty:
            parts.append(self.spec_body_pretty)
        return sum(len(p.splitlines()) for p in parts if p)


@dataclasses.dataclass
class EscapeHatch:
    file: str
    line: int
    kind: str       # "admit", "assume", "external_body", "assume_specification_project", "unsafe"
    detail: str


@dataclasses.dataclass
class FileAudit:
    rel_path: str
    sloc_total: int
    sloc_in_verus: int
    sloc_outside_verus: int
    fns: List[FnDecl]
    escapes: List[EscapeHatch]
    std_axioms: List[Tuple[int, str]]   # (line, target)
    module_doc: str = ""


@dataclasses.dataclass
class RepoAudit:
    root: str
    rs_files: List[FileAudit]
    boundary_files: Dict[str, List[Tuple[str, int]]]   # risk_tier -> [(rel_path, sloc)]
    test_witnesses: Dict[str, List[str]]               # symbol -> [test_file::test_fn (optional via ...)]
    spec_deps: Dict[str, Set[str]]                     # qual_name -> transitive spec fn names
    entry_points: Dict[str, List[str]] = dataclasses.field(default_factory=dict)  # (file::qual_name) -> external callers


# ---------------------------------------------------------------------------
# Single-File Rust/Verus Parser
# ---------------------------------------------------------------------------

def _count_sloc_lines(src: str) -> Dict[int, bool]:
    """Return map of 1-based line -> is_code_line (non-blank, non-comment)."""
    toks = tokenize_rust(src)
    code_lines: Dict[int, bool] = {}
    for t in toks:
        if t.kind == "DOC":
            continue
        code_lines[t.line] = True
    return code_lines


def _parse_block(
    src: str,
    toks: List[Tok],
    start: int,
    end: int,
    rel_path: str,
    in_verus: bool,
    impl_type: Optional[str],
    fns_out: List[FnDecl],
    escapes_out: List[EscapeHatch],
    std_axioms_out: List[Tuple[int, str]],
    verus_line_ranges: List[Tuple[int, int]],
) -> None:
    """Recursively parse a token range (file top-level, `verus!{...}`, `impl {...}`, `mod {...}`)."""
    i = start
    pending_docs: List[str] = []
    pending_attrs: List[str] = []

    while i < end:
        t = toks[i]

        # Collect doc comments
        if t.kind == "DOC":
            pending_docs.append(t.text)
            i += 1
            continue

        # Collect attributes #[...] or #![...]
        if t.kind == "PUNCT" and t.text in ("#[", "#!"):
            if t.text == "#!" and i + 1 < end and toks[i + 1].text == "[":
                end_a = _match_delim(toks, i + 1, "[", "]")
                attr_txt = src[t.start:toks[end_a].end]
                i = end_a + 1
                continue
            if t.text == "#[":
                # Match closing `]` starting after `#[`
                depth = 1
                j = i + 1
                while j < end and depth > 0:
                    if toks[j].text == "[":
                        depth += 1
                    elif toks[j].text == "]":
                        depth -= 1
                    j += 1
                end_a = j - 1
                attr_txt = src[t.start:toks[end_a].end]
                pending_attrs.append(attr_txt)
                if "external_body" in attr_txt:
                    escapes_out.append(EscapeHatch(rel_path, t.line, "external_body", attr_txt))
                i = end_a + 1
                continue

        # Detect `verus! { ... }` macro block
        if t.kind == "IDENT" and t.text == "verus" and i + 2 < end and toks[i + 1].text == "!" and toks[i + 2].text == "{":
            close_b = _match_delim(toks, i + 2, "{", "}")
            verus_line_ranges.append((toks[i + 2].line, toks[close_b].line))
            _parse_block(
                src, toks, i + 3, close_b, rel_path,
                in_verus=True, impl_type=impl_type,
                fns_out=fns_out, escapes_out=escapes_out,
                std_axioms_out=std_axioms_out, verus_line_ranges=verus_line_ranges,
            )
            pending_docs.clear()
            pending_attrs.clear()
            i = close_b + 1
            continue

        # Detect `mod foo { ... }`
        if t.kind == "IDENT" and t.text == "mod":
            j = i + 1
            while j < end and toks[j].text not in ("{", ";"):
                j += 1
            if j < end and toks[j].text == "{":
                close_b = _match_delim(toks, j, "{", "}")
                # Skip #[cfg(test)] mod tests { ... } from production contracts
                is_test_mod = any("cfg(test)" in a.replace(" ", "") for a in pending_attrs)
                if not is_test_mod:
                    _parse_block(
                        src, toks, j + 1, close_b, rel_path,
                        in_verus=in_verus, impl_type=impl_type,
                        fns_out=fns_out, escapes_out=escapes_out,
                        std_axioms_out=std_axioms_out, verus_line_ranges=verus_line_ranges,
                    )
                pending_docs.clear()
                pending_attrs.clear()
                i = close_b + 1
                continue
            pending_docs.clear()
            pending_attrs.clear()
            i = j + 1
            continue

        # Detect `impl ... { ... }`
        if t.kind == "IDENT" and t.text == "impl":
            j = i + 1
            # Scan to opening `{` at angle/paren depth 0
            ang = 0
            while j < end:
                tj = toks[j].text
                if tj == "(":
                    j = _match_delim(toks, j, "(", ")") + 1
                    continue
                if tj == "<":
                    ang += 1
                elif tj == ">" and ang > 0:
                    ang -= 1
                elif tj == "{" and ang == 0:
                    break
                j += 1
            if j < end and toks[j].text == "{":
                close_b = _match_delim(toks, j, "{", "}")
                # Extract target type name cleanly (last IDENT before `<` / `where` / `{`)
                hdr = [x for x in toks[i + 1:j] if x.kind != "DOC"]
                # If `impl Trait for Type`, pick after `for`
                for_idx = next((idx for idx, x in enumerate(hdr) if x.text == "for"), -1)
                type_slice = hdr[for_idx + 1:] if for_idx >= 0 else hdr
                # Strip leading `<...>` generic params
                k = 0
                if k < len(type_slice) and type_slice[k].text == "<":
                    d = 0
                    while k < len(type_slice):
                        if type_slice[k].text == "<":
                            d += 1
                        elif type_slice[k].text == ">":
                            d -= 1
                            if d == 0:
                                k += 1
                                break
                        k += 1
                type_name = None
                for x in type_slice[k:]:
                    if x.kind == "IDENT" and x.text not in ("where", "dyn"):
                        type_name = x.text
                        break
                _parse_block(
                    src, toks, j + 1, close_b, rel_path,
                    in_verus=in_verus, impl_type=type_name or impl_type,
                    fns_out=fns_out, escapes_out=escapes_out,
                    std_axioms_out=std_axioms_out, verus_line_ranges=verus_line_ranges,
                )
                pending_docs.clear()
                pending_attrs.clear()
                i = close_b + 1
                continue

        # Parse item prefix (pub, open/closed/uninterp, broadcast, spec/proof/exec, unsafe, extern "C", const)
        j = i
        vis = "priv"
        mode = "exec"
        spec_open = ""
        is_unsafe = False
        is_extern_c = False
        is_assume_spec = False

        # Visibility
        if j < end and toks[j].kind == "IDENT" and toks[j].text == "pub":
            vis = "pub"
            j += 1
            if j < end and toks[j].text == "(":
                end_p = _match_delim(toks, j, "(", ")")
                inner = "".join(x.text for x in toks[j + 1:end_p])
                vis = f"pub({inner})"
                j = end_p + 1

        # Modifiers before `fn` or `assume_specification`
        while j < end:
            w = toks[j].text
            if w in ("open", "closed", "uninterp"):
                spec_open = w
                j += 1
            elif w in ("broadcast", "const", "async", "default"):
                j += 1
            elif w == "spec":
                mode = "spec"
                j += 1
            elif w == "proof":
                mode = "proof"
                j += 1
            elif w == "exec":
                mode = "exec"
                j += 1
            elif w == "unsafe":
                is_unsafe = True
                j += 1
            elif w == "extern":
                j += 1
                if j < end and toks[j].kind == "STR":
                    if '"C"' in toks[j].text:
                        is_extern_c = True
                    j += 1
            elif w == "assume_specification":
                is_assume_spec = True
                j += 1
                break
            else:
                break

        # Handle `assume_specification[ target ](...) ...;`
        if is_assume_spec:
            target = ""
            if j < end and toks[j].text == "<":
                d = 0
                while j < end:
                    if toks[j].text == "<":
                        d += 1
                    elif toks[j].text == ">":
                        d -= 1
                        if d == 0:
                            j += 1
                            break
                    j += 1
            if j < end and toks[j].text == "[":
                end_br = _match_delim(toks, j, "[", "]")
                target = "".join(x.text for x in toks[j + 1:end_br])
                j = end_br + 1
            stmt_start = j
            while j < end and toks[j].text != ";":
                if toks[j].text == "(":
                    j = _match_delim(toks, j, "(", ")") + 1
                elif toks[j].text == "{":
                    j = _match_delim(toks, j, "{", "}") + 1
                else:
                    j += 1
            stmt_toks = _strip_doc(toks[stmt_start:j])
            has_ens = any(x.text == "ensures" for x in stmt_toks)
            is_std = target.startswith(_STD_AXIOM_PREFIXES)
            if is_std and not has_ens:
                std_axioms_out.append((t.line, target))
            else:
                escapes_out.append(
                    EscapeHatch(rel_path, t.line, "assume_specification_project", f"{target} (ensures={has_ens})")
                )
            pending_docs.clear()
            pending_attrs.clear()
            i = j + 1
            continue

        # Handle `fn name<...>(...) -> ... [requires ...] [ensures ...] { ... }`
        if j < end and toks[j].kind == "IDENT" and toks[j].text == "fn":
            fn_kw = j
            if j + 1 >= end or toks[j + 1].kind != "IDENT":
                i = j + 1
                pending_docs.clear()
                pending_attrs.clear()
                continue
            short_name = toks[j + 1].text
            qual_name = f"{impl_type}::{short_name}" if impl_type else short_name
            k = j + 2
            # Skip optional generic `<...>`
            if k < end and toks[k].text == "<":
                d = 0
                while k < end:
                    if toks[k].text == "<":
                        d += 1
                    elif toks[k].text == ">":
                        d -= 1
                        if d == 0:
                            k += 1
                            break
                    k += 1
            # Parameter list `(...)`
            if k < end and toks[k].text == "(":
                end_p = _match_delim(toks, k, "(", ")")
                k = end_p + 1
            # Scan return type + optional `where` + Verus clauses up to `{` or `;`
            sig_end = k
            clause_spans: List[Tuple[str, int, int]] = []
            cur_clause: Optional[str] = None
            cur_clause_start = k

            while k < end:
                tk = toks[k]
                if tk.text == "(":
                    k = _match_delim(toks, k, "(", ")") + 1
                    continue
                if tk.text == "[":
                    k = _match_delim(toks, k, "[", "]") + 1
                    continue
                if tk.text == "{":
                    # Inside an active Verus clause (requires/ensures/...), `{` belongs to an
                    # expression (`match res { ... }`, `if cond { ... } else { ... }`, `Foo { ... }`,
                    # `assert(...) by { ... }`) rather than the function body when preceded by
                    # `match <expr>`, `if <expr>`, `else`, `=>`, `by`, or a capitalized type name.
                    if cur_clause is not None:
                        clause_real = [x for x in toks[cur_clause_start:k] if x.kind != "DOC"]
                        prev_real = clause_real[-1] if clause_real else None
                        # Find start of current comma-separated expression in this clause
                        last_comma = -1
                        for ci in range(len(clause_real) - 1, -1, -1):
                            if clause_real[ci].text == ",":
                                last_comma = ci
                                break
                        item_toks = clause_real[last_comma + 1:]
                        starts_block_expr = bool(
                            item_toks and item_toks[0].text in ("match", "if", "else")
                        )
                        has_open_match_if = any(
                            x.text in ("match", "if") for x in item_toks
                        ) and not any(x.text == "}" for x in item_toks)
                        if prev_real is not None and (
                            starts_block_expr
                            or has_open_match_if
                            or (prev_real.kind == "IDENT" and prev_real.text[:1].isupper())
                            or prev_real.text in ("match", "if", "else", "=>", "in", "by", "&&", "||", "==>", "<==", "=")
                        ):
                            k = _match_delim(toks, k, "{", "}") + 1
                            continue
                    break
                if tk.text == ";":
                    break
                if tk.kind == "IDENT" and tk.text in _CLAUSE_KEYWORDS:
                    if cur_clause is None:
                        sig_end = k
                    else:
                        clause_spans.append((cur_clause, cur_clause_start, k))
                    cur_clause = tk.text
                    cur_clause_start = k + 1
                k += 1

            if cur_clause is None:
                sig_end = k
            else:
                clause_spans.append((cur_clause, cur_clause_start, k))

            body_start = k
            body_end = k
            if k < end and toks[k].text == "{":
                body_end = _match_delim(toks, k, "{", "}")
                end_line = toks[body_end].line
                next_i = body_end + 1
            else:
                end_line = toks[k].line if k < end else t.line
                next_i = k + 1

            # Extract requires / ensures / spec body
            req_toks: List[Tok] = []
            ens_toks: List[Tok] = []
            for cname, cs, ce in clause_spans:
                if cname == "requires":
                    req_toks.extend(toks[cs:ce])
                elif cname == "ensures":
                    ens_toks.extend(toks[cs:ce])

            sig_toks = toks[i:sig_end]
            body_inner = toks[body_start + 1:body_end] if body_end > body_start else []
            has_ext_body = any("external_body" in a for a in pending_attrs)
            is_test_fn = any("#[test]" in a.replace(" ", "") for a in pending_attrs)

            # Scan body for escape hatches (admit, assume, unsafe inside vs outside verus!{})
            if not is_test_fn:
                if is_unsafe:
                    uk = "unsafe_in_verus" if in_verus else "ffi_unsafe"
                    escapes_out.append(EscapeHatch(rel_path, t.line, uk, f"unsafe fn {qual_name}"))
                b_real = _strip_doc(body_inner)
                for bi, bt in enumerate(b_real):
                    if bt.kind == "IDENT" and bt.text == "admit" and bi + 1 < len(b_real) and b_real[bi + 1].text == "(":
                        escapes_out.append(EscapeHatch(rel_path, bt.line, "admit", f"admit() in {qual_name}"))
                    elif bt.kind == "IDENT" and bt.text == "assume" and bi + 1 < len(b_real) and b_real[bi + 1].text == "(":
                        escapes_out.append(EscapeHatch(rel_path, bt.line, "assume", f"assume(...) in {qual_name}"))
                    elif bt.kind == "IDENT" and bt.text == "unsafe" and bi + 1 < len(b_real) and b_real[bi + 1].text == "{":
                        uk = "unsafe_in_verus" if in_verus else "ffi_unsafe"
                        escapes_out.append(EscapeHatch(rel_path, bt.line, uk, f"unsafe {{...}} in {qual_name}"))

                spec_body_pretty = _pretty_slice(src, body_inner) if mode == "spec" else ""
                spec_body_canon = _canon_tokens(body_inner) if mode == "spec" else ""
                contract_idents = _extract_idents(req_toks) | _extract_idents(ens_toks)
                if mode == "spec":
                    contract_idents |= _extract_idents(body_inner)
                    contract_idents.discard(short_name)

                has_num, num_fp = (False, "")
                body_calls = _extract_body_calls(body_inner) if mode == "exec" else set()
                if mode == "exec" and in_verus and not has_ext_body:
                    has_num, num_fp = _numeric_ir_fingerprint(body_inner)

                fns_out.append(
                    FnDecl(
                        file=rel_path,
                        qual_name=qual_name,
                        short_name=short_name,
                        impl_type=impl_type,
                        line=t.line,
                        end_line=end_line,
                        visibility=vis,
                        mode=mode,
                        spec_open=spec_open,
                        in_verus=in_verus,
                        is_extern_c=is_extern_c,
                        is_unsafe=is_unsafe,
                        has_external_body=has_ext_body,
                        doc="\n".join(pending_docs).strip(),
                        sig_pretty=_pretty_slice(src, sig_toks),
                        sig_canon=_canon_tokens(sig_toks),
                        requires_pretty=_pretty_slice(src, req_toks),
                        requires_canon=_canon_tokens(req_toks),
                        ensures_pretty=_pretty_slice(src, ens_toks),
                        ensures_canon=_canon_tokens(ens_toks),
                        spec_body_pretty=spec_body_pretty,
                        spec_body_canon=spec_body_canon,
                        contract_idents=contract_idents,
                        body_calls=body_calls,
                        has_numeric_ops=has_num,
                        numeric_fp=num_fp,
                    )
                )

            pending_docs.clear()
            pending_attrs.clear()
            i = next_i
            continue

        # Skip other top-level statements (`struct`, `enum`, `const`, `use`, `type`, `trait`, etc.)
        pending_docs.clear()
        pending_attrs.clear()
        if t.text == "{":
            i = _match_delim(toks, i, "{", "}") + 1
        elif t.text == "(":
            i = _match_delim(toks, i, "(", ")") + 1
        elif t.text == "[":
            i = _match_delim(toks, i, "[", "]") + 1
        else:
            i += 1


def parse_rust_file(src: str, rel_path: str) -> FileAudit:
    toks = tokenize_rust(src)
    code_lines = _count_sloc_lines(src)
    fns: List[FnDecl] = []
    escapes: List[EscapeHatch] = []
    std_axioms: List[Tuple[int, str]] = []
    verus_ranges: List[Tuple[int, int]] = []

    _parse_block(
        src, toks, 0, len(toks), rel_path,
        in_verus=False, impl_type=None,
        fns_out=fns, escapes_out=escapes,
        std_axioms_out=std_axioms, verus_line_ranges=verus_ranges,
    )

    # Extract first meaningful `//!` (or leading `//`) module description line
    mod_doc = ""
    for raw_ln in src.splitlines()[:25]:
        s_ln = raw_ln.strip()
        if s_ln.startswith("//!"):
            cand = s_ln[3:].strip()
            if cand and not re.fullmatch(r"[=\-*#_~]{3,}", cand):
                mod_doc = cand.rstrip(":, ")
                break
        elif s_ln.startswith("//") and not s_ln.startswith("///"):
            cand = s_ln[2:].strip()
            if cand and not re.fullmatch(r"[=\-*#_~]{3,}", cand) and not mod_doc:
                mod_doc = cand.rstrip(":, ")
        elif s_ln and not s_ln.startswith("#!["):
            break

    sloc_in = 0
    for ln in code_lines:
        if any(lo <= ln <= hi for lo, hi in verus_ranges):
            sloc_in += 1
    sloc_total = len(code_lines)
    return FileAudit(
        rel_path=rel_path,
        sloc_total=sloc_total,
        sloc_in_verus=sloc_in,
        sloc_outside_verus=sloc_total - sloc_in,
        fns=fns,
        escapes=escapes,
        std_axioms=std_axioms,
        module_doc=mod_doc,
    )


# ---------------------------------------------------------------------------
# Repo-Wide Audit, Transitive `spec fn` Closure, Boundary & Witness Discovery
# ---------------------------------------------------------------------------

def classify_boundary_file(rel_path: str) -> Optional[str]:
    """Classify non-Rust files into High / Medium / Low boundary risk tiers."""
    p = rel_path.replace("\\", "/")
    low_p = p.lower()
    if any(seg in p.split("/") for seg in ("target", ".git", "__pycache__", "build", ".pytest_cache")):
        return None
    if low_p.endswith((".md", ".txt", ".rst", ".json", ".toml", ".yaml", ".yml", ".sh", ".bib", ".tex", ".pdf", ".png")):
        return "low"
    if "/tests/" in f"/{low_p}" or Path(p).name.startswith("test_") or low_p.endswith("_test.py"):
        return "low"
    if low_p.endswith((".cpp", ".cc", ".cxx", ".hpp", ".h", ".c")):
        return "high"
    if low_p.endswith(".py"):
        fname = Path(p).name.lower()
        # High-risk boundary: binary cache ABI, FFI/ctypes/cffi, core solver/AD dispatch, ROOT bridge
        if any(k in fname for k in ("cache_reader", "ffi", "bridge", "ctypes", "native", "fitter", "solver", "wave", "matched", "constraints", "histutils", "root")):
            return "high"
        # Medium-risk: CLI, plotting, high-level wrappers, tables
        return "medium"
    return None


def _count_text_sloc(path: Path) -> int:
    cnt = 0
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                s = ln.strip()
                if s and not s.startswith(("#", "//")):
                    cnt += 1
    except OSError:
        return 0
    return cnt


def _detect_external_entry_points(root: Path, all_fns: Sequence[FnDecl]) -> Dict[str, List[str]]:
    """Identify external API entry points among verified `pub fn`s (and record their callers).

    An external entry point is a verified `pub fn` that is:
      1. Defined directly in `lib.rs` or `main.rs`,
      2. Directly called by an `extern "C"` FFI shim or `fn main()`,
      3. Explicitly referenced by a Python/C++ boundary file in the repo.
    Returns `{f"{f.file}::{f.qual_name}": [caller_label, ...]}`.
    """
    verified_pubs = [f for f in all_fns if f.mode == "exec" and f.is_public_api and f.in_verus and not f.has_external_body]
    by_short: Dict[str, List[FnDecl]] = {}
    for f in verified_pubs:
        by_short.setdefault(f.short_name, []).append(f)

    entries: Dict[str, List[str]] = {}

    def _add(f: FnDecl, reason: str) -> None:
        key = f"{f.file}::{f.qual_name}"
        lst = entries.setdefault(key, [])
        if reason not in lst and len(lst) < 4:
            lst.append(reason)

    # 1. Verified `pub fn`s directly in lib.rs / main.rs
    for f in verified_pubs:
        base_name = Path(f.file).name
        if base_name in ("lib.rs", "main.rs"):
            _add(f, f"crate root (`{f.file}`)")

    # 2. Verified `pub fn`s directly called by `extern "C"` shims or `main()`
    for caller in all_fns:
        if caller.mode != "exec":
            continue
        if caller.is_extern_c:
            label = f'extern "C" `{caller.short_name}`'
        elif caller.short_name == "main" and Path(caller.file).name == "main.rs":
            label = f"CLI `main()` (`{caller.file}`)"
        else:
            continue
        for callee_name in sorted(caller.body_calls):
            for target in by_short.get(callee_name, []):
                _add(target, label)

    # 3. Verified `pub fn`s referenced directly in non-test Python/C++ files (e.g., emitted kernels / ctypes)
    elig = sorted({nm for nm in by_short if len(nm) >= 6}, key=len, reverse=True)
    if elig:
        sym_re = re.compile(r"\b(" + "|".join(re.escape(s) for s in elig) + r")\b")
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in ("target", ".git", "__pycache__", "build", ".pytest_cache"))
            for fn in sorted(filenames):
                if not fn.endswith((".py", ".cpp", ".cc", ".hpp", ".h")):
                    continue
                fp = Path(dirpath) / fn
                rel = fp.relative_to(root).as_posix()
                if "/tests/" in f"/{rel}" or fn.startswith("test_"):
                    continue
                try:
                    txt = fp.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                for m in set(sym_re.findall(txt)):
                    for target in by_short.get(m, []):
                        _add(target, f"boundary `{rel}`")

    return entries


def _discover_test_witnesses(
    root: Path,
    all_fns: Sequence[FnDecl],
) -> Dict[str, List[str]]:
    """Discover direct AND multi-hop call-graph test witnesses for Rust/Verus functions.

    Walks:
      1. Direct references in `pytest` (`test_*.py`, `tests/*.py`) and Rust `#[test]` files,
      2. Indirect callers through intra-crate Rust calls (including `extern "C"` FFI shims),
      3. Indirect callers through non-test Python/C++ wrappers that call Rust FFI shims.
    """
    exec_fns = [f for f in all_fns if f.mode == "exec"]
    rust_names = {f.short_name for f in exec_fns if len(f.short_name) >= 4}
    # Build reverse Rust call graph: callee -> set of callers
    rev_calls: Dict[str, Set[str]] = {nm: set() for nm in rust_names}
    for f in exec_fns:
        for callee in f.body_calls:
            if callee in rev_calls and callee != f.short_name:
                rev_calls[callee].add(f.short_name)

    # Also map Python wrapper functions `def py_fn(...)` -> Rust symbols they reference
    py_wrappers: Dict[str, Set[str]] = {}   # rust_sym -> set of py wrapper fn names
    if rust_names:
        elig_rs = sorted(rust_names, key=len, reverse=True)
        rs_re = re.compile(r"\b(" + "|".join(re.escape(s) for s in elig_rs) + r")\b")
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in ("target", ".git", "__pycache__", "build", ".pytest_cache"))
            for fn in sorted(filenames):
                if not fn.endswith(".py") or fn.startswith("test_"):
                    continue
                fp = Path(dirpath) / fn
                rel = fp.relative_to(root).as_posix()
                if "/tests/" in f"/{rel}":
                    continue
                try:
                    txt = fp.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                parts = re.split(r"(?m)^[ \t]*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", txt)
                for idx in range(1, len(parts), 2):
                    wname = parts[idx]
                    if len(wname) < 4 or wname.startswith("_"):
                        continue
                    wbody = parts[idx + 1] if idx + 1 < len(parts) else ""
                    for m in set(rs_re.findall(wbody)):
                        py_wrappers.setdefault(m, set()).add(wname)

    all_searchable = rust_names | {w for ws in py_wrappers.values() for w in ws}
    direct_hits: Dict[str, List[str]] = {nm: [] for nm in all_searchable}
    if all_searchable:
        elig_all = sorted(all_searchable, key=len, reverse=True)
        sym_re = re.compile(r"\b(" + "|".join(re.escape(s) for s in elig_all) + r")\b")
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in ("target", ".git", "__pycache__", "build", ".pytest_cache"))
            for fn in sorted(filenames):
                fp = Path(dirpath) / fn
                rel = fp.relative_to(root).as_posix()
                is_test = (
                    (fn.startswith("test_") and fn.endswith(".py"))
                    or ("/tests/" in f"/{rel}" and fn.endswith((".py", ".rs")))
                )
                if not is_test:
                    continue
                try:
                    txt = fp.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                if fn.endswith(".py"):
                    parts = re.split(r"(?m)^def\s+(test_[A-Za-z0-9_]+)\b", txt)
                else:
                    parts = re.split(r"(?m)^\s*(?:pub\s+)?fn\s+(test_[A-Za-z0-9_]+)\b", txt)
                if len(parts) <= 1:
                    for m in set(sym_re.findall(txt)):
                        if len(direct_hits[m]) < 5 and rel not in direct_hits[m]:
                            direct_hits[m].append(rel)
                else:
                    for idx in range(1, len(parts), 2):
                        tname = parts[idx]
                        tbody = parts[idx + 1] if idx + 1 < len(parts) else ""
                        ref = f"{rel}::{tname}"
                        for m in set(sym_re.findall(tbody)):
                            if len(direct_hits[m]) < 5 and ref not in direct_hits[m]:
                                direct_hits[m].append(ref)

    # Propagate up to 4 hops from callers/wrappers down to each Rust symbol
    witnesses: Dict[str, List[str]] = {}
    for sym in rust_names:
        found: List[str] = list(direct_hits.get(sym, []))
        if len(found) < 4:
            # BFS upward through Rust callers + Python wrappers
            visited: Set[str] = {sym}
            frontier: List[Tuple[str, str]] = []  # (node_name, via_label)
            for caller in sorted(rev_calls.get(sym, set())):
                frontier.append((caller, caller))
            for pw in sorted(py_wrappers.get(sym, set())):
                frontier.append((pw, pw))
            depth = 0
            while frontier and len(found) < 4 and depth < 4:
                next_frontier: List[Tuple[str, str]] = []
                for node, via in frontier:
                    if node in visited:
                        continue
                    visited.add(node)
                    for hit in direct_hits.get(node, []):
                        label = f"{hit} *(via `{via}`)*"
                        if label not in found and len(found) < 4:
                            found.append(label)
                    if len(found) >= 4:
                        break
                    for up in sorted(rev_calls.get(node, set())):
                        if up not in visited:
                            next_frontier.append((up, via))
                    for pw in sorted(py_wrappers.get(node, set())):
                        if pw not in visited:
                            next_frontier.append((pw, f"{pw} -> {via}"))
                frontier = next_frontier
                depth += 1
        witnesses[sym] = found
    return witnesses


def compute_transitive_spec_deps(fns: Sequence[FnDecl]) -> Dict[str, Set[str]]:
    """Map every function's `qual_name` -> transitive set of `spec fn` short_names it depends on."""
    spec_by_short: Dict[str, List[FnDecl]] = {}
    for f in fns:
        if f.mode == "spec":
            spec_by_short.setdefault(f.short_name, []).append(f)

    spec_names = set(spec_by_short.keys())
    direct_spec_calls: Dict[str, Set[str]] = {}
    for f in fns:
        direct_spec_calls[f.qual_name] = f.contract_idents & spec_names

    # Transitive closure over spec fns
    spec_closure: Dict[str, Set[str]] = {}
    for sname in spec_names:
        visited: Set[str] = set()
        stack = list(set().union(*(f.contract_idents & spec_names for f in spec_by_short[sname])))
        while stack:
            cur = stack.pop()
            if cur in visited or cur == sname:
                continue
            visited.add(cur)
            for nxt in set().union(*(f.contract_idents & spec_names for f in spec_by_short.get(cur, []))):
                if nxt not in visited:
                    stack.append(nxt)
        spec_closure[sname] = visited

    out: Dict[str, Set[str]] = {}
    for f in fns:
        deps = set(direct_spec_calls[f.qual_name])
        for d in list(deps):
            deps |= spec_closure.get(d, set())
        out[f.qual_name] = deps
    return out


def audit_directory(root: Path, *, collect_witnesses: bool = True) -> RepoAudit:
    rs_files: List[FileAudit] = []
    boundary: Dict[str, List[Tuple[str, int]]] = {"high": [], "medium": [], "low": []}

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in ("target", ".git", "__pycache__", "build", ".pytest_cache", "node_modules")
        )
        for fn in sorted(filenames):
            fp = Path(dirpath) / fn
            rel = fp.relative_to(root).as_posix()
            if fn.endswith(".rs"):
                if "/tests/" in f"/{rel}" or fn.startswith("test_"):
                    boundary["low"].append((rel, _count_text_sloc(fp)))
                    continue
                src = fp.read_text(encoding="utf-8", errors="replace")
                rs_files.append(parse_rust_file(src, rel))
            else:
                tier = classify_boundary_file(rel)
                if tier is not None:
                    boundary[tier].append((rel, _count_text_sloc(fp)))

    all_fns = [f for fa in rs_files for f in fa.fns]
    spec_deps = compute_transitive_spec_deps(all_fns)
    entry_points = _detect_external_entry_points(root, all_fns) if collect_witnesses else {}
    witnesses = _discover_test_witnesses(root, all_fns) if collect_witnesses else {}

    return RepoAudit(
        root=str(root),
        rs_files=rs_files,
        boundary_files=boundary,
        test_witnesses=witnesses,
        spec_deps=spec_deps,
        entry_points=entry_points,
    )


# ---------------------------------------------------------------------------
# Summary Metrics & Formatters
# ---------------------------------------------------------------------------

def summarize_audit(audit: RepoAudit) -> Dict[str, Any]:
    sloc_total = sum(f.sloc_total for f in audit.rs_files)
    sloc_verus = sum(f.sloc_in_verus for f in audit.rs_files)
    sloc_unver = sum(f.sloc_outside_verus for f in audit.rs_files)
    all_fns = [fn for fa in audit.rs_files for fn in fa.fns]
    all_escapes = [e for fa in audit.rs_files for e in fa.escapes]
    all_axioms = [(fa.rel_path, ln, tgt) for fa in audit.rs_files for (ln, tgt) in fa.std_axioms]

    spec_fns = [f for f in all_fns if f.mode == "spec"]
    proof_fns = [f for f in all_fns if f.mode == "proof"]
    exec_fns = [f for f in all_fns if f.mode == "exec"]
    pub_exec = [f for f in exec_fns if f.is_public_api]

    pub_functional = [f for f in pub_exec if f.contract_kind == "functional"]
    pub_safety = [f for f in pub_exec if f.contract_kind == "safety_only"]
    pub_unverified = [f for f in pub_exec if f.contract_kind == "unverified"]

    all_functional = [f for f in exec_fns if f.contract_kind == "functional"]
    all_safety = [f for f in exec_fns if f.contract_kind == "safety_only"]

    # Auditable contract lines = all spec fns + public exec signatures & requires/ensures
    pub_contract_lines = sum(f.contract_lines for f in spec_fns) + sum(f.contract_lines for f in pub_exec if f.in_verus)
    all_contract_lines = sum(f.contract_lines for f in spec_fns) + sum(f.contract_lines for f in exec_fns if f.in_verus)
    reduction_pct = (1.0 - pub_contract_lines / max(sloc_total, 1)) * 100.0

    witnessed = sum(1 for f in pub_exec if audit.test_witnesses.get(f.short_name))

    proof_escapes = [e for e in all_escapes if e.kind != "ffi_unsafe"]
    ffi_unsafe = [e for e in all_escapes if e.kind == "ffi_unsafe"]
    escape_counts: Dict[str, int] = {}
    for e in proof_escapes:
        escape_counts[e.kind] = escape_counts.get(e.kind, 0) + 1

    boundary_sloc = {
        tier: sum(sl for _, sl in items)
        for tier, items in audit.boundary_files.items()
    }

    return {
        "root": audit.root,
        "rs_file_count": len(audit.rs_files),
        "sloc_total": sloc_total,
        "sloc_in_verus": sloc_verus,
        "sloc_outside_verus": sloc_unver,
        "verus_pct": round(100.0 * sloc_verus / max(sloc_total, 1), 1),
        "spec_fns": len(spec_fns),
        "proof_fns": len(proof_fns),
        "exec_fns": len(exec_fns),
        "pub_exec_fns": len(pub_exec),
        "pub_functional_fns": len(pub_functional),
        "pub_safety_only_fns": len(pub_safety),
        "pub_unverified_fns": len(pub_unverified),
        "all_functional_fns": len(all_functional),
        "all_safety_only_fns": len(all_safety),
        "pub_contract_lines": pub_contract_lines,
        "all_contract_lines": all_contract_lines,
        "noise_hidden_pct": round(reduction_pct, 1),
        "pub_witnessed_fns": witnessed,
        "escapes_total": len(proof_escapes),
        "ffi_unsafe_total": len(ffi_unsafe),
        "escape_counts": escape_counts,
        "std_axioms": len(all_axioms),
        "boundary_sloc": boundary_sloc,
    }


