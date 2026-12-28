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

_NUMERIC_OPS = {
    "+", "-", "*", "/", "%", "+=", "-=", "*=", "/=",
    "<", "<=", ">", ">=", "==", "!=",
}

_STD_AXIOM_PREFIXES = (
    "f64::", "f32::", "core::", "std::", "alloc::", "vstd::",
    "u8::", "u16::", "u32::", "u64::", "u128::", "usize::",
    "i8::", "i16::", "i32::", "i64::", "i128::", "isize::",
    "bool::", "char::", "str::", "Vec::", "slice::", "Option::", "Result::",
    "erf", "erfc", "lgamma", "tgamma",
)


_RUST_EXTRA_WS = frozenset({"\x0b", "\x0c", "\u0085", "\u200e", "\u200f", "\u2028", "\u2029"})


def _is_rust_ws(ch: str) -> bool:
    return ch in " \t\r\n" or ch in _RUST_EXTRA_WS or ch.isspace()


def _is_rust_ident_cont(ch: str) -> bool:
    return (not _is_rust_ws(ch)) and (ch.isalnum() or ch == "_" or ord(ch) >= 0x80)


def _is_rust_ident_start(ch: str) -> bool:
    return (not _is_rust_ws(ch)) and (ch.isalpha() or ch == "_" or ord(ch) >= 0x80)


def _skip_rust_ws_and_comments_str(src: str, j: int) -> int:
    """Advance `j` past Rust full whitespace and `//` / nested `/* ... */` comments."""
    n = len(src)
    while j < n:
        if _is_rust_ws(src[j]):
            j += 1
            continue
        if src[j] == "/" and j + 1 < n and src[j + 1] == "/":
            nl = src.find("\n", j + 2)
            j = n if nl == -1 else nl
            continue
        if src[j] == "/" and j + 1 < n and src[j + 1] == "*":
            j += 2
            depth = 1
            while j < n and depth > 0:
                if src[j] == "/" and j + 1 < n and src[j + 1] == "*":
                    depth += 1
                    j += 2
                elif src[j] == "*" and j + 1 < n and src[j + 1] == "/":
                    depth -= 1
                    j += 2
                else:
                    j += 1
            continue
        break
    return j


def _consume_rust_literal_suffix_str(src: str, i: int) -> int:
    """Consume any contiguous Rust identifier suffix immediately after a closing literal."""
    n = len(src)
    while i < n and _is_rust_ident_cont(src[i]):
        i += 1
    return i


def _tokenize_rust_ext(src: str) -> Tuple[List[Tok], bool, bool, bool]:
    """Tokenize Rust/Verus source and report `(tokens, has_shebang, has_unclosed_comment, has_unclosed_literal)`."""
    n = len(src)
    i = 0
    line = 1
    out: List[Tok] = []
    has_shebang = False
    has_unclosed_comment = False
    has_unclosed_literal = False

    # Optional UTF-8 BOM (U+FEFF)
    if i < n and src[i] == "\ufeff":
        i += 1

    # Strict Rust initial shebang rule: `#!` NOT immediately followed by `[` (`#![`).
    # NEVER skip doc comments (`/** a */`) or Unicode spaces (`U+00A0`, `U+3000`) looking for `[`!
    if src.startswith("#!", i):
        if not (i + 2 < n and src[i + 2] == "["):
            has_shebang = True
            nl = src.find("\n", i)
            i = n if nl == -1 else nl

    while i < n:
        ch = src[i]
        # Full Rust whitespace (ASCII + Pattern_White_Space + Unicode isspace)
        if _is_rust_ws(ch):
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
            if depth > 0:
                has_unclosed_comment = True
            continue

        prev_blocks_prefix = i > 0 and (_is_rust_ident_cont(src[i - 1]) or src[i - 1] == "'")

        # Raw strings r#"..."# / br#"..."# / cr#"..."#
        if not prev_blocks_prefix and (
            ch == "r" or (ch in ("b", "c") and i + 1 < n and src[i + 1] == "r")
        ) and i + 1 < n:
            start = i
            start_line = line
            k = i + (2 if ch in ("b", "c") else 1)
            hashes = 0
            while k < n and src[k] == "#":
                hashes += 1
                k += 1
            if k < n and src[k] == '"':
                k += 1
                delim = '"' + ("#" * hashes)
                end_pos = src.find(delim, k)
                if end_pos == -1:
                    has_unclosed_literal = True
                    end_pos = n
                else:
                    end_pos = _consume_rust_literal_suffix_str(src, end_pos + len(delim))
                line += src[start:end_pos].count("\n")
                out.append(Tok("STR", src[start:end_pos], start_line, start, end_pos))
                i = end_pos
                continue

        # Raw identifiers r#<ident> (e.g. `r#external`, `r#verifier`, `r#admit`, `r#r"\"/*"`)
        if (
            not prev_blocks_prefix
            and ch == "r"
            and i + 2 < n
            and src[i + 1] == "#"
            and _is_rust_ident_start(src[i + 2])
        ):
            start = i
            i += 2
            while i < n and _is_rust_ident_cont(src[i]):
                i += 1
            out.append(Tok("IDENT", src[start:i], line, start, i))
            continue

        # Normal string "...", byte string b"...", or C string c"..."
        if ch == '"' or (not prev_blocks_prefix and ch in ("b", "c") and i + 1 < n and src[i + 1] == '"'):
            start = i
            start_line = line
            i += 2 if ch in ("b", "c") else 1
            closed = False
            while i < n:
                if src[i] == "\\":
                    if i + 1 < n and src[i + 1] == "\n":
                        line += 1
                    i += 2
                    continue
                if src[i] == "\n":
                    line += 1
                if src[i] == '"':
                    i += 1
                    closed = True
                    break
                i += 1
            if closed:
                i = _consume_rust_literal_suffix_str(src, i)
            else:
                has_unclosed_literal = True
            out.append(Tok("STR", src[start:i], start_line, start, i))
            continue

        # Char literal vs lifetime ('a vs 'a' vs '\n' vs '\'' vs '\u{...}' vs b'x' vs 'ér)
        if ch == "'" or (not prev_blocks_prefix and ch == "b" and i + 1 < n and src[i + 1] == "'"):
            start = i
            start_line = line
            off = 2 if ch == "b" else 1
            if i + off < n and src[i + off] == "\\":
                esc_pos = i + off + 1
                matched_end: Optional[int] = None
                if esc_pos < n:
                    esc = src[esc_pos]
                    if esc in "nrt0'\"\\":
                        if esc_pos + 1 < n and src[esc_pos + 1] == "'":
                            matched_end = esc_pos + 2
                    elif esc == "x":
                        if (
                            esc_pos + 3 < n
                            and all(c in "0123456789abcdefABCDEF" for c in src[esc_pos + 1:esc_pos + 3])
                            and src[esc_pos + 3] == "'"
                        ):
                            matched_end = esc_pos + 4
                    elif esc == "u" and esc_pos + 1 < n and src[esc_pos + 1] == "{":
                        # Unlimited hex digits and '_' inside \u{...}'
                        k = esc_pos + 2
                        digits = 0
                        while k < n:
                            ck = src[k]
                            if ck == "}":
                                if digits > 0 and k + 1 < n and src[k + 1] == "'":
                                    matched_end = k + 2
                                break
                            if ck in "0123456789abcdefABCDEF":
                                digits += 1
                            elif ck != "_":
                                break
                            k += 1
                if matched_end is not None:
                    matched_end = _consume_rust_literal_suffix_str(src, matched_end)
                    out.append(Tok("CHAR", src[start:matched_end], start_line, start, matched_end))
                    i = matched_end
                    continue
                # Fallback for malformed escape: consume up to closing `'` on same line without swallowing `\'`
                k = esc_pos + (1 if esc_pos < n and src[esc_pos] != "\n" else 0)
                while k < n and src[k] != "'" and src[k] != "\n":
                    k += 1
                if k < n and src[k] == "'":
                    k = _consume_rust_literal_suffix_str(src, k + 1)
                else:
                    has_unclosed_literal = True
                out.append(Tok("CHAR", src[start:k], start_line, start, k))
                i = k
                continue
            if i + off + 1 < n and src[i + off] not in ("'", "\n", "\r") and src[i + off + 1] == "'":
                k = _consume_rust_literal_suffix_str(src, i + off + 2)
                out.append(Tok("CHAR", src[start:k], start_line, start, k))
                i = k
                continue
            # Lifetime 'a / 'r / 'ér / 'static
            k = i + off
            while k < n and _is_rust_ident_cont(src[k]):
                k += 1
            out.append(Tok("LIFETIME", src[start:k], start_line, start, k))
            i = k
            continue

        # Identifiers
        if _is_rust_ident_start(ch):
            start = i
            while i < n and _is_rust_ident_cont(src[i]):
                i += 1
            out.append(Tok("IDENT", src[start:i], line, start, i))
            continue

        # Numbers (int / hex / float including 1.0e-5)
        if ch.isdigit():
            start = i
            if ch == "0" and i + 1 < n and src[i + 1] in "xXbBoO":
                i += 2
                while i < n and _is_rust_ident_cont(src[i]):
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
                while i < n and _is_rust_ident_cont(src[i]):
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

    return out, has_shebang, has_unclosed_comment, has_unclosed_literal


def tokenize_rust(src: str) -> List[Tok]:
    """Tokenize Rust/Verus source preserving doc comments and exact line numbers."""
    return _tokenize_rust_ext(src)[0]


def _match_delim(toks: Sequence[Tok], idx: int, open_ch: str, close_ch: str) -> int:
    """Given toks[idx].text == open_ch (or `#[`/`#![` when open_ch == `[`), return index of matching close_ch (or len-1)."""
    depth = 0
    n = len(toks)
    i = idx
    while i < n:
        t = toks[i].text
        if t == open_ch or (open_ch == "[" and t in ("#[", "#![")):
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


def _extract_receiver_expr(toks: Sequence[Tok], dot_idx: int) -> str:
    """Extract the receiver expression immediately preceding `.` at `dot_idx` (e.g. `x`, `a[i]`, `s.f`)."""
    j = dot_idx - 1
    parts: List[str] = []
    while j >= 0:
        tj = toks[j]
        if tj.text == "]":
            # Walk back to matching `[`
            depth = 1
            k = j - 1
            while k >= 0 and depth > 0:
                if toks[k].text == "]":
                    depth += 1
                elif toks[k].text == "[":
                    depth -= 1
                k -= 1
            open_b = k + 1
            parts.append("".join(x.text for x in toks[open_b:j + 1]))
            j = open_b - 1
            continue
        if tj.text == ")":
            depth = 1
            k = j - 1
            while k >= 0 and depth > 0:
                if toks[k].text == ")":
                    depth += 1
                elif toks[k].text == "(":
                    depth -= 1
                k -= 1
            open_p = k + 1
            parts.append("".join(x.text for x in toks[open_p:j + 1]))
            j = open_p - 1
            continue
        if tj.kind in ("IDENT", "NUM"):
            parts.append(tj.text)
            if j > 0 and toks[j - 1].text in (".", "::"):
                parts.append(toks[j - 1].text)
                j -= 2
                continue
            break
        break
    return "".join(reversed(parts))


def _extract_next_operand(toks: Sequence[Tok], idx: int) -> str:
    """Extract operand starting at `idx`, preserving index suffix `a[i]` or field `s.f`."""
    n = len(toks)
    if idx >= n:
        return ""
    out = [toks[idx].text]
    k = idx + 1
    while k < n:
        if toks[k].text == "[":
            end_b = _match_delim(list(toks), k, "[", "]")
            out.append("".join(x.text for x in toks[k:end_b + 1]))
            k = end_b + 1
        elif toks[k].text == "." and k + 1 < n and toks[k + 1].kind == "IDENT":
            out.append("." + toks[k + 1].text)
            k += 2
        else:
            break
    return "".join(out)


def _numeric_ir_fingerprint(body_toks: Sequence[Tok], *, sig_has_float: bool = False) -> Tuple[bool, str]:
    """Extract a deterministic fingerprint of floating-point / IR math inside a function body.

    Strips `proof { ... }`, `assert(...)`, `invariant ...`, and `decreases ...` blocks so
    pure proof edits do not register as numeric changes, while any change to f64 ops,
    comparisons, float literals, receiver/index tokens, transcendental math calls, or SSA
    builder calls IS captured.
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

        # Detect math/IR method calls `.sqrt(`, `.exp(`, `b.add(`, `b.sub(`, preserving receiver!
        if t.kind == "IDENT" and t.text in _FLOAT_MATH_CALLS:
            if i + 1 < n and toks[i + 1].text == "(":
                has_numeric = True
                end_p = _match_delim(toks, i + 1, "(", ")")
                args_str = " ".join(x.text for x in toks[i + 1:end_p + 1])
                recv = ""
                if i >= 2 and toks[i - 1].text == ".":
                    recv = _extract_receiver_expr(toks, i - 1) + "."
                elif i >= 2 and toks[i - 1].text == "::":
                    recv = toks[i - 2].text + "::"
                sig_parts.append(f"CALL:{recv}{t.text}{args_str}")
                i = end_p + 1
                continue

        # Detect `as f64` / `as f32` casts or `ConstVal::` IR constants
        if t.kind == "IDENT" and t.text in ("f64", "f32", "ConstVal"):
            has_numeric = True
            sig_parts.append(f"TY:{t.text}")
            i += 1
            continue

        # Capture indexing expressions (`a[i]` vs `a[j]`)
        if t.kind == "PUNCT" and t.text == "[" and i > 0 and toks[i - 1].kind == "IDENT":
            end_b = _match_delim(toks, i, "[", "]")
            idx_expr = "".join(x.text for x in toks[i + 1:end_b])
            sig_parts.append(f"IDX:{toks[i - 1].text}[{idx_expr}]")
            i = end_b + 1
            continue

        # Record arithmetic and comparison operators preserving receiver/index operands
        if t.kind == "PUNCT" and t.text in _NUMERIC_OPS:
            prev_t = _extract_receiver_expr(toks, i) if i > 0 else ""
            next_t = _extract_next_operand(toks, i + 1) if i + 1 < n else ""
            sig_parts.append(f"OP:{prev_t}{t.text}{next_t}")
            i += 1
            continue

        i += 1

    if sig_has_float and sig_parts:
        has_numeric = True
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
    returns_pretty: str = ""
    returns_canon: str = ""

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
        if self.ensures_canon or self.returns_canon:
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
        if self.returns_pretty:
            parts.append(self.returns_pretty)
        if self.mode == "spec" and self.spec_body_pretty:
            parts.append(self.spec_body_pretty)
        return sum(len(p.splitlines()) for p in parts if p)


@dataclasses.dataclass
class EscapeHatch:
    file: str
    line: int
    kind: str       # "admit", "assume", "external_body", "verifier_external", "external_fn_specification", "assume_specification_project", "unsafe_in_verus", "ffi_unsafe"
    detail: str


@dataclasses.dataclass
class ConstDecl:
    file: str
    name: str
    line: int
    visibility: str
    in_verus: bool
    type_canon: str
    value_canon: str
    value_pretty: str


@dataclasses.dataclass
class TypeDecl:
    file: str
    kind: str       # "type", "struct", "enum"
    name: str
    line: int
    visibility: str
    in_verus: bool
    def_canon: str
    def_pretty: str


@dataclasses.dataclass
class FileAudit:
    rel_path: str
    sloc_total: int
    sloc_in_verus: int
    sloc_outside_verus: int
    fns: List[FnDecl]
    escapes: List[EscapeHatch]
    std_axioms: List[Tuple[int, str]]   # (line, target) genuine Rust stdlib axioms (no ensures)
    module_doc: str = ""
    project_trusted_axioms: List[Tuple[int, str]] = dataclasses.field(default_factory=list)
    consts: List[ConstDecl] = dataclasses.field(default_factory=list)
    no_decreases_clauses: List[Tuple[int, str]] = dataclasses.field(default_factory=list)
    type_decls: List[TypeDecl] = dataclasses.field(default_factory=list)
    contract_fp: str = ""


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


_EXTERNAL_ATTR_TOKENS = frozenset({
    "external",
    "external_body",
    "external_fn_specification",
    "external_type_specification",
    "external_trait_specification",
})

_VERUS_MENTION_IDENTS = frozenset({
    "verus",
    "verus_",
    "vstd",
    "verifier",
    "verus_verify",
    "verus_spec",
})

_VERUS_EXEMPT_BLOCKER_IDENTS = frozenset({
    "verus",
    "verus_",
    "vstd",
    "verus_verify",
    "verus_spec",
    "requires",
    "ensures",
    "spec",
    "proof",
    "decreases",
    "recommends",
    "invariant",
    "opens_invariants",
})

_MACRO_SUSPICIOUS_IDENTS = frozenset({
    "verus",
    "verus_",
    "verifier",
    "verus_verify",
    "verus_spec",
    "cfg_attr",
    "external",
    "external_body",
    "external_fn_specification",
    "external_type_specification",
    "external_trait_specification",
    "admit",
    "assume",
    "assume_specification",
    "axiom",
    "unsafe",
    "include",
    "macro_rules",
})

_MACRO_ITEM_OR_CONTRACT_KWS = frozenset({
    "fn",
    "struct",
    "enum",
    "union",
    "trait",
    "impl",
    "mod",
    "use",
    "pub",
    "extern",
    "type",
    "static",
    "const",
    "global",
    "spec",
    "proof",
    "requires",
    "ensures",
    "decreases",
    "invariant",
    "recommends",
    "returns",
})

_UNARY_NOT_PREFIX_KWS = frozenset({
    "if",
    "else",
    "while",
    "match",
    "return",
    "in",
    "as",
    "let",
    "break",
    "move",
    "yield",
})

_DANGEROUS_MACRO_FRAG_SPECS = frozenset({
    "tt",
    "meta",
    "item",
    "ident",
    "path",
    "vis",
    "stmt",
    "block",
    "pat",
    "pat_param",
    "ty",
    "lifetime",
    "literal",
})

_FP_CLAUSE_KEYWORDS = frozenset({
    "requires",
    "ensures",
    "returns",
    "decreases",
    "recommends",
    "invariant",
    "opens_invariants",
})

_FP_CLAUSE_CONT_PUNCT = frozenset({
    ",", "&&", "||", "&&&", "|||", "==", "!=", "==>", "<==", "<", "<=", ">", ">=",
    "+", "-", "*", "/", "%", ".", "{", "=", "&", "|", "!", "@",
})

_FN_BODY_FOLLOWER_KEYWORDS = frozenset({
    "pub",
    "fn",
    "proof",
    "spec",
    "exec",
    "const",
    "static",
    "struct",
    "enum",
    "union",
    "trait",
    "impl",
    "mod",
    "use",
    "type",
    "global",
    "broadcast",
    "extern",
    "unsafe",
    "async",
    "open",
    "closed",
    "uninterp",
    "ghost",
    "tracked",
    "default",
    "macro_rules",
    "assume_specification",
    "axiom",
})


def _strip_raw_ident(ident: str) -> str:
    """Strip Rust's optional raw-identifier prefix `r#` (e.g. `r#external` -> `external`)."""
    return ident[2:] if ident.startswith("r#") and len(ident) > 2 else ident


def _normalize_attr_tokens(attr_txt: str) -> List[Tok]:
    """Tokenize an attribute stripping doc comments and `r#` raw-ident prefixes."""
    out: List[Tok] = []
    for tok in tokenize_rust(attr_txt):
        if tok.kind == "DOC":
            continue
        if tok.kind == "IDENT":
            out.append(Tok(tok.kind, _strip_raw_ident(tok.text), tok.line, tok.start, tok.end))
        else:
            out.append(tok)
    return out


def _normalize_attr_text(attr_txt: str) -> str:
    """Strip Rust comments, full Rust whitespace, and `r#` raw-ident prefixes from an attribute."""
    return " ".join(tok.text for tok in _normalize_attr_tokens(attr_txt))


def _unquote_rust_str_literal(lit: str) -> Optional[str]:
    """Extract the inner path text of a plain or raw Rust string literal (`"..."` / `r#"..."#`)."""
    if lit.startswith('"') and lit.endswith('"') and len(lit) >= 2:
        return lit[1:-1]
    if lit.startswith("r"):
        k = 1
        hashes = 0
        while k < len(lit) and lit[k] == "#":
            hashes += 1
            k += 1
        suffix = '"' + ("#" * hashes)
        if k < len(lit) and lit[k] == '"' and lit.endswith(suffix) and len(lit) >= k + 1 + len(suffix):
            return lit[k + 1 : len(lit) - len(suffix)]
    return None


def _is_verifier_external_attr(attr_txt: str) -> bool:
    """Return True if ANY identifier token in `attr_txt` (after stripping comments/ws/`r#`) is an external marker."""
    return any(
        tok.kind == "IDENT" and tok.text in _EXTERNAL_ATTR_TOKENS
        for tok in _normalize_attr_tokens(attr_txt)
    )


def _is_exempt_host_main_external(
    attr_toks: Sequence[Tok],
    following_toks: Sequence[Tok],
    *,
    file_has_verus_blocker: bool,
) -> bool:
    """Single host-entrypoint exemption: `#[verifier::external]` directly on `fn main()` in a file with zero Verus markers."""
    if file_has_verus_blocker:
        return False
    texts = [t.text for t in attr_toks]
    if texts not in (["#[", "verifier", "::", "external", "]"], ["#", "[", "verifier", "::", "external", "]"]):
        return False
    if len(following_toks) < 3:
        return False
    return (
        following_toks[0].kind == "IDENT"
        and _strip_raw_ident(following_toks[0].text) == "fn"
        and following_toks[1].kind == "IDENT"
        and _strip_raw_ident(following_toks[1].text) == "main"
        and following_toks[2].text == "("
    )


def _record_attr_escapes(
    attr_txt: str,
    rel_path: str,
    line: int,
    escapes_out: List[EscapeHatch],
    no_decreases_out: List[Tuple[int, str]],
    *,
    file_mentions_verus: bool = False,
    file_has_verus_blocker: bool = True,
    following_toks: Sequence[Tok] = (),
) -> None:
    """Enforce structural escape Rules 1, 2 (attr `$`), and 3 (`#[path = "..."]`) on any `#[...]` / `#![...]`."""
    attr_toks = _normalize_attr_tokens(attr_txt)
    ident_set = {t.text for t in attr_toks if t.kind == "IDENT"}

    if "exec_allows_no_decreases_clause" in ident_set:
        no_decreases_out.append((line, attr_txt))

    # Rule 1: ANY attribute containing an external identifier token regardless of outer attr name or delimiter.
    if "external_body" in ident_set:
        escapes_out.append(EscapeHatch(rel_path, line, "external_body", attr_txt))
    elif "external_fn_specification" in ident_set:
        escapes_out.append(EscapeHatch(rel_path, line, "external_fn_specification", attr_txt))
    elif "external_type_specification" in ident_set:
        escapes_out.append(EscapeHatch(rel_path, line, "external_type_specification", attr_txt))
    elif "external_trait_specification" in ident_set:
        escapes_out.append(EscapeHatch(rel_path, line, "external_trait_specification", attr_txt))
    elif "external" in ident_set:
        if not _is_exempt_host_main_external(
            attr_toks, following_toks, file_has_verus_blocker=file_has_verus_blocker
        ):
            escapes_out.append(EscapeHatch(rel_path, line, "verifier_external", attr_txt))
    # Rule 2 (attr part): ANY `$` token inside ANY attribute in a Verus-mentioning file.
    elif file_mentions_verus and any(t.kind == "PUNCT" and t.text == "$" for t in attr_toks):
        escapes_out.append(EscapeHatch(rel_path, line, "macro_verifier_attr", attr_txt))

    # Rule 3 (`#[path = "..."]` pointing to a non-`.rs` file or non-literal path expression).
    for ai, at in enumerate(attr_toks):
        if at.kind == "IDENT" and at.text == "path" and ai + 1 < len(attr_toks) and attr_toks[ai + 1].text == "=":
            if ai + 2 < len(attr_toks) and attr_toks[ai + 2].kind == "STR":
                path_val = _unquote_rust_str_literal(attr_toks[ai + 2].text)
                if path_val is None or not path_val.lower().endswith(".rs"):
                    escapes_out.append(EscapeHatch(rel_path, line, "non_rs_path_attr", attr_txt))
            else:
                escapes_out.append(EscapeHatch(rel_path, line, "non_rs_path_attr", attr_txt))


def _match_delim_checked(toks: Sequence[Tok], idx: int, open_ch: str, close_ch: str) -> Tuple[int, bool]:
    """Given `toks[idx].text == open_ch` (or `#[`/`#![` when open_ch == `[`), return `(close_idx, is_closed)`."""
    depth = 0
    n = len(toks)
    i = idx
    while i < n:
        t = toks[i].text
        if t == open_ch or (open_ch == "[" and t in ("#[", "#![")):
            depth += 1
        elif t == close_ch:
            depth -= 1
            if depth == 0:
                return i, True
        i += 1
    return max(idx, n - 1), False


def _match_delim_bounded(
    toks: Sequence[Tok],
    idx: int,
    open_ch: str,
    close_ch: str,
    stop: int,
) -> int:
    """Given `toks[idx]` opens `open_ch`, return matching `close_ch` index < `stop`, or `stop`."""
    depth = 0
    i = idx
    while i < stop:
        t = toks[i].text
        if t == open_ch or (open_ch == "[" and t in ("#[", "#![")):
            depth += 1
        elif t == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return stop


def _macro_rules_escape_reason(real: Sequence[Tok], body_lo: int, body_hi: int) -> Optional[str]:
    """Unified `macro_rules!` acceptance policy matching native `escape_scan.rs` and `build.sh`.

    Applies identically to ALL `.rs` files regardless of whether the file mentions Verus.
    Flags ANY `macro_rules!` whose body contains:
      - `#` (`#`, `#[`, `#!`)
      - `[` followed by `$` (`[$...]`)
      - any Verus / escape / include / nested `macro_rules` keyword
      - any item / declaration / contract keyword (`fn`, `struct`, `enum`, `union`, `trait`,
        `impl`, `mod`, `use`, `pub`, `extern`, `type`, `static`, `const`, `global`, `spec`,
        `proof`, `requires`, `ensures`, `decreases`, `invariant`, `recommends`, `returns`)
      - any nested `<ident>!` macro call (excluding unary `!` after prefix keywords)
      - any non-`:expr` fragment specifier (`:tt`, `:ident`, `:path`, `:meta`, `:item`, `:ty`,
        `:stmt`, `:block`, `:pat`, `:pat_param`, `:vis`, `:lifetime`, `:literal`, etc.)
      - any adjacent metavariable / bracket / bang assembly (`$a $b`, `$a [`, `$a !`)
      - any transcriber RHS repetition (`$(...)[sep](*|+|?)`) followed by `$`, `[`, or `!`.
    Pure `:expr`-only outside-`verus!{}` helpers (`check_nonnull!`, `my_mac!`) pass cleanly.
    """
    in_rhs = False
    arm_delim_depth = 0
    paren_is_rep: List[bool] = []
    for mi in range(body_lo, body_hi):
        mt = real[mi]
        tx = mt.text

        # Track arm LHS vs RHS (`=>` at depth 0 enters transcriber; matching close or depth-0 `;` exits)
        if tx == "=>" and arm_delim_depth == 0:
            in_rhs = True
        elif tx in ("{", "(", "["):
            arm_delim_depth += 1
            if tx == "(":
                paren_is_rep.append(mi > body_lo and real[mi - 1].text == "$")
        elif tx in ("}", ")", "]"):
            is_rep_close = False
            if tx == ")" and paren_is_rep:
                is_rep_close = paren_is_rep.pop()
            if arm_delim_depth > 0:
                arm_delim_depth -= 1
                if arm_delim_depth == 0 and in_rhs:
                    in_rhs = False
            # 5. In transcriber RHS: repetition `$(...)[sep](*|+|?)` followed by `$`, `[`, or `!`
            if in_rhs and tx == ")" and is_rep_close:
                r = mi + 1
                rep_idx = -1
                if r < body_hi and real[r].text in ("*", "+", "?"):
                    rep_idx = r
                elif (
                    r + 1 < body_hi
                    and real[r].text not in ("(", ")", "[", "]", "{", "}")
                    and real[r + 1].text in ("*", "+", "?")
                ):
                    rep_idx = r + 1
                if rep_idx >= 0 and rep_idx + 1 < body_hi and real[rep_idx + 1].text in ("$", "[", "!"):
                    return f"adjacent RHS repetition and `{real[rep_idx + 1].text}`"
        elif tx == ";" and arm_delim_depth == 0:
            in_rhs = False

        # 1. Attribute introducer (`#`, `#[`, `#!`)
        if mt.kind == "PUNCT" and tx in ("#", "#[", "#!"):
            return f"attribute introducer `{tx}`"
        # 2. Bracketed metavariable / repetition (`[$...]` like `[$($a)*]`)
        if mt.kind == "PUNCT" and tx == "[" and mi + 1 < body_hi and real[mi + 1].text == "$":
            return "bracketed metavariable `[$...]`"
        # 3. Verifier / escape / include / item / contract keywords and nested macro calls (`<ident>!`)
        if mt.kind == "IDENT":
            m_ident = _strip_raw_ident(tx)
            if m_ident in _MACRO_SUSPICIOUS_IDENTS:
                return f"verifier/escape token `{m_ident}`"
            if m_ident in _MACRO_ITEM_OR_CONTRACT_KWS:
                return f"item/contract keyword `{m_ident}`"
            if (
                mi + 1 < body_hi
                and real[mi + 1].text == "!"
                and m_ident not in _UNARY_NOT_PREFIX_KWS
            ):
                return f"nested macro invocation `{m_ident}!`"
        # 4. Metavariable patterns: non-`:expr` fragment specifiers, `$ident!`, `$h $a`, `$h $(...`, `$h [...]`
        if mt.kind == "PUNCT" and tx == "$" and mi + 1 < body_hi and real[mi + 1].kind == "IDENT":
            mv_name = _strip_raw_ident(real[mi + 1].text)
            if mi + 3 < body_hi and real[mi + 2].text == ":" and real[mi + 3].kind == "IDENT":
                frag = _strip_raw_ident(real[mi + 3].text)
                if frag != "expr":
                    return f"non-expr fragment specifier `${mv_name}:{frag}`"
            if mi + 2 < body_hi:
                nxt = real[mi + 2]
                if nxt.text == "$":
                    return f"adjacent metavariables `${mv_name} $...`"
                if nxt.text == "!":
                    return f"metavariable macro call `${mv_name}!`"
                if nxt.text == "[":
                    return f"metavariable before bracket `${mv_name} [...]`"
    return None


def _scan_token_stream_escapes(
    src: str,
    toks: Sequence[Tok],
    rel_path: str,
    escapes_out: List[EscapeHatch],
    no_decreases_out: List[Tuple[int, str]],
    seen_call_offsets: Set[Tuple[str, int]],
) -> None:
    """Whole-token-stream escape scan implementing the unified structural escape rules:

      - Rule 1: ANY `#[...]`/`#![...]` containing an external identifier token (`external`,
        `external_body`, `external_fn_specification`, `external_type_specification`,
        `external_trait_specification`) regardless of outer attribute name or delimiter
        (only exempting `#[verifier::external]` directly on private `fn main()` in zero-Verus/spec
        files); plus ANY bare `external*` identifier outside attributes in ANY `.rs` file
        (closing cross-file / pre-existing-macro `cat!{ #, [vv(external)], ... }` escapes even
        in files with zero Verus mentions!).
      - Rule 2: Unified `macro_rules!` policy in ALL `.rs` files (rejecting any `macro_rules!`
        inside `verus!{}`/`verus_!{}`, unclosed, or containing `#`, `[$`, Verus/escape/include
        keywords, item/contract keywords, nested `<ident>!`, non-`:expr` fragment specifiers,
        or adjacent metavariable/bracket/bang/RHS-repetition assembly), plus `$` inside attributes.
      - Rule 3: `include!` macro calls and `::include` / `use ... include` import aliases
        (exact identifier `include`, NOT `include_str`/`include_bytes`) in ANY `.rs` file, plus
        `#[path = "..."]` attributes whose target does not end with `.rs` (case-insensitive).
    """
    real = [t for t in toks if t.kind != "DOC"]
    n = len(real)
    file_mentions_verus = any(
        t.kind == "IDENT" and _strip_raw_ident(t.text) in _VERUS_MENTION_IDENTS
        for t in real
    )
    file_has_verus_blocker = any(
        t.kind == "IDENT" and _strip_raw_ident(t.text) in _VERUS_EXEMPT_BLOCKER_IDENTS
        for t in real
    )

    seen_attr_starts: Set[int] = set()
    attr_tok_indices: Set[int] = set()
    in_use_stmt = False
    use_brace_depth = 0
    verus_open_indices: Set[int] = set()
    verus_delim_stack: List[Tuple[str, bool]] = []
    verus_depth = 0
    for idx, t in enumerate(real):
        # Track `verus!{...}` / `verus!(...)` / `verus![...]` / `verus_!{...}` block depth
        if (
            t.kind == "IDENT"
            and _strip_raw_ident(t.text) in ("verus", "verus_")
            and idx + 2 < n
            and real[idx + 1].text == "!"
            and real[idx + 2].text in ("{", "(", "[")
        ):
            verus_open_indices.add(idx + 2)
        if t.text == "#[":
            verus_delim_stack.append(("]", False))
        elif t.text in ("{", "(", "["):
            is_v = idx in verus_open_indices
            close_d = {"{": "}", "(": ")", "[": "]"}[t.text]
            verus_delim_stack.append((close_d, is_v))
            if is_v:
                verus_depth += 1
        elif t.text in ("}", ")", "]"):
            if verus_delim_stack and verus_delim_stack[-1][0] == t.text:
                _, is_v = verus_delim_stack.pop()
                if is_v and verus_depth > 0:
                    verus_depth -= 1

        if in_use_stmt:
            if t.text == "{":
                use_brace_depth += 1
            elif t.text == "}" and use_brace_depth > 0:
                use_brace_depth -= 1
            elif t.text == ";" and use_brace_depth == 0:
                in_use_stmt = False
        elif t.kind == "IDENT" and _strip_raw_ident(t.text) == "use" and idx not in attr_tok_indices:
            in_use_stmt = True
            use_brace_depth = 0

        # 1. Every `#[...]`, `#![...]`, `# [...]`, `# ! [...]` anywhere in the token stream
        if t.kind == "PUNCT" and t.text in ("#[", "#!", "#") and t.start not in seen_attr_starts:
            end_a: Optional[int] = None
            if t.text == "#[":
                end_a = _match_delim(real, idx, "[", "]")
            elif t.text == "#!" and idx + 1 < n and real[idx + 1].text == "[":
                end_a = _match_delim(real, idx + 1, "[", "]")
            elif t.text == "#":
                j = idx + 1
                if j < n and real[j].text == "!":
                    j += 1
                if j < n and real[j].text == "[":
                    end_a = _match_delim(real, j, "[", "]")
            if end_a is not None and end_a < n:
                seen_attr_starts.add(t.start)
                for ai in range(idx, end_a + 1):
                    attr_tok_indices.add(ai)
                attr_txt = src[t.start:real[end_a].end]
                following = real[end_a + 1 : end_a + 5]
                _record_attr_escapes(
                    attr_txt,
                    rel_path,
                    t.line,
                    escapes_out,
                    no_decreases_out,
                    file_mentions_verus=file_mentions_verus,
                    file_has_verus_blocker=file_has_verus_blocker,
                    following_toks=following,
                )
        # 2. Rule 2 (Unified `macro_rules!` policy across ALL `.rs` files)
        elif (
            t.kind == "IDENT"
            and _strip_raw_ident(t.text) == "macro_rules"
            and idx + 1 < n
            and real[idx + 1].text == "!"
        ):
            j = idx + 2
            m_name = _strip_raw_ident(real[j].text) if (j < n and real[j].kind == "IDENT") else "<anon>"
            if j < n and real[j].kind == "IDENT":
                j += 1
            if m_name in ("verus", "verus_"):
                escapes_out.append(
                    EscapeHatch(
                        rel_path,
                        t.line,
                        "verus_macro_shadow",
                        f"macro_rules! {m_name} shadows Verus macro",
                    )
                )
            elif verus_depth > 0:
                escapes_out.append(
                    EscapeHatch(
                        rel_path,
                        t.line,
                        "macro_escape_def",
                        f"macro_rules! {m_name} defined inside verus! block",
                    )
                )
            elif j >= n or real[j].text not in ("{", "(", "["):
                escapes_out.append(
                    EscapeHatch(
                        rel_path,
                        t.line,
                        "macro_escape_def",
                        f"macro_rules! {m_name} missing body delimiter",
                    )
                )
            else:
                open_d = real[j].text
                close_d = {"{": "}", "(": ")", "[": "]"}[open_d]
                close_m, is_closed = _match_delim_checked(real, j, open_d, close_d)
                if not is_closed:
                    escapes_out.append(
                        EscapeHatch(
                            rel_path,
                            t.line,
                            "macro_escape_def",
                            f"macro_rules! {m_name} has unclosed body delimiter",
                        )
                    )
                else:
                    suspicious_reason = _macro_rules_escape_reason(real, j + 1, close_m)
                    if suspicious_reason is not None:
                        escapes_out.append(
                            EscapeHatch(
                                rel_path,
                                t.line,
                                "macro_escape_def",
                                f"macro_rules! {m_name} contains {suspicious_reason}",
                            )
                        )
        # 2b. Aliasing `as verus` / `as verus_` shadows the Verus macro (Opus P1-1)
        elif (
            idx not in attr_tok_indices
            and t.kind == "IDENT"
            and _strip_raw_ident(t.text) == "as"
            and idx + 1 < n
            and real[idx + 1].kind == "IDENT"
            and _strip_raw_ident(real[idx + 1].text) in ("verus", "verus_")
        ):
            alias_name = _strip_raw_ident(real[idx + 1].text)
            escapes_out.append(
                EscapeHatch(
                    rel_path,
                    t.line,
                    "verus_macro_shadow",
                    f"`as {alias_name}` shadows Verus macro",
                )
            )
        # 3. Rule 3 (`include!` macro call and `::include` / `use ... include` alias in ANY `.rs` file)
        elif t.kind == "IDENT" and _strip_raw_ident(t.text) == "include":
            if idx + 1 < n and real[idx + 1].text == "!":
                escapes_out.append(EscapeHatch(rel_path, t.line, "include_macro", "include!(...)"))
            elif (idx > 0 and real[idx - 1].text == "::") or in_use_stmt:
                escapes_out.append(
                    EscapeHatch(
                        rel_path,
                        t.line,
                        "include_alias",
                        "include import/path (`::include` or `use ... include`)",
                    )
                )
        # 4. Bare `external*` identifier outside attributes in ANY `.rs` file (NOT gated on Verus mention;
        #    closes cross-file / pre-existing-macro `cat!{ #, [vv(external)], ... }` escapes!)
        elif (
            idx not in attr_tok_indices
            and t.kind == "IDENT"
            and _strip_raw_ident(t.text) in _EXTERNAL_ATTR_TOKENS
        ):
            ext_id = _strip_raw_ident(t.text)
            esc_kind = "verifier_external" if ext_id == "external" else ext_id
            escapes_out.append(
                EscapeHatch(rel_path, t.line, esc_kind, f"bare `{ext_id}` token")
            )
        # 5. Any `admit(` / `assume(` not already recorded inside a parsed fn body
        elif t.kind == "IDENT" and idx + 1 < n and real[idx + 1].text == "(":
            b_ident = _strip_raw_ident(t.text)
            if b_ident == "admit" and ("admit", t.start) not in seen_call_offsets:
                seen_call_offsets.add(("admit", t.start))
                escapes_out.append(EscapeHatch(rel_path, t.line, "admit", "admit()"))
            elif b_ident == "assume" and ("assume", t.start) not in seen_call_offsets:
                seen_call_offsets.add(("assume", t.start))
                escapes_out.append(EscapeHatch(rel_path, t.line, "assume", "assume(...)"))


_CLAUSE_OR_EXPR_KEYWORDS = frozenset({
    "requires", "ensures", "decreases", "invariant", "invariant_except_break",
    "recommends", "returns", "via", "when", "where", "else",
    "no_unwind", "opens_invariants", "default_ensures",
    "if", "match", "while", "for", "loop", "return", "break", "continue",
    "let", "assert", "assume", "reveal", "in", "as",
})


def _is_fn_body_follower(real: Sequence[Tok], after_close: int, stop: int) -> bool:
    """Positive check: return True ONLY when `real[after_close]` can legally follow an item-level fn body.

    Allows EOF (`after_close >= stop`), closing enclosing block `}`, attribute introducer (`#[`/`#![`/`#`),
    a non-raw Rust/Verus item-starting keyword, or an item-level macro invocation `<path>!<delim>`
    (excluding clause/expr keywords like `ensures !c` / `ensures !(c)` and requiring a macro delimiter).
    Explicitly rejects `;`, `where`, `no_unwind`, `opens_invariants`, `default_ensures`,
    `requires`, `ensures`, `returns`, `decreases`, `recommends`, `else`, operators, `,`, `{`, etc.
    """
    if after_close >= stop:
        return True
    nt = real[after_close]
    tx = nt.text
    if tx in ("}", "#[", "#![", "#"):
        return True
    if nt.kind == "IDENT":
        if not tx.startswith("r#") and tx in _FN_BODY_FOLLOWER_KEYWORDS:
            return True
        j = after_close + 1
        while j + 1 < stop and real[j].text == "::" and real[j + 1].kind == "IDENT":
            j += 2
        if j + 1 < stop and real[j].text == "!" and real[j + 1].text in ("{", "(", "["):
            # Unqualified clause/expr keyword followed by `!(...)` (e.g. `ensures !(c)`) is NEVER a macro!
            if j == after_close + 1 and not tx.startswith("r#") and tx in _CLAUSE_OR_EXPR_KEYWORDS:
                return False
            return True
    elif tx == "::" and after_close + 1 < stop and real[after_close + 1].kind == "IDENT":
        j = after_close + 2
        while j + 1 < stop and real[j].text == "::" and real[j + 1].kind == "IDENT":
            j += 2
        if j + 1 < stop and real[j].text == "!" and real[j + 1].text in ("{", "(", "["):
            return True
    return False


def _scan_contract_clause_end_toks(
    real: Sequence[Tok],
    start: int,
    stop: Optional[int] = None,
    *,
    item_scope: bool = True,
) -> int:
    """Scan a Verus fn/static header or loop contract clause up to body `{`, `;`, or unmatched closing delim.

    Properly skips brace-delimited macro calls (`ty!{wide}`), struct literals
    (`ensures r == S { a: 1 }, r.b > 0`), block expressions (`ensures c ==> { p(2) };`),
    `match`/`if`/`else` expressions (never raw identifiers `r#match`/`r#if`/`r#else`),
    and nested `(...)`/`[...]` delimiters without stopping prematurely, while ALWAYS
    stopping at any unmatched `}`, `)`, `]`, or `stop` boundary.
    """
    n = len(real) if stop is None else min(len(real), stop)
    k = start
    p_depth = 0
    sq_depth = 0
    expr_brace_depth = 0
    expect_expr_brace = False
    while k < n:
        tk = real[k]
        tx = tk.text
        if expr_brace_depth == 0 and p_depth == 0 and sq_depth == 0 and tk.kind == "IDENT":
            # Never treat raw identifiers (`r#match`, `r#if`, `r#else`) as expression keywords!
            if not tx.startswith("r#") and tx in ("match", "if", "else"):
                expect_expr_brace = True
        if tx == "(":
            p_depth += 1
            k += 1
        elif tx == ")":
            if p_depth > 0:
                p_depth -= 1
                k += 1
            else:
                return k
        elif tx in ("[", "#[", "#!["):
            sq_depth += 1
            k += 1
        elif tx == "]":
            if sq_depth > 0:
                sq_depth -= 1
                k += 1
            else:
                return k
        elif tx == "{":
            if (
                p_depth == 0
                and sq_depth == 0
                and expr_brace_depth == 0
                and k >= start + 2
                and real[k - 1].text == "!"
                and real[k - 2].kind == "IDENT"
            ):
                # Brace-delimited macro call (`ty!{wide}`, `mac!{...}`) is NEVER a function body,
                # whereas never-type return `-> ! { ... }` (`real[k - 2]` is `->`) IS a function body!
                close_b = _match_delim_bounded(real, k, "{", "}", n)
                k = (close_b + 1) if close_b < n else n
            elif p_depth > 0 or sq_depth > 0 or expr_brace_depth > 0 or expect_expr_brace:
                expr_brace_depth += 1
                expect_expr_brace = False
                k += 1
            else:
                close_b = _match_delim_bounded(real, k, "{", "}", n)
                if close_b >= n:
                    # Unclosed `{`: fail closed by emitting up to `n` instead of skipping as a body
                    return n
                after_close = close_b + 1
                if item_scope:
                    if _is_fn_body_follower(real, after_close, n):
                        return k
                    k = after_close
                else:
                    is_cont = False
                    if after_close < n:
                        nt = real[after_close]
                        if nt.text in _FP_CLAUSE_CONT_PUNCT:
                            is_cont = True
                        elif nt.kind == "IDENT" and not nt.text.startswith("r#") and nt.text in (
                            "else",
                            "where",
                            "no_unwind",
                            "default_ensures",
                            "requires",
                            "ensures",
                            "decreases",
                            "recommends",
                            "returns",
                            "invariant",
                            "is",
                            "matches",
                            "invariant_except_break",
                            "opens_invariants",
                            "via",
                            "as",
                        ):
                            is_cont = True
                    if is_cont:
                        k = after_close
                    else:
                        return k
        elif tx == "}":
            if expr_brace_depth > 0:
                expr_brace_depth -= 1
                k += 1
            else:
                return k
        elif tx == "," and p_depth == 0 and sq_depth == 0 and expr_brace_depth == 0:
            expect_expr_brace = False
            k += 1
        elif tx == ";" and p_depth == 0 and sq_depth == 0 and expr_brace_depth == 0:
            return k + 1
        else:
            k += 1
    return n


def _file_has_non_vstd_verus_binding(real: Sequence[Tok]) -> bool:
    """Return True if the file shadows or ambiguously imports `verus`/`verus_` from a non-Verus path."""
    n = len(real)
    for idx in range(n):
        t = real[idx]
        if t.kind != "IDENT":
            continue
        kw = _strip_raw_ident(t.text)
        if (
            kw == "as"
            and idx + 1 < n
            and real[idx + 1].kind == "IDENT"
            and _strip_raw_ident(real[idx + 1].text) in ("verus", "verus_")
        ):
            return True
        if (
            kw == "macro_rules"
            and idx + 2 < n
            and real[idx + 1].text == "!"
            and real[idx + 2].kind == "IDENT"
            and _strip_raw_ident(real[idx + 2].text) in ("verus", "verus_")
        ):
            return True
        if kw == "use":
            # Scan through the `use ...;` statement checking if `verus`/`verus_` is imported
            # from a root crate other than `vstd` or `verus_builtin_macros`.
            j = idx + 1
            if j < n and real[j].text == "::":
                j += 1
            root_ident = _strip_raw_ident(real[j].text) if (j < n and real[j].kind == "IDENT") else ""
            b_d = 0
            k = j
            while k < n:
                tk = real[k]
                if tk.text == "{":
                    b_d += 1
                elif tk.text == "}":
                    if b_d > 0:
                        b_d -= 1
                    else:
                        break
                elif tk.text == ";" and b_d == 0:
                    break
                elif (
                    tk.kind == "IDENT"
                    and _strip_raw_ident(tk.text) in ("verus", "verus_")
                    and root_ident not in ("vstd", "verus_builtin_macros")
                    and (k + 1 >= n or real[k + 1].text != "::")
                ):
                    return True
                k += 1
    return False


def _fp_attr_end(real: Sequence[Tok], idx: int, hi: int) -> Optional[int]:
    """If `real[idx]` starts an attribute (`#[...]`, `#![...]`, `# [...]`, `# ! [...]`), return its closing `]` index (< hi)."""
    tx = real[idx].text
    if tx == "#[":
        return _match_delim_bounded(real, idx, "[", "]", hi)
    if tx == "#!" and idx + 1 < hi and real[idx + 1].text == "[":
        return _match_delim_bounded(real, idx + 1, "[", "]", hi)
    if tx == "#":
        j = idx + 1
        if j < hi and real[j].text == "!":
            j += 1
        if j < hi and real[j].text == "[":
            return _match_delim_bounded(real, j, "[", "]", hi)
    return None


def _fp_scan_fn_body(real: Sequence[Tok], body_lo: int, body_hi: int, out: List[str]) -> None:
    """Scan strictly within `real[body_lo:body_hi]` for attributes, nested `spec fn`, and loop verification clauses."""
    k = body_lo
    while k < body_hi:
        tk = real[k]
        tx = tk.text

        # 1. Attributes inside fn bodies (e.g. `#[verifier::loop_isolation(false)]`)
        if tk.kind == "PUNCT" and tx in ("#[", "#!", "#"):
            end_a = _fp_attr_end(real, k, body_hi)
            if end_a is not None:
                hi_a = (end_a + 1) if end_a < body_hi else body_hi
                out.append(" ".join(t.text for t in real[k:hi_a]))
                k = hi_a
                continue

        if tk.kind != "IDENT":
            k += 1
            continue

        kw = _strip_raw_ident(tx)

        # 2. Nested `spec fn` / `spec(...) fn` -> emit entire declaration including body (bounded by body_hi)
        if kw == "spec":
            j = k + 1
            if j < body_hi and real[j].text == "(":
                close_p = _match_delim_bounded(real, j, "(", ")", body_hi)
                j = (close_p + 1) if close_p < body_hi else body_hi
            if j < body_hi and real[j].kind == "IDENT" and real[j].text == "fn":
                end_hdr = _scan_contract_clause_end_toks(real, j + 1, body_hi, item_scope=False)
                if end_hdr < body_hi and real[end_hdr].text == "{":
                    spec_end = _match_delim_bounded(real, end_hdr, "{", "}", body_hi)
                    hi_s = (spec_end + 1) if spec_end < body_hi else body_hi
                else:
                    hi_s = end_hdr
                out.append(" ".join(t.text for t in real[k:hi_s]))
                k = hi_s if hi_s > k else k + 1
                continue

        # 3. Loop verification clauses (`invariant`, `invariant_except_break`, `decreases`, `ensures`)
        #    Exclude method calls (`f.ensures(...)`), paths (`::`), and local bindings (`let`/`mut`/`ref`).
        if kw in ("invariant", "invariant_except_break", "decreases", "ensures"):
            prev_tx = real[k - 1].text if k > body_lo else ""
            if prev_tx not in (".", "::", "let", "mut", "ref"):
                cl_end = _scan_contract_clause_end_toks(real, k + 1, body_hi, item_scope=False)
                out.append(" ".join(t.text for t in real[k:cl_end]))
                k = cl_end if cl_end > k else k + 1
                continue

        k += 1


def _fp_scan_items(
    real: Sequence[Tok],
    lo: int,
    hi: int,
    out: List[str],
    *,
    opaque_verus: bool,
) -> None:
    """Emit EVERY normalized token outside exec/proof `fn` bodies; skip only bounded `fn` bodies."""
    i = lo
    while i < hi:
        t = real[i]
        tx = t.text

        # 1. Attributes `#[...]`, `#![...]`, `# [...]` -> emit verbatim (prevents keywords inside attrs from triggering item rules)
        if t.kind == "PUNCT" and tx in ("#[", "#!", "#"):
            end_a = _fp_attr_end(real, i, hi)
            if end_a is not None:
                hi_a = (end_a + 1) if end_a < hi else hi
                out.append(" ".join(tok.text for tok in real[i:hi_a]))
                i = hi_a
                continue

        # 2. `macro_rules!` full definition -> emit verbatim (never treat `fn` inside macro rules as exec fn body)
        if t.kind == "IDENT" and _strip_raw_ident(tx) == "macro_rules" and i + 1 < hi and real[i + 1].text == "!":
            k = i + 2
            if k < hi and real[k].kind == "IDENT":
                k += 1
            if k < hi and real[k].text in ("{", "(", "["):
                open_d = real[k].text
                close_d = {"{": "}", "(": ")", "[": "]"}[open_d]
                close_m = _match_delim_bounded(real, k, open_d, close_d, hi)
                k = (close_m + 1) if close_m < hi else hi
                if k < hi and real[k].text == ";":
                    k += 1
            elif k < hi and real[k].text == ";":
                k += 1
            out.append(" ".join(tok.text for tok in real[i:k]))
            i = k
            continue

        # 3. Macro invocation `<ident>!{` / `(` / `[` at item scope
        #    - Unqualified, unshadowed `verus!{...}` / `verus_!{...}` with `{`: emit boundary and recurse
        #      so body-only refactors inside `verus!{ pub fn f() { ... } }` remain identical while ANY
        #      non-fn-body tokens (e.g. `verus!{ wide }` vs `verus!{ small }`) are emitted verbatim!
        #    - ALL other macro calls (`api!(...)`, `api![#[a] Clone]`, `api!{...}`, `crate::verus!{...}`,
        #      shadowed `verus!{...}`, `verus!(...)`, `verus![...]`): emit ENTIRE balanced invocation verbatim!
        if (
            t.kind == "IDENT"
            and i + 2 < hi
            and real[i + 1].text == "!"
            and real[i + 2].text in ("{", "(", "[")
        ):
            m_ident = _strip_raw_ident(tx)
            open_d = real[i + 2].text
            close_d = {"{": "}", "(": ")", "[": "]"}[open_d]
            is_qualified = i > lo and real[i - 1].text == "::"
            close_m = _match_delim_bounded(real, i + 2, open_d, close_d, hi)
            if m_ident in ("verus", "verus_") and open_d == "{" and not opaque_verus and not is_qualified:
                out.append(f"{tx} ! {{")
                _fp_scan_items(real, i + 3, close_m, out, opaque_verus=opaque_verus)
                if close_m < hi:
                    out.append("}")
                    i = close_m + 1
                else:
                    i = hi
                continue
            hi_m = (close_m + 1) if close_m < hi else hi
            out.append(" ".join(tok.text for tok in real[i:hi_m]))
            i = hi_m
            continue

        # 4. `spec fn` / `spec(...) fn` -> emit EVERYTHING including its full `{ ... }` body (or `;`)
        if t.kind == "IDENT" and tx == "spec":
            j = i + 1
            if j < hi and real[j].text == "(":
                close_p = _match_delim_bounded(real, j, "(", ")", hi)
                j = (close_p + 1) if close_p < hi else hi
            if j < hi and real[j].kind == "IDENT" and real[j].text == "fn":
                end_hdr = _scan_contract_clause_end_toks(real, j + 1, hi)
                if end_hdr < hi and real[end_hdr].text == "{":
                    spec_end = _match_delim_bounded(real, end_hdr, "{", "}", hi)
                    hi_s = (spec_end + 1) if spec_end < hi else hi
                else:
                    hi_s = end_hdr
                out.append(" ".join(tok.text for tok in real[i:hi_s]))
                i = hi_s if hi_s > i else i + 1
                continue

        # 5. `const NAME: TYPE = EXPR;` item (NOT `*const`, NOT `<const N: usize>`, NOT `const fn`)
        #    Emit entire initializer verbatim so even `{ fn helper() { 1 } helper() }` cannot be skipped.
        if (
            t.kind == "IDENT"
            and tx == "const"
            and (i == lo or real[i - 1].text not in ("<", ",", "*", "&"))
            and i + 2 < hi
            and real[i + 1].kind == "IDENT"
            and real[i + 2].text == ":"
        ):
            k = i + 3
            p_d = s_d = b_d = 0
            while k < hi:
                ck = real[k].text
                if ck == "(":
                    p_d += 1
                elif ck == ")":
                    if p_d > 0:
                        p_d -= 1
                    else:
                        break
                elif ck in ("[", "#[", "#!["):
                    s_d += 1
                elif ck == "]":
                    if s_d > 0:
                        s_d -= 1
                    else:
                        break
                elif ck == "{":
                    b_d += 1
                elif ck == "}":
                    if b_d > 0:
                        b_d -= 1
                    else:
                        break
                elif ck == ";" and p_d == 0 and s_d == 0 and b_d == 0:
                    k += 1
                    break
                k += 1
            out.append(" ".join(tok.text for tok in real[i:k]))
            i = k
            continue

        # 6. `static [mut] NAME: TYPE ...` item (including Verus `exec static ... ensures ... { ... }`)
        #    Emit entire static item including initializer verbatim.
        if t.kind == "IDENT" and tx == "static":
            j = i + 1
            if j < hi and real[j].kind == "IDENT" and real[j].text == "mut":
                j += 1
            if j + 1 < hi and real[j].kind == "IDENT" and real[j + 1].text == ":":
                end_hdr = _scan_contract_clause_end_toks(real, j + 1, hi)
                if end_hdr < hi and real[end_hdr].text == "{":
                    st_end = _match_delim_bounded(real, end_hdr, "{", "}", hi)
                    hi_st = (st_end + 1) if st_end < hi else hi
                else:
                    hi_st = end_hdr
                out.append(" ".join(tok.text for tok in real[i:hi_st]))
                i = hi_st if hi_st > i else i + 1
                continue

        # 7. Regular / `proof` `fn` declaration (NOT `spec fn`, NOT `fn(...)` function-pointer type):
        #    Require `fn` followed by an `IDENT` name before `(` or `<`.
        #    Emit header + generics + `where` + all contract clauses up to body `{` (or `;`).
        #    Locate exact matching `body_end` via `_match_delim_bounded`, emit `{`, scan STRICTLY
        #    within `real[body_open + 1 : body_end]`, emit `}`, and jump `i = body_end + 1`.
        if (
            t.kind == "IDENT"
            and tx == "fn"
            and i + 2 < hi
            and real[i + 1].kind == "IDENT"
            and real[i + 2].text in ("(", "<")
        ):
            end_fn = _scan_contract_clause_end_toks(real, i + 1, hi)
            out.append(" ".join(tok.text for tok in real[i:end_fn]))
            if end_fn < hi and real[end_fn].text == "{":
                body_end = _match_delim_bounded(real, end_fn, "{", "}", hi)
                out.append("{")
                _fp_scan_fn_body(real, end_fn + 1, body_end, out)
                if body_end < hi:
                    out.append("}")
                    i = body_end + 1
                else:
                    i = hi
            else:
                i = end_fn if end_fn > i else i + 1
            continue

        # 8. Default (item scope): emit EVERY normalized token!
        #    Captures all modifiers (`pub`, `ghost`, `tracked`, `async`, `unsafe`, `extern`, `open`,
        #    `closed`, `uninterp`, `broadcast`, `exec`, `proof`), all structs/enums/unions/traits/
        #    impls/mods/uses/types/globals, AND any unrecognized top-level tokens inside `verus!{...}`!
        out.append(tx)
        i += 1


def extract_rust_contract_fingerprint(src: str) -> str:
    """Emit-all-outside-fn-bodies Rust/Verus contract fingerprint.

    Emits EVERY normalized token outside exec/proof `fn` bodies (all modifiers, attributes,
    structs/enums/unions/traits/impls/mods/uses/consts/statics/globals/macros, full `spec fn`
    bodies, and any unrecognized tokens inside `verus!{...}`). For regular/`proof` `fn`
    declarations, emits the full signature, generics, `where`, and contract clauses, then locates
    the exact matching body `}` and scans strictly within the body for attributes, nested
    `spec fn`, and loop verification clauses (`invariant`, `decreases`, `ensures`) — making it
    structurally impossible for a function body to hide later items or macro invocations.
    """
    toks, has_shebang, has_unclosed_comment, has_unclosed_literal = _tokenize_rust_ext(src)
    if has_shebang or has_unclosed_comment or has_unclosed_literal:
        return f"__LEX_ERROR__\n{src}"

    real = [t for t in toks if t.kind != "DOC"]
    out: List[str] = []
    opaque_verus = _file_has_non_vstd_verus_binding(real)
    _fp_scan_items(real, 0, len(real), out, opaque_verus=opaque_verus)
    return "\n".join(out)


def _format_rust_type_tokens(toks: Sequence[Tok]) -> str:
    """Format a normalized Rust path/type header (e.g. `crate::A`, `crate::A<T>`, `&mut A`)."""
    out: List[str] = []
    no_space_before = {"::", "<", ">", ",", ")", "]", ";"}
    no_space_after = {"::", "<", "(", "[", "&"}
    for tok in toks:
        txt = tok.text
        if not out:
            out.append(txt)
            continue
        prev = out[-1]
        if txt in no_space_before or prev in no_space_after:
            out.append(txt)
        else:
            out.append(" " + txt)
    return "".join(out).strip()


def _extract_impl_scope(hdr: Sequence[Tok], enclosing: Optional[str]) -> Optional[str]:
    """Extract full canonical impl target scope preserving generic parameter bounds and `where` clauses."""
    # 1. Preserve leading generic parameter list `<...>` (e.g. `<T: Copy>`) so bound changes alter scope
    k = 0
    n = len(hdr)
    gen_toks: Sequence[Tok] = ()
    if k < n and hdr[k].text == "<":
        gen_start = k
        d = 0
        while k < n:
            if hdr[k].text == "<":
                d += 1
            elif hdr[k].text == ">":
                d -= 1
                if d == 0:
                    k += 1
                    break
            k += 1
        gen_toks = hdr[gen_start:k]

    # 2. Split top-level `where` clause (preserving it!) and detect top-level `for`
    clean: List[Tok] = []
    where_toks: Sequence[Tok] = ()
    for_idx = -1
    ang = 0
    par = 0
    brk = 0
    rest = hdr[k:]
    for idx_r, tok in enumerate(rest):
        tx = tok.text
        if tx == "<":
            ang += 1
        elif tx == ">" and ang > 0:
            ang -= 1
        elif tx == "(":
            par += 1
        elif tx == ")" and par > 0:
            par -= 1
        elif tx == "[":
            brk += 1
        elif tx == "]" and brk > 0:
            brk -= 1
        elif ang == 0 and par == 0 and brk == 0:
            if tok.kind == "IDENT" and tx == "where":
                where_toks = rest[idx_r + 1 :]
                break
            if tok.kind == "IDENT" and tx == "for" and for_idx < 0:
                for_idx = len(clean)
        clean.append(tok)

    if not clean:
        return enclosing

    if for_idx >= 0:
        trait_s = _format_rust_type_tokens(clean[:for_idx])
        target_s = _format_rust_type_tokens(clean[for_idx + 1:])
        scope = f"{trait_s} for {target_s}".strip() if trait_s and target_s else (target_s or trait_s)
    else:
        scope = _format_rust_type_tokens(clean)

    if not scope:
        return enclosing
    if gen_toks:
        gen_s = _format_rust_type_tokens(gen_toks)
        if gen_s:
            scope = f"{gen_s} {scope}"
    if where_toks:
        where_s = _format_rust_type_tokens(where_toks)
        if where_s:
            scope = f"{scope} where {where_s}"
    return f"{enclosing}::{scope}" if enclosing else scope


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
    project_trusted_axioms_out: List[Tuple[int, str]],
    consts_out: List[ConstDecl],
    no_decreases_out: List[Tuple[int, str]],
    type_decls_out: Optional[List[TypeDecl]] = None,
    default_vis: str = "priv",
    seen_call_offsets: Optional[Set[Tuple[str, int]]] = None,
) -> None:
    """Recursively parse a token range (file top-level, `verus!{...}`, `impl {...}`, `trait {...}`, `mod {...}`)."""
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

        # Collect attributes #[...], #![...], or comment/ws-separated `# [...]` / `# ! [...]`
        # (Whole-token-stream attribute escape scanning runs once in `parse_rust_file`.)
        if t.kind == "PUNCT" and t.text in ("#[", "#!", "#"):
            if t.text == "#!":
                k_attr = i + 1
                while k_attr < end and toks[k_attr].kind == "DOC":
                    k_attr += 1
                if k_attr < end and toks[k_attr].text == "[":
                    end_a = _match_delim(toks, k_attr, "[", "]")
                    i = end_a + 1
                    continue
            elif t.text == "#":
                k_attr = i + 1
                while k_attr < end and toks[k_attr].kind == "DOC":
                    k_attr += 1
                is_inner_attr = False
                if k_attr < end and toks[k_attr].text == "!":
                    is_inner_attr = True
                    k_attr += 1
                    while k_attr < end and toks[k_attr].kind == "DOC":
                        k_attr += 1
                if k_attr < end and toks[k_attr].text == "[":
                    end_a = _match_delim(toks, k_attr, "[", "]")
                    attr_txt = src[t.start:toks[end_a].end]
                    if not is_inner_attr:
                        pending_attrs.append(attr_txt)
                    i = end_a + 1
                    continue
            elif t.text == "#[":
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
                i = end_a + 1
                continue

        # Detect `verus! { ... }`, `verus!( ... )`, or `verus![ ... ]` macro block
        if (
            t.kind == "IDENT"
            and _strip_raw_ident(t.text) == "verus"
            and i + 2 < end
            and toks[i + 1].text == "!"
            and toks[i + 2].text in ("{", "(", "[")
        ):
            open_d = toks[i + 2].text
            close_d = {"{": "}", "(": ")", "[": "]"}[open_d]
            close_b = _match_delim(toks, i + 2, open_d, close_d)
            verus_line_ranges.append((toks[i + 2].line, toks[close_b].line))
            _parse_block(
                src, toks, i + 3, close_b, rel_path,
                in_verus=True, impl_type=impl_type,
                fns_out=fns_out, escapes_out=escapes_out,
                std_axioms_out=std_axioms_out, verus_line_ranges=verus_line_ranges,
                project_trusted_axioms_out=project_trusted_axioms_out,
                consts_out=consts_out, no_decreases_out=no_decreases_out,
                type_decls_out=type_decls_out,
                default_vis=default_vis,
                seen_call_offsets=seen_call_offsets,
            )
            pending_docs.clear()
            pending_attrs.clear()
            i = close_b + 1
            continue

        # Detect `mod foo { ... }`
        if t.kind == "IDENT" and t.text == "mod":
            mod_name = toks[i + 1].text if (i + 1 < end and toks[i + 1].kind == "IDENT") else "mod"
            j = i + 1
            while j < end and toks[j].text not in ("{", ";"):
                j += 1
            if j < end and toks[j].text == "{":
                close_b = _match_delim(toks, j, "{", "}")
                # Skip #[cfg(test)] mod tests { ... } from production contracts
                is_test_mod = any("cfg(test)" in a.replace(" ", "") for a in pending_attrs)
                if not is_test_mod:
                    mod_scope = f"{impl_type}::mod {mod_name}" if impl_type else f"mod {mod_name}"
                    _parse_block(
                        src, toks, j + 1, close_b, rel_path,
                        in_verus=in_verus, impl_type=mod_scope,
                        fns_out=fns_out, escapes_out=escapes_out,
                        std_axioms_out=std_axioms_out, verus_line_ranges=verus_line_ranges,
                        project_trusted_axioms_out=project_trusted_axioms_out,
                        consts_out=consts_out, no_decreases_out=no_decreases_out,
                        type_decls_out=type_decls_out,
                        seen_call_offsets=seen_call_offsets,
                    )
                pending_docs.clear()
                pending_attrs.clear()
                i = close_b + 1
                continue
            pending_docs.clear()
            pending_attrs.clear()
            i = j + 1
            continue

        # Detect `impl ... { ... }` (preserving full canonical target path, e.g. `crate::A` vs `crate::B`)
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
                hdr = [x for x in toks[i + 1:j] if x.kind != "DOC"]
                impl_scope = _extract_impl_scope(hdr, impl_type)
                _parse_block(
                    src, toks, j + 1, close_b, rel_path,
                    in_verus=in_verus, impl_type=impl_scope,
                    fns_out=fns_out, escapes_out=escapes_out,
                    std_axioms_out=std_axioms_out, verus_line_ranges=verus_line_ranges,
                    project_trusted_axioms_out=project_trusted_axioms_out,
                    consts_out=consts_out, no_decreases_out=no_decreases_out,
                    type_decls_out=type_decls_out,
                    seen_call_offsets=seen_call_offsets,
                )
                pending_docs.clear()
                pending_attrs.clear()
                i = close_b + 1
                continue

        # Parse item prefix (pub, open/closed/uninterp, broadcast, spec/proof/exec, unsafe, extern "C", const)
        j = i
        vis = default_vis
        mode = "exec"
        spec_open = ""
        is_unsafe = False
        is_extern_c = False
        is_assume_spec = False
        saw_const = False

        # Visibility
        if j < end and toks[j].kind == "IDENT" and toks[j].text == "pub":
            vis = "pub"
            j += 1
            if j < end and toks[j].text == "(":
                end_p = _match_delim(toks, j, "(", ")")
                inner = "".join(x.text for x in toks[j + 1:end_p])
                vis = f"pub({inner})"
                j = end_p + 1

        # Modifiers before `fn`, `trait`, `const NAME`, or `assume_specification`
        while j < end:
            w = toks[j].text
            if w in ("open", "closed", "uninterp"):
                spec_open = w
                j += 1
            elif w == "const":
                saw_const = True
                j += 1
            elif w in ("broadcast", "async", "default"):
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

        # Detect `[unsafe] impl ... { ... }` (after `unsafe` modifier)
        if j < end and toks[j].kind == "IDENT" and toks[j].text == "impl":
            k = j + 1
            ang = 0
            while k < end:
                tk = toks[k].text
                if tk == "(":
                    k = _match_delim(toks, k, "(", ")") + 1
                    continue
                if tk == "<":
                    ang += 1
                elif tk == ">" and ang > 0:
                    ang -= 1
                elif tk == "{" and ang == 0:
                    break
                k += 1
            if k < end and toks[k].text == "{":
                close_b = _match_delim(toks, k, "{", "}")
                hdr = [x for x in toks[j + 1:k] if x.kind != "DOC"]
                impl_scope = _extract_impl_scope(hdr, impl_type)
                _parse_block(
                    src, toks, k + 1, close_b, rel_path,
                    in_verus=in_verus, impl_type=impl_scope,
                    fns_out=fns_out, escapes_out=escapes_out,
                    std_axioms_out=std_axioms_out, verus_line_ranges=verus_line_ranges,
                    project_trusted_axioms_out=project_trusted_axioms_out,
                    consts_out=consts_out, no_decreases_out=no_decreases_out,
                    type_decls_out=type_decls_out,
                    seen_call_offsets=seen_call_offsets,
                )
                pending_docs.clear()
                pending_attrs.clear()
                i = close_b + 1
                continue

        # Detect `[pub] [unsafe] trait Name ... { ... }` so trait specs/contracts are never skipped!
        if j < end and toks[j].kind == "IDENT" and toks[j].text == "trait":
            trait_name = toks[j + 1].text if (j + 1 < end and toks[j + 1].kind == "IDENT") else "Trait"
            k = j + 1
            ang = 0
            while k < end:
                tk = toks[k].text
                if tk == "(":
                    k = _match_delim(toks, k, "(", ")") + 1
                    continue
                if tk == "<":
                    ang += 1
                elif tk == ">" and ang > 0:
                    ang -= 1
                elif tk == "{" and ang == 0:
                    break
                k += 1
            if k < end and toks[k].text == "{":
                close_b = _match_delim(toks, k, "{", "}")
                trait_scope = f"{impl_type}::trait {trait_name}" if impl_type else f"trait {trait_name}"
                _parse_block(
                    src, toks, k + 1, close_b, rel_path,
                    in_verus=in_verus, impl_type=trait_scope,
                    fns_out=fns_out, escapes_out=escapes_out,
                    std_axioms_out=std_axioms_out, verus_line_ranges=verus_line_ranges,
                    project_trusted_axioms_out=project_trusted_axioms_out,
                    consts_out=consts_out, no_decreases_out=no_decreases_out,
                    type_decls_out=type_decls_out,
                    default_vis=vis,
                    seen_call_offsets=seen_call_offsets,
                )
                pending_docs.clear()
                pending_attrs.clear()
                i = close_b + 1
                continue

        # Track `[pub] type Name ...;`, `[pub] struct Name ...`, and `[pub] enum Name ...`
        if j < end and toks[j].kind == "IDENT" and toks[j].text in ("type", "struct", "enum"):
            decl_kind = toks[j].text
            decl_name = toks[j + 1].text if (j + 1 < end and toks[j + 1].kind == "IDENT") else decl_kind
            k = j + 1
            if decl_kind == "type":
                while k < end and toks[k].text != ";":
                    if toks[k].text == "(":
                        k = _match_delim(toks, k, "(", ")") + 1
                    elif toks[k].text == "[":
                        k = _match_delim(toks, k, "[", "]") + 1
                    elif toks[k].text == "{":
                        k = _match_delim(toks, k, "{", "}") + 1
                    else:
                        k += 1
                decl_end = k + 1 if k < end else end
            else:
                while k < end and toks[k].text not in ("{", ";"):
                    if toks[k].text == "(":
                        k = _match_delim(toks, k, "(", ")") + 1
                    elif toks[k].text == "[":
                        k = _match_delim(toks, k, "[", "]") + 1
                    else:
                        k += 1
                if k < end and toks[k].text == "{":
                    decl_end = _match_delim(toks, k, "{", "}") + 1
                else:
                    decl_end = k + 1 if k < end else end
            if type_decls_out is not None:
                full_tname = f"{impl_type}::{decl_name}" if impl_type else decl_name
                decl_toks = toks[i:decl_end]
                type_decls_out.append(
                    TypeDecl(
                        file=rel_path,
                        kind=decl_kind,
                        name=full_tname,
                        line=t.line,
                        visibility=vis,
                        in_verus=in_verus,
                        def_canon=_canon_tokens(decl_toks),
                        def_pretty=_pretty_slice(src, decl_toks),
                    )
                )
            pending_docs.clear()
            pending_attrs.clear()
            i = decl_end
            continue

        # Track `const NAME: TYPE = EXPR;` items (never skip silently!)
        if saw_const and j < end and toks[j].kind == "IDENT" and toks[j].text != "fn":
            const_name = toks[j].text
            k = j + 1
            colon_idx = -1
            eq_idx = -1
            while k < end and toks[k].text != ";":
                if toks[k].text == "(":
                    k = _match_delim(toks, k, "(", ")") + 1
                    continue
                if toks[k].text == "[":
                    k = _match_delim(toks, k, "[", "]") + 1
                    continue
                if toks[k].text == "{":
                    k = _match_delim(toks, k, "{", "}") + 1
                    continue
                if toks[k].text == ":" and colon_idx < 0 and eq_idx < 0:
                    colon_idx = k
                elif toks[k].text == "=" and eq_idx < 0:
                    eq_idx = k
                k += 1
            if colon_idx >= 0 and eq_idx > colon_idx:
                type_toks = toks[colon_idx + 1:eq_idx]
                val_toks = toks[eq_idx + 1:k]
                full_cname = f"{impl_type}::{const_name}" if impl_type else const_name
                consts_out.append(
                    ConstDecl(
                        file=rel_path,
                        name=full_cname,
                        line=t.line,
                        visibility=vis,
                        in_verus=in_verus,
                        type_canon=_canon_tokens(type_toks),
                        value_canon=_canon_tokens(val_toks),
                        value_pretty=_pretty_slice(src, val_toks),
                    )
                )
            pending_docs.clear()
            pending_attrs.clear()
            i = k + 1
            continue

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
            is_verus_hep_sys_fma_axiom = (
                has_ens
                and ("verus_hep_sys" in rel_path or rel_path.endswith("std_simd_axioms.rs"))
                and target in (
                    "f64::mul_add",
                    "f32::mul_add",
                    "raw_f64_add",
                    "raw_f64_sub",
                    "raw_f64_mul",
                    "raw_f64x4_add",
                    "raw_f64x4_sub",
                    "raw_f64x4_mul",
                    "raw_f64x4_fma",
                    "raw_f64x4_fma_scalar",
                    "raw_f64x4_load",
                    "raw_f64x4_store",
                    "raw_f64x8_add",
                    "raw_f64x8_sub",
                    "raw_f64x8_mul",
                    "raw_f64x8_fma",
                    "raw_f64x8_fma_scalar",
                    "raw_f64x8_load",
                    "raw_f64x8_store",
                    "raw_f32_add",
                    "raw_f32_mul",
                    "raw_i8_to_f32",
                    "raw_f32x8_add",
                    "raw_f32x8_fma",
                    "raw_f32x8_fma_scalar",
                    "raw_f32x8_load",
                    "raw_f32x8_store",
                    "raw_i8x8_load_f32x8",
                    "raw_f32x16_add",
                    "raw_f32x16_fma",
                    "raw_f32x16_fma_scalar",
                    "raw_f32x16_load",
                    "raw_f32x16_store",
                    "raw_i8x16_load_f32x16",
                )
            )
            if is_std and not has_ens:
                std_axioms_out.append((t.line, target))
            elif is_verus_hep_sys_fma_axiom:
                # Separate project-written SIMD/pointer axioms from genuine Rust stdlib axioms (never silently hidden!)
                project_trusted_axioms_out.append((t.line, target))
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

            # Extract requires / ensures / returns / spec body
            req_toks: List[Tok] = []
            ens_toks: List[Tok] = []
            ret_toks: List[Tok] = []
            for cname, cs, ce in clause_spans:
                if cname == "requires":
                    req_toks.extend(toks[cs:ce])
                elif cname == "ensures":
                    ens_toks.extend(toks[cs:ce])
                elif cname == "returns":
                    ret_toks.extend(toks[cs:ce])

            sig_toks = toks[i:sig_end]
            body_inner = toks[body_start + 1:body_end] if body_end > body_start else []
            has_ext_body = any(_is_verifier_external_attr(a) for a in pending_attrs)
            is_test_fn = any("#[test]" in a.replace(" ", "") for a in pending_attrs)

            # Scan body for escape hatches (admit, assume, unsafe inside vs outside verus!{})
            if not is_test_fn:
                if is_unsafe:
                    uk = "unsafe_in_verus" if in_verus else "ffi_unsafe"
                    escapes_out.append(EscapeHatch(rel_path, t.line, uk, f"unsafe fn {qual_name}"))
                b_real = _strip_doc(body_inner)
                for bi, bt in enumerate(b_real):
                    b_ident = _strip_raw_ident(bt.text) if bt.kind == "IDENT" else ""
                    if b_ident == "admit" and bi + 1 < len(b_real) and b_real[bi + 1].text == "(":
                        if seen_call_offsets is not None:
                            seen_call_offsets.add(("admit", bt.start))
                        escapes_out.append(EscapeHatch(rel_path, bt.line, "admit", f"admit() in {qual_name}"))
                    elif b_ident == "assume" and bi + 1 < len(b_real) and b_real[bi + 1].text == "(":
                        if seen_call_offsets is not None:
                            seen_call_offsets.add(("assume", bt.start))
                        escapes_out.append(EscapeHatch(rel_path, bt.line, "assume", f"assume(...) in {qual_name}"))
                    elif b_ident == "unsafe" and bi + 1 < len(b_real) and b_real[bi + 1].text == "{":
                        uk = "unsafe_in_verus" if in_verus else "ffi_unsafe"
                        escapes_out.append(EscapeHatch(rel_path, bt.line, uk, f"unsafe {{...}} in {qual_name}"))

                spec_body_pretty = _pretty_slice(src, body_inner) if mode == "spec" else ""
                spec_body_canon = _canon_tokens(body_inner) if mode == "spec" else ""
                contract_idents = _extract_idents(req_toks) | _extract_idents(ens_toks) | _extract_idents(ret_toks)
                if mode == "spec":
                    contract_idents |= _extract_idents(body_inner)
                    contract_idents.discard(short_name)

                has_num, num_fp = (False, "")
                body_calls = _extract_body_calls(body_inner) if mode == "exec" else set()
                if mode == "exec" and in_verus and not has_ext_body:
                    sig_has_float = any(x.kind == "IDENT" and x.text in ("f64", "f32") for x in sig_toks)
                    has_num, num_fp = _numeric_ir_fingerprint(body_inner, sig_has_float=sig_has_float)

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
                        returns_pretty=_pretty_slice(src, ret_toks),
                        returns_canon=_canon_tokens(ret_toks),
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
    toks, has_shebang, has_unclosed_comment, has_unclosed_literal = _tokenize_rust_ext(src)
    code_lines = {t.line: True for t in toks if t.kind != "DOC"}
    fns: List[FnDecl] = []
    escapes: List[EscapeHatch] = []
    if has_shebang or has_unclosed_comment or has_unclosed_literal:
        reasons: List[str] = []
        if has_shebang:
            reasons.append("shebang")
        if has_unclosed_comment:
            reasons.append("unclosed block comment")
        if has_unclosed_literal:
            reasons.append("unclosed string/char literal")
        escapes.append(
            EscapeHatch(
                rel_path,
                1,
                "unclosed_or_shebang",
                f"Fail-closed lexical escape audit: {', '.join(reasons)}",
            )
        )
    std_axioms: List[Tuple[int, str]] = []
    project_trusted_axioms: List[Tuple[int, str]] = []
    consts: List[ConstDecl] = []
    no_decreases_clauses: List[Tuple[int, str]] = []
    type_decls: List[TypeDecl] = []
    verus_ranges: List[Tuple[int, int]] = []

    seen_call_offsets: Set[Tuple[str, int]] = set()
    _parse_block(
        src, toks, 0, len(toks), rel_path,
        in_verus=False, impl_type=None,
        fns_out=fns, escapes_out=escapes,
        std_axioms_out=std_axioms, verus_line_ranges=verus_ranges,
        project_trusted_axioms_out=project_trusted_axioms,
        consts_out=consts, no_decreases_out=no_decreases_clauses,
        type_decls_out=type_decls,
        seen_call_offsets=seen_call_offsets,
    )
    _scan_token_stream_escapes(
        src, toks, rel_path, escapes, no_decreases_clauses, seen_call_offsets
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
        project_trusted_axioms=project_trusted_axioms,
        consts=consts,
        no_decreases_clauses=no_decreases_clauses,
        type_decls=type_decls,
        contract_fp=extract_rust_contract_fingerprint(src),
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
                    (fn.startswith("test_") and fn.lower().endswith(".py"))
                    or ("/tests/" in f"/{rel}" and Path(fn).suffix.lower() in (".py", ".rs"))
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


_SKIP_AUDIT_DIRS = frozenset({".git", "target", "__pycache__", ".pytest_cache", "node_modules", ".venv"})


def _should_skip_audit_dir(root: Path, dirpath: str, dirname: str) -> bool:
    if dirname in _SKIP_AUDIT_DIRS:
        return True
    rel_dir = Path(dirpath).relative_to(root).as_posix()
    cand = f"{rel_dir}/{dirname}" if rel_dir not in ("", ".") else dirname
    if cand == "engine/verikon_cli/build" or cand.endswith("/engine/verikon_cli/build"):
        return True
    if root.name == "verikon_cli" and cand == "build":
        return True
    return False


def audit_directory(root: Path, *, collect_witnesses: bool = True) -> RepoAudit:
    rs_files: List[FileAudit] = []
    boundary: Dict[str, List[Tuple[str, int]]] = {"high": [], "medium": [], "low": []}

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames
            if not _should_skip_audit_dir(root, dirpath, d)
        )
        for fn in sorted(filenames):
            fp = Path(dirpath) / fn
            rel = fp.relative_to(root).as_posix()
            if Path(fn).suffix.lower() == ".rs":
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
    all_project_axioms = [
        {"file": fa.rel_path, "line": ln, "target": tgt}
        for fa in audit.rs_files
        for (ln, tgt) in fa.project_trusted_axioms
    ]
    all_no_decreases = [
        {"file": fa.rel_path, "line": ln, "attr": attr}
        for fa in audit.rs_files
        for (ln, attr) in fa.no_decreases_clauses
    ]
    all_consts = [c for fa in audit.rs_files for c in fa.consts]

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
        "project_trusted_axioms": len(all_project_axioms),
        "project_trusted_axiom_details": all_project_axioms,
        "no_decreases_clauses": len(all_no_decreases),
        "no_decreases_details": all_no_decreases,
        "consts_count": len(all_consts),
        "boundary_sloc": boundary_sloc,
    }


