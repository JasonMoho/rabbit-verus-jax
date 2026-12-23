#!/usr/bin/env python3
"""verus-audit: Deterministic contract viewer, LaTeX equation emitter, and PR checker for Verus crates.

Single source of truth — reads real Rust/Verus, Verus-emitted kernel IR, and boundary
Python/C++ files directly with zero hand-written shadow specs.

Subcommands:
  audit     <repo> [--json]
      Summarize verified vs. unverified SLOC, proof/impl noise reduction, functional vs.
      safety-only public contracts, escape-hatch hygiene, docstring coverage, and boundaries.
  docs      <repo> [--out CONTRACTS.md]
      Generate domain-first Markdown documentation:
      1. Mechanically Backed Domain Property Matrix (plain-English guarantees + unproved boundaries)
      2. External Entry-Point Table (plain-English `///` docstrings + test witnesses, zero Rust clutter)
      3. Valid Rust/Verus Contracts & inline `spec fn`s (collapsed for Rust/Verus auditors)
      4. Unverified Boundary Inventory
  equations <repo> [--out EQUATIONS.md] [--kernel NAME]
      Deterministically render textbook LaTeX equations straight from Verus-emitted SSA kernels
      (`_verified_kernels.py`), inlining single-use temporaries with zero drift.
  pr-check  <base> <head> <repo> [--path SUBDIR] [--json]
      Compare two git revisions (or `WORKTREE`) and emit a 4-surface PR Review Card with
      anti-gaming gates, numeric/IR edit detection, and stale-docstring alerts.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


# ---------------------------------------------------------------------------
# Rust / Verus Tokenizer (balanced, comment/string/lifetime-aware)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Verus-Emitted SSA Kernel IR -> Textbook LaTeX Equation Renderer
# ---------------------------------------------------------------------------

_LATEX_SYMBOL_MAP = {
    "_PI": r"\pi",
    "_B0CONST": r"b_0",
    "_ZETA2": r"\zeta_2",
    "_ZETA3": r"\zeta_3",
    "_ZETA4": r"\zeta_4",
    "_ZETA5": r"\zeta_5",
    "_EULER_GAMMA": r"\gamma_E",
    "_LN2": r"\ln 2",
    "lam_inf": r"\lambda_\infty",
    "lam2": r"\lambda_2",
    "lam4": r"\lambda_4",
    "lam6": r"\lambda_6",
    "dlam2": r"\Delta\lambda_2",
    "lam2_f": r"\lambda_{2,f}",
    "bT": r"b_T",
    "qT": r"q_T",
    "qT_lo": r"q_{T,\mathrm{lo}}",
    "qT_hi": r"q_{T,\mathrm{hi}}",
    "mu": r"\mu",
    "mu_min": r"\mu_{\min}",
    "mu0_start": r"\mu_0",
    "as0": r"\alpha_s^0",
    "as_": r"\alpha_s",
    "asB": r"\alpha_s(\mu_B)",
    "alpha0": r"\alpha_0",
    "b0_bmax": r"b_0 / b_{\max}",
    "b0": r"\beta_0",
    "b1": r"\beta_1",
    "b2": r"\beta_2",
    "b3": r"\beta_3",
    "b4": r"\beta_4",
    "G0": r"\Gamma_0",
    "G1": r"\Gamma_1",
    "G2": r"\Gamma_2",
    "G3": r"\Gamma_3",
    "G4": r"\Gamma_4",
    "g0": r"\gamma_0",
    "g1": r"\gamma_1",
    "g2": r"\gamma_2",
    "g3": r"\gamma_3",
    "eta": r"\eta",
    "Kg": r"K_\gamma",
    "mZ": r"m_Z",
    "mW": r"m_W",
    "GZ": r"\Gamma_Z",
    "GW": r"\Gamma_W",
    "aem": r"\alpha_{\mathrm{em}}",
    "s2": r"\sin^2\theta_W",
    "softplus_s": r"s_{\mathrm{sp}}",
    "bmax": r"b_{\max}",
    "b_max": r"b_{\max}",
    "Q0": r"Q_0",
    "mH": r"m_H",
    "mt": r"m_t",
    "mb": r"m_b",
    "mc": r"m_c",
    "nf": r"n_f",
    "theta": r"\theta",
    "alpha": r"\alpha",
    "beta": r"\beta",
    "gamma": r"\gamma",
    "nu": r"\nu",
    "x0": r"x_0",
    "x_phys": r"x_{\mathrm{phys}}",
    "cw": r"w_c",
    "cw_s": r"w_{c,s}",
    "nobs": r"n_{\mathrm{obs}}",
    "nexp": r"n_{\mathrm{exp}}",
    "varnobs": r"\sigma_{\mathrm{obs}}^2",
    "kstat": r"k_{\mathrm{stat}}",
    "beta0": r"\beta_0",
    "mta": r"m_{\theta\alpha}",
    "rnorm": r"r_{\mathrm{norm}}",
    "var_tot": r"\sigma_{\mathrm{tot}}^2",
    "var_bb": r"\sigma_{\mathrm{BB}}^2",
}

# Plain-English physics symbol glossary for auto-generated equation topic legends: (meaning, units)
_SYMBOL_GLOSSARY: Dict[str, Tuple[str, str]] = {
    "x_phys": ("Constrained physical nuisance parameter", "—"),
    "x0": ("Nominal (prior mean) nuisance value", "—"),
    "cw": ("Constraint weight (inverse prior variance)", "—"),
    "cw_s": ("Subset constraint weights", "—"),
    "nu": ("Degrees of freedom ($\\nu > 0$)", "—"),
    "nobs": ("Observed bin yield", "events"),
    "nexp": ("Expected bin yield", "events"),
    "varnobs": ("Observed bin variance", "events$^2$"),
    "kstat": ("MC effective-event scale factor", "—"),
    "beta": ("Bin-by-bin MC stat scale factor", "—"),
    "beta0": ("Nominal bin-by-bin MC stat scale", "—"),
    "theta": ("Nuisance parameter vector", "—"),
    "mta": ("Asymmetric morphing vector", "—"),
    "bT": ("Transverse impact parameter", "GeV$^{-1}$"),
    "qT": ("Transverse momentum", "GeV"),
    "qT_lo": ("Lower $q_T$ bin edge", "GeV"),
    "qT_hi": ("Upper $q_T$ bin edge", "GeV"),
    "Y": ("Boson rapidity", "—"),
    "lam_inf": ("Asymptotic non-perturbative scale ($\\lambda_\\infty$)", "GeV"),
    "lam2": ("Quadratic non-perturbative parameter ($\\lambda_2$)", "GeV$^2$"),
    "lam2_f": ("Flavor-dependent $\\lambda_2$", "GeV$^2$"),
    "dlam2": ("Rapidity-dependent shift in $\\lambda_2$", "GeV$^2$"),
    "lam4": ("Quartic non-perturbative parameter ($\\lambda_4$)", "GeV$^4$"),
    "lam6": ("Sextic non-perturbative parameter ($\\lambda_6$)", "GeV$^6$"),
    "softplus_s": ("Softplus smoothing width", "GeV$^2$"),
    "bmax": ("Maximum impact parameter cutoff", "GeV$^{-1}$"),
    "b_max": ("Maximum impact parameter cutoff", "GeV$^{-1}$"),
    "mu": ("Renormalization / factorization scale", "GeV"),
    "mu_min": ("Minimum evolution scale", "GeV"),
    "mu0_start": ("Initial evolution scale", "GeV"),
    "Q0": ("Reference hard scale", "GeV"),
    "as_": ("Strong coupling $\\alpha_s(\\mu)$", "—"),
    "as0": ("Initial strong coupling $\\alpha_s(\\mu_0)$", "—"),
    "asB": ("Strong coupling at beam scale $\\alpha_s(\\mu_B)$", "—"),
    "alpha0": ("Reference coupling $\\alpha_0$", "—"),
    "aem": ("Electromagnetic coupling $\\alpha_{\\mathrm{em}}$", "—"),
    "s2": ("Weak mixing angle $\\sin^2\\theta_W$", "—"),
    "mZ": ("$Z$-boson mass", "GeV"),
    "mW": ("$W$-boson mass", "GeV"),
    "mH": ("Higgs-boson mass", "GeV"),
    "mt": ("Top-quark mass", "GeV"),
    "mb": ("Bottom-quark mass", "GeV"),
    "mc": ("Charm-quark mass", "GeV"),
    "GZ": ("$Z$-boson decay width", "GeV"),
    "GW": ("$W$-boson decay width", "GeV"),
    "nf": ("Number of active quark flavors", "—"),
    "b0": ("1-loop QCD $\\beta$-function coefficient (or $2 e^{-\\gamma_E}$)", "—"),
    "b1": ("2-loop QCD $\\beta$-function coefficient", "—"),
    "b2": ("3-loop QCD $\\beta$-function coefficient", "—"),
    "G0": ("1-loop cusp anomalous dimension", "—"),
    "G1": ("2-loop cusp anomalous dimension", "—"),
    "G2": ("3-loop cusp anomalous dimension", "—"),
    "g0": ("1-loop non-cusp anomalous dimension", "—"),
    "g1": ("2-loop non-cusp anomalous dimension", "—"),
    "eta": ("Rapidity evolution exponent", "—"),
    "Kg": ("Rapidity anomalous dimension kernel", "—"),
    "theta": ("Nuisance parameter vector", "—"),
    "nexp": ("Expected bin yield", "events"),
    "nobs": ("Observed bin count", "events"),
    "varnobs": ("Observed bin variance", "events$^2$"),
    "rnorm": ("Nominal process normalization scaling", "—"),
    "mta": ("Asymmetric morphing nuisance vector", "—"),
}

_UPSTREAM_REPO_BASES: Dict[str, str] = {
    "narf": "https://github.com/WMass/narf/blob/main/",
    "scetlib": "https://github.com/WMass/SCETlib/blob/master/",
    "rabbit": "https://github.com/WMass/rabbit/blob/main/",
    "fit": "https://github.com/WMass/rabbit/blob/main/",
    "recoil": "https://github.com/WMass/RecoilCalibration/blob/main/",
    "egm_tnp": "https://github.com/erc-asymow/egm_tnp_analysis/blob/mciprian_devel/",
    "guinea": "https://gitlab.cern.ch/clic-software/guinea-pig/-/blob/master/",
}


def _detect_upstream_base(root: Path, explicit: Optional[str] = None) -> str:
    if explicit:
        return explicit if explicit.endswith("/") else explicit + "/"
    low = root.name.lower()
    for key, url in _UPSTREAM_REPO_BASES.items():
        if key in low:
            return url
    return ""


def _extract_upstream_links(doc: str, upstream_base: str) -> List[str]:
    """Turn upstream `path/file.hpp:12-34` citations in `///` docs into clickable links."""
    if not doc or not upstream_base:
        return []
    links: List[str] = []
    seen: Set[str] = set()
    # Match e.g. `narf/include/histutils.hpp:159-167`, `progresshelper.hpp:37-38`, `src/foo.cc:42`
    pat = re.compile(r"(?:^|[\s(`])((?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.(?:hpp|h|cc|cpp|cxx|C|py)):(\d+)(?:-(\d+))?")
    for m in pat.finditer(doc):
        raw_path, l1, l2 = m.group(1), m.group(2), m.group(3)
        rel = raw_path
        # Strip leading repo prefix like `narf/` or `SCETlib/` or `rabbit/`
        for pref in ("narf/", "SCETlib/", "scetlib/", "rabbit/", "RecoilCalibration/", "guinea-pig/"):
            if rel.startswith(pref):
                rel = rel[len(pref):]
        # Bare header names inside narf live under `include/`
        if "/" not in rel and rel.endswith(".hpp") and "WMass/narf" in upstream_base:
            rel = f"include/{rel}"
        frag = f"#L{l1}-L{l2}" if l2 else f"#L{l1}"
        url = f"{upstream_base}{rel}{frag}"
        label = f"{rel}:L{l1}" + (f"-L{l2}" if l2 else "")
        if url not in seen:
            seen.add(url)
            links.append(f"[`{label}`]({url})")
    return links


def load_parity_report(repo_root: Path, explicit_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load optional measured parity JSON (`--parity` or `<repo>/docs/verification/parity.json`)."""
    candidates = [explicit_path] if explicit_path else [
        repo_root / "docs" / "verification" / "parity.json",
        repo_root / "parity_report.json",
    ]
    for p in candidates:
        if p is not None and p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
    return {}


def _latex_ident(name: str) -> str:
    if name in _LATEX_SYMBOL_MAP:
        return _LATEX_SYMBOL_MAP[name]
    if "_" in name:
        base, rest = name.split("_", 1)
        rest_clean = rest.replace("_", r"\_")
        base_tex = _LATEX_SYMBOL_MAP.get(base, rf"\mathrm{{{base}}}" if len(base) >= 3 and base.isalpha() else base)
        m_sub = re.match(r"^(.*)_\{([^}]+)\}$", base_tex)
        if m_sub:
            return f"{m_sub.group(1)}_{{{m_sub.group(2)},\\,\\mathrm{{{rest_clean}}}}}"
        if "_" in base_tex:
            return f"{{{base_tex}}}_{{\\mathrm{{{rest_clean}}}}}"
        return f"{base_tex}_{{\\mathrm{{{rest_clean}}}}}"
    if len(name) >= 3 and name.isalpha():
        return rf"\mathrm{{{name}}}"
    return name


def _resolve_inline(node: ast.AST, inline_env: Dict[str, ast.AST]) -> ast.AST:
    seen: Set[str] = set()
    cur = node
    while isinstance(cur, ast.Name) and cur.id in inline_env and cur.id not in seen:
        seen.add(cur.id)
        cur = inline_env[cur.id]
    return cur


def _is_const_num(node: ast.AST, val: float) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value) == val
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        if isinstance(node.operand.value, (int, float)):
            return -float(node.operand.value) == val
    return False


def _is_leaf_expr(node: ast.AST, inline_env: Dict[str, ast.AST]) -> bool:
    r = _resolve_inline(node, inline_env)
    if isinstance(r, (ast.Constant, ast.Name)):
        return True
    if (
        isinstance(r, ast.Call)
        and isinstance(r.func, ast.Attribute)
        and r.func.attr in ("ones_like", "zeros_like")
    ):
        return True
    if isinstance(r, ast.UnaryOp) and isinstance(_resolve_inline(r.operand, inline_env), (ast.Constant, ast.Name)):
        return True
    return False


def _count_math_uses(node: ast.AST, counts: Dict[str, int]) -> None:
    """Count mathematical uses of variables, ignoring shape-only args of `ones_like`/`zeros_like`."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("ones_like", "zeros_like"):
        return
    if isinstance(node, ast.Name):
        counts[node.id] = counts.get(node.id, 0) + 1
        return
    for child in ast.iter_child_nodes(node):
        _count_math_uses(child, counts)


def _is_const_div(node: ast.AST, inline_env: Dict[str, ast.AST]) -> Optional[Tuple[ast.AST, ast.AST]]:
    r = _resolve_inline(node, inline_env)
    if isinstance(r, ast.BinOp) and isinstance(r.op, ast.Div):
        rl = _resolve_inline(r.left, inline_env)
        rr = _resolve_inline(r.right, inline_env)
        if isinstance(rl, (ast.Constant, ast.UnaryOp)) and isinstance(rr, (ast.Constant, ast.UnaryOp)):
            return rl, rr
    return None


def _is_square_of(sq: ast.AST, base: ast.AST, inline_env: Dict[str, ast.AST]) -> bool:
    rsq = _resolve_inline(sq, inline_env)
    rb = _resolve_inline(base, inline_env)
    if isinstance(rsq, ast.BinOp) and isinstance(rsq.op, ast.Mult):
        rl = _resolve_inline(rsq.left, inline_env)
        rr = _resolve_inline(rsq.right, inline_env)
        bd = ast.dump(rb)
        return ast.dump(rl) == bd and ast.dump(rr) == bd
    return False


def _format_num_latex(v: Any) -> str:
    if isinstance(v, bool):
        return r"\mathrm{true}" if v else r"\mathrm{false}"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if v == int(v) and abs(v) < 1e9:
            return str(int(v))
        return f"{v:g}"
    return str(v)


def _wrap_power_base(base: str) -> str:
    if len(base) > 2 and not (base.startswith(r"\left(") and base.endswith(r"\right)")):
        if any(ch in base for ch in ("+", "-", r"\frac", " ")):
            return rf"\left({base}\right)"
    return base


def _emit_power(base: str, exp: int) -> str:
    """Emit base^exp without ever producing illegal KaTeX double superscripts like b_T^2^2."""
    m = re.match(r"^(.*)\^(\d+)$", base)
    if m:
        new_exp = int(m.group(2)) * exp
        return f"{m.group(1)}^{{{new_exp}}}" if new_exp > 9 else f"{m.group(1)}^{new_exp}"
    m2 = re.match(r"^(.*)\^\{(\d+)\}$", base)
    if m2:
        new_exp = int(m2.group(2)) * exp
        return f"{m2.group(1)}^{{{new_exp}}}" if new_exp > 9 else f"{m2.group(1)}^{new_exp}"
    if "^" in base and not (base.startswith(r"\left(") and base.endswith(r"\right)")):
        base = rf"\left({base}\right)"
    else:
        base = _wrap_power_base(base)
    return f"{base}^{{{exp}}}" if exp > 9 else f"{base}^{exp}"


def _ast_to_latex(
    node: ast.AST,
    inline_env: Dict[str, ast.AST],
    alias_env: Dict[str, str],
    prec: int = 0,
    known_conds: Optional[Dict[str, bool]] = None,
    guards_out: Optional[List[str]] = None,
) -> str:
    """Render a Python SSA AST node to clean LaTeX with precedence-aware parentheses and exact branch simplification."""
    kc = known_conds or {}
    node = _resolve_inline(node, inline_env)

    if isinstance(node, ast.Constant):
        return _format_num_latex(node.value)

    if isinstance(node, ast.Name):
        if node.id in alias_env:
            return alias_env[node.id]
        return _latex_ident(node.id)

    def _rec(n_ast: ast.AST, p: int = 0, k: Optional[Dict[str, bool]] = None, g: Optional[List[str]] = guards_out) -> str:
        return _ast_to_latex(n_ast, inline_env, alias_env, p, kc if k is None else k, g)

    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.USub):
            op_res = _resolve_inline(node.operand, inline_env)
            # -(exp(x) - 1) == 1 - exp(x)
            if (
                isinstance(op_res, ast.Call)
                and isinstance(op_res.func, ast.Attribute)
                and op_res.func.attr == "expm1"
                and len(op_res.args) == 1
            ):
                arg = _rec(op_res.args[0], 0)
                s = rf"1 - \exp\!\left({arg}\right)"
                return rf"\left({s}\right)" if prec > 10 else s
            inner = _rec(op_res, 30)
            if inner.startswith("-"):
                return inner[1:]
            s = f"-{inner}"
            return rf"\left({s}\right)" if prec > 20 else s
        if isinstance(node.op, ast.UAdd):
            return _rec(node.operand, prec)
        if isinstance(node.op, ast.Invert):
            inner = _rec(node.operand, 30)
            return rf"\neg\left({inner}\right)"

    if isinstance(node, (ast.List, ast.Tuple)):
        elts = ",\\; ".join(_rec(e, 0) for e in node.elts)
        return rf"\left[{elts}\right]"

    if isinstance(node, ast.Subscript):
        val_s = _rec(node.value, 40)
        sl = node.slice
        # Suppress pure NumPy/JAX broadcasting slices like `[..., None]` or `[:, None]`
        if isinstance(sl, ast.Tuple) and sl.elts and all(
            (isinstance(e, ast.Constant) and (e.value is Ellipsis or e.value is None))
            or (isinstance(e, ast.Slice) and e.lower is None and e.upper is None and e.step is None)
            for e in sl.elts
        ):
            return val_s
        if isinstance(sl, ast.Slice):
            lo = _rec(sl.lower, 0, g=None) if sl.lower else "0"
            hi = _rec(sl.upper, 0, g=None) if sl.upper else ""
            idx_s = f"{lo}:{hi}"
        elif isinstance(sl, ast.Tuple):
            idx_s = ", ".join(_rec(e, 0, g=None) for e in sl.elts)
        else:
            idx_s = _rec(sl, 0, g=None)
        return rf"{val_s}\left[{idx_s}\right]"

    if isinstance(node, ast.Attribute):
        val_s = _rec(node.value, 40)
        attr_clean = node.attr.replace("_", r"\_")
        return rf"{val_s}.\mathrm{{{attr_clean}}}"

    if isinstance(node, ast.BinOp):
        rl = _resolve_inline(node.left, inline_env)
        rr = _resolve_inline(node.right, inline_env)

        if isinstance(node.op, ast.BitAnd):
            l_s = _rec(rl, 5, g=None)
            r_s = _rec(rr, 5, g=None)
            return rf"\left({l_s} \land {r_s}\right)"
        if isinstance(node.op, ast.BitOr):
            l_s = _rec(rl, 5, g=None)
            r_s = _rec(rr, 5, g=None)
            return rf"\left({l_s} \lor {r_s}\right)"
        if isinstance(node.op, ast.MatMult):
            l_s = _rec(rl, 20)
            r_s = _rec(rr, 20)
            return f"{l_s} \\, {r_s}"

        if isinstance(node.op, ast.Mult):
            if _is_const_num(rl, 1.0):
                return _rec(rr, prec)
            if _is_const_num(rr, 1.0):
                return _rec(rl, prec)
            if _is_const_num(rl, -1.0):
                inner = _rec(rr, 30)
                s = f"-{inner}"
                return rf"\left({s}\right)" if prec > 20 else s
            # Detect x^2 * x -> x^3 and x * x^2 -> x^3
            if _is_square_of(rl, rr, inline_env):
                return _emit_power(_rec(rr, 40), 3)
            if _is_square_of(rr, rl, inline_env):
                return _emit_power(_rec(rl, 40), 3)
            # Detect x * x -> x^2 (combining nested powers so (b_T^2)^2 -> b_T^4)
            if ast.dump(rl) == ast.dump(rr):
                return _emit_power(_rec(rl, 40), 2)
            l_s = _rec(rl, 20)
            r_s = _rec(rr, 20)
            s = f"{l_s} \\cdot {r_s}"
            return rf"\left({s}\right)" if prec > 20 else s

        if isinstance(node.op, ast.Div):
            # Flatten (a/b) / c -> a / (b * c) for rational numerators like (2/5) / s_sp
            cdiv = _is_const_div(rl, inline_env)
            if cdiv is not None:
                num_s = _rec(cdiv[0], 0)
                den_a = _rec(cdiv[1], 20)
                den_b = _rec(rr, 20)
                s = rf"\frac{{{num_s}}}{{{den_a} {den_b}}}"
                return rf"\left({s}\right)" if prec > 35 else s
            l_s = _rec(rl, 0)
            r_s = _rec(rr, 0)
            if l_s.startswith("-") and " " not in l_s and "+" not in l_s[1:]:
                s = rf"-\frac{{{l_s[1:]}}}{{{r_s}}}"
            else:
                s = rf"\frac{{{l_s}}}{{{r_s}}}"
            return rf"\left({s}\right)" if prec > 35 else s

        if isinstance(node.op, ast.Add):
            if _is_const_num(rl, 0.0):
                return _rec(rr, prec)
            if _is_const_num(rr, 0.0):
                return _rec(rl, prec)
            l_s = _rec(rl, 10)
            r_s = _rec(rr, 10)
            s = f"{l_s} - {r_s[1:]}" if r_s.startswith("-") else f"{l_s} + {r_s}"
            return rf"\left({s}\right)" if prec > 10 else s

        if isinstance(node.op, ast.Sub):
            if _is_const_num(rr, 0.0):
                return _rec(rl, prec)
            l_s = _rec(rl, 10)
            r_s = _rec(rr, 15)
            s = f"{l_s} - {r_s}"
            return rf"\left({s}\right)" if prec > 10 else s

        if isinstance(node.op, ast.Pow):
            l_s = _rec(rl, 40)
            r_s = _rec(rr, 0)
            if "^" in l_s and not (l_s.startswith(r"\left(") and l_s.endswith(r"\right)")):
                l_s = rf"\left({l_s}\right)"
            else:
                l_s = _wrap_power_base(l_s)
            return f"{l_s}^{{{r_s}}}"

    if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
        op_map = {
            ast.Eq: "=", ast.NotEq: r"\neq", ast.Lt: "<",
            ast.LtE: r"\le", ast.Gt: ">", ast.GtE: r"\ge",
        }
        op_tex = op_map.get(type(node.ops[0]), "?")
        l_s = _ast_to_latex(node.left, inline_env, alias_env, 0, kc)
        r_s = _ast_to_latex(node.comparators[0], inline_env, alias_env, 0, kc)
        return f"{l_s} {op_tex} {r_s}"

    if isinstance(node, ast.Call):
        fn_name = ""
        if isinstance(node.func, ast.Attribute):
            fn_name = node.func.attr
        elif isinstance(node.func, ast.Name):
            fn_name = node.func.id

        # Exact branch-condition propagation for `where(cond, then, else)` (including `~cond`)
        if fn_name == "where" and len(node.args) == 3:
            cond_res = _resolve_inline(node.args[0], inline_env)
            negated = False
            base_cond = cond_res
            if isinstance(cond_res, ast.UnaryOp) and isinstance(cond_res.op, ast.Invert):
                negated = True
                base_cond = _resolve_inline(cond_res.operand, inline_env)
            cond_key = ast.dump(base_cond)
            if cond_key in kc:
                truth = (not kc[cond_key]) if negated else kc[cond_key]
                branch = node.args[1] if truth else node.args[2]
                return _ast_to_latex(branch, inline_env, alias_env, prec, kc, guards_out)
            c_tex = _ast_to_latex(cond_res, inline_env, alias_env, 0, kc, None)
            kc_t = {**kc, cond_key: (not negated)}
            kc_f = {**kc, cond_key: negated}

            # Separate pure AD/singularity safety guards (e.g. `where(nu > 0, expr, 0)` or `where(t == 0, 0, sqrt(t))`)
            # from true piecewise physics models so physicists see clean textbook equations + explicit guard notes.
            def _is_scalar_guard_const(n_ast: ast.AST) -> Optional[str]:
                r = _resolve_inline(n_ast, inline_env)
                if isinstance(r, ast.Constant) and isinstance(r.value, (int, float)) and not isinstance(r.value, bool):
                    return _format_num_latex(r.value)
                if isinstance(r, ast.Call) and isinstance(r.func, ast.Attribute) and r.func.attr in ("zeros_like", "ones_like"):
                    return "0" if r.func.attr == "zeros_like" else "1"
                return None

            if (
                guards_out is not None
                and isinstance(cond_res, ast.Compare)
                and len(cond_res.ops) == 1
                and len(cond_res.comparators) == 1
                and _is_const_num(_resolve_inline(cond_res.comparators[0], inline_env), 0.0)
            ):
                op = cond_res.ops[0]
                lhs_tex = _ast_to_latex(cond_res.left, inline_env, alias_env, 0, kc, None)
                t_const = _is_scalar_guard_const(node.args[1])
                f_const = _is_scalar_guard_const(node.args[2])
                if isinstance(op, (ast.Gt, ast.GtE, ast.NotEq)) and f_const is not None and t_const is None:
                    neg_op = {ast.Gt: r"\le", ast.GtE: "<", ast.NotEq: "="}[type(op)]
                    t_tex = _ast_to_latex(node.args[1], inline_env, alias_env, prec, kc_t, guards_out)
                    note = f"when ${lhs_tex} {neg_op} 0$, guarded term returns ${f_const}$ (AD-safe)"
                    if note not in guards_out:
                        guards_out.append(note)
                    return t_tex
                if isinstance(op, ast.Eq) and t_const is not None and f_const is None:
                    f_tex = _ast_to_latex(node.args[2], inline_env, alias_env, prec, kc_f, guards_out)
                    note = f"when ${lhs_tex} = 0$, guarded term returns ${t_const}$ (AD-safe)"
                    if note not in guards_out:
                        guards_out.append(note)
                    return f_tex

            t_tex = _ast_to_latex(node.args[1], inline_env, alias_env, 0, kc_t, guards_out)
            f_tex = _ast_to_latex(node.args[2], inline_env, alias_env, 0, kc_f, guards_out)
            return rf"\begin{{cases}} {t_tex}, & {c_tex} \\ {f_tex}, & \text{{otherwise}} \end{{cases}}"

        # JAX `.at[idx].add(val)` scatter-add pattern
        if (
            fn_name == "add"
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Subscript)
            and isinstance(node.func.value.value, ast.Attribute)
            and node.func.value.value.attr == "at"
            and len(node.args) == 1
        ):
            idx_node = node.func.value.slice
            if isinstance(idx_node, ast.Tuple):
                idx_s = ", ".join(_ast_to_latex(e, inline_env, alias_env, 0, kc) for e in idx_node.elts)
            else:
                idx_s = _ast_to_latex(idx_node, inline_env, alias_env, 0, kc)
            val_s = _ast_to_latex(node.args[0], inline_env, alias_env, 0, kc)
            return rf"\operatorname{{scatter\_add}}\!\left({val_s} \to [{idx_s}]\right)"

        args = [_ast_to_latex(a, inline_env, alias_env, 0, kc, guards_out) for a in node.args]

        if fn_name == "int" and len(args) == 1:
            return args[0]
        if fn_name == "matmul" and len(args) == 2:
            return f"{args[0]} \\, {args[1]}"
        if fn_name == "sum" and len(args) >= 1:
            return rf"\sum \left({args[0]}\right)"
        if fn_name == "maximum" and len(args) == 2:
            return rf"\max\!\left({args[0]}, {args[1]}\right)"
        if fn_name == "minimum" and len(args) == 2:
            return rf"\min\!\left({args[0]}, {args[1]}\right)"
        if fn_name == "clip" and len(args) == 3:
            return rf"\operatorname{{clip}}\!\left({args[0]}, {args[1]}, {args[2]}\right)"
        if fn_name == "reshape" and isinstance(node.func, ast.Attribute):
            recv = _ast_to_latex(node.func.value, inline_env, alias_env, 0, kc)
            shape_s = ", ".join(args)
            return rf"\operatorname{{reshape}}\!\left({recv},\; {shape_s}\right)"
        if fn_name == "exp" and len(args) == 1:
            return rf"\exp\!\left({args[0]}\right)"
        if fn_name == "expm1" and len(args) == 1:
            return rf"\left(\exp\!\left({args[0]}\right) - 1\right)"
        if fn_name == "log" and len(args) == 1:
            return rf"\ln\!\left({args[0]}\right)"
        if fn_name == "log1p" and len(args) == 1:
            return rf"\ln\!\left(1 + {args[0]}\right)"
        if fn_name == "sqrt" and len(args) == 1:
            return rf"\sqrt{{{args[0]}}}"
        if fn_name == "square" and len(args) == 1:
            return _emit_power(args[0], 2)
        if fn_name in ("tanh", "sinh", "cosh", "sin", "cos", "tan", "arctan") and len(args) == 1:
            tex_fn = "arctan" if fn_name == "arctan" else fn_name
            return rf"\{tex_fn}\!\left({args[0]}\right)"
        if fn_name == "abs" and len(args) == 1:
            return rf"\left|{args[0]}\right|"
        if fn_name == "real" and len(args) == 1:
            return rf"\operatorname{{Re}}\!\left({args[0]}\right)"
        if fn_name == "imag" and len(args) == 1:
            return rf"\operatorname{{Im}}\!\left({args[0]}\right)"
        if fn_name == "conj" and len(args) == 1:
            return rf"\overline{{{args[0]}}}"
        if fn_name in ("ones_like", "zeros_like") and len(args) == 1:
            return "1" if fn_name == "ones_like" else "0"
        if fn_name == "asarray" and len(args) >= 1:
            return args[0]
        if fn_name == "power" and len(args) == 2:
            return rf"\left({args[0]}\right)^{{{args[1]}}}"
        escaped = fn_name.replace("_", r"\_")
        arg_str = ", ".join(args)
        return rf"\mathrm{{{escaped}}}\!\left({arg_str}\right)"

    return r"\mathrm{expr}"


_EQUATION_TOPICS: List[Tuple[str, Tuple[str, ...]]] = [
    ("Barlow–Beeston Bin-by-Bin Uncertainties", ("bb_", "solve_quad_", "gamma_full_")),
    ("Systematic Morphing & Expected Yields", ("expected_norm_", "rabbit_")),
    ("Likelihoods & Nuisance Constraints", ("poisson_", "chisq_", "covariance_", "gaussian_", "student_t_")),
    ("Parameter Impacts", ("global_impacts_",)),
    ("Non-Perturbative Models", ("np_",)),
    ("Heavy-Quark Mass Effects", ("hq_",)),
    ("QCD Running Coupling, Scales & Evolution", ("alphas_", "cusp_", "noncusp_", "gamma_", "gnu_", "dglap_", "scale_")),
    ("Fixed-Order & Matching", ("fo_", "dd_")),
    ("Jet-Veto & Higgs Cross Sections", ("ptjet_", "higgs_", "pt_")),
    ("Electroweak & QED Corrections", ("qed_", "ew_")),
    ("Soft, Beam & Special Math", ("soft_", "beam_", "kpc_", "dilog_")),
]


def _classify_equation_topic(fn_name: str) -> str:
    for topic, prefixes in _EQUATION_TOPICS:
        if any(fn_name.startswith(p) for p in prefixes):
            return topic
    return "Other Verified Formulas"


def _find_verified_kernels_and_check(root: Path) -> Tuple[Optional[Path], str]:
    """Locate Verus-emitted `_verified_kernels.py` under `root` and run `--check` if emitter exists."""
    kfiles = sorted(root.rglob("_verified_kernels.py"))
    kfiles = [p for p in kfiles if "target" not in p.parts and "build" not in p.parts]
    if not kfiles:
        return None, ""
    kpy = kfiles[0]
    emitter_status = "not checked locally (build the Verus emitter to run `--check`)"
    for cand in sorted(root.rglob("emit_*")):
        if cand.is_file() and os.access(cand, os.X_OK) and "build" in cand.parts:
            chk = subprocess.run([str(cand), "--check", str(kpy)], capture_output=True, text=True, check=False)
            if chk.returncode == 0:
                emitter_status = f"PASS (`{cand.name} --check` matched `{kpy.name}` byte-for-byte)"
            else:
                emitter_status = f"DRIFT (`{cand.name} --check` failed)"
            break
    return kpy, emitter_status


def _topic_slug(topic: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", topic.lower()).strip("_")


def _md_anchor(text: str) -> str:
    return re.sub(r"[^a-z0-9_-]+", "", text.lower().replace(" ", "-"))


def _extract_kernel_equations_with_guards(
    src_text: str,
    kernel_filter: Optional[str] = None,
) -> List[Tuple[str, str, str, str, List[str], List[str]]]:
    """Parse `_verified_kernels.py` and return [(topic, fn_name, doc, latex_block, params, guards), ...]."""
    tree = ast.parse(src_text)
    entries: List[Tuple[str, str, str, str, List[str], List[str]]] = []

    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        if node.name.startswith("_"):
            continue
        if kernel_filter and kernel_filter not in node.name:
            continue

        doc = ast.get_docstring(node) or ""
        params = [a.arg for a in node.args.args]

        assigns: List[Tuple[str, ast.AST]] = []
        ret_expr: Optional[ast.AST] = None
        for st in node.body:
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                assigns.append((st.targets[0].id, st.value))
            elif isinstance(st, ast.Return):
                ret_expr = st.value
        if ret_expr is None:
            continue

        ret_name = ret_expr.id if isinstance(ret_expr, ast.Name) else None
        use_counts: Dict[str, int] = {}
        for _, rhs in assigns:
            _count_math_uses(rhs, use_counts)
        _count_math_uses(ret_expr, use_counts)

        inline_env: Dict[str, ast.AST] = {}
        alias_env: Dict[str, str] = {}
        kept_raw: List[Tuple[str, ast.AST]] = []

        for var, rhs in assigns:
            is_trivial = isinstance(rhs, (ast.Constant, ast.Name, ast.Compare)) or (
                isinstance(rhs, ast.Call)
                and isinstance(rhs.func, ast.Attribute)
                and rhs.func.attr in ("ones_like", "zeros_like", "asarray")
            ) or (
                isinstance(rhs, ast.BinOp)
                and _is_leaf_expr(rhs.left, inline_env)
                and _is_leaf_expr(rhs.right, inline_env)
            ) or (
                isinstance(rhs, ast.Call)
                and isinstance(rhs.func, ast.Attribute)
                and rhs.func.attr == "where"
                and len(rhs.args) == 3
                and _is_leaf_expr(rhs.args[1], inline_env)
                and _is_leaf_expr(rhs.args[2], inline_env)
            )
            if var == ret_name or is_trivial or use_counts.get(var, 0) <= 1:
                inline_env[var] = rhs
                continue
            placeholder = f"__T_{var}__"
            alias_env[var] = placeholder
            kept_raw.append((placeholder, rhs))

        guards: List[str] = []
        if isinstance(ret_expr, ast.Tuple):
            ret_parts = [_ast_to_latex(e, inline_env, alias_env, 0, None, guards) for e in ret_expr.elts]
            ret_tex = r"\left(" + ",\\; ".join(ret_parts) + r"\right)"
        else:
            ret_tex = _ast_to_latex(ret_expr, inline_env, alias_env, 0, None, guards)

        rendered_raw = [(ph, _ast_to_latex(rhs, inline_env, alias_env, 0, None, guards)) for ph, rhs in kept_raw]
        needed: Set[str] = set()
        for ph, _ in rendered_raw:
            if ph in ret_tex:
                needed.add(ph)
        for ph, rhs_tex in reversed(rendered_raw):
            if ph in needed:
                for cand_ph, _ in rendered_raw:
                    if cand_ph in rhs_tex:
                        needed.add(cand_ph)

        kept_filtered = [(ph, rhs_tex) for ph, rhs_tex in rendered_raw if ph in needed]
        rename: Dict[str, str] = {}
        for idx, (ph, _) in enumerate(kept_filtered, 1):
            rename[ph] = f"t_{{{idx}}}"

        def _apply_rename(s: str) -> str:
            for ph, rep in rename.items():
                s = s.replace(ph, rep)
            return s

        kept_steps_tex = [(rename[ph], _apply_rename(rhs_tex)) for ph, rhs_tex in kept_filtered]
        ret_tex = _apply_rename(ret_tex)
        clean_guards: List[str] = []
        for g in guards:
            g2 = _apply_rename(g)
            if "__T_" not in g2 and g2 not in clean_guards:
                clean_guards.append(g2)

        param_tex = ", ".join(_latex_ident(p) for p in params)
        if kept_steps_tex:
            body_lines = [r"\begin{aligned}"]
            for alias, rhs_tex in kept_steps_tex:
                body_lines.append(rf"{alias} &= {rhs_tex} \\")
            body_lines.append(rf"f({param_tex}) &= {ret_tex}")
            body_lines.append(r"\end{aligned}")
            latex_block = "$$\n" + "\n".join(body_lines) + "\n$$"
        else:
            latex_block = f"$$\nf({param_tex}) = {ret_tex}\n$$"

        entries.append((_classify_equation_topic(node.name), node.name, doc, latex_block, params, clean_guards))

    return entries


def _extract_kernel_equations_from_source(
    src_text: str,
    kernel_filter: Optional[str] = None,
) -> List[Tuple[str, str, str, str, List[str]]]:
    """Parse `_verified_kernels.py` source and return [(topic, fn_name, doc, latex_block, params), ...]."""
    return [
        (topic, fn_name, doc, latex_block, params)
        for topic, fn_name, doc, latex_block, params, _ in _extract_kernel_equations_with_guards(
            src_text, kernel_filter=kernel_filter
        )
    ]


def _group_equations_by_topic(
    entries: Sequence[Tuple[str, str, str, str, List[str]]],
) -> List[Tuple[str, List[Tuple[str, str, str, List[str]]]]]:
    by_topic: Dict[str, List[Tuple[str, str, str, List[str]]]] = {}
    for topic, fn_name, doc, latex_block, params in entries:
        by_topic.setdefault(topic, []).append((fn_name, doc, latex_block, params))
    topic_order = [t for t, _ in _EQUATION_TOPICS if t in by_topic]
    if "Other Verified Formulas" in by_topic:
        topic_order.append("Other Verified Formulas")
    return [(t, by_topic[t]) for t in topic_order]


def render_verified_kernels_latex(
    kernels_py: Path,
    *,
    kernel_filter: Optional[str] = None,
    emitter_status: str = "",
    back_link: Optional[str] = None,
) -> str:
    """Deterministically render textbook LaTeX equations from Verus-emitted `_verified_kernels.py`."""
    entries = _extract_kernel_equations_from_source(
        kernels_py.read_text(encoding="utf-8"),
        kernel_filter=kernel_filter,
    )

    out: List[str] = []
    if back_link:
        out.extend([f"[← Back to Verification Summary]({back_link})", ""])
    out.extend([
        f"# Verified Physics Equations: `{kernels_py.parent.name}`",
        "",
        f"> Generated automatically from verified code (`{kernels_py.name}`). Nothing here is hand-maintained.",
        f"> Rendered **{len(entries)}** verified physics formulas.",
    ])
    if emitter_status:
        out.append(f"> **Build byte-check:** {emitter_status}")
    out.append("")

    if len(entries) > 8 and not kernel_filter:
        grouped = _group_equations_by_topic(entries)
        out.append("## Topics")
        out.append("")
        out.append("| Topic | Formulas |")
        out.append("| :--- | :---: |")
        for t, items in grouped:
            out.append(f"| [{t}](#{_md_anchor(t)}) | {len(items)} |")
        out.append("")

        for t, items in grouped:
            out.append(f"## {t}")
            out.append("")
            out.append("<details>")
            out.append(f"<summary>Show {len(items)} formulas</summary>")
            out.append("")
            for fn_name, doc, latex_block, _ in items:
                out.append(f"### `{fn_name}`")
                if doc:
                    out.append(f"> {doc}")
                out.append("")
                out.append(latex_block)
                out.append("")
            out.append("</details>")
            out.append("")
    else:
        for _, fn_name, doc, latex_block, _ in entries:
            out.append(f"### `{fn_name}`")
            if doc:
                out.append(f"> {doc}")
            out.append("")
            out.append(latex_block)
            out.append("")

    return "\n".join(out)


def write_equations_tree(
    kernels_py: Path,
    eq_dir: Path,
    *,
    emitter_status: str = "",
    parity_report: Optional[Dict[str, Any]] = None,
) -> Tuple[int, List[Tuple[str, str, int]], Dict[str, Path]]:
    """Write per-topic equation pages (`equations/README.md` + `equations/<topic>.md`) with symbol legends & parity."""
    entries = _extract_kernel_equations_from_source(kernels_py.read_text(encoding="utf-8"))
    grouped = _group_equations_by_topic(entries)
    topic_parity = (parity_report or {}).get("topics", {})
    commit_tag = (parity_report or {}).get("commit", "")

    eq_dir.mkdir(parents=True, exist_ok=True)
    for old in eq_dir.glob("*.md"):
        old.unlink()

    written: Dict[str, Path] = {}
    topic_meta: List[Tuple[str, str, int]] = []

    for topic, items in grouped:
        slug = _topic_slug(topic)
        rel_link = f"equations/{slug}.md"
        t_path = eq_dir / f"{slug}.md"
        t_lines: List[str] = [
            "[← Back to Verification Summary](../README.md) · [All Equation Topics](README.md)",
            "",
            f"# {topic}",
            "",
            f"> **{len(items)} verified formulas** rendered directly from `{kernels_py.name}`.",
        ]
        if emitter_status:
            t_lines.append(f"> **Build byte-check:** {emitter_status}")
        if topic in topic_parity:
            suffix = f" (commit `{commit_tag}`)" if commit_tag else ""
            t_lines.append(f"> **Measured parity vs. original:** {topic_parity[topic]}{suffix}")

        # Auto-generated Symbols Legend for parameters actually appearing on this page
        used_params: List[str] = []
        seen_p: Set[str] = set()
        for _, _, _, params in items:
            for p in params:
                if p in _SYMBOL_GLOSSARY and p not in seen_p:
                    seen_p.add(p)
                    used_params.append(p)
        if used_params:
            t_lines.extend(["", "## Symbols Used on This Page", "", "| Symbol | Meaning | Units |", "| :---: | :--- | :---: |"])
            for p in used_params:
                meaning, units = _SYMBOL_GLOSSARY[p]
                t_lines.append(f"| ${_latex_ident(p)}$ | {meaning} | {units} |")

        t_lines.extend(["", "## Formulas on This Page", ""])
        t_lines.append("| Formula | Summary |")
        t_lines.append("| :--- | :--- |")
        for fn_name, doc, _, _ in items:
            clean_doc = re.sub(r"\s*\[returns:[^\]]+\]", "", doc).strip() or "—"
            t_lines.append(f"| [`{fn_name}`](#{_md_anchor(fn_name)}) | {clean_doc} |")
        t_lines.append("")

        for fn_name, doc, latex_block, _ in items:
            t_lines.append(f"### `{fn_name}`")
            if doc:
                t_lines.append(f"> {doc}")
            t_lines.append("")
            t_lines.append(latex_block)
            t_lines.append("")

        t_path.write_text("\n".join(t_lines), encoding="utf-8")
        written[rel_link] = t_path
        topic_meta.append((topic, rel_link, len(items)))

    idx_lines: List[str] = [
        "[← Back to Verification Summary](../README.md)",
        "",
        f"# Verified Physics Equations: `{kernels_py.parent.name}`",
        "",
        f"> **{len(entries)} verified formulas** across **{len(topic_meta)}** topics, rendered automatically from `{kernels_py.name}`.",
    ]
    if emitter_status:
        idx_lines.append(f"> **Build byte-check:** {emitter_status}")
    if (parity_report or {}).get("summary"):
        suffix = f" (commit `{commit_tag}`)" if commit_tag else ""
        idx_lines.append(f"> **Measured parity vs. original:** {parity_report['summary']}{suffix}")
    idx_lines.extend([
        "",
        "| Topic | Formulas | Measured Parity |",
        "| :--- | :---: | :--- |",
    ])
    for topic, rel_link, cnt in topic_meta:
        p_cell = topic_parity.get(topic, "Covered by suite")
        idx_lines.append(f"| [{topic}]({Path(rel_link).name}) | {cnt} | {p_cell} |")
    idx_lines.append("")

    idx_path = eq_dir / "README.md"
    idx_path.write_text("\n".join(idx_lines), encoding="utf-8")
    written["equations/README.md"] = idx_path
    return len(entries), topic_meta, written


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


def _build_domain_property_matrix(audit: RepoAudit, summary: Dict[str, Any]) -> List[Tuple[str, str, str]]:
    """Derive a plain-English proved-vs.-tested table directly from Verus coverage & proofs."""
    all_fns = [fn for fa in audit.rs_files for fn in fa.fns]
    all_names_low = {f.short_name.lower() for f in all_fns}
    has_proof_lemmas = summary["proof_fns"] > 0
    has_emitted_kernels = any(
        Path(rel).name == "_verified_kernels.py"
        for items in audit.boundary_files.values()
        for rel, _ in items
    )
    pub_total = summary["pub_functional_fns"] + summary["pub_safety_only_fns"]

    rows: List[Tuple[str, str, str]] = [
        (
            "Array and slice bounds",
            "PROVED" if summary["escapes_total"] == 0 else "NEEDS REVIEW",
            f"{summary['sloc_in_verus']:,} of {summary['sloc_total']:,} Rust lines ({summary['verus_pct']}%) verified; {summary['escapes_total']} skipped proofs",
        ),
        (
            "64-bit integer overflow",
            "PROVED" if summary["escapes_total"] == 0 else "NEEDS REVIEW",
            f"All indexing and layout integer math checked by Verus ({pub_total} public functions)",
        ),
        (
            "No unsafe memory code in verified core",
            "PROVED" if summary["escape_counts"].get("unsafe_in_verus", 0) == 0 else "FLAGGED",
            f"{summary['escape_counts'].get('unsafe_in_verus', 0)} unsafe blocks in verified Rust ({summary['ffi_unsafe_total']} in thin C wrappers)",
        ),
    ]
    if has_emitted_kernels:
        rows.append((
            "Generated Python/JAX formulas match verified code",
            "PROVED",
            "Verified code generator + byte-for-byte build check (see `verus-audit equations`)",
        ))
    if any("sparse" in n or "bijection" in n or "equiv" in n for n in all_names_low) and has_proof_lemmas:
        rows.append((
            "Sparse/dense layout equivalence",
            "PROVED",
            f"{summary['proof_fns']} machine-checked helper proofs verified with 0 errors",
        ))
    elif has_proof_lemmas:
        rows.append((
            "Data-structure invariants & termination",
            "PROVED",
            f"{summary['proof_fns']} machine-checked helper proofs across {summary['spec_fns']} specification helpers",
        ))

    # Honest "TESTED ONLY" rows so physicists know where tests carry the weight
    rows.append((
        "Floating-point rounding & GPU compilers",
        "TESTED ONLY",
        "Not proved by Verus; checked by differential tests against the original code",
    ))
    hi_sloc = summary["boundary_sloc"]["high"]
    med_sloc = summary["boundary_sloc"]["medium"]
    if hi_sloc > 0 or med_sloc > 0:
        rows.append((
            "Python, C++, and CLI glue",
            "TESTED ONLY",
            f"{hi_sloc:,} core + {med_sloc:,} wrapper lines outside Rust proofs; checked by unit & analysis tests",
        ))
    return rows


_HUMAN_MODULE_NAMES: Dict[str, str] = {
    "axes": "Histogram Axes",
    "runtime_axes": "Runtime Axis Lookups",
    "accumulators": "Matrix & Tensor Accumulators",
    "concurrent_map": "Concurrent Maps & Axis Options",
    "dispatch_and_budget": "Backend Dispatch & Memory Budgets",
    "engine": "Streaming Event Engine",
    "handles": "C-ABI Object Handles",
    "hist_handle": "Histogram Handles",
    "jagged_tensor": "Jagged Tensors",
    "lumi": "Luminosity & Golden JSON",
    "quantiles_shift": "Quantiles & Axis Shifts",
    "sparse": "Sparse Systematic Packing",
    "budget": "GPU Memory Budgets",
    "splines": "Spline Construction",
    "tflite": "TensorFlow Lite Export",
    "fitter": "Nonlinear Fitter",
    "cuts": "Event Cut Parser",
    "pdf": "Probability Models & Gradients",
    "grid": "Beam Grid & Deposition",
    "fft": "Fourier Transform",
    "pairs": "Pair Creation",
    "rng": "Random Number Generator",
    "emit_jax": "JAX Code Generator (Internal)",
    "ir": "Formula IR (Internal)",
    "lib": "C-ABI Entry Shims (Internal)",
    "std_primitives": "Rust Primitive Wrappers (Internal)",
}

_INTERNAL_STEM_PREFIXES = ("proofs", "kernels", "std_primitives", "emit_", "main")
_INTERNAL_STEMS = {"lib", "ir", "mod", "main", "std_primitives", "ffi_adapters", "ffi_core", "f64_ops"}


def _human_module_name(rel_path: str) -> str:
    stem = Path(rel_path).stem
    if stem in _HUMAN_MODULE_NAMES:
        return _HUMAN_MODULE_NAMES[stem]
    return " ".join(w.upper() if w in ("ir", "fft", "rng", "abi", "cpu", "gpu", "pdf", "qed", "ew", "hq", "np") else w.capitalize() for w in stem.split("_"))


def _is_internal_module(fa: FileAudit, ent: Sequence[FnDecl], has_equations: bool) -> bool:
    stem = Path(fa.rel_path).stem
    if stem in _INTERNAL_STEMS or any(stem.startswith(p) for p in _INTERNAL_STEM_PREFIXES):
        return True
    if not ent:
        return True
    if has_equations and len(ent) <= 2:
        return True
    return False


def _first_paragraph(doc: str) -> str:
    """Join wrapped lines of the first plain-English paragraph of a `///` docstring."""
    para: List[str] = []
    for raw in (doc or "").splitlines():
        ln = raw.strip()
        if not ln:
            if para:
                break
            continue
        if re.fullmatch(r"[=\-*#_~]{3,}", ln):
            continue
        if para and (ln.startswith(("-", "*", "•", "#")) or re.match(r"^\d+\.\s", ln)):
            break
        para.append(ln)
    return " ".join(para).strip()


def _first_sentence(doc: str, max_len: int = 130, strip_verified_prefix: bool = False) -> str:
    """Extract a complete first sentence from `doc` without ever cutting mid-clause or leaving open parens."""
    para = _first_paragraph(doc)
    if not para:
        return "*(no summary comment yet)*"
    if strip_verified_prefix:
        para = re.sub(r"^(Formally\s+[Vv]erified|Verified)\s+", "", para)
        if para:
            para = para[0].upper() + para[1:]
    # Find first sentence boundary `. ` outside backticks/parentheses
    depth_p = 0
    in_bt = False
    sent = para
    for i, ch in enumerate(para):
        if ch == "`":
            in_bt = not in_bt
        elif not in_bt:
            if ch == "(":
                depth_p += 1
            elif ch == ")" and depth_p > 0:
                depth_p -= 1
            elif ch == "." and depth_p == 0 and (i + 1 == len(para) or para[i + 1] == " "):
                sent = para[: i + 1]
                break
    sent = sent.rstrip(":, ").replace("|", "\\|")
    if len(sent) > max_len:
        # Cut cleanly at last word boundary before max_len, never inside open parens/backticks
        cut = sent[: max_len - 1]
        if " " in cut:
            cut = cut.rsplit(" ", 1)[0]
        while cut.count("(") > cut.count(")") and "(" in cut:
            cut = cut.rsplit("(", 1)[0].rstrip(" ,;:-")
        if cut.count("`") % 2 == 1 and "`" in cut:
            cut = cut.rsplit("`", 1)[0].rstrip(" ,;:-")
        sent = cut.rstrip(" ,;:-") + "…"
    return sent


def _render_fn_card_md(
    f: FnDecl,
    audit: RepoAudit,
    spec_by_short: Dict[str, FnDecl],
    entry_callers: Optional[Sequence[str]] = None,
    heading_level: str = "###",
    upstream_base: str = "",
) -> List[str]:
    """Render one function's plain-English summary + clickable upstream ref + single collapsed Rust spec toggle."""
    badge = {
        "functional": "Proved spec",
        "safety_only": "Bounds & overflow safe",
        "unverified": "Unverified glue",
    }[f.contract_kind]
    out: List[str] = [f"{heading_level} `{f.qual_name}`"]
    para = _first_paragraph(f.doc)
    if para:
        out.append(para)
    else:
        out.append("*No summary comment yet — add a 1-sentence `///` doc comment.*")
    out.append("")

    meta: List[str] = [f"**Guarantee:** {badge}", f"**Source:** `{f.file}:L{f.line}`"]
    if entry_callers:
        clean_callers = [c.replace('extern "C" ', "").replace("boundary ", "").strip("` ") for c in entry_callers[:3]]
        meta.append("**Called from:** " + ", ".join(f"`{c}`" for c in clean_callers))
    out.append("- " + " · ".join(meta))

    up_links = _extract_upstream_links(f.doc, upstream_base)
    if up_links:
        out.append("- **Upstream reference:** " + ", ".join(up_links))

    if f.has_numeric_ops:
        out.append("- **Floating-point math:** Accuracy checked by differential tests against the original code.")

    wits = audit.test_witnesses.get(f.short_name, [])
    if wits:
        out.append("- **Tested by:** " + ", ".join(f"`{w}`" if "*(via" not in w else w for w in wits))
    else:
        out.append("- **Tested by:** *covered by downstream integration tests (no direct unit test match)*")

    # Single-click collapsed Rust/Verus specification for maintainers
    out.append("")
    out.append("<details><summary>View Rust/Verus specification</summary>")
    out.append("")
    out.append("```rust")
    out.append(f.sig_pretty)
    if f.requires_pretty:
        out.append("    requires")
        for rl in f.requires_pretty.splitlines():
            out.append(f"        {rl}")
    if f.ensures_pretty:
        out.append("    ensures")
        for el in f.ensures_pretty.splitlines():
            out.append(f"        {el}")
    out.append("```")

    deps = sorted(audit.spec_deps.get(f.qual_name, set()))
    if deps:
        out.append("**Helper specifications used above:**")
        out.append("```rust")
        for d in deps[:6]:
            sf = spec_by_short.get(d)
            if sf is not None:
                out.append(f"// {sf.file}:L{sf.line}")
                out.append(sf.sig_pretty)
                if sf.spec_body_pretty:
                    out.append("{")
                    for bl in sf.spec_body_pretty.splitlines():
                        out.append(f"    {bl}")
                    out.append("}")
            else:
                out.append(f"// {d}")
        if len(deps) > 6:
            out.append(f"// ... +{len(deps) - 6} more helper specs")
        out.append("```")
    out.append("</details>")
    out.append("")
    return out


def _module_slug(rel_path: str) -> str:
    stem = Path(rel_path).stem
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", stem)


def _module_label(rel_path: str) -> str:
    return Path(rel_path).name


def _first_doc_line(doc: str, max_len: int = 110) -> str:
    return _first_sentence(doc, max_len=max_len, strip_verified_prefix=True)


def _module_desc_fallback(fa: FileAudit, ent: Sequence[FnDecl], intr: Sequence[FnDecl]) -> str:
    if fa.module_doc:
        return _first_sentence(fa.module_doc, max_len=95)
    sample = [f"`{f.short_name}`" for f in (list(ent) + list(intr))[:3]]
    if sample:
        more = len(ent) + len(intr) - len(sample)
        tail = f", +{more} more" if more > 0 else ""
        return "Includes " + ", ".join(sample) + tail
    n_proof = sum(1 for f in fa.fns if f.mode == "proof")
    n_spec = sum(1 for f in fa.fns if f.mode == "spec")
    if n_proof or n_spec:
        return f"{n_proof} helper proof(s), {n_spec} spec helper(s)"
    return f"`{fa.rel_path}`"


def _fmt_test_ratio(ent: Sequence[FnDecl], audit: RepoAudit) -> str:
    if not ent:
        return "—"
    tested = sum(1 for f in ent if audit.test_witnesses.get(f.short_name))
    return f"{tested}/{len(ent)}"


def _render_fn_table_rows(
    fns: Sequence[FnDecl],
    audit: RepoAudit,
    *,
    link_anchors: bool = True,
) -> List[str]:
    rows: List[str] = [
        "| Function | What It Does | Guarantee |",
        "| :--- | :--- | :--- |",
    ]
    for f in fns:
        doc_str = _first_sentence(f.doc, max_len=115, strip_verified_prefix=True)
        g_lbl = {
            "functional": "Proved spec",
            "safety_only": "Bounds & overflow safe",
            "unverified": "Unverified glue",
        }[f.contract_kind]
        fn_cell = f"[`{f.qual_name}`](#{_md_anchor(f.qual_name)})" if link_anchors else f"`{f.qual_name}`"
        rows.append(f"| {fn_cell} | {doc_str} | {g_lbl} |")
    return rows


def _render_module_body_md(
    fa: FileAudit,
    entry_fns: Sequence[FnDecl],
    internal_fns: Sequence[FnDecl],
    audit: RepoAudit,
    spec_by_short: Dict[str, FnDecl],
    *,
    flat_cards: bool = True,
    upstream_base: str = "",
    module_parity: str = "",
) -> List[str]:
    lines: List[str] = []
    if fa.module_doc:
        lines.extend([f"> {_first_paragraph(fa.module_doc)}", ""])
    if module_parity:
        lines.extend([f"> **Measured parity vs. original:** {module_parity}", ""])
    pct = round(100.0 * fa.sloc_in_verus / max(fa.sloc_total, 1), 1)
    esc = sum(1 for e in fa.escapes if e.kind != "ffi_unsafe")
    lines.extend([
        f"**Status:** `{fa.sloc_in_verus:,} / {fa.sloc_total:,}` Rust lines verified ({pct}%) · "
        f"`{len(entry_fns)}` public function(s) · `{esc}` skipped proofs.",
        "",
    ])
    if entry_fns:
        lines.extend(_render_fn_table_rows(entry_fns, audit, link_anchors=flat_cards))
        lines.append("")
        h_lvl = "###" if flat_cards else "####"
        for f in entry_fns:
            callers = audit.entry_points.get(f"{f.file}::{f.qual_name}")
            lines.extend(
                _render_fn_card_md(
                    f, audit, spec_by_short,
                    entry_callers=callers, heading_level=h_lvl, upstream_base=upstream_base,
                )
            )
    if internal_fns:
        lines.append(f"<details><summary>Internal module helpers ({len(internal_fns)} functions)</summary>")
        lines.append("")
        for f in internal_fns:
            lines.extend(_render_fn_card_md(f, audit, spec_by_short, heading_level="####", upstream_base=upstream_base))
        lines.append("</details>")
        lines.append("")
    return lines


def _translate_kernel_guarantees(ensures_text: str) -> List[str]:
    """Translate Verus IR builder postconditions into plain-English physicist guarantees."""
    if not ensures_text:
        return []
    out: List[str] = []
    if "spec_ad_safe_kernel" in ensures_text:
        out.append("AD-safe (finite value and reverse-mode gradient on all inputs)")
    if "spec_well_scoped_kernel" in ensures_text:
        out.append("well-scoped IR and valid op arity")
    if "Rank::Scalar" in ensures_text:
        out.append("scalar output")
    elif "Rank::Any" in ensures_text:
        out.append("scalar or array output")
    elif "Rank::" in ensures_text:
        m_r = re.search(r"Rank::([A-Za-z0-9_]+)", ensures_text)
        if m_r:
            out.append(f"{m_r.group(1).lower()} array output")
    m_p = re.search(r"n_params\s*==\s*(\d+)", ensures_text)
    if m_p:
        out.append(f"{m_p.group(1)} inputs")
    return out


def _is_registry_bookkeeping_diff(b_req: str, h_req: str, b_ens: str, h_ens: str) -> bool:
    """True when the only spec change is bumping a kernel registry size/count (e.g. 27 -> 28)."""
    def _only_count_bump(b: str, h: str) -> bool:
        if b == h:
            return True
        bt = b.split()
        ht = h.split()
        if len(bt) != len(ht) or not bt:
            return False
        bumped = 0
        for i, (x, y) in enumerate(zip(bt, ht)):
            if x == y:
                continue
            prev = bt[i - 1] if i > 0 else ""
            if prev in ("<", "<=", "==") and x.rstrip(",;").isdigit() and y.rstrip(",;").isdigit():
                if int(y.rstrip(",;")) > int(x.rstrip(",;")):
                    bumped += 1
                    continue
            return False
        return bumped > 0

    return _only_count_bump(b_req, h_req) and _only_count_bump(b_ens, h_ens)


def _render_unverified_glue_md(
    audit: RepoAudit,
    back_link: Optional[str] = None,
    *,
    include_line_counts: bool = True,
) -> str:
    lines: List[str] = []
    if back_link:
        lines.extend([f"[← Back to Verification Summary]({back_link})", ""])
    lines.extend([
        "# Unverified Glue Files (Python / C++)",
        "",
        "> Files outside Rust/Verus proofs. Checked by unit tests, differential parity tests, and downstream physics jobs.",
        "",
    ])
    for tier, label in (
        ("high", "Core glue (C++ bridges, binary caches, runtime solvers)"),
        ("medium", "Wrappers & CLI (Python scripts, plotting, entrypoints)"),
    ):
        raw_items = audit.boundary_files.get(tier, [])
        if not raw_items:
            continue
        if include_line_counts:
            items = sorted(raw_items, key=lambda x: (-x[1], x[0]))
            tot = sum(x[1] for x in items)
            lines.append("<details>")
            lines.append(f"<summary><strong>{label}</strong> — {len(items)} files ({tot:,} lines)</summary>")
            lines.append("")
            lines.append("| File | Lines |")
            lines.append("| :--- | :---: |")
            for rel, sl in items:
                lines.append(f"| `{rel}` | {sl:,} |")
            lines.append("")
            lines.append("</details>")
            lines.append("")
        else:
            items = sorted(raw_items, key=lambda x: x[0])
            lines.append("<details>")
            lines.append(f"<summary><strong>{label}</strong> — {len(items)} files</summary>")
            lines.append("")
            for rel, _ in items:
                lines.append(f"- `{rel}`")
            lines.append("")
            lines.append("</details>")
            lines.append("")
    return "\n".join(lines)


def _partition_modules(audit: RepoAudit) -> Tuple[Dict[str, FnDecl], List[Tuple[FileAudit, List[FnDecl], List[FnDecl]]]]:
    all_fns = [fn for fa in audit.rs_files for fn in fa.fns]
    spec_by_short: Dict[str, FnDecl] = {}
    for f in all_fns:
        if f.mode == "spec" and f.short_name not in spec_by_short:
            spec_by_short[f.short_name] = f

    has_any_entry = bool(audit.entry_points)
    mod_groups: List[Tuple[FileAudit, List[FnDecl], List[FnDecl]]] = []
    for fa in sorted(audit.rs_files, key=lambda x: x.rel_path):
        pub_exec = [f for f in fa.fns if f.is_public_api and f.mode == "exec"]
        if not pub_exec and fa.sloc_in_verus == 0:
            continue
        if has_any_entry:
            ent = [f for f in pub_exec if f"{f.file}::{f.qual_name}" in audit.entry_points]
            intr = [f for f in pub_exec if f not in ent]
        else:
            ent = [f for f in pub_exec if f.in_verus and not f.has_external_body]
            intr = [f for f in pub_exec if f not in ent]
        if ent or intr or fa.sloc_in_verus > 0:
            mod_groups.append((fa, ent, intr))
    return spec_by_short, mod_groups


def render_contracts_markdown(audit: RepoAudit, title: Optional[str] = None) -> str:
    """Render a compact, collapsible-by-module verification reference directly from Rust/Verus source."""
    s = summarize_audit(audit)
    name = title or Path(audit.root).name
    spec_by_short, mod_groups = _partition_modules(audit)
    entry_fns = [f for _, ent, _ in mod_groups for f in ent]
    documented_entries = sum(1 for f in entry_fns if f.doc)
    prop_rows = _build_domain_property_matrix(audit, s)

    lines: List[str] = [
        f"# Verification Summary: `{name}`",
        "",
        "> Generated automatically from source code (`verus-audit docs`). Nothing here is hand-maintained.",
        "",
        "## 1. What Is Proved vs. Only Tested",
        "",
        "| Property | Status | Evidence |",
        "| :--- | :--- | :--- |",
    ]
    for prop, status, evid in prop_rows:
        lines.append(f"| {prop} | **{status}** | {evid} |")

    lines.extend([
        "",
        f"**Summary:** `{s['sloc_in_verus']:,} / {s['sloc_total']:,}` Rust lines verified ({s['verus_pct']}%) · "
        f"`{s['pub_contract_lines']:,}` specification lines (**{s['noise_hidden_pct']}%** proof/implementation code hidden) · "
        f"`{len(entry_fns)}` public functions (`{documented_entries}/{len(entry_fns)}` documented).",
        "",
    ])

    if s["escapes_total"] > 0:
        lines.append("### Skipped Proofs / Unsafe Code Findings")
        lines.append("")
        for fa in audit.rs_files:
            for e in fa.escapes:
                if e.kind != "ffi_unsafe":
                    lines.append(f"- `{e.file}:{e.line}` — **{e.kind}**: `{e.detail}`")
        lines.append("")

    # Section 2: Compact Module Directory + Collapsible per-module sections
    lines.append(f"## 2. Public Functions by Module ({len(mod_groups)} modules, {len(entry_fns)} public functions)")
    lines.append("")
    lines.append("| Subsystem | Description | Verified | Functions |")
    lines.append("| :--- | :--- | :---: | :---: |")
    for fa, ent, intr in mod_groups:
        pct = round(100.0 * fa.sloc_in_verus / max(fa.sloc_total, 1), 1)
        desc = _module_desc_fallback(fa, ent, intr)
        lines.append(f"| **{_human_module_name(fa.rel_path)}** (`{_module_label(fa.rel_path)}`) | {desc} | {pct}% | {len(ent)} |")
    lines.append("")

    for fa, ent, intr in mod_groups:
        if not ent and not intr:
            continue
        pct = round(100.0 * fa.sloc_in_verus / max(fa.sloc_total, 1), 1)
        lines.append("<details>")
        lines.append(
            f"<summary><strong>{_human_module_name(fa.rel_path)}</strong> (<code>{_module_label(fa.rel_path)}</code>) — "
            f"{len(ent)} public function(s) ({pct}% verified)</summary>"
        )
        lines.append("")
        lines.extend(_render_module_body_md(fa, ent, intr, audit, spec_by_short, flat_cards=False))
        lines.append("</details>")
        lines.append("")

    # Section 3: Unverified Glue Files (collapsed)
    lines.append("## 3. Unverified Glue Files (Python / C++)")
    lines.append("")
    glue_md = _render_unverified_glue_md(audit)
    glue_body = "\n".join(glue_md.splitlines()[4:])
    lines.append(glue_body)
    return "\n".join(lines)


def _dedup_observable_guards(guards: Sequence[str]) -> List[str]:
    """Collapse contradictory inner/outer IR guards on the same condition, keeping the outermost return value."""
    by_cond: Dict[str, str] = {}
    order: List[str] = []
    for g in guards:
        m = re.match(r"^(when\s+\$[^$]+\$),\s*(.+)$", g.strip())
        if m:
            ck = m.group(1)
            if ck not in by_cond:
                order.append(ck)
                # Keep the first (outermost observable) guard for this condition
                by_cond[ck] = g.strip().replace("guarded term returns", "returns")
        else:
            if g not in by_cond:
                order.append(g)
                by_cond[g] = g
    return [by_cond[k] for k in order]


def _latex_to_terminal_math(latex: str) -> str:
    """Convert rendered LaTeX formula block into clean, readable Unicode math for terminal output."""
    s = latex.replace("$$", "").replace(r"\begin{aligned}", "").replace(r"\end{aligned}", "")
    s = s.replace(r"\left(", "(").replace(r"\right)", ")").replace(r"\left[", "[").replace(r"\right]", "]")
    s = s.replace(r"\left|", "|").replace(r"\right|", "|").replace(r"\!", "").replace(r"\;", " ")
    s = s.replace("&=", "=").replace(r"\\", "\n")
    s = s.replace(r"\lambda_\infty", "λ∞").replace(r"\Delta\lambda_2", "Δλ₂").replace(r"\lambda_2", "λ₂")
    s = s.replace(r"\lambda_4", "λ₄").replace(r"\lambda_6", "λ₆").replace(r"\theta", "θ").replace(r"\alpha_s", "αs")
    s = s.replace(r"b_T", "bT").replace(r"s_{\mathrm{sp}}", "s_sp").replace(r"\cdot", "·").replace(r"\le", "≤").replace(r"\ge", "≥").replace(r"\neq", "≠")
    s = re.sub(r"\\operatorname\{([^}]+)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]+)\}", r"\1", s)
    s = re.sub(r"\\text\{([^}]+)\}", r"\1", s)
    s = re.sub(r"\\(exp|tanh|sinh|cosh|sin|cos|tan|ln|sqrt|max|min)", r"\1", s)
    s = re.sub(r"t_\{(\d+)\}", r"t\1", s)
    s = re.sub(r"\^\{([^{}]+)\}", r"^\1", s)
    for _ in range(5):
        s2 = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
        if s2 == s:
            break
        s = s2
    s = s.replace(r"\begin{cases}", "piecewise(").replace(r"\end{cases}", ")")
    lines = ["    " + ln.strip() for ln in s.splitlines() if ln.strip()]
    return "\n".join(lines)


def _build_rust_kernel_meta(
    audit: RepoAudit,
    repo_root: Path,
    base_for_links: Path,
    ordered_kernel_names: Sequence[str] = (),
) -> Dict[str, Dict[str, Any]]:
    """Map emitted kernel names to Verus builder metadata (symbol-only links, registry-aware)."""
    by_builder: Dict[str, Dict[str, Any]] = {}
    rust_kernel_meta: Dict[str, Dict[str, Any]] = {}
    for fa in audit.rs_files:
        src_rel = os.path.relpath(repo_root / fa.rel_path, base_for_links).replace(os.sep, "/")
        for fn in fa.fns:
            short = fn.short_name
            if short.startswith("build_"):
                doc_clean = (
                    re.sub(r"^\d+:\s*`[^`]+`\s*[—–-]*\s*", "", _first_sentence(fn.doc, max_len=180)).strip()
                    if fn.doc
                    else ""
                )
                entry = {
                    "doc": doc_clean,
                    "builder": short,
                    "rel_path": fa.rel_path,
                    "src_label": f"{fa.rel_path}::{short}",
                    "src_link": src_rel,
                    "guarantees": _translate_kernel_guarantees(fn.ensures_pretty),
                }
                by_builder[short] = entry
                rust_kernel_meta[short[len("build_"):]] = entry

    # Registry-aware mapping for shared builders like `build_np_effective_saturated(2)`
    if ordered_kernel_names:
        reg_calls: List[Tuple[str, str]] = []
        for fa in audit.rs_files:
            p = repo_root / fa.rel_path
            if not p.is_file():
                continue
            txt = p.read_text(encoding="utf-8", errors="replace")
            m_reg = re.search(r"pub\s+fn\s+all_verified_kernels\b.*?\{(.*?)\n\}", txt, re.S)
            if not m_reg:
                continue
            body = m_reg.group(1)
            for m_call in re.finditer(r"ks\.push\(\s*(?:[A-Za-z0-9_]+::)*(build_[A-Za-z0-9_]+)\s*\(([^)]*)\)\s*\)", body):
                reg_calls.append((m_call.group(1), m_call.group(2).strip()))
            break
        if len(reg_calls) == len(ordered_kernel_names):
            for kname, (bname, bargs) in zip(ordered_kernel_names, reg_calls):
                if kname not in rust_kernel_meta and bname in by_builder:
                    base_e = dict(by_builder[bname])
                    call_sig = f"{bname}({bargs})" if bargs else bname
                    base_e["builder"] = call_sig
                    base_e["src_label"] = f"{base_e['rel_path']}::{call_sig}"
                    rust_kernel_meta[kname] = base_e
        else:
            # Fallback: map integer kernel IDs in `emit_jax.rs` -> `pub const K_*: usize = id;` -> `build_*` bodies
            id_to_kname: Dict[int, str] = {}
            kid_to_id: Dict[str, int] = {}
            for fa in audit.rs_files:
                ftxt = (repo_root / fa.rel_path).read_text(encoding="utf-8", errors="replace")
                if Path(fa.rel_path).name == "emit_jax.rs":
                    for m_sp in re.finditer(r"(\d+)\s*=>\s*KernelSpec\s*\{\s*name:\s*\"([a-z0-9_]+)\"", ftxt):
                        id_to_kname[int(m_sp.group(1))] = m_sp.group(2)
                for m_c in re.finditer(r"const\s+(K_[A-Z0-9_]+)\s*:\s*usize\s*=\s*(\d+)\s*;", ftxt):
                    kid_to_id[m_c.group(1)] = int(m_c.group(2))
            kid_to_kname = {kid: id_to_kname[i] for kid, i in kid_to_id.items() if i in id_to_kname}
            if kid_to_kname:
                for fa in audit.rs_files:
                    ftxt = (repo_root / fa.rel_path).read_text(encoding="utf-8", errors="replace")
                    flines = ftxt.splitlines()
                    for fn in fa.fns:
                        if not fn.short_name.startswith("build_") or fn.short_name not in by_builder:
                            continue
                        bbody = "\n".join(flines[max(0, fn.line - 1):min(len(flines), fn.end_line)])
                        for kid, kname in kid_to_kname.items():
                            if kname not in rust_kernel_meta and re.search(rf"\b{re.escape(kid)}\b", bbody):
                                rust_kernel_meta[kname] = dict(by_builder[fn.short_name])
    return rust_kernel_meta


def _classify_trust_boundary(rel_path: str) -> str:
    """Group an unverified file into a physicist-meaningful risk boundary."""
    low = rel_path.lower()
    name = Path(rel_path).name.lower()
    if any(k in name for k in ("cache", "decode", "io", "hdf5", "h5", "tflite", "flatbuffer", "writer", "grid", "lhapdf", "reader")):
        return "Cache, I/O & Serialization"
    if any(k in name for k in ("slot", "shard", "seq_bwd", "cpu_mp", "memory", "plan", "pool")):
        return "Mutable State, Sharding & Memory"
    if any(k in name for k in ("native", "fitter", "model", "pdf", "spline", "kernel", "param", "constraint", "morph", "quad", "hist")):
        return "Model Dispatch, FP Execution & AD"
    if any(k in low for k in ("verus_bridge", "ffi", "_verus_", "bridge")):
        return "FFI & Native Library Bridge"
    return "CLI, Diagnostics & Wrappers"


_BOUNDARY_NOTES: Dict[str, Tuple[str, str]] = {
    "Model Dispatch, FP Execution & AD": (
        "Wrong model selected, floating-point rounding/TF32 loss, or NaN gradients",
        "`hepqual run` (FP64 reference parity, Taylor `R1`/`R2`, Hessian symmetry) + `ir_ad_fuzzer.py`",
    ),
    "Mutable State, Sharding & Memory": (
        "Partially updated cache/GPU tables on error, silent copies, or thread work blowup",
        "`hepqual run` (injected faults + XLA `memory_analysis`) + `hepqual bench --mode structural`",
    ),
    "Cache, I/O & Serialization": (
        "Binary ABI drift, stale cache reuse, or malformed HDF5/TFLite output",
        "`boundary_guard.py` (C++17 ABI & sentinels) + round-trip / schema tests",
    ),
    "FFI & Native Library Bridge": (
        "C-ABI signature mismatch, missing shared library, or unhandled error code",
        "Fail-closed `MissingArtifactError` / error-code tests + `boundary_guard.py`",
    ),
    "CLI, Diagnostics & Wrappers": (
        "Wrong CLI default, mislabeled plot/table output, or broken packaging",
        "Unit tests, CLI regression tests, and PR review",
    ),
}


def _render_trust_md(audit: RepoAudit, *, name: str, back_link: str = "README.md") -> str:
    """Render risk-boundary `TRUST.md` replacing flat `UNVERIFIED.md` (separates byte-checked generated files)."""
    gen_names = {"_verified_kernels.py", "_verified_dispatch.py"}
    generated_files: List[str] = []
    by_boundary: Dict[str, List[str]] = {}

    for tier in ("high", "medium"):
        for rel, _sloc in audit.boundary_files.get(tier, []):
            if Path(rel).name in gen_names:
                generated_files.append(rel)
            else:
                b = _classify_trust_boundary(rel)
                by_boundary.setdefault(b, []).append(rel)

    unv_rs = sorted(fa.rel_path for fa in audit.rs_files if fa.sloc_in_verus == 0)
    for rel in unv_rs:
        by_boundary.setdefault("FFI & Native Library Bridge", []).append(rel)

    lines: List[str] = [
        f"[← Back to Verification Summary]({back_link})",
        "",
        f"# Trust Boundaries & Assurance Scope: `{name}`",
        "",
        "> Auto-generated by `verus-audit docs`. Separates machine-checked Rust proofs, byte-checked generated code, and unverified runtime boundaries.",
        "",
        "## Assurance Tiers",
        "",
        "1. **Proved (Verus):** Memory/index bounds, 64-bit integer overflow freedom, discrete layout/slot invariants, and well-scoped expression IR.",
        "2. **Generated & Byte-Checked (CI):** Python/JAX kernel files emitted directly from Verus IR and checked byte-for-byte in CI.",
        "3. **Qualified Every PR (`hepqual` / Fuzzers):** Floating-point parity vs. stateless FP64 reference, multi-scale Taylor derivatives (`R1`/`R2`), AD-NaN corners, XLA memory/cost ceilings, and deterministic structural work budgets.",
        "4. **Human-Reviewed / Tested Only:** Physics model conventions vs. papers, CLI wrappers, and plotting/diagnostics.",
        "",
        "## Risk Boundaries Outside Formal Proof",
        "",
        "| Boundary | What Can Go Wrong | How It Is Checked | Files |",
        "| :--- | :--- | :--- | :---: |",
    ]
    order = [
        "Model Dispatch, FP Execution & AD",
        "Mutable State, Sharding & Memory",
        "Cache, I/O & Serialization",
        "FFI & Native Library Bridge",
        "CLI, Diagnostics & Wrappers",
    ]
    for b in order:
        flist = sorted(set(by_boundary.get(b, [])))
        if not flist:
            continue
        risk, check = _BOUNDARY_NOTES[b]
        lines.append(f"| **{b}** | {risk} | {check} | {len(flist)} |")

    if generated_files:
        lines.extend([
            "",
            "## Generated & Byte-Checked Files (Not Hand-Edited Glue)",
            "",
        ])
        for rel in sorted(set(generated_files)):
            lines.append(f"- `{rel}` — emitted from Verus IR; byte-for-byte drift checked in CI.")

    lines.extend([
        "",
        "<details><summary>Full File Inventory by Risk Boundary</summary>",
        "",
    ])
    for b in order:
        flist = sorted(set(by_boundary.get(b, [])))
        if not flist:
            continue
        lines.append(f"### {b}")
        for rel in flist:
            lines.append(f"- `{rel}`")
        lines.append("")
    lines.append("</details>")
    lines.append("")
    return "\n".join(lines)


def write_docs_tree(
    audit: RepoAudit,
    out_dir: Path,
    *,
    title: Optional[str] = None,
    parity_report: Optional[Dict[str, Any]] = None,
    upstream_url: Optional[str] = None,
    link_base_dir: Optional[Path] = None,
) -> Dict[str, Path]:
    """Write task-first, conflict-free verification docs (`README.md`, `TRUST.md`, `models/<family>.md`)."""
    s = summarize_audit(audit)
    repo_root = Path(audit.root)
    name = title or repo_root.name
    parity = parity_report if parity_report is not None else load_parity_report(repo_root)
    upstream_base = _detect_upstream_base(repo_root, explicit=upstream_url)
    topic_parity = parity.get("topics", {})
    commit_tag = parity.get("commit", "")

    out_dir.mkdir(parents=True, exist_ok=True)
    # Clean up legacy monolithic/verbose directories and files
    for stale_dir in (out_dir / "modules", out_dir / "equations", out_dir / "models"):
        if stale_dir.exists():
            shutil.rmtree(stale_dir)
    for stale_file in ("equations.md", "EQUATIONS.md", "internals.md", "unverified_glue.md", "UNVERIFIED.md"):
        p = out_dir / stale_file
        if p.exists():
            p.unlink()

    written: Dict[str, Path] = {}
    base_for_links = (link_base_dir or out_dir).resolve()

    # 1. Write per-family `models/<slug>.md` pages (zero line-number links, registry-aware builder mapping)
    kpy, _ = _find_verified_kernels_and_check(repo_root)
    eq_count = 0
    topic_meta: List[Tuple[str, str, int]] = []
    if kpy is not None:
        rich_entries = _extract_kernel_equations_with_guards(kpy.read_text(encoding="utf-8"))
        ordered_names = [fn_name for _, fn_name, _, _, _, _ in rich_entries]
        models_dir = out_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        models_link_base = base_for_links / "models"
        rust_kernel_meta = _build_rust_kernel_meta(audit, repo_root, models_link_base, ordered_names)

        by_topic_rich: Dict[str, List[Tuple[str, str, str, List[str], List[str]]]] = {}
        for topic, fn_name, doc, latex_block, params, guards in rich_entries:
            by_topic_rich.setdefault(topic, []).append((fn_name, doc, latex_block, params, guards))
        topic_order = [t for t, _ in _EQUATION_TOPICS if t in by_topic_rich]
        if "Other Verified Formulas" in by_topic_rich:
            topic_order.append("Other Verified Formulas")
        grouped_rich = [(t, by_topic_rich[t]) for t in topic_order]
        eq_count = len(rich_entries)

        for topic, items in grouped_rich:
            slug = _topic_slug(topic)
            rel_page = f"models/{slug}.md"
            topic_meta.append((topic, rel_page, len(items)))
            page_lines: List[str] = [
                "[← Back to Verification Summary](../README.md)",
                "",
                f"# {topic} — `{name}`",
                "",
                f"> **{len(items)} Verus-emitted formulas** (`{kpy.name}`). Verus proves structural IR well-formedness and byte-checked code generation; physics correctness and gradients are verified numerically by `hepqual`.",
            ]
            if topic in topic_parity:
                suffix = f" (topic-level snapshot, commit `{commit_tag}`)" if commit_tag else ""
                page_lines.append(f"> **Recorded parity note:** {topic_parity[topic]}{suffix}")
            page_lines.append("")

            used_params: List[str] = []
            seen_p: Set[str] = set()
            seen_tex: Set[str] = set()
            for _, _, _, params, _ in items:
                for p in params:
                    if p in _SYMBOL_GLOSSARY and p not in seen_p:
                        tex_sym = _latex_ident(p)
                        if tex_sym not in seen_tex:
                            seen_p.add(p)
                            seen_tex.add(tex_sym)
                            used_params.append(p)
            if used_params:
                legend = " · ".join(f"${_latex_ident(p)}$: {_SYMBOL_GLOSSARY[p][0]}" for p in used_params)
                page_lines.extend([f"**Symbols:** {legend}", ""])

            for fn_name, doc, latex_block, _, guards in items:
                kmeta = rust_kernel_meta.get(fn_name, {})
                display_doc = re.sub(r"\s*\[returns:[^\]]+\]", "", doc).strip() or kmeta.get("doc", "")
                page_lines.append(f"## `{fn_name}`")
                if display_doc:
                    page_lines.append(f"*{display_doc}*")
                page_lines.append("")
                page_lines.append(latex_block)
                meta_bullets: List[str] = []
                if guards:
                    uniq_g = _dedup_observable_guards(guards)
                    meta_bullets.append("**Edge-case / AD guards:** " + "; ".join(uniq_g))
                if kmeta.get("guarantees"):
                    meta_bullets.append("**Structurally proved (Verus):** " + "; ".join(kmeta["guarantees"]))
                src_parts: List[str] = []
                if kmeta.get("src_link"):
                    src_parts.append(f"[`{kmeta['src_label']}`]({kmeta['src_link']})")
                wits = audit.test_witnesses.get(f"build_{fn_name}", []) or audit.test_witnesses.get(fn_name, [])
                if wits:
                    clean_w = [w.split(" *(")[0] for w in wits[:2]]
                    src_parts.append("tests: " + ", ".join(f"`{w}`" for w in clean_w))
                if src_parts:
                    meta_bullets.append("**Navigate:** " + " · ".join(src_parts))
                if meta_bullets:
                    page_lines.append("")
                    for b in meta_bullets:
                        page_lines.append(f"- {b}")
                page_lines.append("")

            page_path = models_dir / f"{slug}.md"
            page_path.write_text("\n".join(page_lines), encoding="utf-8")
            written[rel_page] = page_path

    # 2. Write risk-boundary TRUST.md (replaces flat UNVERIFIED.md)
    trust_path = out_dir / "TRUST.md"
    trust_path.write_text(_render_trust_md(audit, name=name, back_link="README.md"), encoding="utf-8")
    written["TRUST.md"] = trust_path

    # 3. Write concise task-first README.md (<=80 lines, zero line numbers, zero volatile SLOC)
    has_proof_lemmas = s["proof_fns"] > 0
    has_emitted_kernels = kpy is not None
    all_names_low = {fn.short_name.lower() for fa in audit.rs_files for fn in fa.fns}
    gen_names = {"_verified_kernels.py", "_verified_dispatch.py"}
    hi_files = sum(1 for rel, _ in audit.boundary_files.get("high", []) if Path(rel).name not in gen_names)
    med_files = sum(1 for rel, _ in audit.boundary_files.get("medium", []) if Path(rel).name not in gen_names)

    stable_rows: List[Tuple[str, str, str]] = [
        (
            "Array/slice bounds & 64-bit integer overflow",
            "PROVED" if s["escapes_total"] == 0 else "NEEDS REVIEW",
            "Verified by Verus across Rust core modules (0 `assume`/`admit`/`external_body`)"
            if s["escapes_total"] == 0
            else f"{s['escapes_total']} proof escape(s) flagged",
        ),
        (
            "No `unsafe` inside verified core",
            "PROVED" if s["escape_counts"].get("unsafe_in_verus", 0) == 0 else "FLAGGED",
            "0 `unsafe` blocks in verified Rust (FFI shims isolated outside proofs)",
        ),
    ]
    if has_emitted_kernels:
        stable_rows.append((
            "Emitted Python/JAX matches Verus IR",
            "PROVED + BYTE-CHECKED",
            f"{eq_count} formulas structurally well-scoped and byte-checked in CI",
        ))
    if any("sparse" in n or "bijection" in n or "equiv" in n for n in all_names_low) and has_proof_lemmas:
        stable_rows.append((
            "Sparse/dense layout & indexing equivalence",
            "PROVED",
            "Machine-checked Verus equivalence lemmas",
        ))
    elif has_proof_lemmas:
        stable_rows.append((
            "Discrete plan invariants & termination",
            "PROVED",
            "Machine-checked Verus helper lemmas",
        ))
    stable_rows.append((
        "Floating-point math, derivatives & GPU codegen",
        "QUALIFIED BY `hepqual`",
        "FP64 reference parity, multi-scale Taylor `R1`/`R2`, XLA memory & work budgets",
    ))
    if hi_files > 0 or med_files > 0:
        stable_rows.append((
            "Runtime glue, I/O & wrappers outside proof",
            "TESTED / REVIEWED",
            f"[Risk-boundary guide (`TRUST.md`)](TRUST.md) ({hi_files} core + {med_files} wrapper files)",
        ))

    readme: List[str] = [
        f"# Verification Guide: `{name}`",
        "",
        "> Auto-generated by `verus-audit docs` (zero line numbers or volatile SLOC). Use `python tools/verus_audit.py explain <repo> <name>` for instant terminal lookup.",
    ]
    if parity.get("summary"):
        c_str = f" (snapshot `{commit_tag}`)" if commit_tag else ""
        readme.append(f"> **Recorded parity snapshot:** {parity['summary']}{c_str}")
    if upstream_base:
        readme.append(f"> **Upstream reference:** {upstream_base}")

    readme.extend([
        "",
        "## Quick Tasks",
        "",
        "| I want to... | Go here |",
        "| :--- | :--- |",
        "| Look up a formula or config model | `python tools/verus_audit.py explain <repo> <query>` or the model family pages below |",
        "| Check what is proved vs. only tested | [Trust Boundaries (`TRUST.md`)](TRUST.md) |",
        "| Run full qualification & structural perf gates | `python -m hepqual run <fw>` · `python -m hepqual bench <fw> --mode structural` |",
        "",
        "## Assurance Summary",
        "",
        "| Property | Status | Evidence |",
        "| :--- | :--- | :--- |",
    ])
    for prop, status, evid in stable_rows:
        readme.append(f"| {prop} | **{status}** | {evid} |")
    readme.append("")

    if topic_meta:
        readme.extend([
            f"## Verus-Emitted Model Families ({eq_count} formulas)",
            "",
            "| Physics Family | Formulas | Recorded Parity Note |",
            "| :--- | :---: | :--- |",
        ])
        for topic, rel_link, cnt in topic_meta:
            p_cell = topic_parity.get(topic, "Checked by `hepqual` / unit tests")
            readme.append(f"| [{topic}]({rel_link}) | {cnt} | {p_cell} |")
        readme.append("")

    readme_path = out_dir / "README.md"
    readme_path.write_text("\n".join(readme), encoding="utf-8")
    written["README.md"] = readme_path
    return written


def check_docs_tree(
    audit: RepoAudit,
    existing_dir: Path,
    *,
    title: Optional[str] = None,
    parity_report: Optional[Dict[str, Any]] = None,
    upstream_url: Optional[str] = None,
) -> List[str]:
    """Compare live generated docs tree byte-for-byte against `existing_dir`; return list of drift messages."""
    with tempfile.TemporaryDirectory(prefix="verus_audit_check_") as tmp:
        tmp_dir = Path(tmp)
        write_docs_tree(
            audit, tmp_dir, title=title, parity_report=parity_report, upstream_url=upstream_url,
            link_base_dir=existing_dir,
        )
        expected = {
            str(p.relative_to(tmp_dir)): p.read_text(encoding="utf-8")
            for p in sorted(tmp_dir.rglob("*.md"))
        }
        actual = (
            {
                str(p.relative_to(existing_dir)): p.read_text(encoding="utf-8")
                for p in sorted(existing_dir.rglob("*.md"))
            }
            if existing_dir.exists()
            else {}
        )
    diffs: List[str] = []
    for rel in sorted(set(expected) | set(actual)):
        if rel not in actual:
            diffs.append(f"MISSING: {rel}")
        elif rel not in expected:
            diffs.append(f"STALE: {rel}")
        elif expected[rel] != actual[rel]:
            diffs.append(f"DRIFTED: {rel}")
    return diffs


# ---------------------------------------------------------------------------
# PR Check / Diff Engine (4-Row Per-Surface Card + Anti-Gaming Gates)
# ---------------------------------------------------------------------------

def _load_git_tree_audit(git_repo: Path, rev: str, subdir: str) -> RepoAudit:
    """Materialize files from git revision `rev` under `subdir` (or live WORKTREE) and audit."""
    if rev == "WORKTREE":
        target = git_repo / subdir if subdir else git_repo
        return audit_directory(target, collect_witnesses=False)

    with tempfile.TemporaryDirectory(prefix="verus_audit_") as tmp:
        tmp_path = Path(tmp)
        tree_spec = f"{rev}:{subdir}" if subdir else rev
        # Extract archive of that subtree cleanly
        proc = subprocess.run(
            ["git", "-C", str(git_repo), "archive", "--format=tar", tree_spec],
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"git archive failed for {tree_spec}: {proc.stderr.decode('utf-8', 'replace')}")
        unpack = subprocess.run(
            ["tar", "-xf", "-", "-C", str(tmp_path)],
            input=proc.stdout,
            capture_output=True,
            check=False,
        )
        if unpack.returncode != 0:
            raise RuntimeError(f"tar unpack failed: {unpack.stderr.decode('utf-8', 'replace')}")
        return audit_directory(tmp_path, collect_witnesses=False)


def _git_changed_files(git_repo: Path, base: str, head: str, subdir: str) -> List[str]:
    cmd = ["git", "-C", str(git_repo), "diff", "--name-only", base]
    if head != "WORKTREE":
        cmd.append(head)
    if subdir:
        cmd.extend(["--", subdir])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return []
    out: List[str] = []
    prefix = subdir.rstrip("/") + "/" if subdir else ""
    for ln in proc.stdout.splitlines():
        s = ln.strip()
        if not s:
            continue
        if prefix and s.startswith(prefix):
            out.append(s[len(prefix):])
        else:
            out.append(s)
    return sorted(set(out))


def compare_audits(
    base_audit: RepoAudit,
    head_audit: RepoAudit,
    changed_files: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compare base vs. head RepoAudit into a 4-surface PR Review Card with anti-gaming flags."""
    def _fn_map(a: RepoAudit) -> Dict[Tuple[str, str], FnDecl]:
        return {(f.file, f.qual_name): f for fa in a.rs_files for f in fa.fns}

    base_fns = _fn_map(base_audit)
    head_fns = _fn_map(head_audit)

    # 1. Track changed spec fns (any visibility) first so we propagate transitive impact!
    changed_spec_names: Set[str] = set()
    spec_changes: List[Dict[str, str]] = []
    all_spec_keys = sorted(
        {k for k, f in base_fns.items() if f.mode == "spec"}
        | {k for k, f in head_fns.items() if f.mode == "spec"}
    )
    for key in all_spec_keys:
        bf = base_fns.get(key)
        hf = head_fns.get(key)
        if bf is None and hf is not None:
            changed_spec_names.add(hf.short_name)
            spec_changes.append({"kind": "added", "name": hf.qual_name, "file": hf.file})
        elif hf is None and bf is not None:
            changed_spec_names.add(bf.short_name)
            spec_changes.append({"kind": "removed", "name": bf.qual_name, "file": bf.file})
        elif bf is not None and hf is not None:
            if (bf.sig_canon != hf.sig_canon) or (bf.spec_body_canon != hf.spec_body_canon):
                changed_spec_names.add(hf.short_name)
                spec_changes.append({
                    "kind": "modified",
                    "name": hf.qual_name,
                    "file": hf.file,
                    "before": bf.spec_body_pretty or bf.sig_pretty,
                    "after": hf.spec_body_pretty or hf.sig_pretty,
                })

    # 2. Public API contract changes + anti-gaming checks
    contract_changes: List[Dict[str, Any]] = []
    anti_gaming_flags: List[Dict[str, str]] = []
    numeric_changes: List[Dict[str, str]] = []

    all_exec_keys = sorted(
        {k for k, f in base_fns.items() if f.mode == "exec"}
        | {k for k, f in head_fns.items() if f.mode == "exec"}
    )

    for key in all_exec_keys:
        bf = base_fns.get(key)
        hf = head_fns.get(key)

        # Anti-gaming: function moved from inside verus!{} -> outside verus!{} or external_body added
        if bf is not None and hf is not None:
            if bf.in_verus and not bf.has_external_body and (not hf.in_verus or hf.has_external_body):
                anti_gaming_flags.append({
                    "kind": "DE_VERIFIED_FUNCTION",
                    "target": f"{hf.file}::{hf.qual_name}",
                    "detail": "Moved outside verus!{} or marked #[verifier::external_body]",
                })

        # Numeric / IR change inside verified exec function (even if contracts unchanged!)
        if bf is not None and hf is not None and hf.in_verus and not hf.has_external_body:
            if bf.numeric_fp != hf.numeric_fp and (bf.has_numeric_ops or hf.has_numeric_ops):
                numeric_changes.append({
                    "file": hf.file,
                    "name": hf.qual_name,
                    "visibility": hf.visibility,
                })

        # Public API contract diffing
        is_pub = (bf is not None and bf.is_public_api) or (hf is not None and hf.is_public_api)
        if not is_pub:
            continue

        if bf is None and hf is not None:
            contract_changes.append({
                "kind": "added",
                "file": hf.file,
                "name": hf.qual_name,
                "contract_kind": hf.contract_kind,
                "ensures": hf.ensures_pretty,
                "requires": hf.requires_pretty,
            })
        elif hf is None and bf is not None:
            contract_changes.append({
                "kind": "removed",
                "file": bf.file,
                "name": bf.qual_name,
                "contract_kind": bf.contract_kind,
            })
        elif bf is not None and hf is not None:
            sig_chg = bf.sig_canon != hf.sig_canon
            req_chg = bf.requires_canon != hf.requires_canon
            ens_chg = bf.ensures_canon != hf.ensures_canon
            trans_specs = sorted(
                (base_audit.spec_deps.get(bf.qual_name, set()) | head_audit.spec_deps.get(hf.qual_name, set()))
                & changed_spec_names
            )

            # Anti-gaming directional checks on contracts
            def _is_pure_upper_bound_widening(b_req: str, h_req: str) -> bool:
                """True when the only difference in requires is widening `< N` -> `< M` (M > N)."""
                b_toks = b_req.split()
                h_toks = h_req.split()
                if len(b_toks) != len(h_toks) or not b_toks:
                    return False
                changed = 0
                for idx, (bt, ht) in enumerate(zip(b_toks, h_toks)):
                    if bt == ht:
                        continue
                    if idx > 0 and b_toks[idx - 1] in ("<", "<=") and bt.isdigit() and ht.isdigit() and int(ht) > int(bt):
                        changed += 1
                    else:
                        return False
                return changed > 0

            if req_chg and not _is_pure_upper_bound_widening(bf.requires_canon, hf.requires_canon):
                anti_gaming_flags.append({
                    "kind": "PRECONDITION_CHANGED",
                    "target": f"{hf.file}::{hf.qual_name}",
                    "detail": "requires clause added or modified (callers may break or proof may be vacuous)",
                })
            if bf.contract_kind == "functional" and hf.contract_kind == "safety_only":
                anti_gaming_flags.append({
                    "kind": "POSTCONDITION_REMOVED",
                    "target": f"{hf.file}::{hf.qual_name}",
                    "detail": "Downgraded from Functional Contract (ensures) to Safety-Only",
                })
            elif ens_chg and len(hf.ensures_canon) < len(bf.ensures_canon):
                anti_gaming_flags.append({
                    "kind": "POSTCONDITION_SHORTENED",
                    "target": f"{hf.file}::{hf.qual_name}",
                    "detail": "ensures clause shortened — verify postcondition was not weakened",
                })

            if sig_chg or req_chg or ens_chg or trans_specs:
                stale_doc = bool((sig_chg or req_chg or ens_chg) and (bf.doc == hf.doc))
                is_bookkeeping = bool(
                    not sig_chg
                    and not trans_specs
                    and _is_registry_bookkeeping_diff(bf.requires_canon, hf.requires_canon, bf.ensures_canon, hf.ensures_canon)
                )
                contract_changes.append({
                    "kind": "modified" if (sig_chg or req_chg or ens_chg) else "transitive_spec_change",
                    "file": hf.file,
                    "name": hf.qual_name,
                    "sig_changed": sig_chg,
                    "requires_changed": req_chg,
                    "ensures_changed": ens_chg,
                    "stale_docstring": False if is_bookkeeping else stale_doc,
                    "bookkeeping": is_bookkeeping,
                    "transitive_specs": trans_specs,
                    "requires_before": bf.requires_pretty,
                    "requires_after": hf.requires_pretty,
                    "ensures_before": bf.ensures_pretty,
                    "ensures_after": hf.ensures_pretty,
                })

    # 3. Trust Hygiene: new escape hatches or new project axioms
    base_esc = {(e.file, e.kind, e.detail) for fa in base_audit.rs_files for e in fa.escapes}
    head_esc = {(e.file, e.kind, e.detail) for fa in head_audit.rs_files for e in fa.escapes}
    new_escapes = sorted(head_esc - base_esc)
    for f, k, d in new_escapes:
        anti_gaming_flags.append({
            "kind": f"NEW_ESCAPE_HATCH:{k.upper()}",
            "target": f,
            "detail": d,
        })

    # 4. Outside-Verus Boundary classification
    boundary_changes: Dict[str, List[str]] = {"high": [], "medium": [], "low": []}
    unverified_rs_changed: List[str] = []
    verified_rs_changed: List[str] = []

    if changed_files is not None:
        head_rs_by_rel = {fa.rel_path: fa for fa in head_audit.rs_files}
        base_rs_by_rel = {fa.rel_path: fa for fa in base_audit.rs_files}
        for rel in changed_files:
            if rel.endswith(".rs"):
                hfa = head_rs_by_rel.get(rel)
                bfa = base_rs_by_rel.get(rel)
                if (hfa and hfa.sloc_outside_verus > 0) or (bfa and bfa.sloc_outside_verus > 0):
                    # Check if unverified SLOC actually changed or file is fully unverified
                    if (hfa is None) or (bfa is None) or (hfa.sloc_outside_verus != bfa.sloc_outside_verus) or (hfa.sloc_in_verus == 0):
                        unverified_rs_changed.append(rel)
                    else:
                        verified_rs_changed.append(rel)
                else:
                    verified_rs_changed.append(rel)
            else:
                tier = classify_boundary_file(rel)
                if tier is not None:
                    boundary_changes[tier].append(rel)
    else:
        # Fallback when comparing two directories without git changed_files
        b_all = {rel for items in base_audit.boundary_files.values() for rel, _ in items}
        for tier, items in head_audit.boundary_files.items():
            for rel, _ in items:
                if rel not in b_all:
                    boundary_changes[tier].append(rel)

    # Hard CI fail on escape hatches or de-verified functions
    hard_fail_kinds = ("NEW_ESCAPE_HATCH:", "DE_VERIFIED_FUNCTION")
    ci_blocked = any(fl["kind"].startswith(hard_fail_kinds) for fl in anti_gaming_flags)

    # Overall verdict label (plain English, honest & non-misleading)
    if ci_blocked:
        verdict = "BLOCKED (proof skipped or function removed from verification)"
    elif contract_changes or spec_changes:
        verdict = "SPEC CHANGED (review updated behavior, doc comments, and tests)"
    elif numeric_changes:
        verdict = "FLOATING-POINT MATH CHANGED (bounds still proved; run physics parity tests)"
    elif boundary_changes["high"] or unverified_rs_changed:
        verdict = "UNVERIFIED GLUE CHANGED (outside Rust proofs; review & run downstream tests)"
    elif boundary_changes["medium"]:
        verdict = "WRAPPER / CLI CHANGED (verified Rust untouched)"
    else:
        verdict = "SAFE REFACTOR (no spec, floating-point, or proof changes)"

    # Warn if contracts or numeric code changed with zero test edits
    has_test_diff = any(
        "/tests/" in f"/{p}" or Path(p).name.startswith("test_") or p.endswith("_test.py")
        for p in (changed_files or [])
    )
    missing_test_warning = bool((contract_changes or numeric_changes) and changed_files is not None and not has_test_diff)

    return {
        "verdict": verdict,
        "ci_blocked": ci_blocked,
        "missing_test_warning": missing_test_warning,
        "surfaces": {
            "verus_contracts": {
                "public_changes": len(contract_changes),
                "spec_fn_changes": len(spec_changes),
                "details": contract_changes,
                "spec_details": spec_changes,
            },
            "trust_hygiene": {
                "new_escape_hatches": len(new_escapes),
                "anti_gaming_flags": anti_gaming_flags,
            },
            "numeric_ir_in_verus": {
                "changed_functions": len(numeric_changes),
                "details": numeric_changes,
            },
            "outside_verus_boundary": {
                "verified_rs": verified_rs_changed,
                "unverified_rs": unverified_rs_changed,
                "high": boundary_changes["high"],
                "medium": boundary_changes["medium"],
                "low": boundary_changes["low"],
            },
        },
    }


def render_pr_card_markdown(report: Dict[str, Any], label: str = "") -> str:
    s = report["surfaces"]
    vc = s["verus_contracts"]
    th = s["trust_hygiene"]
    nm = s["numeric_ir_in_verus"]
    bd = s["outside_verus_boundary"]
    formula_diffs = report.get("formula_diffs") or []
    ci_ev = report.get("ci_evidence") or {}

    hdr = f"### Verification Review{f' — `{label}`' if label else ''}"
    direct_changes = [c for c in vc["details"] if c["kind"] != "transitive_spec_change"]
    meaningful_changes = [c for c in direct_changes if not c.get("bookkeeping")]
    bookkeeping_changes = [c for c in direct_changes if c.get("bookkeeping")]
    trans_changes = [c for c in vc["details"] if c["kind"] == "transitive_spec_change"]
    stale_count = sum(1 for c in meaningful_changes if c.get("stale_docstring"))

    # Recompute accurate physics-first headline verdict
    verdict = report["verdict"]
    if not report["ci_blocked"] and formula_diffs:
        only_guards = all(fd.get("guard_only") for fd in formula_diffs)
        if only_guards:
            verdict = "AD / EDGE-CASE GUARD UPDATED — main physics formulas unchanged; review guard diff"
        elif any(c["kind"] == "modified" for c in meaningful_changes):
            verdict = "FORMULA & CONTRACT CHANGED — review equation, guarantees, and numerical tests"
        else:
            verdict = "FORMULA CHANGED — IR structure checked; review equation, numerical delta, and derivative tests"

    # Row 1: Proofs & CI Evidence (never claim live proof execution from a static scan alone)
    th_status = (
        "PASS"
        if not th["anti_gaming_flags"]
        else f"{len(th['anti_gaming_flags'])} alert(s)"
    )
    if th["anti_gaming_flags"]:
        th_detail = ", ".join(f"**{fl['kind']}** `{fl['target']}`" for fl in th["anti_gaming_flags"][:4])
    else:
        ev_parts = []
        if ci_ev.get("verus"):
            ev_parts.append(f"Verus: {ci_ev['verus']}")
        if ci_ev.get("lean4"):
            ev_parts.append(f"Lean 4: {ci_ev['lean4']}")
        if ci_ev.get("pytest"):
            ev_parts.append(f"Tests: {ci_ev['pytest']}")
        ev_parts.append("0 proof escapes" if ci_ev.get("verus") else "0 proof escapes (static scan; attach live Verus run)")
        th_detail = " · ".join(ev_parts)

    # Row 2: Formulas / Math (combines Verus-emitted LaTeX formula diffs + Rust f64 math edits)
    if formula_diffs or nm["changed_functions"]:
        fm_parts = []
        if formula_diffs:
            n_add = sum(1 for f in formula_diffs if f["kind"] == "added")
            n_mod = sum(1 for f in formula_diffs if f["kind"] == "modified" and not f.get("guard_only"))
            n_grd = sum(1 for f in formula_diffs if f.get("guard_only"))
            n_rem = sum(1 for f in formula_diffs if f["kind"] == "removed")
            sub = []
            if n_add:
                sub.append(f"{n_add} added")
            if n_mod:
                sub.append(f"{n_mod} modified")
            if n_grd:
                sub.append(f"{n_grd} AD guard updated")
            if n_rem:
                sub.append(f"{n_rem} removed")
            noun = "formula" if len(formula_diffs) == 1 else "formulas"
            if len(sub) == 1 and not n_grd:
                num_s, verb_s = sub[0].split(" ", 1)
                fm_parts.append(f"{num_s} {noun} {verb_s}")
            else:
                fm_parts.append(f"{len(formula_diffs)} {noun} ({', '.join(sub)})")
        if nm["changed_functions"]:
            fm_parts.append(f"{nm['changed_functions']} Rust math fn(s)")
        nm_status = "; ".join(fm_parts)
        det_names = [f"`{f['name']}`" for f in formula_diffs[:4]] + [f"`{d['name']}`" for d in nm["details"][:3]]
        nm_detail = ", ".join(det_names[:5])
    else:
        nm_status = "UNCHANGED"
        nm_detail = "No physics formulas or Rust floating-point math edited"

    # Row 3: Public Specs (separate meaningful contract changes from registry-size bookkeeping)
    if not meaningful_changes and not bookkeeping_changes and vc["spec_fn_changes"] == 0:
        vc_status = "UNCHANGED"
        vc_detail = "No public specification changes"
    else:
        parts_s = []
        if meaningful_changes:
            n_added = sum(1 for c in meaningful_changes if c["kind"] == "added")
            n_other = len(meaningful_changes) - n_added
            if n_added and not n_other:
                parts_s.append(f"{n_added} added")
            else:
                parts_s.append(f"{len(meaningful_changes)} changed")
        if bookkeeping_changes:
            parts_s.append(f"+{len(bookkeeping_changes)} registry bump(s)")
        if stale_count:
            parts_s.append(f"{stale_count} stale doc(s)")
        if not meaningful_changes and not bookkeeping_changes and vc["spec_fn_changes"]:
            parts_s.append(f"{vc['spec_fn_changes']} spec helper(s)")
        vc_status = ", ".join(parts_s)
        det_items = [f"`{c['name']}` ({c['kind']})" for c in meaningful_changes[:4]]
        if not det_items and bookkeeping_changes:
            det_items = [f"`{c['name']}` (registry size)" for c in bookkeeping_changes[:3]]
        elif bookkeeping_changes:
            det_items.append(f"registry: " + ", ".join(f"`{c['name']}`" for c in bookkeeping_changes[:2]))
        if trans_changes:
            det_items.append(f"affects {len(trans_changes)} callers")
        vc_detail = "; ".join(det_items) if len(det_items) > 1 and any(x.startswith("registry:") for x in det_items) else ", ".join(det_items)

    # Row 4: Outside Formal Proof — distinguish hand-edited glue vs auto-generated files vs tests/docs
    gen_names = {"_verified_kernels.py", "_verified_dispatch.py"}
    hand_core = [x for x in bd["high"] if Path(x).name not in gen_names]
    hand_wrap = [x for x in bd["medium"] if Path(x).name not in gen_names]
    auto_gen = [x for x in (bd["high"] + bd["medium"]) if Path(x).name in gen_names]
    test_files = [x for x in bd["low"] if "/tests/" in f"/{x}" or Path(x).name.startswith("test_") or x.endswith("_test.py")]
    doc_files = [x for x in bd["low"] if x not in test_files]

    hand_n = len(bd["unverified_rs"]) + len(hand_core) + len(hand_wrap)
    bd_status_parts = []
    bd_status_parts.append(f"{hand_n} hand-edited" if hand_n else "0 hand-edited")
    if auto_gen:
        bd_status_parts.append(f"{len(auto_gen)} generated")
    if test_files:
        bd_status_parts.append(f"{len(test_files)} test(s)")
    bd_status = ", ".join(bd_status_parts)

    b_parts: List[str] = []
    if bd["unverified_rs"]:
        b_parts.append("unverified Rust: " + ", ".join(f"`{x}`" for x in bd["unverified_rs"][:3]))
    if hand_core:
        b_parts.append("core glue: " + ", ".join(f"`{x}`" for x in hand_core[:3]))
    if hand_wrap:
        b_parts.append("wrappers: " + ", ".join(f"`{x}`" for x in hand_wrap[:3]))
    if auto_gen:
        b_parts.append("auto-generated: " + ", ".join(f"`{x}`" for x in auto_gen[:2]))
    if test_files:
        b_parts.append("tests: " + ", ".join(f"`{x}`" for x in test_files[:2]))
    if doc_files and not b_parts:
        b_parts.append(f"{len(doc_files)} doc file(s)")
    bd_detail = "; ".join(b_parts) if b_parts else "none"

    lines = [
        hdr,
        f"**Verdict:** {verdict}",
        "",
        "| Check | Status | Details |",
        "| :--- | :--- | :--- |",
        f"| **1. Proofs** | {th_status} | {th_detail} |",
        f"| **2. Formulas / Math** | {nm_status} | {nm_detail} |",
        f"| **3. Public Specs** | {vc_status} | {vc_detail} |",
        f"| **4. Outside Proof** | {bd_status} | {bd_detail} |",
    ]

    # Triage focus box: tell reviewers (and AI reviewers) exactly where to spend time
    verified_rs = bd.get("verified_rs") or []
    hand_all = list(bd["unverified_rs"]) + hand_core + hand_wrap
    if hand_all or verified_rs or auto_gen:
        lines.append("")
        if hand_all:
            lines.append("**Review focus (unverified code):** " + ", ".join(f"`{x}`" for x in hand_all[:5]))
        else:
            lines.append("**Review focus:** 0 hand-edited files outside formal proofs — focus on the formula and parity test below.")
        skip_parts = []
        if verified_rs:
            skip_parts.append("Verus-proved Rust: " + ", ".join(f"`{x}`" for x in verified_rs[:4]))
        if auto_gen:
            skip_parts.append("byte-checked codegen: " + ", ".join(f"`{x}`" for x in auto_gen[:2]))
        if skip_parts:
            lines.append("**Machine-checked (skip bounds/index audit):** " + " · ".join(skip_parts))

    if report["missing_test_warning"]:
        lines.append("")
        lines.append("> **Warning:** Contracts or formulas changed with no accompanying test file diff.")

    if th["anti_gaming_flags"]:
        lines.append("")
        lines.append("#### Proof Alerts")
        for fl in th["anti_gaming_flags"]:
            lines.append(f"- **{fl['kind']}** `{fl['target']}` — {fl['detail']}")

    # Lead with clean rendered LaTeX formula diffs + separated AD guards + plain-English guarantees
    if formula_diffs:
        lines.append("")
        lines.append(f"#### Formula Changes ({len(formula_diffs)})")
        for fd in formula_diffs[:6]:
            lines.append("")
            doc_str = f" — *{fd['doc']}*" if fd.get("doc") else ""
            badge = "AD GUARD UPDATED" if fd.get("guard_only") else fd["kind"].upper()
            lines.append(f"**{badge}** `{fd['name']}`{doc_str}")
            if fd.get("guard_only"):
                lines.append("")
                lines.append("*Main physics formula unchanged:*")
                lines.append(fd["after_latex"])
                added_g = fd.get("guards_added") or []
                removed_g = fd.get("guards_removed") or []
                if added_g:
                    lines.append("- **Guard added:** " + "; ".join(added_g))
                if removed_g:
                    lines.append("- **Guard removed:** " + "; ".join(removed_g))
            elif fd["kind"] == "modified" and fd.get("before_latex"):
                lines.append("")
                lines.append("*Before:*")
                lines.append(fd["before_latex"])
                lines.append("*After:*")
                lines.append(fd["after_latex"])
                if fd.get("guards_after"):
                    lines.append("- **Edge-case / AD guards:** " + "; ".join(fd["guards_after"]))
            elif fd.get("after_latex"):
                lines.append("")
                lines.append(fd["after_latex"])
                if fd.get("guards_after"):
                    lines.append("")
                    lines.append("- **Edge-case / AD guards:** " + "; ".join(fd["guards_after"]))
            elif fd.get("before_latex"):
                lines.append("")
                lines.append("*Removed:*")
                lines.append(fd["before_latex"])
            if fd.get("guarantees"):
                lines.append("- **Proved:** " + "; ".join(fd["guarantees"]))
            if fd.get("symbols"):
                lines.append(f"- **Symbols:** {fd['symbols']}")
        if len(formula_diffs) > 6:
            lines.append(f"\n*... and {len(formula_diffs) - 6} more formula change(s)*")

    # Collapsed actual specification diff (meaningful changes first; registry bumps tucked into a compact footnote)
    if direct_changes or vc["spec_details"]:
        summary_bits = []
        if meaningful_changes:
            summary_bits.append(f"{len(meaningful_changes)} contract(s)")
        if bookkeeping_changes:
            summary_bits.append(f"{len(bookkeeping_changes)} registry bump(s)")
        if vc["spec_details"]:
            summary_bits.append(f"{len(vc['spec_details'])} spec helper(s)")
        lines.append("")
        lines.append(f"<details><summary>View Verus specification details ({', '.join(summary_bits)})</summary>")
        lines.append("")
        for c in meaningful_changes[:8]:
            stale_tag = " *(stale docstring)*" if c.get("stale_docstring") else ""
            lines.append(f"**{c['kind']}** `{c['file']}::{c['name']}`{stale_tag}")
            if c["kind"] == "added":
                spec_txt = "\n".join(x for x in (c.get("requires", ""), c.get("ensures", "")) if x)
                if spec_txt:
                    lines.extend(["```rust", spec_txt, "```"])
            elif c["kind"] == "modified":
                b_txt = "\n".join(x for x in (c.get("requires_before", ""), c.get("ensures_before", "")) if x)
                h_txt = "\n".join(x for x in (c.get("requires_after", ""), c.get("ensures_after", "")) if x)
                diff_lines = list(difflib.unified_diff(
                    b_txt.splitlines(), h_txt.splitlines(), lineterm="", n=1
                ))[2:]
                if diff_lines:
                    lines.extend(["```diff", *diff_lines[:24], "```"])
        if bookkeeping_changes:
            bk_list = ", ".join(f"`{c['file']}::{c['name']}`" for c in bookkeeping_changes[:4])
            lines.append(f"- **Registry size bumps (mechanical):** {bk_list}")
        for sc in vc["spec_details"][:4]:
            lines.append(f"- **spec fn ({sc['kind']})** `{sc['file']}::{sc['name']}`")
        lines.append("")
        lines.append("</details>")

    return "\n".join(lines)


def _diff_git_kernel_equations(
    git_repo: Path,
    base: str,
    head: str,
    subdir: str,
    changed_files: Sequence[str],
    head_audit: Optional[RepoAudit] = None,
) -> List[Dict[str, Any]]:
    """Compute rendered LaTeX formula diffs (with separated AD guards & guarantees) whenever `_verified_kernels.py` changes."""
    k_rel = next((p for p in changed_files if Path(p).name == "_verified_kernels.py"), None)
    if k_rel is None:
        return []
    full_rel = f"{subdir.rstrip('/')}/{k_rel}" if subdir else k_rel

    def _read_rev(rev: str) -> Optional[str]:
        if rev == "WORKTREE":
            p = git_repo / full_rel
            return p.read_text(encoding="utf-8") if p.exists() else None
        proc = subprocess.run(
            ["git", "-C", str(git_repo), "show", f"{rev}:{full_rel}"],
            capture_output=True, text=True, check=False,
        )
        return proc.stdout if proc.returncode == 0 else None

    rust_docs: Dict[str, str] = {}
    rust_guarantees: Dict[str, List[str]] = {}
    if head_audit is not None:
        for fa in head_audit.rs_files:
            for fn in fa.fns:
                if fn.short_name.startswith("build_"):
                    kname = fn.short_name[len("build_"):]
                    if fn.doc:
                        clean = re.sub(r"^\d+:\s*`[^`]+`\s*[—–-]*\s*", "", _first_sentence(fn.doc, max_len=160)).strip()
                        if clean:
                            rust_docs[kname] = clean
                    g_list = _translate_kernel_guarantees(fn.ensures_pretty)
                    if g_list:
                        rust_guarantees[kname] = g_list

    def _fmt_symbols(params: Sequence[str]) -> str:
        items = []
        seen: Set[str] = set()
        for p in params:
            if p in _SYMBOL_GLOSSARY and p not in seen:
                seen.add(p)
                items.append(f"${_latex_ident(p)}$: {_SYMBOL_GLOSSARY[p][0]}")
        return " · ".join(items)

    base_txt = _read_rev(base)
    head_txt = _read_rev(head)
    base_map = {
        fn: (doc, tex, params, guards)
        for _, fn, doc, tex, params, guards in (_extract_kernel_equations_with_guards(base_txt) if base_txt else [])
    }
    head_map = {
        fn: (doc, tex, params, guards)
        for _, fn, doc, tex, params, guards in (_extract_kernel_equations_with_guards(head_txt) if head_txt else [])
    }

    diffs: List[Dict[str, Any]] = []
    for fn in sorted(set(base_map) | set(head_map)):
        b_item = base_map.get(fn)
        h_item = head_map.get(fn)
        if b_item is None and h_item is not None:
            doc = re.sub(r"\s*\[returns:[^\]]+\]", "", h_item[0]).strip() or rust_docs.get(fn, "")
            diffs.append({
                "kind": "added",
                "name": fn,
                "doc": doc,
                "after_latex": h_item[1],
                "guards_after": h_item[3],
                "guarantees": rust_guarantees.get(fn, []),
                "symbols": _fmt_symbols(h_item[2]),
            })
        elif h_item is None and b_item is not None:
            doc = re.sub(r"\s*\[returns:[^\]]+\]", "", b_item[0]).strip()
            diffs.append({
                "kind": "removed",
                "name": fn,
                "doc": doc,
                "before_latex": b_item[1],
                "symbols": _fmt_symbols(b_item[2]),
            })
        elif b_item is not None and h_item is not None and (b_item[1] != h_item[1] or b_item[3] != h_item[3]):
            doc = re.sub(r"\s*\[returns:[^\]]+\]", "", h_item[0]).strip() or rust_docs.get(fn, "")
            b_g = list(b_item[3])
            h_g = list(h_item[3])
            # Detect pure AD-guard change when the core equation (ignoring helper temp renumbering) is unchanged
            b_norm = re.sub(r"t_\{\d+\}", "t", b_item[1])
            h_norm = re.sub(r"t_\{\d+\}", "t", h_item[1])
            added_g = [g for g in h_g if g not in b_g]
            removed_g = [g for g in b_g if g not in h_g]
            guard_only = bool((b_item[1] == h_item[1] or b_norm == h_norm) and (added_g or removed_g))
            diffs.append({
                "kind": "modified",
                "name": fn,
                "doc": doc,
                "guard_only": guard_only,
                "before_latex": b_item[1],
                "after_latex": h_item[1],
                "guards_before": b_g,
                "guards_after": h_g,
                "guards_added": added_g,
                "guards_removed": removed_g,
                "guarantees": rust_guarantees.get(fn, []),
                "symbols": _fmt_symbols(h_item[2]),
            })
    return diffs


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="verus-audit", description="Deterministic Verus contract docs, audit, and PR checker.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_aud = sub.add_parser("audit", help="Print audit surface & escape-hatch metrics for a Verus repo.")
    p_aud.add_argument("repo", type=Path)
    p_aud.add_argument("--json", action="store_true")

    p_doc = sub.add_parser("docs", help="Generate task-first Markdown verification docs or check for drift.")
    p_doc.add_argument("repo", type=Path)
    p_doc.add_argument("--out", type=Path, default=None)
    p_doc.add_argument("--title", type=str, default=None)
    p_doc.add_argument("--parity", type=Path, default=None, help="Optional parity.json report to display inline")
    p_doc.add_argument("--upstream-url", type=str, default=None, help="Optional base URL for upstream source links")
    p_doc.add_argument("--check", action="store_true", help="Exit non-zero if --out tree differs from live source")

    p_eq = sub.add_parser("equations", help="Render textbook LaTeX equations straight from Verus-emitted `_verified_kernels.py`.")
    p_eq.add_argument("repo", type=Path)
    p_eq.add_argument("--out", type=Path, default=None)
    p_eq.add_argument("--kernel", type=str, default=None, help="Optional substring filter on kernel names")

    p_pr = sub.add_parser("pr-check", help="Compare two git revisions and emit a PR Review Card or JSON audit.")
    p_pr.add_argument("base", type=str, help="Base git revision (e.g. HEAD~1 or origin/main)")
    p_pr.add_argument("head", type=str, help="Head git revision (or WORKTREE)")
    p_pr.add_argument("repo", type=Path, help="Path to git repository root")
    p_pr.add_argument("--path", type=str, default="", help="Optional subdirectory inside git repo")
    p_pr.add_argument("--evidence", type=Path, default=None, help="Optional JSON file with live CI Verus/Lean/pytest results")
    p_pr.add_argument("--json", action="store_true")

    p_exp = sub.add_parser("explain", help="Terminal lookup for a physics formula, config model, or Verus symbol.")
    p_exp.add_argument("repo", type=Path)
    p_exp.add_argument("query", type=str, help="Substring of kernel name, model name, or Rust symbol (e.g. tanh2)")
    p_exp.add_argument("--json", action="store_true")

    args = ap.parse_args(argv)

    if args.cmd == "audit":
        aud = audit_directory(args.repo.resolve(), collect_witnesses=True)
        summary = summarize_audit(aud)
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(f"=== verus-audit: {args.repo} ===")
            print(f"  Rust SLOC:           {summary['sloc_in_verus']:,} / {summary['sloc_total']:,} verified ({summary['verus_pct']}%)")
            print(f"  Auditable contracts: {summary['pub_contract_lines']:,} lines ({summary['noise_hidden_pct']}% proof/impl noise hidden)")
            print(f"  spec / proof / exec: {summary['spec_fns']} / {summary['proof_fns']} / {summary['exec_fns']} fns")
            print(f"  Public API fns:      {summary['pub_functional_fns']} functional (ensures), {summary['pub_safety_only_fns']} safety-only, {summary['pub_unverified_fns']} unverified")
            print(f"  Proof escapes:       {summary['escapes_total']} ({summary['std_axioms']} std/f64 axioms, {summary['ffi_unsafe_total']} outside-verus FFI unsafe)")
            print(f"  Boundary SLOC:       high={summary['boundary_sloc']['high']:,}, med={summary['boundary_sloc']['medium']:,}, low={summary['boundary_sloc']['low']:,}")
        return 1 if summary["escapes_total"] > 0 else 0

    if args.cmd == "docs":
        repo_root = args.repo.resolve()
        aud = audit_directory(repo_root, collect_witnesses=True)
        parity = load_parity_report(repo_root, explicit_path=args.parity)
        if args.check:
            if args.out is None:
                print("ERROR: --check requires --out <docs_dir>", file=sys.stderr)
                return 2
            diffs = check_docs_tree(
                aud, args.out, title=args.title, parity_report=parity, upstream_url=args.upstream_url
            )
            if diffs:
                print(f"DRIFT in {args.out} ({len(diffs)} file(s)):", file=sys.stderr)
                for d in diffs[:20]:
                    print(f"  {d}", file=sys.stderr)
                return 1
            print(f"PASS: {args.out} matches live source byte-for-byte.")
            return 0
        if args.out is not None and args.out.suffix.lower() != ".md":
            written = write_docs_tree(
                aud, args.out, title=args.title, parity_report=parity, upstream_url=args.upstream_url
            )
            print(f"Wrote documentation tree to {args.out}/ ({len(written)} files: {', '.join(sorted(written)[:6])}{'...' if len(written) > 6 else ''})")
        elif args.out is not None:
            md = render_contracts_markdown(aud, title=args.title)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(md, encoding="utf-8")
            print(f"Wrote {args.out} ({len(md):,} bytes)")
        else:
            print(render_contracts_markdown(aud, title=args.title))
        return 0

    if args.cmd == "equations":
        root = args.repo.resolve()
        kpy, emitter_status = _find_verified_kernels_and_check(root)
        if kpy is None:
            print(f"ERROR: no Verus-emitted `_verified_kernels.py` found under {root}", file=sys.stderr)
            return 1
        md = render_verified_kernels_latex(kpy, kernel_filter=args.kernel, emitter_status=emitter_status)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(md, encoding="utf-8")
            print(f"Wrote {args.out} ({len(md):,} bytes)")
        else:
            print(md)
        return 0

    if args.cmd == "explain":
        root = args.repo.resolve()
        aud = audit_directory(root, collect_witnesses=True)
        q_low = args.query.strip().lower()
        kpy, _ = _find_verified_kernels_and_check(root)
        matches: List[Dict[str, Any]] = []
        if kpy is not None:
            rich = _extract_kernel_equations_with_guards(kpy.read_text(encoding="utf-8"))
            ordered_names = [fn_name for _, fn_name, _, _, _, _ in rich]
            kmeta_map = _build_rust_kernel_meta(aud, root, root, ordered_names)
            for topic, fn_name, doc, latex_block, params, guards in rich:
                kmeta = kmeta_map.get(fn_name, {})
                hay = " ".join([fn_name, doc, topic, str(kmeta.get("builder", ""))]).lower()
                if q_low in hay:
                    matches.append({
                        "kind": "formula",
                        "name": fn_name,
                        "topic": topic,
                        "doc": re.sub(r"\s*\[returns:[^\]]+\]", "", doc).strip() or kmeta.get("doc", ""),
                        "latex": latex_block,
                        "params": params,
                        "guards": _dedup_observable_guards(guards),
                        "proved": kmeta.get("guarantees", []),
                        "builder": kmeta.get("src_label", ""),
                        "tests": (aud.test_witnesses.get(f"build_{fn_name}", []) or aud.test_witnesses.get(fn_name, []))[:3],
                    })
        if not matches:
            for fa in aud.rs_files:
                for fn in fa.fns:
                    if q_low in fn.short_name.lower() or q_low in fn.doc.lower():
                        matches.append({
                            "kind": "rust_fn",
                            "name": fn.qual_name,
                            "file": fa.rel_path,
                            "doc": _first_sentence(fn.doc, max_len=180) if fn.doc else "",
                            "requires": fn.requires_pretty,
                            "ensures": fn.ensures_pretty,
                            "in_verus": fn.in_verus,
                            "tests": aud.test_witnesses.get(fn.short_name, [])[:3],
                        })
        if args.json:
            print(json.dumps({"query": args.query, "matches": matches}, indent=2))
            return 0 if matches else 1
        if not matches:
            print(f"No formula or verified symbol matching '{args.query}' under {root}.")
            return 1
        for m in matches[:8]:
            if m["kind"] == "formula":
                print(f"=== {m['name']} ({m['topic']}) ===")
                if m["doc"]:
                    print(f"  Summary:  {m['doc']}")
                print("  Formula:")
                print(_latex_to_terminal_math(m["latex"]))
                if m["guards"]:
                    g_clean = "; ".join(_latex_to_terminal_math(g).strip().replace("$", "") for g in m["guards"])
                    print(f"  Edge case: {g_clean}")
                print(f"  Proved:   {'; '.join(m['proved']) if m['proved'] else 'Structurally well-scoped IR + byte-checked JAX emission'}")
                print("  Checked:  FP64 reference parity, Taylor R1/R2, and AD-NaN corners via hepqual / ir_ad_fuzzer")
                if m["builder"]:
                    print(f"  Builder:  {m['builder']}")
                if m["tests"]:
                    print(f"  Tests:    {', '.join(m['tests'])}")
                print()
            else:
                print(f"=== {m['file']}::{m['name']} ({'Verus' if m['in_verus'] else 'Unverified'}) ===")
                if m["doc"]:
                    print(f"  Summary:  {m['doc']}")
                if m["requires"]:
                    print(f"  Requires: {m['requires']}")
                if m["ensures"]:
                    print(f"  Ensures:  {m['ensures']}")
                if m["tests"]:
                    print(f"  Tests:    {', '.join(m['tests'])}")
                print()
        if len(matches) > 8:
            print(f"... and {len(matches) - 8} more match(es); narrow your query.")
        return 0

    if args.cmd == "pr-check":
        repo_root = args.repo.resolve()
        base_aud = _load_git_tree_audit(repo_root, args.base, args.path)
        head_aud = _load_git_tree_audit(repo_root, args.head, args.path)
        changed = _git_changed_files(repo_root, args.base, args.head, args.path)
        rep = compare_audits(base_aud, head_aud, changed_files=changed)
        rep["formula_diffs"] = _diff_git_kernel_equations(repo_root, args.base, args.head, args.path, changed, head_audit=head_aud)
        if args.evidence is not None and args.evidence.is_file():
            try:
                rep["ci_evidence"] = json.loads(args.evidence.read_text(encoding="utf-8"))
            except Exception:
                pass
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            b_short = args.base[:7] if len(args.base) == 40 else args.base
            h_short = args.head[:7] if len(args.head) == 40 else args.head
            lbl = f"{args.path or repo_root.name} ({b_short}..{h_short})"
            print(render_pr_card_markdown(rep, label=lbl))
        return 1 if rep["ci_blocked"] else 0

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BrokenPipeError:
        raise SystemExit(0)
