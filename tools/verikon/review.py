"""Unified, repo-agnostic PR Review Evidence Aggregator & 3-Row Card Renderer (`hepqual review`).

Works identically in:
  - the `verified-hep` monorepo (`python -m hepqual review ...`),
  - any standalone framework repository (`PYTHONPATH=tools python -m hepqual review ...`), and
  - any future verified HEP library registered via `hepqual/adapters/` + `hepqual/policies/`.

Unifies structured outputs from:
  - `verus_audit.py pr-check --json` (proof escapes, contract diffs, equation diffs),
  - `hepqual run` (qualification receipts: FP64 parity, Taylor R1/R2, XLA memory),
  - `hepqual bench --mode structural|measured` (deterministic work / hardware profiles),
  - `hepqual compare` (One-Factor speedup CIs & bottleneck report),
  - `hepqual delta` (pinned base-vs-head numerical shift on aligned default seed 101),
  - `hepqual guard` (complexity, precision, and translation guards),
  - cross-cutting Check-Weakened git diff scanner (policies, tolerances, skips/xfails, goalposts).
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .audit import (
    _load_git_tree_audit,
    run_pr_check as _run_verus_pr_check,
    summarize_audit,
)
from .behavior_card import (
    _collect_verus_contract_diffs,
    build_behavior_card,
    github_diff_anchor_url,
    render_behavior_card_html,
    render_behavior_card_markdown,
    sanitize_http_url,
)
from .config import (
    _CHECK_ALIAS_TO_BACKEND,
    _parse_toml_fallback,
    load_manifest,
    validate_manifest_dict,
)
from .diff_coverage import DIFF_COVERAGE_SCHEMA
from .lean_check import resolve_lean_dir, scan_lean_tree
from .paths import MONOREPO_SUBDIRS, detect_standalone_framework, framework_subdirs, repo_root
from .receipts import verify_receipt
from .typed_cuts import (
    SCHEMA_VERSION as TYPED_CUTS_SCHEMA,
    TypedCutValidationError,
    diff_typed_cuts,
    validate_cut_spec,
)

_PROTECTED_PATTERNS = (
    "verikon/",
    "verikon.toml",
    "hepqual/",
    "hepqual.toml",
    "tools/hepqual/",
    "tools/verikon/",
    "tools/install_verus.sh",
    "install.sh",
    "action.yml",
    "action.yaml",
    "perf/",
    "tools/boundary_guard.py",
    "tools/verus_audit.py",
    "tools/ir_ad_fuzzer.py",
    ".github/workflows/",
    ".github/codeowners",
    "codeowners",
    "docs/codeowners",
    "engine/verus_hep_ir/",
    "crates/verikon_ir/",
    "engine/verikon_cli/",
    "crates/verikon_cli/",
)

_PERF_KEYWORDS = (
    "slot_plan.rs",
    "_slot_store.py",
    "_sharding.py",
    "_seq_bwd.py",
    "_cpu_mp.py",
    "standalone_quad.py",
    "perf/",
)

_NUMERICAL_IO_KEYWORDS = (
    "cache_decode.rs",
    "dat_parse.rs",
    "cache_reader.py",
    "tflite_writer.py",
    "io_and_aux.py",
    "verus_bridge.py",
    "config.py",
)

_DIAGNOSTIC_KEYWORDS = (
    "plot",
    "cli.py",
    "diagnostics",
    "report",
    "scripts/",
    "examples/",
)

_PRESENTATION_DOC_NAMES = frozenset({
    "readme.md",
    "license",
    "license.md",
    "contributing.md",
    "changelog.md",
    ".gitignore",
    "authors",
    "notice",
})

_PRESENTATION_DOC_EXTS = (".md", ".rst", ".tex", ".bib", ".png", ".pdf", ".svg")

_SCIENCE_OR_DATA_EXTS = (
    ".cc", ".cpp", ".cxx", ".h", ".hpp", ".c",
    ".cu", ".cuh",
    ".yaml", ".yml", ".json", ".txt", ".npz",
    ".dat", ".root", ".onnx", ".tflite",
)


class _SubnormalNonZeroFloat(float):
    """Non-zero JSON float literal that underflows IEEE-754 f64 to 0.0 (e.g. `1e-400`)."""

    raw_literal: str

    def __new__(cls, raw_literal: str) -> "_SubnormalNonZeroFloat":
        obj = super().__new__(cls, 0.0)
        obj.raw_literal = raw_literal
        return obj


def _check_json_depth(raw_text: str, *, max_depth: int = 128) -> None:
    """Iterative pre-scan enforcing JSON nesting depth <= `max_depth` before `json.loads`."""
    depth = 0
    in_str = False
    esc = False
    for ch in raw_text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            depth += 1
            if depth > max_depth:
                raise ValueError(f"JSON nesting depth exceeds maximum allowed ({max_depth})")
        elif ch in "}]":
            if depth > 0:
                depth -= 1


def _reject_lone_surrogates(obj: Any) -> None:
    """Iteratively reject lone UTF-16 surrogates (U+D800..U+DFFF) in decoded JSON strings."""
    stack: List[Any] = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, str):
            for ch in cur:
                cp = ord(ch)
                if 0xD800 <= cp <= 0xDFFF:
                    raise ValueError(f"Invalid Unicode lone surrogate U+{cp:04X} in JSON string")
        elif isinstance(cur, dict):
            for k, v in cur.items():
                stack.append(k)
                stack.append(v)
        elif isinstance(cur, list):
            stack.extend(cur)


def strict_json_loads(raw_text: str, *, max_depth: int = 128) -> Any:
    """Strict RFC 8259 JSON parser for evidence receipts and policies.

    Rejects duplicate object keys (including `\\uXXXX`-escaped duplicates), `NaN`/`Infinity`,
    overflow floats (`1e400`), lone UTF-16 surrogates, trailing data, and nesting depth > `max_depth`.
    Preserves non-zero underflow literals (e.g. `1e-400`) as `_SubnormalNonZeroFloat` so they
    cannot silently round to `0.0`.
    """
    _check_json_depth(raw_text, max_depth=max_depth)

    def _no_dup_pairs(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON object key: {k!r}")
            out[k] = v
        return out

    def _reject_constant(tok: str) -> Any:
        raise ValueError(f"Non-standard JSON constant not allowed: {tok!r}")

    def _strict_parse_float(s: str) -> float:
        v = float(s)
        if not math.isfinite(v):
            raise ValueError(f"Non-finite JSON floating-point value: {s!r}")
        if v == 0.0:
            mant = s.split("e", 1)[0].split("E", 1)[0]
            if any(ch in "123456789" for ch in mant):
                return _SubnormalNonZeroFloat(s)
        return v

    parsed = json.loads(
        raw_text,
        object_pairs_hook=_no_dup_pairs,
        parse_constant=_reject_constant,
        parse_float=_strict_parse_float,
    )
    _reject_lone_surrogates(parsed)
    return parsed


def _parse_manifest_targets_strict(text: str, source: str) -> Dict[str, Dict[str, Any]]:
    """Strictly parse and validate `verikon.toml`/`hepqual.toml`, supporting BOTH `[targets.*]` and `[frameworks.*]`."""
    try:
        import tomllib  # type: ignore[import-not-found]
        raw = tomllib.loads(text)
    except ImportError:
        raw = _parse_toml_fallback(text)

    errs = validate_manifest_dict(raw, source=source)
    if errs:
        raise ValueError("; ".join(errs))

    combined: Dict[str, Mapping[str, Any]] = {}
    for sec in ("frameworks", "targets"):
        tbl = raw.get(sec)
        if isinstance(tbl, Mapping):
            for name, cfg in tbl.items():
                if isinstance(cfg, Mapping):
                    combined[str(name)] = cfg

    normalized: Dict[str, Dict[str, Any]] = {}
    for name, cfg in combined.items():
        r_old = cfg.get("ratchets") if isinstance(cfg.get("ratchets"), Mapping) else {}
        r_new = cfg.get("max_lines") if isinstance(cfg.get("max_lines"), Mapping) else {}
        overlap = sorted(set(str(k) for k in r_old.keys()) & set(str(k) for k in r_new.keys()))
        if overlap:
            raise ValueError(
                f"{source}: target '{name}' declares duplicate ratchet key(s) in both "
                f"`ratchets` and `max_lines`: {', '.join(overlap)}"
            )
        ratchets: Dict[str, int] = {}
        for rk, rv in {**r_old, **r_new}.items():
            ratchets[str(rk)] = int(rv)

        raw_backends = list(cfg.get("backends") or []) + list(cfg.get("checks") or [])
        backends = {
            _CHECK_ALIAS_TO_BACKEND.get(str(tok), str(tok))
            for tok in raw_backends
        }
        normalized[name] = {
            "path": str(cfg.get("path", ".")),
            "build_cmd": str(cfg.get("build_cmd", "")),
            "generate_cmd": str(cfg.get("generate_cmd", "")),
            "lean_cmd": str(cfg.get("lean_cmd", "")),
            "lean_dir": str(cfg.get("lean_dir", "")),
            "policy": str(cfg.get("policy", "")),
            "adapter": str(cfg.get("adapter", "")),
            "parity_file": str(cfg.get("parity_file", "")),
            "kernels_file": str(cfg.get("kernels_file", "")),
            "ad_fuzz": bool(cfg.get("ad_fuzz", False)),
            "native_glob": str(cfg.get("native_glob", "")),
            "backends": backends,
            "ptx_paths": {str(x) for x in (cfg.get("ptx_paths") or [])},
            "build_inputs": {str(x) for x in (cfg.get("build_inputs") or [])},
            "ratchets": ratchets,
        }
    return normalized


def _effective_science_exts(repo: Optional[Path] = None) -> Tuple[str, ...]:
    """Merge core science/data extensions with active Verikon domain plugin extensions."""
    try:
        from verikon.plugins import resolve_repo_plugin
        plugin, _ = resolve_repo_plugin(repo)
        return tuple(dict.fromkeys([*_SCIENCE_OR_DATA_EXTS, *plugin.science_config_extensions]))
    except Exception:
        return _SCIENCE_OR_DATA_EXTS


def _is_presentation_doc_only(rel: str) -> bool:
    """Strict allowlist for non-executable presentation/doc files (NEVER .txt, .yaml, .json, .spec.*, or unknown exts)."""
    if _is_protected_path(rel):
        return False
    low = rel.replace("\\", "/").lower()
    name = Path(low).name
    if ".spec." in name:
        return False
    if name in _PRESENTATION_DOC_NAMES:
        return True
    if low.startswith(("paper/", "docs/")) and name.endswith(_PRESENTATION_DOC_EXTS):
        return True
    return False


def _git_out(repo: Path, args: Sequence[str], *, strict: bool = False) -> str:
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        if strict:
            raise ValueError(f"git {' '.join(args)} failed (exit {proc.returncode}): {(proc.stderr or proc.stdout).strip()}")
        return ""
    return proc.stdout.strip()


def _verify_git_rev(repo: Path, rev: str) -> None:
    if rev == "WORKTREE":
        return
    proc = subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", f"{rev}^{{commit}}"], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise ValueError(f"Invalid git revision '{rev}': {(proc.stderr or proc.stdout).strip()}")


def _git_changed_files(repo: Path, base: str, head: str) -> List[str]:
    _verify_git_rev(repo, base)
    _verify_git_rev(repo, head)
    cmd = ["diff", "--text", "--no-textconv", "--no-ext-diff", "--no-renames", "--name-only", "-z", base]
    if head != "WORKTREE":
        cmd.append(head)
    proc = subprocess.run(["git", "-C", str(repo), *cmd], capture_output=True, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).decode("utf-8", errors="replace").strip()
        raise ValueError(f"git {' '.join(cmd)} failed (exit {proc.returncode}): {err}")
    out_str = proc.stdout.decode("utf-8", errors="replace")
    return sorted({p for p in out_str.split("\0") if p})


def _git_file_diff(repo: Path, base: str, head: str, rel_path: str) -> str:
    cmd = ["diff", "--text", "--no-textconv", "--no-ext-diff", "--no-renames", "-U0", base]
    if head != "WORKTREE":
        cmd.append(head)
    cmd.extend(["--", rel_path])
    return _git_out(repo, cmd)


def _git_show_file(repo: Path, rev: str, rel_path: str) -> Optional[str]:
    if rev == "WORKTREE":
        p = repo / rel_path
        return p.read_text(encoding="utf-8") if p.is_file() else None
    proc = subprocess.run(["git", "-C", str(repo), "show", f"{rev}:{rel_path}"], capture_output=True, text=True, check=False)
    return proc.stdout if proc.returncode == 0 else None


def _is_policy_file(rel: str) -> bool:
    return (
        rel.startswith("verikon/policies/")
        or rel.startswith("tools/verikon/policies/")
        or rel.startswith("hepqual/policies/")
        or rel.startswith("tools/hepqual/policies/")
    ) and rel.endswith(".json")


def _is_adapter_or_test_file(rel: str) -> bool:
    if not rel.endswith(".py"):
        return False
    return (
        rel.startswith("verikon/")
        or rel.startswith("tools/verikon/")
        or rel.startswith("hepqual/")
        or rel.startswith("tools/hepqual/")
        or "/tests/" in f"/{rel}"
        or Path(rel).name.startswith("test_")
    )


def _is_protected_path(rel: str) -> bool:
    low = _strip_dot_slash(rel).lower()
    if low == "build.sh" or low.endswith("/build.sh"):
        return True
    for p in _PROTECTED_PATTERNS:
        if p.endswith("/"):
            if low.startswith(p):
                return True
        elif low == p:
            return True
    return False


_NON_FRAMEWORK_POLICIES = frozenset({"fp_bounds", "hlo_guard"})


def _is_typed_cut_path(rel: str) -> bool:
    low = rel.replace("\\", "/").lower()
    return low.endswith("_cuts.json") or Path(low).name == "cuts.json" or ("typed_cut" in low and low.endswith(".json"))


def _strip_dot_slash(p: str, *, strip_trailing: bool = False) -> str:
    """Normalize a relative repo path without stripping meaningful leading dots (e.g. `.engine/fit`)."""
    nf = p.replace("\\", "/")
    while nf.startswith("./"):
        nf = nf[2:]
    if strip_trailing:
        nf = nf.rstrip("/")
    return nf


def _target_ownership_entries(repo: Path) -> List[Tuple[str, str]]:
    """Return `(framework, normalized_prefix)` pairs from `framework_subdirs(repo)` preserving every target.

    Root targets (`path = "."`, `""`, or `"./"`) normalize to `""` and remain in the mapping so
    `_affected_frameworks()` and `_uncovered_target_code_files()` always agree (including overlapping targets).
    """
    try:
        sub_map = framework_subdirs(repo)
    except Exception:
        return []
    entries: List[Tuple[str, str]] = []
    for fw, raw_v in sub_map.items():
        pfx = _strip_dot_slash(str(raw_v), strip_trailing=True)
        if pfx == ".":
            pfx = ""
        entries.append((str(fw), pfx))
    return entries


def _path_matches_target_prefix(norm_file: str, norm_prefix: str) -> bool:
    """Return True iff normalized relative path `norm_file` lies under `norm_prefix` (`""` = repo root)."""
    if norm_prefix == "":
        return True
    return norm_file == norm_prefix or norm_file.startswith(norm_prefix + "/")


def _affected_frameworks(repo: Path, changed_files: Sequence[str]) -> List[str]:
    if not changed_files:
        return []
    try:
        m = load_manifest(repo, strict=False)
    except Exception:
        m = None
    if m is not None:
        if m.is_standalone:
            return [next(iter(m.frameworks.keys()))]
    else:
        try:
            standalone_fw = detect_standalone_framework(repo)
        except Exception:
            standalone_fw = None
        if standalone_fw is not None:
            return [standalone_fw]

    ownership = _target_ownership_entries(repo)
    found: Set[str] = set()
    for f in changed_files:
        nf = _strip_dot_slash(f)
        for fw, prefix in ownership:
            if _path_matches_target_prefix(nf, prefix):
                found.add(fw)
        if (
            nf.startswith("verikon/adapters/")
            or nf.startswith("tools/verikon/adapters/")
            or nf.startswith("hepqual/adapters/")
            or nf.startswith("tools/hepqual/adapters/")
        ) and nf.endswith(".py"):
            stem = Path(nf).stem
            if stem == "guinea_pig":
                found.add("guinea-pig")
            elif stem not in ("__init__",):
                found.add(stem)
        if _is_policy_file(nf):
            stem = Path(nf).stem
            if stem in _NON_FRAMEWORK_POLICIES:
                continue
            if _is_typed_cut_path(nf):
                p = repo / f
                if p.is_file():
                    try:
                        data = json.loads(p.read_text(encoding="utf-8"))
                        if isinstance(data, dict) and isinstance(data.get("framework"), str) and data["framework"].strip():
                            found.add(data["framework"].strip())
                    except Exception:
                        pass
                continue
            found.add(stem)
    return sorted(found)


def _humanize_check_failure(bucket: str, check: Mapping[str, Any]) -> str:
    """Turn raw hepqual check diagnostics into a crisp 1-sentence physicist-readable reason."""
    cname = str(check.get("name", bucket))
    raw = str(check.get("detail", "")).strip()
    metrics = check.get("metrics") or {}
    if cname == "trajectory_fuzz":
        det = str(metrics.get("failed_detail", raw))
        m = re.search(r"Numeric mismatch in '([^']+)':\s*max_rel=([0-9eE.+-]+).*?\(rtol=([0-9eE.+-]+)", det)
        if m:
            return f"Differs from frozen FP64 reference in `{m.group(1)}` (`max rel {m.group(2)}` > limit `{m.group(3)}`)"
        det = re.sub(r"^seed=\d+,\s*cfg=\{[^}]*\},\s*step=\d+:\s*", "", raw)
        return f"Reference mismatch: {det}"
    if cname == "fault_injection":
        return f"Transactional rollback failed: {raw}"
    if cname == "multi_scale_taylor":
        return f"Derivative smoothness check failed: {raw}"
    return f"{cname}: {raw}"


def _extract_inline_formula_diff(before_latex: str, after_latex: str) -> str:
    """Extract a concise inline token diff (e.g. `15 -> 15.1`) between two LaTeX formula strings."""
    if not before_latex or not after_latex or before_latex == after_latex:
        return ""
    tok_re = re.compile(r"\\[A-Za-z]+|[0-9]+(?:\.[0-9]+)?|[A-Za-z_][A-Za-z0-9_]*|[^\s]")
    bt = tok_re.findall(before_latex)
    at = tok_re.findall(after_latex)
    sm = difflib.SequenceMatcher(a=bt, b=at)
    changes: List[str] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        old_s = " ".join(bt[i1:i2]).strip()
        new_s = " ".join(at[j1:j2]).strip()
        if tag == "replace":
            changes.append(f"`{old_s}` → `{new_s}`")
        elif tag == "insert":
            changes.append(f"added `{new_s}`")
        elif tag == "delete":
            changes.append(f"removed `{old_s}`")
    return "; ".join(changes[:4])


def _split_top_level_delim(text: str, delim: str) -> List[str]:
    """Split `text` on top-level occurrences of `delim` outside `()`, `[]`, `{}`, and string/char literals."""
    out: List[str] = []
    buf: List[str] = []
    d_paren = 0
    d_brack = 0
    d_brace = 0
    in_str: Optional[str] = None
    esc = False
    i = 0
    n = len(text)
    dlen = len(delim)
    while i < n:
        ch = text[i]
        if in_str is not None:
            buf.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            # Avoid treating Rust lifetime `'a` as a char literal
            if ch == "'" and i + 2 < n and text[i + 1] != "\\" and text[i + 2] != "'":
                buf.append(ch)
                i += 1
                continue
            in_str = ch
            buf.append(ch)
            i += 1
            continue
        if ch == "(":
            d_paren += 1
        elif ch == ")":
            d_paren = max(0, d_paren - 1)
        elif ch == "[":
            d_brack += 1
        elif ch == "]":
            d_brack = max(0, d_brack - 1)
        elif ch == "{":
            d_brace += 1
        elif ch == "}":
            d_brace = max(0, d_brace - 1)
        if d_paren == 0 and d_brack == 0 and d_brace == 0 and text[i : i + dlen] == delim:
            seg = "".join(buf).strip()
            if seg:
                out.append(seg)
            buf = []
            i += dlen
            continue
        buf.append(ch)
        i += 1
    seg = "".join(buf).strip()
    if seg:
        out.append(seg)
    return out


def _split_contract_conjuncts(clause: str) -> List[str]:
    """Extract normalized top-level conjuncts from a Verus `ensures` clause."""
    raw = clause.strip()
    if not raw:
        return []
    conjuncts: List[str] = []
    for part in _split_top_level_delim(raw, ","):
        p = part.strip().rstrip(";").strip()
        if not p:
            continue
        # Safely split top-level `&&` only when no quantifier/implication/disjunction can bind across it
        has_outer_op = any(tok in p for tok in ("forall|", "exists|", "==>", "<==>", "||"))
        if not has_outer_op and "&&" in p:
            for sub in _split_top_level_delim(p, "&&"):
                norm = " ".join(sub.strip().split())
                if norm:
                    conjuncts.append(norm)
        else:
            norm = " ".join(p.split())
            if norm:
                conjuncts.append(norm)
    return conjuncts


def _is_pure_postcondition_strengthening(ens_before: str, ens_after: str) -> bool:
    """Return True iff every base `ensures` conjunct is preserved in head AND at least one new conjunct is added."""
    b_conjs = _split_contract_conjuncts(ens_before)
    h_conjs = _split_contract_conjuncts(ens_after)
    if len(h_conjs) <= len(b_conjs):
        return False
    b_counts = Counter(b_conjs)
    h_counts = Counter(h_conjs)
    return all(h_counts[k] >= v for k, v in b_counts.items())


def detect_weakened_checks(
    repo: Path,
    base: str,
    head: str,
    changed_files: Sequence[str],
    verus_reports: Mapping[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Detect weakened proofs, raised policy ceilings, relaxed tolerances, added skips, or moved goalposts."""
    findings: List[Dict[str, Any]] = []

    # Spec/contract changes (requires/ensures edits, const changes) route to REVIEW
    # (`domain_owner` / `behavior-changed` / `CLASS_S`), NOT hard BLOCKED.
    # Hard BLOCKED is reserved for proof escapes (`NEW_ESCAPE_HATCH:*`),
    # `DE_VERIFIED_FUNCTION`, `NO_DECREASES_ADDED`, `POSTCONDITION_REMOVED`, and
    # `NEW_PROJECT_TRUSTED_AXIOM`.
    _REVIEW_ONLY_VERUS_FLAGS = frozenset({
        "CONST_VALUE_CHANGED",
        "CONST_REMOVED",
        "POSTCONDITION_CHANGED",
        "POSTCONDITION_SHORTENED",
        "PRECONDITION_CHANGED",
    })

    has_formula_change = False
    for fw, rep in sorted(verus_reports.items()):
        if rep.get("formula_diffs"):
            has_formula_change = True
        vc_details = ((rep.get("surfaces") or {}).get("verus_contracts") or {}).get("details") or []
        detail_by_target: Dict[str, Mapping[str, Any]] = {}
        for cd in vc_details:
            if isinstance(cd, Mapping):
                key_t = f"{cd.get('file', '')}::{cd.get('name', '')}"
                detail_by_target[key_t] = cd
        flags = (rep.get("surfaces", {}).get("trust_hygiene", {}) or {}).get("anti_gaming_flags", [])
        for fl in flags:
            fl_kind = str(fl.get("kind", "ALERT"))
            fl_target = str(fl.get("target", ""))
            fl_detail = str(fl.get("detail", ""))
            sev = "REVIEW" if fl_kind in _REVIEW_ONLY_VERUS_FLAGS else "BLOCKED"
            if fl_kind == "POSTCONDITION_CHANGED":
                cd = detail_by_target.get(fl_target)
                if cd is not None:
                    ret_b = str(cd.get("returns_before") or "").strip()
                    ret_a = str(cd.get("returns_after") or "").strip()
                    ens_b = str(cd.get("ensures_before") or "").strip()
                    ens_a = str(cd.get("ensures_after") or "").strip()
                    if ret_b == ret_a and _is_pure_postcondition_strengthening(ens_b, ens_a):
                        fl_detail = "postcondition strengthened — review new guarantee"
            findings.append({
                "severity": sev,
                "kind": f"verus:{fl_kind}",
                "target": f"{fw}:{fl_target}",
                "detail": fl_detail,
            })

    # Policy JSON regressions (`hepqual/policies/*.json` or `tools/hepqual/policies/*.json`)
    for rel in changed_files:
        if not _is_policy_file(rel):
            continue
        b_txt = _git_show_file(repo, base, rel)
        h_txt = _git_show_file(repo, head, rel)
        if not b_txt or not h_txt:
            continue
        try:
            bp = strict_json_loads(b_txt)
            hp = strict_json_loads(h_txt)
            if not isinstance(bp, dict) or not isinstance(hp, dict):
                raise ValueError("Policy JSON root must be an object")
        except Exception as exc:
            findings.append({
                "severity": "BLOCKED",
                "kind": "policy_invalid_json",
                "target": rel,
                "detail": f"Invalid policy JSON in '{rel}': {exc}",
            })
            continue
        for k, bval in (bp.get("structural_max") or {}).items():
            hval = (hp.get("structural_max") or {}).get(k)
            if hval is None:
                findings.append({"severity": "BLOCKED", "kind": "policy_ceiling_removed", "target": f"{rel}:{k}", "detail": f"Removed structural ceiling '{k}' (was {bval})"})
            elif float(hval) > float(bval):
                findings.append({"severity": "BLOCKED", "kind": "policy_ceiling_raised", "target": f"{rel}:{k}", "detail": f"Raised ceiling '{k}' {bval} -> {hval}"})
        for k, bval in (bp.get("complexity_max") or {}).items():
            hval = (hp.get("complexity_max") or {}).get(k)
            if hval is None or float(hval) > float(bval):
                findings.append({"severity": "BLOCKED", "kind": "policy_complexity_relaxed", "target": f"{rel}:{k}", "detail": f"Relaxed complexity cap '{k}' {bval} -> {hval}"})
        for k, bval in (bp.get("structural_exact") or {}).items():
            if k not in (hp.get("structural_exact") or {}):
                findings.append({"severity": "BLOCKED", "kind": "policy_exact_removed", "target": f"{rel}:{k}", "detail": f"Removed exact structural check '{k}' (was {bval})"})
        if float(hp.get("max_cpu_work_amp", 1.5)) > float(bp.get("max_cpu_work_amp", 1.5)):
            findings.append({"severity": "BLOCKED", "kind": "policy_cpu_amp_raised", "target": rel, "detail": f"Raised max_cpu_work_amp {bp.get('max_cpu_work_amp')} -> {hp.get('max_cpu_work_amp')}"})
        if int(hp.get("min_pairs", 5)) < int(bp.get("min_pairs", 5)):
            findings.append({"severity": "BLOCKED", "kind": "policy_min_pairs_lowered", "target": rel, "detail": f"Lowered min_pairs {bp.get('min_pairs')} -> {hp.get('min_pairs')}"})
        for k, bval in (bp.get("max_regression") or {}).items():
            hval = (hp.get("max_regression") or {}).get(k)
            if hval is None or float(hval) > float(bval):
                findings.append({"severity": "BLOCKED", "kind": "policy_regression_cap_raised", "target": f"{rel}:{k}", "detail": f"Relaxed max_regression '{k}' {bval} -> {hval}"})

    # Effective manifest ratchet/build_cmd/backends weakening (`verikon.toml` takes precedence over `hepqual.toml`).
    # Resolving the effective manifest at BASE and HEAD ensures introducing a weaker `verikon.toml`
    # while leaving `hepqual.toml` intact is always compared against BASE `hepqual.toml` and blocked.
    if "verikon.toml" in changed_files or "hepqual.toml" in changed_files:
        b_name: Optional[str] = None
        b_toml: Optional[str] = None
        for cand in ("verikon.toml", "hepqual.toml"):
            txt = _git_show_file(repo, base, cand)
            if txt is not None:
                b_name, b_toml = cand, txt
                break

        h_name: Optional[str] = None
        h_toml: Optional[str] = None
        for cand in ("verikon.toml", "hepqual.toml"):
            txt = _git_show_file(repo, head, cand)
            if txt is not None:
                h_name, h_toml = cand, txt
                break

        if b_toml is not None and h_toml is None:
            findings.append({
                "severity": "BLOCKED",
                "kind": "manifest_deleted",
                "target": b_name or "verikon.toml",
                "detail": f"Deleted effective manifest '{b_name}'",
            })
        elif b_toml is None and h_toml is not None:
            try:
                _parse_manifest_targets_strict(h_toml, source=f"HEAD:{h_name}")
            except Exception as exc:
                findings.append({
                    "severity": "BLOCKED",
                    "kind": "manifest_invalid_head",
                    "target": h_name or "verikon.toml",
                    "detail": f"Invalid newly added manifest '{h_name}': {exc}",
                })
        elif b_toml is not None and h_toml is not None:
            mf_rel = h_name or b_name or "verikon.toml"
            bt: Optional[Dict[str, Dict[str, Any]]] = None
            ht: Optional[Dict[str, Dict[str, Any]]] = None
            try:
                bt = _parse_manifest_targets_strict(b_toml, source=f"BASE:{b_name}")
            except Exception as exc:
                findings.append({
                    "severity": "BLOCKED",
                    "kind": "manifest_invalid_base",
                    "target": b_name or mf_rel,
                    "detail": f"Invalid BASE manifest '{b_name}' (fail-closed): {exc}",
                })
            if bt is not None:
                try:
                    ht = _parse_manifest_targets_strict(h_toml, source=f"HEAD:{h_name}")
                except Exception as exc:
                    findings.append({
                        "severity": "BLOCKED",
                        "kind": "manifest_invalid_head",
                        "target": mf_rel,
                        "detail": f"Invalid HEAD manifest '{h_name}' (fail-closed): {exc}",
                    })

            if bt is not None and ht is not None:
                for fw_name, bcfg in sorted(bt.items()):
                    hcfg = ht.get(fw_name)
                    if hcfg is None:
                        findings.append({
                            "severity": "BLOCKED",
                            "kind": "manifest_framework_removed",
                            "target": f"{mf_rel}:{fw_name}",
                            "detail": f"Removed target/framework '{fw_name}' from effective manifest {mf_rel}",
                        })
                        continue
                    if bcfg["path"] != hcfg["path"]:
                        findings.append({
                            "severity": "BLOCKED",
                            "kind": "manifest_path_changed",
                            "target": f"{mf_rel}:{fw_name}",
                            "detail": f"Changed path for '{fw_name}': {bcfg['path']!r} -> {hcfg['path']!r}",
                        })
                    if bcfg["build_cmd"] and hcfg["build_cmd"] != bcfg["build_cmd"]:
                        kind = "manifest_build_removed" if not hcfg["build_cmd"] else "manifest_build_changed"
                        findings.append({
                            "severity": "BLOCKED",
                            "kind": kind,
                            "target": f"{mf_rel}:{fw_name}",
                            "detail": f"Modified build_cmd for '{fw_name}': {bcfg['build_cmd']!r} -> {hcfg['build_cmd']!r}",
                        })
                    if bcfg["generate_cmd"] and hcfg["generate_cmd"] != bcfg["generate_cmd"]:
                        findings.append({
                            "severity": "BLOCKED",
                            "kind": "manifest_generate_changed",
                            "target": f"{mf_rel}:{fw_name}",
                            "detail": f"Modified generate_cmd for '{fw_name}': {bcfg['generate_cmd']!r} -> {hcfg['generate_cmd']!r}",
                        })
                    if bcfg["lean_cmd"] and hcfg["lean_cmd"] != bcfg["lean_cmd"]:
                        kind = "manifest_lean_removed" if not hcfg["lean_cmd"] else "manifest_lean_changed"
                        findings.append({
                            "severity": "BLOCKED",
                            "kind": kind,
                            "target": f"{mf_rel}:{fw_name}",
                            "detail": f"Modified lean_cmd for '{fw_name}': {bcfg['lean_cmd']!r} -> {hcfg['lean_cmd']!r}",
                        })
                    if bcfg["lean_dir"] and hcfg["lean_dir"] != bcfg["lean_dir"]:
                        kind = "manifest_lean_removed" if not hcfg["lean_dir"] else "manifest_lean_changed"
                        findings.append({
                            "severity": "BLOCKED",
                            "kind": kind,
                            "target": f"{mf_rel}:{fw_name}",
                            "detail": f"Modified lean_dir for '{fw_name}': {bcfg['lean_dir']!r} -> {hcfg['lean_dir']!r}",
                        })
                    if bcfg["policy"] and hcfg["policy"] != bcfg["policy"]:
                        findings.append({
                            "severity": "BLOCKED",
                            "kind": "manifest_policy_changed",
                            "target": f"{mf_rel}:{fw_name}",
                            "detail": f"Modified policy for '{fw_name}': {bcfg['policy']!r} -> {hcfg['policy']!r}",
                        })
                    if bcfg["adapter"] and hcfg["adapter"] != bcfg["adapter"]:
                        findings.append({
                            "severity": "BLOCKED",
                            "kind": "manifest_adapter_changed",
                            "target": f"{mf_rel}:{fw_name}",
                            "detail": f"Modified adapter for '{fw_name}': {bcfg['adapter']!r} -> {hcfg['adapter']!r}",
                        })
                    if bcfg["parity_file"] and hcfg["parity_file"] != bcfg["parity_file"]:
                        kind = "manifest_parity_file_removed" if not hcfg["parity_file"] else "manifest_parity_file_changed"
                        findings.append({
                            "severity": "BLOCKED",
                            "kind": kind,
                            "target": f"{mf_rel}:{fw_name}",
                            "detail": f"Modified parity_file for '{fw_name}': {bcfg['parity_file']!r} -> {hcfg['parity_file']!r}",
                        })
                    if bcfg["kernels_file"] and hcfg["kernels_file"] != bcfg["kernels_file"]:
                        kind = "manifest_kernels_file_removed" if not hcfg["kernels_file"] else "manifest_kernels_file_changed"
                        findings.append({
                            "severity": "BLOCKED",
                            "kind": kind,
                            "target": f"{mf_rel}:{fw_name}",
                            "detail": f"Modified kernels_file for '{fw_name}': {bcfg['kernels_file']!r} -> {hcfg['kernels_file']!r}",
                        })
                    if bcfg["ad_fuzz"] and not hcfg["ad_fuzz"]:
                        findings.append({
                            "severity": "BLOCKED",
                            "kind": "manifest_ad_fuzz_disabled",
                            "target": f"{mf_rel}:{fw_name}",
                            "detail": f"Disabled ad_fuzz for '{fw_name}': True -> False",
                        })
                    if bcfg["native_glob"] and hcfg["native_glob"] != bcfg["native_glob"]:
                        findings.append({
                            "severity": "BLOCKED",
                            "kind": "manifest_native_glob_changed",
                            "target": f"{mf_rel}:{fw_name}",
                            "detail": f"Modified native_glob for '{fw_name}': {bcfg['native_glob']!r} -> {hcfg['native_glob']!r}",
                        })
                    for rb in sorted(bcfg["backends"] - hcfg["backends"]):
                        findings.append({
                            "severity": "BLOCKED",
                            "kind": "manifest_backend_removed",
                            "target": f"{mf_rel}:{fw_name}:{rb}",
                            "detail": f"Removed declared backend '{rb}' from '{fw_name}'",
                        })
                    for rp in sorted(bcfg["ptx_paths"] - hcfg["ptx_paths"]):
                        findings.append({
                            "severity": "BLOCKED",
                            "kind": "manifest_ptx_removed",
                            "target": f"{mf_rel}:{fw_name}:{rp}",
                            "detail": f"Removed declared PTX path '{rp}' from '{fw_name}'",
                        })
                    for rbi in sorted(bcfg["build_inputs"] - hcfg["build_inputs"]):
                        findings.append({
                            "severity": "BLOCKED",
                            "kind": "manifest_build_input_removed",
                            "target": f"{mf_rel}:{fw_name}:{rbi}",
                            "detail": f"Removed declared build_input '{rbi}' from '{fw_name}'",
                        })
                    for rpath, blim in sorted(bcfg["ratchets"].items()):
                        hlim = hcfg["ratchets"].get(rpath)
                        if hlim is None:
                            findings.append({
                                "severity": "BLOCKED",
                                "kind": "manifest_ratchet_removed",
                                "target": f"{mf_rel}:{fw_name}:{rpath}",
                                "detail": f"Removed line-count ratchet on '{rpath}' (was {blim})",
                            })
                        elif int(hlim) > int(blim):
                            findings.append({
                                "severity": "BLOCKED",
                                "kind": "manifest_ratchet_raised",
                                "target": f"{mf_rel}:{fw_name}:{rpath}",
                                "detail": f"Raised line-count ratchet on '{rpath}' {blim} -> {hlim}",
                            })

    # Tolerance relaxation, added skips/xfails, or deleted tests
    tol_re = re.compile(r"\b(rtol|atol|grad_rtol|hvp_rtol)\s*=\s*([0-9eE.+_-]+)")
    for rel in changed_files:
        if not _is_adapter_or_test_file(rel):
            continue
        diff = _git_file_diff(repo, base, head, rel)
        removed_tols: Dict[str, float] = {}
        added_tols: Dict[str, float] = {}
        added_skips = 0
        removed_tests = 0
        added_tests = 0
        for ln in diff.splitlines():
            if ln.startswith("---") or ln.startswith("+++"):
                continue
            if ln.startswith("-"):
                for m in tol_re.finditer(ln):
                    try:
                        removed_tols[m.group(1)] = float(m.group(2).replace("_", ""))
                    except ValueError:
                        pass
                if re.match(r"-\s*def\s+test_", ln):
                    removed_tests += 1
            elif ln.startswith("+"):
                for m in tol_re.finditer(ln):
                    try:
                        added_tols[m.group(1)] = float(m.group(2).replace("_", ""))
                    except ValueError:
                        pass
                if re.search(r"pytest\.mark\.(skip|xfail)|@unittest\.skip", ln):
                    added_skips += 1
                if re.match(r"\+\s*def\s+test_", ln):
                    added_tests += 1
        for k, bv in removed_tols.items():
            if k in added_tols and added_tols[k] > bv * 1.0001:
                findings.append({"severity": "BLOCKED", "kind": "tolerance_relaxed", "target": f"{rel}:{k}", "detail": f"Loosened {k} {bv:.2e} -> {added_tols[k]:.2e}"})
        if added_skips > 0:
            findings.append({"severity": "BLOCKED", "kind": "test_skip_added", "target": rel, "detail": f"Added {added_skips} skip/xfail marker(s)"})
        if removed_tests > added_tests:
            findings.append({"severity": "REVIEW", "kind": "tests_deleted", "target": rel, "detail": f"Net {removed_tests - added_tests} test function(s) removed"})

    ref_changed = [
        rel for rel in changed_files
        if Path(rel).name in ("_reference.py", "parity.json") or "golden" in Path(rel).name.lower()
    ]
    if has_formula_change and ref_changed:
        findings.append({
            "severity": "REVIEW",
            "kind": "goalposts_moved",
            "target": ", ".join(ref_changed[:3]),
            "detail": "Reference/golden data changed in the same PR as a formula edit — verify independently against paper/upstream.",
        })

    protected_touched = [rel for rel in changed_files if _is_protected_path(rel)]
    if protected_touched and not any(f["severity"] == "BLOCKED" for f in findings):
        findings.append({
            "severity": "REVIEW",
            "kind": "protected_surface_changed",
            "target": ", ".join(protected_touched[:4]),
            "detail": f"{len(protected_touched)} CODEOWNERS-protected acceptance/CI file(s) modified",
        })

    return findings


def classify_pr(
    changed_files: Sequence[str],
    verus_reports: Mapping[str, Dict[str, Any]],
    *,
    repo: Optional[Path] = None,
) -> Tuple[str, List[str], bool]:
    """Deterministically classify PR archetype via a strict allowlist (`M > B > P > D > T`).

    ONLY explicitly non-executable presentation files (`README.md`, `paper/**`, `LICENSE`, `.gitignore`)
    map to silent Docs/Tooling (`T`, `skip_comment=True`). Any C++/CUDA/YAML/JSON/TXT/NPZ/spec or
    unrecognized file defaults to Science/Code Review (`M`), NEVER silent `T` or suppressed PR comment.
    """
    if not changed_files:
        return "T", ["T"], True
    if all(_is_presentation_doc_only(f) for f in changed_files):
        return "T", ["T"], True

    types: Set[str] = set()
    for rep in verus_reports.values():
        fdiffs = rep.get("formula_diffs") or []
        if fdiffs:
            types.add("B" if all(fd.get("guard_only") for fd in fdiffs) else "M")
        nm = rep.get("surfaces", {}).get("numeric_ir_in_verus", {}) or {}
        if nm.get("changed_functions", 0) > 0 and "M" not in types:
            types.add("M")
        vc = rep.get("surfaces", {}).get("verus_contracts", {}) or {}
        if vc.get("const_changes", 0) > 0 and "M" not in types:
            types.add("M")

    science_exts = _effective_science_exts(repo)
    for f in changed_files:
        low = f.replace("\\", "/").lower()
        name = Path(low).name
        if _is_presentation_doc_only(f):
            types.add("T")
        elif ".spec." in name or low.endswith(science_exts):
            types.add("M")
        elif any(k in low for k in ("_verified_kernels.py", "_reference.py", "param_models.py", "morph", "pdfs.py", "splines.py", "kernels")):
            types.add("M")
        elif any(k in low for k in _PERF_KEYWORDS):
            types.add("P")
        elif any(k in low for k in _NUMERICAL_IO_KEYWORDS):
            types.add("B")
        elif low.endswith(".py") and any(k in low for k in _DIAGNOSTIC_KEYWORDS):
            types.add("D")
        elif (
            low.startswith(("tools/", "verikon/", "hepqual/", "tests/", ".agents/"))
            or name.startswith("test_")
            or name in ("build.sh", "pyproject.toml", "cargo.toml", "cargo.lock")
        ) and low.endswith((".py", ".sh", ".toml", ".lock")):
            types.add("T")
        elif low.endswith((".py", ".rs", ".lean")):
            types.add("B")
        else:
            # Strict allowlist: any unrecognized extension defaults to Science/Code Review (`M`)
            types.add("M")

    priority = ["M", "B", "P", "D", "T"]
    ordered = [t for t in priority if t in types] or ["M"]
    return ordered[0], ordered, False


_KNOWN_RECEIPT_KINDS = frozenset({
    "guard",
    "delta",
    "diff_coverage",
    "verus_build",
    "build",
    "lean_proofs",
    "mine",
    "qualification",
    "structural",
    "measured",
    "compare",
    "audit",
})


def _outcome_fields_error(
    rec: Mapping[str, Any],
    label: str,
    *,
    require_present: bool = True,
) -> Optional[str]:
    """Validate types and PASS/FAIL consistency of `verdict`, `status`, and `pass` on a receipt or check."""
    has_verdict = "verdict" in rec
    has_status = "status" in rec
    has_pass = "pass" in rec
    verdict = rec.get("verdict")
    status = rec.get("status")
    pass_val = rec.get("pass")

    if has_pass and not isinstance(pass_val, bool):
        return f"{label} has non-boolean pass={pass_val!r}"
    if has_verdict and (not isinstance(verdict, str) or not verdict.strip()):
        return f"{label} has invalid verdict={verdict!r}"
    if has_status and (not isinstance(status, str) or not status.strip()):
        return f"{label} has invalid status={status!r}"
    if require_present and not (has_verdict or has_status or has_pass):
        return f"{label} lacks explicit verdict/status/pass field"

    claims_pass = (
        (has_verdict and verdict == "PASS")
        or (has_status and status == "PASS")
        or (has_pass and pass_val is True)
    )
    if claims_pass:
        if has_verdict and verdict != "PASS":
            return f"{label} has contradictory verdict={verdict!r} (contradicts PASS)"
        if has_status and status != "PASS":
            return f"{label} has contradictory status={status!r} (contradicts PASS)"
        if has_pass and pass_val is not True:
            return f"{label} has contradictory pass={pass_val!r} (contradicts PASS)"
    return None


def _is_strict_pass(rec: Mapping[str, Any]) -> bool:
    """Return True iff `rec` affirmatively and consistently reports PASS with valid types."""
    if _outcome_fields_error(rec, "receipt", require_present=True) is not None:
        return False
    return (
        (rec.get("verdict") == "PASS")
        or (rec.get("status") == "PASS")
        or (rec.get("pass") is True)
    )


def _is_audit_blocking(rec: Mapping[str, Any]) -> bool:
    """Return True iff a `verus_audit` receipt reports `ci_blocked` or a failing/malformed outcome."""
    if "ci_blocked" in rec:
        cb = rec.get("ci_blocked")
        if not isinstance(cb, bool) or cb is True:
            return True
    if "pass" in rec and rec.get("pass") is not True:
        return True
    if "verdict" in rec:
        v = rec.get("verdict")
        if not isinstance(v, str) or not v.strip():
            return True
        if v.strip().upper().startswith(("FAIL", "ERROR", "BLOCKED")):
            return True
    if "status" in rec:
        s = rec.get("status")
        if not isinstance(s, str) or not s.strip() or s != "PASS":
            return True
    return False


def _target_scoped_key(fw: str, data: Mapping[str, Any]) -> str:
    """Key receipts by framework + non-CPU execution target so CPU and GPU receipts never collide."""
    tgt = str(data.get("target") or "").strip().lower()
    if tgt and tgt != "cpu":
        return f"{fw}::{tgt}"
    return fw


def _receipts_for_framework(bucket: Mapping[str, Any], fw: str) -> List[Tuple[str, Mapping[str, Any]]]:
    """Return all `(key, receipt)` entries in `bucket` whose exact framework equals `fw` (across targets).

    Never matches via string prefix (`k.startswith(f"{fw}::")`), preventing `"demo::other"` from
    substituting for `"demo"`.
    """
    out: List[Tuple[str, Mapping[str, Any]]] = []
    for k, rec in sorted(bucket.items()):
        if not isinstance(rec, Mapping):
            continue
        if "framework" in rec:
            rec_fw = rec.get("framework")
            if isinstance(rec_fw, str) and rec_fw.strip() == fw:
                out.append((k, rec))
        elif k == fw:
            out.append((k, rec))
    return out


def _dc_targets_list(dc: Mapping[str, Any]) -> Optional[List[str]]:
    """Return validated list of non-empty target strings if `targets` is present on `dc`, else `None`."""
    if "targets" not in dc:
        return None
    raw_t = dc.get("targets")
    if not isinstance(raw_t, list) or len(raw_t) == 0:
        return []
    out: List[str] = []
    for item in raw_t:
        if not isinstance(item, str) or not item.strip():
            return []
        out.append(item.strip())
    return out


def _receipt_covered_targets(rec: Mapping[str, Any]) -> Optional[Set[str]]:
    """Authoritative target-scope resolver for `guard` and `diff_coverage` receipts.

    Returns:
      - `None` ONLY when genuinely repository-wide (no `targets`, no scalar `target`, AND `framework` absent or `"all"`).
      - `set(targets)` whenever `targets` is present and valid (and contains no `"all"`) — EVEN IF
        `framework == "all"` or `framework` is omitted! (Explicit target lists always constrain repo-wide receipts.)
      - `{framework}` when `framework` is a specific target name (and `targets` is absent).
      - `{target}` when BOTH `framework` and `targets` are absent and scalar `target` is present.
      - `set()` (covers nothing) if `targets`, `framework`, or scalar `target` is malformed, wildcarded, or contradictory.
    """
    has_fw = "framework" in rec
    fw = ""
    if has_fw:
        raw_fw = rec.get("framework")
        if not isinstance(raw_fw, str) or not raw_fw.strip():
            return set()
        fw = raw_fw.strip()

    has_tgt = "target" in rec
    tgt = ""
    if has_tgt:
        raw_tgt = rec.get("target")
        if not isinstance(raw_tgt, str) or not raw_tgt.strip():
            return set()
        tgt = raw_tgt.strip()
        if tgt == "all":
            return set()

    if "targets" in rec:
        tlist = _dc_targets_list(rec)
        if not tlist:
            return set()
        tset = set(tlist)
        if "all" in tset:
            return set()
        if fw and fw != "all":
            if any(t != fw for t in tset):
                return set()
            if has_tgt and tgt != fw:
                return set()
            return {fw}
        if has_tgt:
            if any(t != tgt for t in tset):
                return set()
            return {tgt}
        return tset

    if fw:
        if fw == "all":
            if has_tgt:
                return set()
            return None
        if has_tgt and tgt != fw:
            return set()
        return {fw}

    if has_tgt:
        return {tgt}

    return None


def _receipt_scope_key(rec: Mapping[str, Any], *, fallback: str = "all") -> str:
    """Derive canonical storage key for `guard`/`diff_coverage` from `_receipt_covered_targets`."""
    covered = _receipt_covered_targets(rec)
    if covered is None:
        return "all"
    if len(covered) == 1:
        return next(iter(covered))
    if covered:
        return ",".join(sorted(covered))
    return fallback


def _receipts_covering_framework(
    bucket: Mapping[str, Any],
    fw: str,
) -> List[Tuple[str, Mapping[str, Any]]]:
    """Return all `(key, receipt)` entries in `bucket` whose authoritative scope covers `fw`."""
    out: List[Tuple[str, Mapping[str, Any]]] = []
    for k, rec in sorted(bucket.items()):
        if not isinstance(rec, Mapping):
            continue
        if "targets" in rec or "framework" in rec or "target" in rec:
            covered = _receipt_covered_targets(rec)
            if covered is None or fw in covered:
                out.append((k, rec))
        elif k in (fw, "all"):
            out.append((k, rec))
    return out


def _guard_for_framework(
    guard_map: Mapping[str, Any],
    fw: str,
) -> List[Tuple[str, Mapping[str, Any]]]:
    """Return `guard` receipts whose authoritative scope covers framework `fw`."""
    return _receipts_covering_framework(guard_map, fw)


def _diff_coverage_for_framework(
    dc_map: Mapping[str, Any],
    fw: str,
) -> List[Tuple[str, Mapping[str, Any]]]:
    """Return `diff_coverage` receipts whose authoritative scope covers framework `fw`."""
    return _receipts_covering_framework(dc_map, fw)


def _scope_targets_error(
    rec: Mapping[str, Any],
    kind_label: str,
    *,
    allow_all_fw: bool = False,
) -> Optional[str]:
    """Reject malformed, empty, wildcarded, or contradictory `framework`/`targets`/`target` scopes."""
    if "targets" in rec:
        tlist = _dc_targets_list(rec)
        if not tlist:
            return (
                f"{kind_label} receipt has invalid `targets`={rec.get('targets')!r} "
                "(expected non-empty list of non-empty strings)"
            )
        if "all" in tlist:
            return (
                f"{kind_label} receipt has invalid wildcard 'all' in `targets`={tlist!r} "
                "(use framework='all' without `targets` for repo-wide scope)"
            )
        raw_fw = rec.get("framework")
        fw = raw_fw.strip() if isinstance(raw_fw, str) else ""
        if fw and not (allow_all_fw and fw == "all"):
            bad = [t for t in tlist if t != fw]
            if bad:
                return (
                    f"{kind_label} receipt has contradictory scope: "
                    f"framework={fw!r} vs targets={tlist!r}"
                )
    if "target" in rec:
        raw_tgt = rec.get("target")
        if not isinstance(raw_tgt, str) or not raw_tgt.strip():
            return (
                f"{kind_label} receipt has invalid scalar `target`={raw_tgt!r} "
                "(expected non-empty string)"
            )
        tgt = raw_tgt.strip()
        if allow_all_fw:
            if tgt == "all":
                return (
                    f"{kind_label} receipt has invalid wildcard 'all' in scalar `target`={raw_tgt!r} "
                    "(use framework='all' for repo-wide scope)"
                )
            raw_fw = rec.get("framework")
            fw = raw_fw.strip() if isinstance(raw_fw, str) else ""
            if fw == "all":
                return (
                    f"{kind_label} receipt has contradictory scope: "
                    f"framework='all' vs scalar target={tgt!r}"
                )
            if fw and tgt != fw:
                return (
                    f"{kind_label} receipt has contradictory scope: "
                    f"framework={fw!r} vs scalar target={tgt!r}"
                )
            if "targets" in rec:
                tlist = _dc_targets_list(rec) or []
                if any(t != tgt for t in tlist):
                    return (
                        f"{kind_label} receipt has contradictory scope: "
                        f"targets={tlist!r} vs scalar target={tgt!r}"
                    )
    return None


def _perf_checks_error(
    rec: Mapping[str, Any],
    kind_label: str,
    *,
    require_non_empty: bool = False,
) -> Optional[str]:
    """Validate top-level outcome and every nested check in `checks[]` on structural/measured/compare receipts."""
    sc_err = _scope_targets_error(rec, kind_label, allow_all_fw=False)
    if sc_err is not None:
        return sc_err
    oc_err = _outcome_fields_error(rec, f"{kind_label} receipt", require_present=True)
    if oc_err is not None:
        return oc_err
    if "checks" not in rec:
        if require_non_empty and _is_strict_pass(rec):
            return f"{kind_label} receipt claims PASS without required non-empty `checks`"
        return None
    checks = rec.get("checks")
    if not isinstance(checks, list):
        return f"{kind_label} receipt has malformed non-list `checks`"
    if _is_strict_pass(rec):
        if require_non_empty and len(checks) == 0:
            return f"{kind_label} receipt claims PASS with empty `checks`"
        for idx, c in enumerate(checks):
            if not isinstance(c, Mapping):
                return f"{kind_label} `checks[{idx}]` is not an object"
            c_err = _outcome_fields_error(c, f"{kind_label} `checks[{idx}]`", require_present=True)
            if c_err is not None:
                return c_err
            if not _is_strict_pass(c):
                return (
                    f"{kind_label} `checks[{idx}]` did not pass "
                    f"(verdict={c.get('verdict')!r}, status={c.get('status')!r}, pass={c.get('pass')!r})"
                )
    return None


def _diff_coverage_pass_error(dc: Mapping[str, Any]) -> Optional[str]:
    """Return an error string if a `diff_coverage` receipt does not prove a valid, consistent PASS."""
    if "framework" in dc:
        raw_fw = dc.get("framework")
        if not isinstance(raw_fw, str) or not raw_fw.strip():
            return f"diff_coverage receipt has invalid `framework`={raw_fw!r}"
    sc_err = _scope_targets_error(dc, "diff_coverage", allow_all_fw=True)
    if sc_err is not None:
        return sc_err
    if "has_unexercised_diff" in dc and not isinstance(dc.get("has_unexercised_diff"), bool):
        return f"diff_coverage receipt has non-boolean `has_unexercised_diff`={dc.get('has_unexercised_diff')!r}"
    oc_err = _outcome_fields_error(dc, "diff_coverage receipt", require_present=True)
    if oc_err is not None:
        return oc_err
    if not _is_strict_pass(dc):
        return (
            f"diff_coverage receipt did not pass "
            f"(verdict={dc.get('verdict')!r}, status={dc.get('status')!r}, pass={dc.get('pass')!r})"
        )
    if "binary_source_files" in dc:
        bsf = dc.get("binary_source_files")
        if not isinstance(bsf, list):
            return f"diff_coverage receipt has non-list `binary_source_files`: {bsf!r}"
        if len(bsf) > 0:
            return f"diff_coverage receipt reports binary source file(s): {', '.join(str(x) for x in bsf)}"
    for lf_field in ("missing_files", "unmatched_files"):
        if lf_field in dc:
            lf_v = dc.get(lf_field)
            if not isinstance(lf_v, list):
                return f"diff_coverage receipt has non-list `{lf_field}`"
            if len(lf_v) > 0:
                return f"diff_coverage receipt reports {len(lf_v)} `{lf_field}`"
    for uf_field in ("uncovered_lines", "uncovered_branches"):
        if uf_field not in dc:
            return f"diff_coverage receipt claims PASS without explicit `{uf_field}` (0 or [])"
        rv = dc.get(uf_field)
        valid_uf = isinstance(rv, list) or (isinstance(rv, int) and not isinstance(rv, bool) and rv >= 0)
        if not valid_uf:
            return f"diff_coverage receipt has invalid `{uf_field}`={rv!r}"
    for cnt_field in (
        "changed_lines",
        "changed_lines_total",
        "changed_executable_lines",
        "covered_lines",
        "changed_branches",
        "covered_branches",
        "unmapped_lines",
    ):
        if cnt_field in dc:
            cv = dc.get(cnt_field)
            if isinstance(cv, bool) or not isinstance(cv, int) or cv < 0:
                return f"diff_coverage receipt has invalid `{cnt_field}`={cv!r}"
    if "unmapped_lines" not in dc or dc.get("unmapped_lines") != 0:
        return f"diff_coverage receipt lacks explicit `unmapped_lines == 0` (got {dc.get('unmapped_lines')!r})"
    present_changed = [
        (ck, dc[ck])
        for ck in ("changed_executable_lines", "changed_lines", "changed_lines_total")
        if ck in dc
    ]
    if not present_changed:
        return (
            "diff_coverage receipt claims PASS without explicit non-negative integer "
            "`changed_lines`/`changed_lines_total`/`changed_executable_lines`"
        )
    first_k, first_v = present_changed[0]
    for ok, ov in present_changed[1:]:
        if ov != first_v:
            return f"diff_coverage receipt has contradictory changed-line aliases: {first_k}={first_v} vs {ok}={ov}"
    _, n_ul = _dc_uncovered_items_and_count(dc.get("uncovered_lines"))
    _, n_ub = _dc_uncovered_items_and_count(dc.get("uncovered_branches"))
    if "covered_lines" in dc:
        cov_l = dc["covered_lines"]
        if cov_l + n_ul != first_v:
            return (
                f"diff_coverage receipt has contradictory line counts: "
                f"covered_lines={cov_l} + uncovered_lines={n_ul} != {first_k}={first_v}"
            )
    if n_ul > 0 or n_ub > 0 or dc.get("has_unexercised_diff") is True:
        return f"diff_coverage receipt reports uncovered_lines={n_ul}, uncovered_branches={n_ub}"
    if "changed_branches" in dc:
        ch_b = dc["changed_branches"]
        if ch_b > 0 and "covered_branches" not in dc:
            return (
                f"diff_coverage receipt reports changed_branches={ch_b} > 0 "
                "without explicit `covered_branches`"
            )
        if "covered_branches" in dc:
            cov_b = dc["covered_branches"]
            if cov_b + n_ub != ch_b or cov_b < ch_b:
                return (
                    f"diff_coverage receipt has contradictory branch counts: "
                    f"covered_branches={cov_b} + uncovered_branches={n_ub} != changed_branches={ch_b}"
                )
    return None


def _extract_build_row_target(item: Mapping[str, Any], idx: int) -> Tuple[str, Optional[str]]:
    """Require a valid non-empty string `target` (or `framework`) on a `verus_build`/`build` result row."""
    raw_t = item.get("target")
    raw_f = item.get("framework")
    if "target" in item and raw_t is not None and (not isinstance(raw_t, str) or not raw_t.strip()):
        return "", f"verus_build `results[{idx}]` has invalid non-string or empty `target`={raw_t!r}"
    if "framework" in item and raw_f is not None and (not isinstance(raw_f, str) or not raw_f.strip()):
        return "", f"verus_build `results[{idx}]` has invalid non-string or empty `framework`={raw_f!r}"
    t_str = raw_t.strip() if isinstance(raw_t, str) else ""
    f_str = raw_f.strip() if isinstance(raw_f, str) else ""
    if t_str and f_str and t_str != f_str:
        return "", f"verus_build `results[{idx}]` has contradictory target={t_str!r} vs framework={f_str!r}"
    name = t_str or f_str
    if not name:
        return "", f"verus_build `results[{idx}]` is missing required non-empty string `target` (or `framework`)"
    return name, None


def _verus_build_pass_error(vb: Mapping[str, Any]) -> Optional[str]:
    """Return an error string if a `verus_build` receipt does not prove a valid passing build."""
    sc_err = _scope_targets_error(vb, "verus_build", allow_all_fw=False)
    if sc_err is not None:
        return sc_err
    if "pass" in vb and vb.get("pass") is not True:
        return f"verus_build pass is not true (got verdict={vb.get('verdict')!r}, pass={vb.get('pass')!r})"
    oc_err = _outcome_fields_error(vb, "verus_build receipt", require_present=True)
    if oc_err is not None:
        return oc_err
    if not _is_strict_pass(vb):
        return (
            f"verus_build did not pass "
            f"(verdict={vb.get('verdict')!r}, status={vb.get('status')!r}, pass={vb.get('pass')!r})"
        )

    if "results" not in vb:
        return "verus_build receipt is missing required `results` list"
    res_list = vb.get("results")
    if not isinstance(res_list, list) or len(res_list) == 0:
        return "verus_build receipt claims PASS with empty or non-list `results`"
    row_targets: List[str] = []
    for idx, item in enumerate(res_list):
        if not isinstance(item, Mapping):
            return f"verus_build `results[{idx}]` is not an object"
        if item.get("pass") is not True:
            return f"verus_build `results[{idx}]` lacks explicit `pass == true`"
        item_err = _outcome_fields_error(item, f"verus_build `results[{idx}]`", require_present=True)
        if item_err is not None:
            return item_err
        if not _is_strict_pass(item):
            return (
                f"verus_build `results[{idx}]` did not pass "
                f"(verdict={item.get('verdict')!r}, status={item.get('status')!r}, pass={item.get('pass')!r})"
            )
        t_name, t_err = _extract_build_row_target(item, idx)
        if t_err is not None:
            return t_err
        row_targets.append(t_name)
    fw_claim = str(vb.get("framework", "") or "").strip()
    if fw_claim and fw_claim not in row_targets:
        return f"verus_build claims framework={fw_claim!r} but passing results cover only {row_targets!r}"
    return None


_FORBIDDEN_CHECK_STATUS_RE = re.compile(
    r"\b(?:FAIL|ERROR|BLOCKED|MISSING|MISSING_EVIDENCE|INCONCLUSIVE)\b"
)


def _validate_native_guard_string_check(check_str: str) -> Optional[str]:
    """Validate a native `verikon guard` string check entry (`<name> => PASS` or `<name> => PASS (...)`).

    Rejects multi-arrow chains (`a => PASS => FAIL`), semicolon-chained failures (`a => FAIL; b => PASS`),
    or any embedded failure/error/missing/inconclusive status token.
    """
    if " => " not in check_str:
        return f"string check lacks ' => PASS' format: {check_str!r}"
    parts = check_str.split(" => ")
    if len(parts) != 2:
        return f"string check contains ambiguous multiple ' => ' separators: {check_str!r}"
    lhs, rhs = parts[0].strip(), parts[1].strip()
    if not lhs:
        return f"string check missing check name before ' => ': {check_str!r}"
    if "=>" in lhs or "=>" in rhs:
        return f"string check contains extra '=>' token: {check_str!r}"
    if not (rhs == "PASS" or (rhs.startswith("PASS (") and rhs.endswith(")"))):
        return f"string check does not explicitly report PASS: {check_str!r}"
    if _FORBIDDEN_CHECK_STATUS_RE.search(lhs) or _FORBIDDEN_CHECK_STATUS_RE.search(rhs):
        return f"string check contains contradictory failure/error status: {check_str!r}"
    return None


def _dc_uncovered_items_and_count(raw_val: Any) -> Tuple[List[Any], int]:
    """Normalize `diff_coverage` uncovered lines/branches from either Python (list) or native (int)."""
    if isinstance(raw_val, list):
        return list(raw_val), len(raw_val)
    if isinstance(raw_val, int) and not isinstance(raw_val, bool):
        return [], max(0, raw_val)
    return [], 0


def _checks_and_backends_error(rec: Mapping[str, Any], kind_label: str) -> Optional[str]:
    """Reject `qualification`/`guard` receipts with missing/non-empty unverified_backends or empty/unproven/contradictory/non-PASS checks."""
    sc_err = _scope_targets_error(rec, kind_label, allow_all_fw=(kind_label == "guard"))
    if sc_err is not None:
        return sc_err
    if "unverified_backends" not in rec:
        return f"{kind_label} receipt is missing required `unverified_backends` list"
    ub = rec.get("unverified_backends")
    if not isinstance(ub, list):
        return f"{kind_label} receipt has malformed non-list `unverified_backends`"
    if len(ub) > 0:
        return f"{kind_label} receipt lists unverified_backends: {', '.join(str(x) for x in ub)}"

    oc_err = _outcome_fields_error(rec, f"{kind_label} receipt", require_present=True)
    if oc_err is not None:
        return oc_err

    claims_pass = _is_strict_pass(rec)
    if not claims_pass and kind_label == "guard":
        # Guard receipts MUST affirmatively prove PASS: any non-PASS verdict/status or pass=False blocks!
        return (
            f"guard receipt did not pass "
            f"(verdict={rec.get('verdict')!r}, status={rec.get('status')!r}, pass={rec.get('pass')!r})"
        )

    if claims_pass or kind_label == "guard":
        checks = rec.get("checks")
        if not isinstance(checks, list) or len(checks) == 0:
            return f"{kind_label} receipt claims PASS with empty or missing `checks`"
        for idx, c in enumerate(checks):
            if kind_label == "guard" and isinstance(c, str):
                s_err = _validate_native_guard_string_check(c)
                if s_err is not None:
                    return f"{kind_label} `checks[{idx}]`: {s_err}"
                continue
            if not isinstance(c, Mapping):
                return f"{kind_label} `checks[{idx}]` is not an object"
            c_err = _outcome_fields_error(c, f"{kind_label} `checks[{idx}]`", require_present=True)
            if c_err is not None:
                return c_err
            if not _is_strict_pass(c):
                return (
                    f"{kind_label} `checks[{idx}]` did not pass "
                    f"(verdict={c.get('verdict')!r}, status={c.get('status')!r}, pass={c.get('pass')!r})"
                )
    return None


def _merge_verus_audit(live: Dict[str, Any], supplied: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Keep live audit authoritative while conservatively preserving any extra findings from a supplied receipt."""
    if not isinstance(supplied, Mapping):
        return live
    merged = dict(live)
    live_fdiffs = list(live.get("formula_diffs") or [])
    seen_fd = {json.dumps(x, sort_keys=True, default=str) for x in live_fdiffs}
    for fd in (supplied.get("formula_diffs") or []):
        key = json.dumps(fd, sort_keys=True, default=str)
        if key not in seen_fd:
            live_fdiffs.append(fd)
            seen_fd.add(key)
    merged["formula_diffs"] = live_fdiffs

    live_surf = dict(live.get("surfaces") or {})
    sup_surf = supplied.get("surfaces") or {}

    l_th = dict(live_surf.get("trust_hygiene") or {})
    s_th = sup_surf.get("trust_hygiene") or {}
    l_flags = list(l_th.get("anti_gaming_flags") or [])
    seen_fl = {json.dumps(x, sort_keys=True, default=str) for x in l_flags}
    for fl in (s_th.get("anti_gaming_flags") or []):
        key = json.dumps(fl, sort_keys=True, default=str)
        if key not in seen_fl:
            l_flags.append(fl)
            seen_fl.add(key)
    l_th["anti_gaming_flags"] = l_flags
    l_th["new_escape_hatches"] = max(
        int(l_th.get("new_escape_hatches", 0)),
        int(s_th.get("new_escape_hatches", 0)),
    )
    live_surf["trust_hygiene"] = l_th

    l_vc = dict(live_surf.get("verus_contracts") or {})
    s_vc = sup_surf.get("verus_contracts") or {}
    for ck in ("public_changes", "spec_fn_changes", "const_changes"):
        l_vc[ck] = max(int(l_vc.get(ck, 0)), int(s_vc.get(ck, 0)))
    live_surf["verus_contracts"] = l_vc

    l_nm = dict(live_surf.get("numeric_ir_in_verus") or {})
    s_nm = sup_surf.get("numeric_ir_in_verus") or {}
    l_det = list(l_nm.get("details") or [])
    seen_det = {json.dumps(x, sort_keys=True, default=str) for x in l_det}
    for d in (s_nm.get("details") or []):
        key = json.dumps(d, sort_keys=True, default=str)
        if key not in seen_det:
            l_det.append(d)
            seen_det.add(key)
    l_nm["details"] = l_det
    l_nm["changed_functions"] = max(
        int(l_nm.get("changed_functions", 0)),
        int(s_nm.get("changed_functions", 0)),
        len(l_det),
    )
    live_surf["numeric_ir_in_verus"] = l_nm

    if "head_summary" not in merged and isinstance(supplied.get("head_summary"), Mapping):
        merged["head_summary"] = dict(supplied["head_summary"])
    merged["surfaces"] = live_surf
    sup_blocked = _is_audit_blocking(supplied)
    merged["ci_blocked"] = bool(live.get("ci_blocked")) or sup_blocked
    if sup_blocked and not live.get("ci_blocked"):
        merged["supplied_audit_blocked_detail"] = (
            f"Supplied audit receipt reported blocking outcome "
            f"(verdict={supplied.get('verdict')!r}, status={supplied.get('status')!r}, "
            f"ci_blocked={supplied.get('ci_blocked')!r})"
        )
    return merged


def load_and_validate_evidence(
    evidence_dir: Optional[Path],
    *,
    expected_head_sha: str,
    expected_base_sha: str = "",
    allow_dirty: bool = False,
    require_evidence: bool = False,
) -> Dict[str, Any]:
    """Load and cryptographically verify receipts/reports from `evidence_dir`."""
    ev: Dict[str, Any] = {
        "verus_audit": {},
        "verus_build": {},
        "lean_proofs": {},
        "qualification": {},
        "structural": {},
        "measured": {},
        "compare": {},
        "delta": {},
        "guard": {},
        "backend_guards": {},
        "diff_coverage": {},
        "mine": {},
        "integrity_errors": [],
    }
    if evidence_dir is None or not evidence_dir.is_dir():
        return ev

    def _check_receipt_freshness(
        p_file: Path,
        payload: Mapping[str, Any],
        *,
        allow_missing_rev_in_worktree: bool = False,
    ) -> List[Dict[str, str]]:
        errs: List[Dict[str, str]] = []
        if not allow_dirty:
            if "worktree_dirty" in payload:
                wd = payload.get("worktree_dirty")
                if not isinstance(wd, bool) or wd is True:
                    errs.append({
                        "file": p_file.name,
                        "kind": "DIRTY_WORKTREE_RECEIPT",
                        "detail": (
                            f"{p_file.name} was produced from a dirty or invalid worktree_dirty "
                            f"state (worktree_dirty={wd!r})"
                        ),
                    })
            elif require_evidence:
                errs.append({
                    "file": p_file.name,
                    "kind": "MISSING_WORKTREE_DIRTY",
                    "detail": f"{p_file.name} is missing explicit boolean worktree_dirty attestation",
                })
        has_rev_key = "git_revision" in payload
        rec_rev = str(payload.get("git_revision", "") or "").strip()
        if expected_head_sha:
            if not has_rev_key and allow_dirty and allow_missing_rev_in_worktree:
                pass
            elif not rec_rev or rec_rev.lower() == "unknown":
                errs.append({
                    "file": p_file.name,
                    "kind": "MISSING_RECEIPT_REVISION",
                    "detail": (
                        f"{p_file.name} is missing a valid git_revision "
                        f"(got {rec_rev!r}, expected {expected_head_sha[:8]})"
                    ),
                })
            elif rec_rev != expected_head_sha:
                errs.append({
                    "file": p_file.name,
                    "kind": "STALE_RECEIPT",
                    "detail": f"{p_file.name} is for commit {rec_rev[:8]}, expected {expected_head_sha[:8]}",
                })
        return errs

    def _receipt_is_failing(rec: Mapping[str, Any]) -> bool:
        v = rec.get("verdict")
        s = rec.get("status")
        p = rec.get("pass")
        if p is False:
            return True
        if v is not None and str(v) != "PASS":
            return True
        if s is not None and str(s) != "PASS":
            return True
        if rec.get("has_unexercised_diff") is True:
            return True
        if rec.get("identical") is False:
            return True
        return False

    def _store_receipt(bucket: str, key: str, rec: Mapping[str, Any], filename: str) -> None:
        if key in ev[bucket]:
            ev["integrity_errors"].append({
                "file": filename,
                "kind": "DUPLICATE_RECEIPT",
                "detail": (
                    f"Duplicate {bucket} receipt for key '{key}' in {filename} "
                    "(conflicting/duplicate evidence is rejected fail-closed)"
                ),
            })
            # Failure-dominating preservation: never replace a failing receipt with a passing one
            existing = ev[bucket][key]
            if isinstance(existing, Mapping) and _receipt_is_failing(existing):
                return
            if _receipt_is_failing(rec):
                ev[bucket][key] = rec
            return
        ev[bucket][key] = rec

    for p in sorted(evidence_dir.rglob("*.json")):
        try:
            raw_text = p.read_bytes().decode("utf-8")
            data = strict_json_loads(raw_text)
        except Exception as exc:
            ev["integrity_errors"].append({"file": p.name, "kind": "INVALID_JSON", "detail": str(exc)})
            continue
        if not isinstance(data, dict):
            ev["integrity_errors"].append({
                "file": p.name,
                "kind": "INVALID_JSON",
                "detail": f"{p.name} root must be a JSON object (got {type(data).__name__})",
            })
            continue

        has_kind = "kind" in data
        raw_kind = data.get("kind")
        if has_kind:
            if not isinstance(raw_kind, str) or raw_kind not in _KNOWN_RECEIPT_KINDS:
                ev["integrity_errors"].append({
                    "file": p.name,
                    "kind": "UNKNOWN_RECEIPT",
                    "detail": (
                        f"Unknown explicit receipt kind in {p.name}: "
                        f"kind={raw_kind!r} (schema={data.get('schema')!r})"
                    ),
                })
                continue

        # Reject conflicting explicit `kind` and `mode` immediately (Astra P0-04)
        if has_kind and "mode" in data and data.get("mode") is not None:
            raw_mode = data.get("mode")
            if raw_kind in ("structural", "measured"):
                if not isinstance(raw_mode, str) or raw_mode != raw_kind:
                    ev["integrity_errors"].append({
                        "file": p.name,
                        "kind": "KIND_MODE_CONFLICT",
                        "detail": (
                            f"{p.name} has conflicting explicit kind={raw_kind!r} "
                            f"and mode={raw_mode!r}"
                        ),
                    })
                    continue
            elif isinstance(raw_mode, str) and raw_mode in ("structural", "measured"):
                ev["integrity_errors"].append({
                    "file": p.name,
                    "kind": "KIND_MODE_CONFLICT",
                    "detail": (
                        f"{p.name} has conflicting explicit kind={raw_kind!r} "
                        f"and perf mode={raw_mode!r}"
                    ),
                })
                continue

        # Validate `framework` strictly whenever present (NEVER coerce `false`/`None`/`123`/`""` to repo-wide!)
        if "framework" in data:
            raw_fw = data.get("framework")
            if not isinstance(raw_fw, str) or not raw_fw.strip():
                ev["integrity_errors"].append({
                    "file": p.name,
                    "kind": "INVALID_FRAMEWORK",
                    "detail": f"{p.name} has invalid non-string or empty `framework`={raw_fw!r}",
                })
                continue
            fw = raw_fw.strip()
        else:
            fw = ""

        # Validate `target` strictly whenever present (reject None, "", whitespace, non-strings)
        if "target" in data:
            raw_tgt = data.get("target")
            if not isinstance(raw_tgt, str) or not raw_tgt.strip():
                ev["integrity_errors"].append({
                    "file": p.name,
                    "kind": "INVALID_FRAMEWORK",
                    "detail": f"{p.name} has invalid non-string or empty `target`={raw_tgt!r}",
                })
                continue

        if "receipt_sha256" in data:
            if not verify_receipt(p):
                ev["integrity_errors"].append({"file": p.name, "kind": "INVALID_RECEIPT", "detail": f"SHA-256 verification failed for {p.name}"})
                continue
        else:
            is_signed_kind = (
                (raw_kind in ("delta", "structural", "measured", "qualification", "compare"))
                or ("signature" in data)
                or ("mode" in data and data.get("mode") in ("structural", "measured"))
                or ("attributed_factor" in data)
                or ("execution_configs" in data and "checks" in data)
            )
            if is_signed_kind and str(data.get("verdict", "")) != "ERROR":
                ev["integrity_errors"].append({
                    "file": p.name,
                    "kind": "MISSING_RECEIPT_DIGEST",
                    "detail": f"{p.name} is missing required cryptographic receipt_sha256 digest",
                })
                continue

        if has_kind:
            is_native_build = raw_kind == "build"
            is_verus_build = raw_kind in ("build", "verus_build")
            is_lean_proofs = raw_kind == "lean_proofs"
            is_diff_cov = raw_kind == "diff_coverage"
            is_mine = raw_kind == "mine"
            is_delta = raw_kind == "delta"
            is_perf_mode = raw_kind in ("structural", "measured")
            is_compare = raw_kind == "compare"
            is_qual = raw_kind == "qualification"
            is_audit = raw_kind == "audit"
            is_single_guard = False
            is_guard = raw_kind == "guard"
        else:
            is_native_build = False
            is_verus_build = (
                p.name.startswith(("verus_build", "verus_status"))
                and ("verdict" in data or "pass" in data or "results" in data)
            )
            is_lean_proofs = False
            is_diff_cov = (
                data.get("schema") == DIFF_COVERAGE_SCHEMA
                or p.name.startswith("diff_coverage")
            )
            is_mine = data.get("schema") == "verikon.mine.v1"
            is_delta = False
            is_perf_mode = "mode" in data and data.get("mode") in ("structural", "measured") and bool(fw)
            is_compare = "attributed_factor" in data and bool(fw)
            is_qual = "execution_configs" in data and "checks" in data and bool(fw)
            is_audit = "surfaces" in data and "verdict" in data
            is_single_guard = (
                p.name.startswith(("fp_bounds_", "hlo_guard_", "ffi_gen_", "ptx_guard_"))
                and isinstance(data.get("check"), Mapping)
                and ("verdict" in data or "pass" in data)
            )
            is_guard = (
                not (
                    is_verus_build or is_lean_proofs or is_diff_cov or is_mine or is_delta
                    or is_perf_mode or is_compare or is_qual or is_audit or is_single_guard
                )
                and (
                    p.name.startswith("guard")
                    or (("verdict" in data or "pass" in data) and "checks" in data)
                )
            )

        if not (
            is_verus_build or is_lean_proofs or is_diff_cov or is_mine or is_delta
            or is_perf_mode or is_compare or is_qual or is_audit or is_single_guard or is_guard
        ):
            ev["integrity_errors"].append({
                "file": p.name,
                "kind": "UNKNOWN_RECEIPT",
                "detail": (
                    f"Unrecognized JSON receipt file in evidence directory: {p.name} "
                    f"(kind={data.get('kind')!r}, schema={data.get('schema')!r})"
                ),
            })
            continue

        errs = _check_receipt_freshness(
            p,
            data,
            allow_missing_rev_in_worktree=(is_guard or is_single_guard or is_mine),
        )

        if is_verus_build:
            vb_sc_err = _scope_targets_error(data, "verus_build", allow_all_fw=False)
            if vb_sc_err is not None:
                errs.append({"file": p.name, "kind": "INVALID_FRAMEWORK", "detail": f"{p.name}: {vb_sc_err}"})
            oc_err = _outcome_fields_error(data, "verus_build receipt", require_present=True)
            if oc_err is not None:
                errs.append({"file": p.name, "kind": "INCOMPLETE_RECEIPT", "detail": f"{p.name}: {oc_err}"})
            claims_pass = _is_strict_pass(data)
            if claims_pass:
                vb_err = _verus_build_pass_error(data)
                if vb_err is not None:
                    errs.append({"file": p.name, "kind": "INCOMPLETE_RECEIPT", "detail": f"{p.name}: {vb_err}"})
            if errs:
                ev["integrity_errors"].extend(errs)
                continue

            # Native `verikon build --json` (`kind == "build"`, or build receipt without top-level framework)
            # emits per-target rows in `results: [{"target": ..., "pass": ...}]`; expand into per-target entries.
            raw_results = data.get("results")
            if (is_native_build or not fw) and isinstance(raw_results, list):
                if len(raw_results) == 0:
                    ev["integrity_errors"].append({
                        "file": p.name,
                        "kind": "verus_build_fail" if not claims_pass else "INCOMPLETE_RECEIPT",
                        "detail": f"{p.name}: native build receipt has empty `results` (pass={data.get('pass')!r})",
                    })
                    continue
                top_ok = _is_strict_pass(data)
                stored_any = False
                for idx, item in enumerate(raw_results):
                    if not isinstance(item, Mapping):
                        ev["integrity_errors"].append({
                            "file": p.name,
                            "kind": "INCOMPLETE_RECEIPT",
                            "detail": f"{p.name}: build `results[{idx}]` is not an object",
                        })
                        continue
                    item_oc_err = _outcome_fields_error(item, f"build `results[{idx}]`", require_present=True)
                    if item_oc_err is not None:
                        ev["integrity_errors"].append({
                            "file": p.name,
                            "kind": "INCOMPLETE_RECEIPT",
                            "detail": f"{p.name}: {item_oc_err}",
                        })
                        continue
                    t_name, t_err = _extract_build_row_target(item, idx)
                    if t_err is not None:
                        ev["integrity_errors"].append({
                            "file": p.name,
                            "kind": "INCOMPLETE_RECEIPT",
                            "detail": f"{p.name}: {t_err}",
                        })
                        continue
                    row_ok = top_ok and (item.get("pass") is True) and _is_strict_pass(item)
                    norm_rec: Dict[str, Any] = {
                        "kind": "verus_build",
                        "framework": t_name,
                        "git_revision": data.get("git_revision"),
                        "worktree_dirty": data.get("worktree_dirty"),
                        "pass": row_ok,
                        "verdict": "PASS" if row_ok else "FAIL",
                        "results": [dict(item)],
                        "detail": str(
                            item.get("reason")
                            or item.get("detail")
                            or data.get("detail")
                            or ("Verus build passed" if row_ok else f"Verus build failed for {t_name}")
                        ),
                    }
                    _store_receipt("verus_build", t_name, norm_rec, p.name)
                    stored_any = True
                if not stored_any and not top_ok:
                    ev["integrity_errors"].append({
                        "file": p.name,
                        "kind": "verus_build_fail",
                        "detail": f"{p.name}: native build failed with no valid target rows",
                    })
            else:
                _store_receipt("verus_build", fw or p.stem, data, p.name)
        elif is_lean_proofs:
            lp_sc_err = _scope_targets_error(data, "lean_proofs", allow_all_fw=False)
            if lp_sc_err is not None:
                errs.append({"file": p.name, "kind": "INVALID_FRAMEWORK", "detail": f"{p.name}: {lp_sc_err}"})
            if not fw:
                errs.append({
                    "file": p.name,
                    "kind": "INCOMPLETE_RECEIPT",
                    "detail": f"{p.name}: lean_proofs receipt missing non-empty `framework`",
                })
            oc_err = _outcome_fields_error(data, "lean_proofs receipt", require_present=True)
            if oc_err is not None:
                errs.append({"file": p.name, "kind": "INCOMPLETE_RECEIPT", "detail": f"{p.name}: {oc_err}"})
            for lcnt in ("sorry_count", "admit_count", "axiom_count", "custom_axiom_count"):
                if lcnt in data and data.get(lcnt) is not None:
                    lv_c = data.get(lcnt)
                    if isinstance(lv_c, bool) or not isinstance(lv_c, int) or lv_c < 0:
                        errs.append({
                            "file": p.name,
                            "kind": "INCOMPLETE_RECEIPT",
                            "detail": f"{p.name}: lean_proofs receipt has invalid `{lcnt}`={lv_c!r}",
                        })
                    elif lv_c > 0 and _is_strict_pass(data):
                        errs.append({
                            "file": p.name,
                            "kind": "INCOMPLETE_RECEIPT",
                            "detail": f"{p.name}: lean_proofs claims PASS despite `{lcnt}`={lv_c}",
                        })
            if errs:
                ev["integrity_errors"].extend(errs)
                continue
            _store_receipt("lean_proofs", fw, data, p.name)
        elif is_diff_cov:
            dc_schema = data.get("schema")
            if isinstance(dc_schema, bool) or dc_schema not in (DIFF_COVERAGE_SCHEMA, 1):
                errs.append({
                    "file": p.name,
                    "kind": "INVALID_SCHEMA",
                    "detail": (
                        f"{p.name} expected schema '{DIFF_COVERAGE_SCHEMA}' or 1, "
                        f"got {dc_schema!r}"
                    ),
                })
            if "synthetic_diff" in data and data.get("synthetic_diff") not in (False, None):
                errs.append({
                    "file": p.name,
                    "kind": "SYNTHETIC_DIFF_COVERAGE",
                    "detail": (
                        f"{p.name} has synthetic_diff={data.get('synthetic_diff')!r} "
                        "(synthetic --diff-file patches cannot certify PR diff coverage)"
                    ),
                })
            if expected_base_sha:
                rec_base = str(data.get("base_revision", "") or "").strip()
                if not rec_base or rec_base.lower() == "unknown":
                    errs.append({
                        "file": p.name,
                        "kind": "MISSING_BASE_REVISION",
                        "detail": (
                            f"{p.name} is missing required base_revision "
                            f"(expected {expected_base_sha[:8]})"
                        ),
                    })
                elif rec_base != expected_base_sha:
                    errs.append({
                        "file": p.name,
                        "kind": "STALE_BASE_REVISION",
                        "detail": (
                            f"{p.name} base_revision is {rec_base[:8]}, "
                            f"expected {expected_base_sha[:8]}"
                        ),
                    })
            dc_oc_err = _outcome_fields_error(data, "diff_coverage receipt", require_present=True)
            if dc_oc_err is not None:
                errs.append({
                    "file": p.name,
                    "kind": "INCOMPLETE_RECEIPT",
                    "detail": f"{p.name}: {dc_oc_err}",
                })
            if "binary_source_files" in data:
                bsf = data.get("binary_source_files")
                if not isinstance(bsf, list):
                    errs.append({
                        "file": p.name,
                        "kind": "INVALID_DIFF_COVERAGE",
                        "detail": f"{p.name} has non-list `binary_source_files`: {bsf!r}",
                    })
                elif len(bsf) > 0:
                    errs.append({
                        "file": p.name,
                        "kind": "BINARY_DIFF_COVERAGE",
                        "detail": (
                            f"{p.name} reports unenumerable binary source file(s): "
                            f"{', '.join(str(x) for x in bsf)}"
                        ),
                    })
            for uf_field in ("uncovered_lines", "uncovered_branches"):
                if uf_field in data:
                    rv = data.get(uf_field)
                    valid_uf = isinstance(rv, list) or (
                        isinstance(rv, int) and not isinstance(rv, bool) and rv >= 0
                    )
                    if not valid_uf:
                        errs.append({
                            "file": p.name,
                            "kind": "INVALID_DIFF_COVERAGE",
                            "detail": f"{p.name} has invalid {uf_field}={rv!r} (expected list or int >= 0)",
                        })
            for lf_field in ("missing_files", "unmatched_files"):
                if lf_field in data and not isinstance(data.get(lf_field), list):
                    errs.append({
                        "file": p.name,
                        "kind": "INVALID_DIFF_COVERAGE",
                        "detail": f"{p.name} has non-list {lf_field}",
                    })
            for cnt_field in (
                "changed_lines",
                "changed_lines_total",
                "changed_executable_lines",
                "covered_lines",
                "changed_branches",
                "covered_branches",
            ):
                if cnt_field in data:
                    cv = data.get(cnt_field)
                    if isinstance(cv, bool) or not isinstance(cv, int) or cv < 0:
                        errs.append({
                            "file": p.name,
                            "kind": "INVALID_DIFF_COVERAGE",
                            "detail": f"{p.name} has invalid {cnt_field}={cv!r} (expected integer >= 0)",
                        })
            if "has_unexercised_diff" in data and not isinstance(data.get("has_unexercised_diff"), bool):
                errs.append({
                    "file": p.name,
                    "kind": "INVALID_DIFF_COVERAGE",
                    "detail": (
                        f"{p.name} has non-boolean `has_unexercised_diff`="
                        f"{data.get('has_unexercised_diff')!r}"
                    ),
                })
            sc_err = _scope_targets_error(data, "diff_coverage", allow_all_fw=True)
            if sc_err is not None:
                errs.append({
                    "file": p.name,
                    "kind": "INVALID_FRAMEWORK",
                    "detail": f"{p.name}: {sc_err}",
                })
            # Enforce equality across ALL present changed-line aliases (Astra P0-03)
            present_changed = [
                (ck, data[ck])
                for ck in ("changed_executable_lines", "changed_lines", "changed_lines_total")
                if ck in data and isinstance(data[ck], int) and not isinstance(data[ck], bool) and data[ck] >= 0
            ]
            if len(present_changed) >= 2:
                fk, fv = present_changed[0]
                for ok, ov in present_changed[1:]:
                    if ov != fv:
                        errs.append({
                            "file": p.name,
                            "kind": "INCOMPLETE_RECEIPT",
                            "detail": (
                                f"{p.name} has contradictory changed-line aliases: "
                                f"{fk}={fv} vs {ok}={ov}"
                            ),
                        })
            # Enforce exact line-count arithmetic consistency whenever covered_lines is supplied (Astra P0-04)
            if (
                present_changed
                and "covered_lines" in data
                and isinstance(data["covered_lines"], int)
                and not isinstance(data["covered_lines"], bool)
                and data["covered_lines"] >= 0
            ):
                fk, fv = present_changed[0]
                cov_l = data["covered_lines"]
                if cov_l > fv:
                    errs.append({
                        "file": p.name,
                        "kind": "INCOMPLETE_RECEIPT",
                        "detail": (
                            f"{p.name} has contradictory line counts: "
                            f"covered_lines={cov_l} > {fk}={fv}"
                        ),
                    })
                elif "uncovered_lines" in data:
                    _, n_ul_check = _dc_uncovered_items_and_count(data.get("uncovered_lines"))
                    if cov_l + n_ul_check != fv:
                        errs.append({
                            "file": p.name,
                            "kind": "INCOMPLETE_RECEIPT",
                            "detail": (
                                f"{p.name} has contradictory line counts: "
                                f"covered_lines={cov_l} + uncovered_lines={n_ul_check} != {fk}={fv}"
                            ),
                        })
            # Enforce branch-count arithmetic consistency whenever branch counters are supplied (Astra P0-03, Opus P2)
            if (
                "changed_branches" in data
                and isinstance(data["changed_branches"], int)
                and not isinstance(data["changed_branches"], bool)
                and data["changed_branches"] >= 0
            ):
                ch_b = data["changed_branches"]
                if ch_b > 0 and "covered_branches" not in data:
                    errs.append({
                        "file": p.name,
                        "kind": "INCOMPLETE_RECEIPT",
                        "detail": (
                            f"{p.name} reports changed_branches={ch_b} > 0 "
                            "without explicit `covered_branches`"
                        ),
                    })
                elif (
                    "covered_branches" in data
                    and isinstance(data["covered_branches"], int)
                    and not isinstance(data["covered_branches"], bool)
                    and data["covered_branches"] >= 0
                ):
                    cov_b = data["covered_branches"]
                    if cov_b > ch_b:
                        errs.append({
                            "file": p.name,
                            "kind": "INCOMPLETE_RECEIPT",
                            "detail": (
                                f"{p.name} has contradictory branch counts: "
                                f"covered_branches={cov_b} > changed_branches={ch_b}"
                            ),
                        })
                    elif "uncovered_branches" in data:
                        _, n_ub_check = _dc_uncovered_items_and_count(data.get("uncovered_branches"))
                        if cov_b + n_ub_check != ch_b:
                            errs.append({
                                "file": p.name,
                                "kind": "INCOMPLETE_RECEIPT",
                                "detail": (
                                    f"{p.name} has contradictory branch counts: "
                                    f"covered_branches={cov_b} + uncovered_branches={n_ub_check} "
                                    f"!= changed_branches={ch_b}"
                                ),
                            })
            if "unmapped_lines" not in data:
                if require_evidence:
                    errs.append({
                        "file": p.name,
                        "kind": "MISSING_UNMAPPED_LINES",
                        "detail": f"{p.name} is missing required explicit integer unmapped_lines field",
                    })
            else:
                raw_unmapped = data.get("unmapped_lines")
                if isinstance(raw_unmapped, bool) or not isinstance(raw_unmapped, int) or raw_unmapped < 0:
                    errs.append({
                        "file": p.name,
                        "kind": "INVALID_UNMAPPED_LINES",
                        "detail": f"{p.name} has invalid non-integer unmapped_lines={raw_unmapped!r} (expected integer >= 0)",
                    })
                elif raw_unmapped > 0:
                    errs.append({
                        "file": p.name,
                        "kind": "UNMAPPED_DIFF_COVERAGE",
                        "detail": f"{p.name} reports {raw_unmapped} unmapped changed line(s) (fail-closed)",
                    })
            if _is_strict_pass(data):
                dc_pass_err = _diff_coverage_pass_error(data)
                if dc_pass_err is not None:
                    err_kind = "MISSING_UNMAPPED_LINES" if "unmapped_lines" in dc_pass_err else "INCOMPLETE_RECEIPT"
                    errs.append({
                        "file": p.name,
                        "kind": err_kind,
                        "detail": f"{p.name}: {dc_pass_err}",
                    })
            if errs:
                ev["integrity_errors"].extend(errs)
                continue
            dc_key = _receipt_scope_key(data, fallback=p.stem)
            _store_receipt("diff_coverage", dc_key, data, p.name)
        elif is_mine:
            m_sc_err = _scope_targets_error(data, "mine", allow_all_fw=False)
            if m_sc_err is not None:
                errs.append({"file": p.name, "kind": "INVALID_FRAMEWORK", "detail": f"{p.name}: {m_sc_err}"})
            m_oc_err = _outcome_fields_error(data, "mine receipt", require_present=False)
            if m_oc_err is not None:
                errs.append({
                    "file": p.name,
                    "kind": "INVALID_MINE_RECEIPT",
                    "detail": f"{p.name}: {m_oc_err}",
                })
            for mf_field in ("candidate_bugs", "divergences"):
                if mf_field in data and data.get(mf_field) is not None:
                    mv = data.get(mf_field)
                    if isinstance(mv, bool) or not isinstance(mv, (int, list)) or (isinstance(mv, int) and mv < 0):
                        errs.append({
                            "file": p.name,
                            "kind": "INVALID_MINE_RECEIPT",
                            "detail": f"{p.name} has invalid `{mf_field}` type/value: {mv!r}",
                        })
            cls_map = data.get("classifications")
            if cls_map is not None:
                if not isinstance(cls_map, Mapping):
                    errs.append({
                        "file": p.name,
                        "kind": "INVALID_MINE_RECEIPT",
                        "detail": f"{p.name} has non-object `classifications`: {cls_map!r}",
                    })
                else:
                    for ck, cv in cls_map.items():
                        if isinstance(cv, bool) or not isinstance(cv, int) or cv < 0:
                            errs.append({
                                "file": p.name,
                                "kind": "INVALID_MINE_RECEIPT",
                                "detail": f"{p.name} has invalid classification count `{ck}`: {cv!r}",
                            })
            if errs:
                ev["integrity_errors"].extend(errs)
                continue
            m_key = str(data.get("name") or fw or p.stem)
            _store_receipt("mine", m_key, data, p.name)
        elif is_delta:
            if not fw:
                errs.append({
                    "file": p.name,
                    "kind": "INCOMPLETE_RECEIPT",
                    "detail": f"{p.name}: delta receipt missing non-empty `framework`",
                })
            d_sc_err = _scope_targets_error(data, "delta", allow_all_fw=False)
            if d_sc_err is not None:
                errs.append({
                    "file": p.name,
                    "kind": "INVALID_FRAMEWORK",
                    "detail": f"{p.name}: {d_sc_err}",
                })
            if expected_base_sha:
                rec_base = str(data.get("base_revision", "") or "").strip()
                if rec_base:
                    if rec_base.lower() == "unknown" or rec_base != expected_base_sha:
                        errs.append({
                            "file": p.name,
                            "kind": "STALE_BASE_REVISION",
                            "detail": (
                                f"{p.name} base_revision is {rec_base[:8]}, "
                                f"expected {expected_base_sha[:8]}"
                            ),
                        })
                elif str(data.get("verdict", "")) != "ERROR":
                    errs.append({
                        "file": p.name,
                        "kind": "MISSING_BASE_REVISION",
                        "detail": (
                            f"{p.name} is missing required base_revision "
                            f"(expected {expected_base_sha[:8]})"
                        ),
                    })
            d_err = _validate_delta_receipt(data)
            if d_err is not None:
                errs.append({
                    "file": p.name,
                    "kind": "INVALID_DELTA_RECEIPT",
                    "detail": f"{p.name}: {d_err}",
                })
            if errs:
                ev["integrity_errors"].extend(errs)
                continue
            _store_receipt("delta", fw, data, p.name)
        elif is_perf_mode:
            mode_name = str(raw_kind) if has_kind else str(data.get("mode") or "")
            if mode_name not in ("structural", "measured"):
                errs.append({
                    "file": p.name,
                    "kind": "INCOMPLETE_RECEIPT",
                    "detail": f"{p.name}: invalid perf mode {mode_name!r}",
                })
            if not fw:
                errs.append({
                    "file": p.name,
                    "kind": "INCOMPLETE_RECEIPT",
                    "detail": f"{p.name}: {mode_name} receipt missing non-empty `framework`",
                })
            p_sc_err = _scope_targets_error(data, mode_name or "structural", allow_all_fw=False)
            if p_sc_err is not None:
                errs.append({"file": p.name, "kind": "INVALID_FRAMEWORK", "detail": f"{p.name}: {p_sc_err}"})
            else:
                p_err = _perf_checks_error(
                    data,
                    mode_name or "structural",
                    require_non_empty=(mode_name == "structural"),
                )
                if p_err is not None:
                    errs.append({"file": p.name, "kind": "INCOMPLETE_RECEIPT", "detail": f"{p.name}: {p_err}"})
            if errs:
                ev["integrity_errors"].extend(errs)
                continue
            _store_receipt(mode_name, _target_scoped_key(fw, data), data, p.name)
        elif is_compare:
            if not fw:
                errs.append({
                    "file": p.name,
                    "kind": "INCOMPLETE_RECEIPT",
                    "detail": f"{p.name}: compare receipt missing non-empty `framework`",
                })
            cmp_sc_err = _scope_targets_error(data, "compare", allow_all_fw=False)
            if cmp_sc_err is not None:
                errs.append({"file": p.name, "kind": "INVALID_FRAMEWORK", "detail": f"{p.name}: {cmp_sc_err}"})
            else:
                cmp_err = _perf_checks_error(data, "compare", require_non_empty=False)
                if cmp_err is not None:
                    errs.append({"file": p.name, "kind": "INCOMPLETE_RECEIPT", "detail": f"{p.name}: {cmp_err}"})
            if errs:
                ev["integrity_errors"].extend(errs)
                continue
            _store_receipt("compare", fw, data, p.name)
        elif is_qual:
            if not fw:
                errs.append({
                    "file": p.name,
                    "kind": "INCOMPLETE_RECEIPT",
                    "detail": f"{p.name}: qualification receipt missing non-empty `framework`",
                })
            q_sc_err = _scope_targets_error(data, "qualification", allow_all_fw=False)
            if q_sc_err is not None:
                errs.append({"file": p.name, "kind": "INVALID_FRAMEWORK", "detail": f"{p.name}: {q_sc_err}"})
            else:
                cb_err = _checks_and_backends_error(data, "qualification")
                if cb_err is not None:
                    err_kind = "UNVERIFIED_BACKENDS" if "unverified_backends" in cb_err else "INCOMPLETE_RECEIPT"
                    errs.append({"file": p.name, "kind": err_kind, "detail": f"{p.name}: {cb_err}"})
            if errs:
                ev["integrity_errors"].extend(errs)
                continue
            _store_receipt("qualification", _target_scoped_key(fw, data), data, p.name)
        elif is_audit:
            a_sc_err = _scope_targets_error(data, "audit", allow_all_fw=False)
            if a_sc_err is not None:
                errs.append({"file": p.name, "kind": "INVALID_FRAMEWORK", "detail": f"{p.name}: {a_sc_err}"})
            if "ci_blocked" in data and not isinstance(data.get("ci_blocked"), bool):
                errs.append({
                    "file": p.name,
                    "kind": "INCOMPLETE_RECEIPT",
                    "detail": f"{p.name}: audit receipt has non-boolean `ci_blocked`={data.get('ci_blocked')!r}",
                })
            if "verdict" in data and not isinstance(data.get("verdict"), str):
                errs.append({
                    "file": p.name,
                    "kind": "INCOMPLETE_RECEIPT",
                    "detail": f"{p.name}: audit receipt has non-string `verdict`={data.get('verdict')!r}",
                })
            if "status" in data and not isinstance(data.get("status"), str):
                errs.append({
                    "file": p.name,
                    "kind": "INCOMPLETE_RECEIPT",
                    "detail": f"{p.name}: audit receipt has non-string `status`={data.get('status')!r}",
                })
            if "pass" in data and not isinstance(data.get("pass"), bool):
                errs.append({
                    "file": p.name,
                    "kind": "INCOMPLETE_RECEIPT",
                    "detail": f"{p.name}: audit receipt has non-boolean `pass`={data.get('pass')!r}",
                })
            if errs:
                ev["integrity_errors"].extend(errs)
                continue
            key = fw or p.stem.replace("verus_audit_", "")
            _store_receipt("verus_audit", key, data, p.name)
        elif is_single_guard:
            norm_sg: Dict[str, Any] = {
                "kind": "guard",
                "framework": fw or p.stem,
                "git_revision": data.get("git_revision"),
                "worktree_dirty": data.get("worktree_dirty"),
                "verdict": data.get("verdict"),
                "unverified_backends": [],
                "checks": [dict(data["check"])],
            }
            if "targets" in data:
                norm_sg["targets"] = data.get("targets")
            if "target" in data:
                norm_sg["target"] = data.get("target")
            if "pass" in data:
                norm_sg["pass"] = data.get("pass")
            if "status" in data:
                norm_sg["status"] = data.get("status")
            sg_sc_err = _scope_targets_error(norm_sg, "guard", allow_all_fw=True)
            if sg_sc_err is not None:
                errs.append({"file": p.name, "kind": "INVALID_FRAMEWORK", "detail": f"{p.name}: {sg_sc_err}"})
            else:
                cb_err = _checks_and_backends_error(norm_sg, "guard")
                if cb_err is not None:
                    err_kind = "UNVERIFIED_BACKENDS" if "unverified_backends" in cb_err else "INCOMPLETE_RECEIPT"
                    errs.append({"file": p.name, "kind": err_kind, "detail": f"{p.name}: {cb_err}"})
            if errs:
                ev["integrity_errors"].extend(errs)
                continue
            _store_receipt("backend_guards", p.stem, norm_sg, p.name)
        elif is_guard:
            g_sc_err = _scope_targets_error(data, "guard", allow_all_fw=True)
            if g_sc_err is not None:
                errs.append({"file": p.name, "kind": "INVALID_FRAMEWORK", "detail": f"{p.name}: {g_sc_err}"})
            else:
                cb_err = _checks_and_backends_error(data, "guard")
                if cb_err is not None:
                    err_kind = "UNVERIFIED_BACKENDS" if "unverified_backends" in cb_err else "INCOMPLETE_RECEIPT"
                    errs.append({"file": p.name, "kind": err_kind, "detail": f"{p.name}: {cb_err}"})
            if errs:
                ev["integrity_errors"].extend(errs)
                continue
            _store_receipt("guard", _receipt_scope_key(data, fallback=p.stem), data, p.name)

    return ev


_DELTA_ABS_ALIASES = ("max_abs", "max_abs_diff", "max_abs_shift")
_DELTA_REL_ALIASES = ("max_rel", "max_rel_diff", "max_rel_shift")
_DELTA_ALL_SHIFT_ALIASES = _DELTA_ABS_ALIASES + _DELTA_REL_ALIASES


def _is_valid_delta_number(val: Any) -> bool:
    if isinstance(val, _SubnormalNonZeroFloat):
        return True
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _is_zero_shift(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, _SubnormalNonZeroFloat):
        return False
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    fv = float(val)
    return math.isfinite(fv) and fv == 0.0


def _iter_delta_observables(d: Mapping[str, Any]) -> List[Tuple[str, Mapping[str, Any]]]:
    """Iterate delta observables uniformly across both `dict` and `list` shapes."""
    obs = d.get("observables")
    if isinstance(obs, Mapping):
        return [(str(k), v) for k, v in sorted(obs.items()) if isinstance(v, Mapping)]
    if isinstance(obs, list):
        out: List[Tuple[str, Mapping[str, Any]]] = []
        for idx, v in enumerate(obs):
            if isinstance(v, Mapping):
                label = str(v.get("name") or v.get("observable") or f"obs[{idx}]")
                out.append((label, v))
        return out
    return []


def _extract_delta_shift(obj: Mapping[str, Any], aliases: Sequence[str]) -> Optional[float]:
    """Return the largest-magnitude shift across `aliases` (preserving `_SubnormalNonZeroFloat`)."""
    best: Optional[float] = None
    best_mag = -1.0
    for k in aliases:
        v = obj.get(k)
        if v is None or not _is_valid_delta_number(v):
            continue
        if isinstance(v, _SubnormalNonZeroFloat):
            if best is None or best_mag == 0.0:
                best = v
                best_mag = 0.0
            continue
        mag = abs(float(v))
        if best is None or mag > best_mag:
            best = float(v)
            best_mag = mag
    return best


def _validate_delta_receipt(d: Mapping[str, Any]) -> Optional[str]:
    """Reject structurally malformed, typed-contradictory, or alias-conflicting delta receipts."""
    sc_err = _scope_targets_error(d, "delta", allow_all_fw=False)
    if sc_err is not None:
        return sc_err
    for bfield in ("identical", "pass", "empty_coverage"):
        if bfield in d and d[bfield] is not None and not isinstance(d[bfield], bool):
            return f"delta receipt has non-boolean {bfield}={d[bfield]!r}"
    for sfield in ("verdict", "status"):
        if sfield in d and d[sfield] is not None and not isinstance(d[sfield], str):
            return f"delta receipt has non-string {sfield}={d[sfield]!r}"

    v = d.get("verdict")
    s = d.get("status")
    p = d.get("pass")
    claims_pass = (v == "PASS") or (s == "PASS") or (p is True)
    if claims_pass:
        if v is not None and v != "PASS":
            return f"delta receipt has contradictory verdict={v!r} while claiming PASS"
        if s is not None and s != "PASS":
            return f"delta receipt has contradictory status={s!r} while claiming PASS"
        if p is False:
            return f"delta receipt has contradictory pass=False while claiming PASS"

    for alias in _DELTA_ALL_SHIFT_ALIASES:
        if alias in d and d[alias] is not None and not _is_valid_delta_number(d[alias]):
            return f"delta receipt has invalid non-numeric {alias}={d[alias]!r}"

    # Reject conflicting values across aliases of the same metric (e.g. max_abs=0 and max_abs_diff=5)
    for group_name, group in (("max_abs*", _DELTA_ABS_ALIASES), ("max_rel*", _DELTA_REL_ALIASES)):
        present = [(k, d[k]) for k in group if k in d and d[k] is not None]
        if len(present) >= 2:
            z0 = _is_zero_shift(present[0][1])
            for k_other, v_other in present[1:]:
                if _is_zero_shift(v_other) != z0:
                    return (
                        f"delta receipt has contradictory {group_name} aliases: "
                        f"{present[0][0]}={present[0][1]!r} vs {k_other}={v_other!r}"
                    )

    obs = d.get("observables")
    if obs is not None:
        if isinstance(obs, Mapping):
            obs_items = [(str(k), val) for k, val in obs.items()]
        elif isinstance(obs, list):
            obs_items = [(f"[{idx}]", val) for idx, val in enumerate(obs)]
        else:
            return f"delta receipt has invalid observables type {type(obs).__name__} (expected dict or list)"
        for ok, oval in obs_items:
            if not isinstance(oval, Mapping):
                return f"delta receipt observables[{ok}] must be an object, got {type(oval).__name__}"
            for bfield in ("identical", "pass", "empty_coverage"):
                if bfield in oval and oval[bfield] is not None and not isinstance(oval[bfield], bool):
                    return f"delta receipt observables[{ok}] has non-boolean {bfield}={oval[bfield]!r}"
            for sfield in ("verdict", "status"):
                if sfield in oval and oval[sfield] is not None and not isinstance(oval[sfield], str):
                    return f"delta receipt observables[{ok}] has non-string {sfield}={oval[sfield]!r}"
            if claims_pass:
                if (
                    (oval.get("verdict") is not None and oval.get("verdict") != "PASS")
                    or (oval.get("status") is not None and oval.get("status") != "PASS")
                    or (oval.get("pass") is False)
                ):
                    return f"delta receipt observables[{ok}] reports non-PASS verdict/status/pass"
            for alias in _DELTA_ALL_SHIFT_ALIASES:
                if alias in oval and oval[alias] is not None and not _is_valid_delta_number(oval[alias]):
                    return f"delta receipt observables[{ok}] has invalid non-numeric {alias}={oval[alias]!r}"
    return None


def _is_bit_identical_delta(d: Mapping[str, Any]) -> bool:
    """Return True iff a delta receipt proves strict 0.0 bit-identical numerical equivalence."""
    if _validate_delta_receipt(d) is not None:
        return False
    v = d.get("verdict")
    s = d.get("status")
    p = d.get("pass")
    if not ((v == "PASS") or (s == "PASS") or (p is True)):
        return False
    if v is not None and v != "PASS":
        return False
    if s is not None and s != "PASS":
        return False
    if p is False:
        return False
    if d.get("identical") is not True:
        return False
    if d.get("empty_coverage") is True:
        return False
    if not any(d.get(k) is not None for k in _DELTA_ALL_SHIFT_ALIASES):
        return False
    if any(not _is_zero_shift(d.get(k)) for k in _DELTA_ALL_SHIFT_ALIASES):
        return False
    obs = d.get("observables")
    if obs is not None:
        if isinstance(obs, Mapping):
            entries = list(obs.values())
        elif isinstance(obs, list):
            entries = list(obs)
        else:
            return False
        for oval in entries:
            if not isinstance(oval, Mapping):
                return False
            if oval.get("empty_coverage") is True:
                return False
            if oval.get("identical") is False:
                return False
            if oval.get("pass") is False:
                return False
            if oval.get("verdict") is not None and oval.get("verdict") != "PASS":
                return False
            if oval.get("status") is not None and oval.get("status") != "PASS":
                return False
            if any(not _is_zero_shift(oval.get(k)) for k in _DELTA_ALL_SHIFT_ALIASES):
                return False
    return True


def _uncovered_target_code_files(
    repo: Path,
    changed_files: Sequence[str],
) -> List[str]:
    """Return changed non-doc code files that lie outside EVERY declared manifest target path.

    Computed from the exact same `_target_ownership_entries(repo)` mapping as `_affected_frameworks()`,
    preserving meaningful leading dots (e.g. `.engine/fit/other.rs` is NOT stripped to `engine/fit/other.rs`).
    """
    code_files = [f for f in changed_files if not _is_presentation_doc_only(f)]
    if not code_files:
        return []
    try:
        m = load_manifest(repo, strict=False)
    except Exception:
        m = None
    if m is not None:
        if m.is_standalone:
            return []
    else:
        try:
            if detect_standalone_framework(repo) is not None:
                return []
        except Exception:
            pass
    ownership = _target_ownership_entries(repo)
    if not ownership:
        return list(code_files)
    prefixes = [pfx for _, pfx in ownership]
    if "" in prefixes:
        return []
    outside: List[str] = []
    for f in code_files:
        nf = _strip_dot_slash(f)
        if any(_path_matches_target_prefix(nf, pfx) for pfx in prefixes):
            continue
        outside.append(f)
    return outside


def _compute_review_routing(
    *,
    decision: str,
    primary_type: str,
    changed_files: Sequence[str],
    frameworks: Sequence[str],
    findings: Sequence[Mapping[str, Any]],
    ev: Mapping[str, Any],
    typed_cut_files: Sequence[str],
    repo: Optional[Path] = None,
    require_evidence: bool = False,
) -> Tuple[str, str, List[str]]:
    """Positive-equivalence PR routing into `CLASS_E` (`code_owner`), `CLASS_S` (`science_owner`), or `BLOCKED` (`blocked`).

    `CLASS_E` is strictly opt-in via positive equivalence evidence (never default-green!).
    """
    if decision == "BLOCKED":
        blockers = [f"{f.get('kind', 'blocked')} ({f.get('target', '')})" for f in findings if f.get("severity") == "BLOCKED"]
        return "BLOCKED", "blocked", blockers or ["One or more blocking CI/verification checks failed."]

    # Pure presentation-doc-only on strict allowlist -> CLASS_E (code_owner) when zero findings
    is_pres_only = (not changed_files) or all(_is_presentation_doc_only(f) for f in changed_files)
    if is_pres_only and primary_type == "T" and not findings:
        return (
            "CLASS_E",
            "code_owner",
            ["Pure presentation/documentation diff on strict allowlist with zero findings."],
        )

    reasons: List[str] = []

    # (a0) Mechanical differential parity coverage gate: ALWAYS withhold CLASS_E when code
    # files changed and `diff_coverage` evidence is absent (even when `require_evidence=False`),
    # does not cover an affected framework, or failed / left any modified line or branch uncovered.
    dc_map = ev.get("diff_coverage") or {}
    if not is_pres_only:
        if not dc_map:
            reasons.append("Missing valid `diff_coverage` receipt for code-bearing PR")
        else:
            for fw in frameworks:
                if not _diff_coverage_for_framework(dc_map, fw):
                    reasons.append(f"Missing passing `diff_coverage` receipt for `{fw}`")

    for dc_key, dc in sorted(dc_map.items()):
        if not isinstance(dc, Mapping):
            continue
        if dc.get("worktree_dirty") is not False:
            reasons.append(f"`diff_coverage` receipt for `{dc_key}` lacks explicit `worktree_dirty == false`")
        uncov_lines, uncov_lines_n = _dc_uncovered_items_and_count(dc.get("uncovered_lines"))
        uncov_branches, uncov_branches_n = _dc_uncovered_items_and_count(dc.get("uncovered_branches"))
        miss_files = (
            (list(dc.get("missing_files") or []) if isinstance(dc.get("missing_files"), list) else [])
            + (list(dc.get("unmatched_files") or []) if isinstance(dc.get("unmatched_files"), list) else [])
        )
        dc_err = _diff_coverage_pass_error(dc)
        if dc_err is not None:
            locs: List[str] = []
            for ul in uncov_lines:
                if isinstance(ul, Mapping):
                    loc = f"{ul.get('file', '?')}:{ul.get('line', '?')}"
                    if loc not in locs:
                        locs.append(loc)
            for ub in uncov_branches:
                if isinstance(ub, Mapping):
                    loc = f"{ub.get('file', '?')}:{ub.get('line', '?')} [branch {ub.get('branch', '?')}]"
                    if loc not in locs:
                        locs.append(loc)
            for mf in miss_files:
                if str(mf) not in locs and not any(x.startswith(f"{mf}:") for x in locs):
                    locs.append(str(mf))
            if uncov_lines_n > 0 or uncov_branches_n > 0 or miss_files or bool(dc.get("has_unexercised_diff")):
                first3 = ", ".join(f"`{x}`" for x in locs[:3])
                more = f" (+{len(locs) - 3} more)" if len(locs) > 3 else ""
                loc_txt = f": {first3}{more}" if first3 else ""
                reasons.append(
                    f"Parity did not exercise modified code in `{dc_key}` — "
                    f"{uncov_lines_n} uncovered line(s), {uncov_branches_n} uncovered branch(es){loc_txt}"
                )
            else:
                reasons.append(f"Invalid or failing `diff_coverage` receipt for `{dc_key}`: {dc_err}")

    # (a) Zero blocking / needs-evidence / weakened-check / anti-gaming / proof-escape / no_decreases findings
    for f in findings:
        if f.get("kind") == "unexercised_diff_coverage":
            continue
        reasons.append(f"Finding `{f.get('kind', 'alert')}` ({f.get('severity', 'REVIEW')}): {f.get('detail', '')}")

    # Inspect verus_audit for any spec, const, formula, numeric IR, anti-gaming, escape, or no_decreases edits
    for fw, rep in sorted((ev.get("verus_audit") or {}).items()):
        if not isinstance(rep, Mapping):
            continue
        if _is_audit_blocking(rep):
            reasons.append(f"`{fw}` verus-audit reported blocking outcome")
        if rep.get("formula_diffs"):
            reasons.append(f"`{fw}` modified emitted physics formula(s)")
        surfaces = rep.get("surfaces") or {}
        vc = surfaces.get("verus_contracts") or {}
        if int(vc.get("public_changes", 0)) > 0 or int(vc.get("spec_fn_changes", 0)) > 0:
            reasons.append(f"`{fw}` modified public Verus spec/contract")
        if int(vc.get("const_changes", 0)) > 0:
            reasons.append(f"`{fw}` modified Rust `const` item(s)")
        nm = surfaces.get("numeric_ir_in_verus") or {}
        if int(nm.get("changed_functions", 0)) > 0:
            reasons.append(f"`{fw}` modified floating-point numeric IR")
        th = surfaces.get("trust_hygiene") or {}
        if int(th.get("new_escape_hatches", 0)) > 0:
            reasons.append(f"`{fw}` added proof escape hatch(es)")
        if th.get("anti_gaming_flags"):
            reasons.append(f"`{fw}` triggered verus-audit anti-gaming flag(s)")

    # (b) Zero typed-cut, config/data/conditions, physics-model, protected, or unrecognized file changes
    if typed_cut_files:
        reasons.append(f"Typed selection cut file(s) changed: {', '.join(typed_cut_files[:3])}")
    if primary_type == "M":
        reasons.append("PR touches physics/model/config/data surface (`primary_type == M`)")
    science_exts = _effective_science_exts(repo)
    for rel in changed_files:
        if _is_presentation_doc_only(rel):
            continue
        low = rel.replace("\\", "/").lower()
        name = Path(low).name
        if _is_protected_path(rel):
            reasons.append(f"Protected acceptance/CI file modified: `{rel}`")
        elif ".spec." in name or low.endswith(science_exts):
            reasons.append(f"Config/data/science/native file modified: `{rel}`")
        elif low.endswith(".lean"):
            reasons.append(f"Lean 4 proof/specification file modified: `{rel}`")
        elif not low.endswith((".rs", ".py")):
            reasons.append(f"Unrecognized file type modified: `{rel}`")

    # (b2) Code outside all declared manifest targets MUST withhold CLASS_E (Opus P1-2)
    if repo is not None and not is_pres_only:
        outside_files = _uncovered_target_code_files(repo, changed_files)
        if outside_files:
            preview = ", ".join(f"`{x}`" for x in outside_files[:3])
            more = f" (+{len(outside_files) - 3} more)" if len(outside_files) > 3 else ""
            reasons.append(
                f"Modified code outside all declared manifest targets: {preview}{more}"
            )

    # (c) Positive equivalence evidence required for EVERY affected framework
    if not frameworks:
        reasons.append("No affected framework with positive equivalence receipts")
    else:
        vb_map = ev.get("verus_build") or {}
        qual_map = ev.get("qualification") or {}
        st_map = ev.get("structural") or {}
        delta_map = ev.get("delta") or {}
        guard_map = ev.get("guard") or {}
        for g_key, g_rec in sorted(guard_map.items()):
            if not isinstance(g_rec, Mapping):
                continue
            g_err = _checks_and_backends_error(g_rec, "guard")
            if g_err is not None:
                reasons.append(f"Invalid `guard` receipt for `{g_key}`: {g_err}")
            if g_rec.get("worktree_dirty") is not False:
                reasons.append(f"`guard` receipt for `{g_key}` lacks explicit `worktree_dirty == false`")
        for fw in frameworks:
            if fw not in vb_map or not isinstance(vb_map[fw], Mapping):
                reasons.append(f"Missing passing `verus_build` receipt for `{fw}`")
            else:
                vb_err = _verus_build_pass_error(vb_map[fw])
                if vb_err is not None:
                    reasons.append(f"Invalid `verus_build` receipt for `{fw}`: {vb_err}")
                if vb_map[fw].get("worktree_dirty") is not False:
                    reasons.append(f"`verus_build` receipt for `{fw}` lacks explicit `worktree_dirty == false`")

            g_entries = _guard_for_framework(guard_map, fw)
            if not g_entries:
                reasons.append(f"Missing passing `guard` receipt for `{fw}`")
            else:
                for gk, grec in g_entries:
                    if not _is_strict_pass(grec):
                        reasons.append(f"Missing passing `guard` receipt for `{gk}`")
                    g_err = _checks_and_backends_error(grec, "guard")
                    if g_err is not None:
                        reasons.append(f"Invalid `guard` receipt for `{gk}`: {g_err}")
                    if grec.get("worktree_dirty") is not False:
                        reasons.append(f"`guard` receipt for `{gk}` lacks explicit `worktree_dirty == false`")

            q_entries = _receipts_for_framework(qual_map, fw)
            if not q_entries:
                reasons.append(f"Missing passing `qualification` receipt for `{fw}`")
            else:
                for qk, qrec in q_entries:
                    if not _is_strict_pass(qrec):
                        reasons.append(f"Missing passing `qualification` receipt for `{qk}`")
                    q_err = _checks_and_backends_error(qrec, "qualification")
                    if q_err is not None:
                        reasons.append(f"Invalid `qualification` receipt for `{qk}`: {q_err}")
                    if qrec.get("worktree_dirty") is not False:
                        reasons.append(f"`qualification` receipt for `{qk}` lacks explicit `worktree_dirty == false`")

            st_entries = _receipts_for_framework(st_map, fw)
            if not st_entries:
                reasons.append(f"Missing passing `structural` receipt for `{fw}`")
            else:
                for sk, srec in st_entries:
                    if not _is_strict_pass(srec):
                        reasons.append(f"Missing passing `structural` receipt for `{sk}`")
                    s_err = _perf_checks_error(srec, "structural", require_non_empty=True)
                    if s_err is not None:
                        reasons.append(f"Invalid `structural` receipt for `{sk}`: {s_err}")
                    if srec.get("worktree_dirty") is not False:
                        reasons.append(f"`structural` receipt for `{sk}` lacks explicit `worktree_dirty == false`")

            if fw not in delta_map or not isinstance(delta_map[fw], Mapping):
                reasons.append(f"Missing bit-identical `delta` receipt for `{fw}`")
            elif not _is_bit_identical_delta(delta_map[fw]):
                d = delta_map[fw]
                reasons.append(
                    f"Non-zero or non-identical numerical `delta` for `{fw}` "
                    f"(identical={d.get('identical')}, max_abs={d.get('max_abs_shift')}, max_rel={d.get('max_rel_shift')})"
                )
            elif delta_map[fw].get("worktree_dirty") is not False:
                reasons.append(f"`delta` receipt for `{fw}` lacks explicit `worktree_dirty == false`")

    if not reasons:
        return (
            "CLASS_E",
            "code_owner",
            [
                "Positive equivalence proven: 0 spec/const/formula/cut/data changes; "
                "passing verus_build + qualification + structural + bit-identical (0.0) delta receipts for all affected frameworks."
            ],
        )

    # Deduplicate reasons preserving order
    dedup = list(dict.fromkeys(reasons))
    return "CLASS_S", "science_owner", dedup


def _scan_typed_cut_changes(
    repo: Path,
    base: str,
    head: str,
    changed_files: Sequence[str],
) -> Tuple[List[str], Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    """Detect modified `verikon.typed_cuts.v1` specs, validate fail-closed, and compute boundary witnesses."""
    typed_cut_files: List[str] = []
    cut_diffs: Dict[str, Dict[str, Any]] = {}
    cut_findings: List[Dict[str, Any]] = []

    for rel in changed_files:
        if not rel.lower().endswith(".json"):
            continue
        b_txt = _git_show_file(repo, base, rel)
        h_txt = _git_show_file(repo, head, rel)
        is_cut = _is_typed_cut_path(rel)
        if not is_cut:
            for txt in (b_txt, h_txt):
                if txt and TYPED_CUTS_SCHEMA in txt:
                    is_cut = True
                    break
        if not is_cut:
            continue

        typed_cut_files.append(rel)
        b_spec: Optional[Dict[str, Any]] = None
        h_spec: Optional[Dict[str, Any]] = None

        if h_txt is not None:
            try:
                raw_h = strict_json_loads(h_txt)
                h_spec = validate_cut_spec(raw_h)
            except Exception as exc:
                cut_findings.append({
                    "severity": "BLOCKED",
                    "kind": "invalid_typed_cut_spec",
                    "target": rel,
                    "detail": f"Head typed-cut spec failed schema validation: {exc}",
                })
                continue

        if b_txt is not None:
            try:
                raw_b = strict_json_loads(b_txt)
                b_spec = validate_cut_spec(raw_b)
            except Exception:
                b_spec = None

        if b_spec is not None and h_spec is not None:
            diff_res = diff_typed_cuts(b_spec, h_spec)
            cut_diffs[rel] = diff_res
            if not diff_res["identical"]:
                w_preview = "; ".join(diff_res["witnesses"][:3]) or "Cut metadata changed"
                cut_findings.append({
                    "severity": "REVIEW",
                    "kind": "typed_cut_changed",
                    "target": rel,
                    "detail": w_preview,
                })
        elif h_spec is not None:
            cut_findings.append({
                "severity": "REVIEW",
                "kind": "typed_cut_added",
                "target": rel,
                "detail": f"Added typed-cut table `{h_spec['name']}` ({len(h_spec['cuts'])} cut(s))",
            })
        else:
            cut_findings.append({
                "severity": "REVIEW",
                "kind": "typed_cut_removed",
                "target": rel,
                "detail": f"Removed typed-cut table `{rel}`",
            })

    return typed_cut_files, cut_diffs, cut_findings


def build_review_manifest(
    repo: Path,
    base: str,
    head: str,
    *,
    evidence_dir: Optional[Path] = None,
    require_evidence: bool = False,
) -> Dict[str, Any]:
    """Build the canonical `review.json` manifest joining git diff, verus-audit, and hepqual evidence."""
    base_sha = _git_out(repo, ["rev-parse", base]) or base
    head_sha = _git_out(repo, ["rev-parse", "HEAD" if head == "WORKTREE" else head]) or head
    changed_files = _git_changed_files(repo, base, head)
    frameworks = _affected_frameworks(repo, changed_files)
    try:
        standalone_fw = detect_standalone_framework(repo)
    except Exception:
        standalone_fw = None

    ev = load_and_validate_evidence(
        evidence_dir,
        expected_head_sha=head_sha,
        expected_base_sha=base_sha,
        allow_dirty=(head == "WORKTREE" and not require_evidence),
        require_evidence=require_evidence,
    )
    typed_cut_files, cut_diffs, cut_findings = _scan_typed_cut_changes(repo, base, head, changed_files)
    ev["typed_cut_diffs"] = cut_diffs

    # Always run live verus-audit on every affected framework (and repo-level Rust edits when
    # no framework matched); NEVER allow a supplied `verus_audit` receipt to suppress live blockers!
    try:
        fw_subdirs = framework_subdirs(repo)
    except Exception:
        fw_subdirs = {}
    audited_subdirs: List[str] = []
    for fw in frameworks:
        if standalone_fw is not None:
            subdir = ""
        else:
            raw_sub = fw_subdirs.get(fw, MONOREPO_SUBDIRS.get(fw, ""))
            subdir = _strip_dot_slash(str(raw_sub), strip_trailing=True)
            if subdir in ("", "."):
                subdir = ""
            else:
                if not (repo / subdir).is_dir():
                    continue
                if not any(_path_matches_target_prefix(_strip_dot_slash(f), subdir) for f in changed_files):
                    continue
        try:
            live_audit = _run_verus_pr_check(base, head, repo, subdir=subdir)
            if "head_summary" not in live_audit:
                try:
                    live_audit["head_summary"] = summarize_audit(_load_git_tree_audit(repo, head, subdir))
                except Exception:
                    pass
            ev["verus_audit"][fw] = _merge_verus_audit(live_audit, ev["verus_audit"].get(fw))
            audited_subdirs.append(subdir)
        except Exception as exc:
            ev["integrity_errors"].append({"file": f"verus_audit:{fw}", "kind": "AUDIT_ERROR", "detail": str(exc)})
    has_unaudited_rs = any(
        Path(f).suffix.lower() == ".rs"
        and "" not in audited_subdirs
        and not any(_path_matches_target_prefix(_strip_dot_slash(f), sub) for sub in audited_subdirs)
        for f in changed_files
    )
    if has_unaudited_rs:
        try:
            live_audit = _run_verus_pr_check(base, head, repo, subdir="")
            if "head_summary" not in live_audit:
                try:
                    live_audit["head_summary"] = summarize_audit(_load_git_tree_audit(repo, head, ""))
                except Exception:
                    pass
            ev["verus_audit"]["repository"] = _merge_verus_audit(live_audit, ev["verus_audit"].get("repository"))
        except Exception as exc:
            ev["integrity_errors"].append({"file": "verus_audit:repository", "kind": "AUDIT_ERROR", "detail": str(exc)})

    primary_type, all_types, skip_comment = classify_pr(changed_files, ev["verus_audit"], repo=repo)
    weakened = detect_weakened_checks(repo, base, head, changed_files, ev["verus_audit"])

    findings: List[Dict[str, Any]] = []
    for err in ev["integrity_errors"]:
        findings.append({"severity": "BLOCKED", "target": err.get("target") or err.get("file", ""), **err})
    findings.extend(weakened)
    findings.extend(cut_findings)

    # Propagate blocking supplied/merged `verus_audit` outcomes (Opus P1-2)
    for fw, rep in sorted(ev["verus_audit"].items()):
        if isinstance(rep, Mapping) and _is_audit_blocking(rep):
            has_fw_verus_blocker = any(
                f.get("severity") == "BLOCKED"
                and str(f.get("kind", "")).startswith("verus:")
                and str(f.get("target", "")).startswith(f"{fw}:")
                for f in findings
            )
            if not has_fw_verus_blocker:
                findings.append({
                    "severity": "BLOCKED",
                    "kind": "verus_audit_blocked",
                    "target": fw,
                    "detail": str(
                        rep.get("supplied_audit_blocked_detail")
                        or rep.get("verdict")
                        or f"verus_audit reported ci_blocked for {fw}"
                    ),
                })

    # Check live Verus build outcomes (Hole #6: failed build must BLOCK, never pass silently!)
    for fw, vb in sorted(ev["verus_build"].items()):
        if not _is_strict_pass(vb):
            findings.append({
                "severity": "BLOCKED",
                "kind": "verus_build_fail",
                "target": fw,
                "detail": str(vb.get("detail", "Verus proof verification or build failed")),
            })

    # Check coverage-guided legacy mine receipts (`verikon.mine.v1` or `kind == "mine"`)
    for m_name, m_rep in sorted((ev.get("mine") or {}).items()):
        cls = m_rep.get("classifications") or {}
        top_cb = m_rep.get("candidate_bugs")
        top_cb_n = len(top_cb) if isinstance(top_cb, list) else (int(top_cb) if isinstance(top_cb, int) and not isinstance(top_cb, bool) else 0)
        top_dv = m_rep.get("divergences")
        top_dv_n = len(top_dv) if isinstance(top_dv, list) else (int(top_dv) if isinstance(top_dv, int) and not isinstance(top_dv, bool) else 0)
        n_cand_bug = max(int(cls.get("CANDIDATE_BUG_OR_SPEC_GAP", 0)), top_cb_n)
        n_div = max(int(cls.get("VALUE_DIVERGENCE", 0)), top_dv_n)
        n_leg_crash = int(cls.get("LEGACY_CRASH_OR_NONFINITE", 0))
        m_verdict = m_rep.get("verdict")
        m_status = m_rep.get("status")
        m_pass = m_rep.get("pass")
        m_explicit_fail = (
            ("pass" in m_rep and m_pass is not True)
            or ("verdict" in m_rep and m_verdict != "PASS")
            or ("status" in m_rep and m_status != "PASS")
        )
        if n_cand_bug > 0:
            findings.append({
                "severity": "BLOCKED",
                "kind": "mine_candidate_bug",
                "target": m_name,
                "detail": f"`verikon mine` found {n_cand_bug} candidate bug/spec-gap witness(es) where legacy succeeded",
            })
        elif m_explicit_fail:
            findings.append({
                "severity": "BLOCKED",
                "kind": "mine_fail",
                "target": m_name,
                "detail": f"`verikon mine` reported non-PASS outcome (verdict={m_verdict!r}, status={m_status!r}, pass={m_pass!r})",
            })
        elif n_div > 0 or n_leg_crash > 0:
            findings.append({
                "severity": "REVIEW",
                "kind": "mine_divergence_witness",
                "target": m_name,
                "detail": f"`verikon mine` discovered {n_div} value divergence(s) and {n_leg_crash} legacy crash/non-finite witness(es) requiring science/bug_compatible review",
            })

    # If `.lean` files changed and no lean_proofs receipt was provided, run a read-only static scan
    if any(Path(f).suffix.lower() == ".lean" for f in changed_files) and not ev["lean_proofs"]:
        try:
            rm = load_manifest(repo, strict=False)
        except Exception:
            rm = None
        if rm is not None:
            scanned_dirs: Dict[Path, Dict[str, Any]] = {}
            for fw_name, fcfg in rm.frameworks.items():
                if not fcfg.lean_dir:
                    continue
                ldir = resolve_lean_dir(repo, fcfg.root_dir(repo), fcfg.lean_dir)
                if ldir is None or not ldir.exists():
                    ev["lean_proofs"][fw_name] = {
                        "kind": "lean_proofs",
                        "framework": fw_name,
                        "verdict": "FAIL",
                        "detail": f"Configured lean_dir not found: {fcfg.lean_dir}",
                        "theorems": 0,
                        "files": 0,
                        "sorry_count": 0,
                        "lean_dir": fcfg.lean_dir,
                    }
                    continue
                if ldir not in scanned_dirs:
                    scanned_dirs[ldir] = scan_lean_tree(ldir)
                sc = scanned_dirs[ldir]
                v_l = "PASS" if sc["clean"] else "FAIL"
                det_l = (
                    f"{sc['theorems']} Lean 4 theorem declarations scanned across {sc['files']} files (not built; 0 sorry)"
                    if sc["clean"]
                    else f"Lean 4 proof escapes detected: {sc['sorry_count']} sorry, {sc['admit_count']} admit, {sc['custom_axiom_count']} custom axiom"
                )
                ev["lean_proofs"][fw_name] = {
                    "kind": "lean_proofs",
                    "framework": fw_name,
                    "verdict": v_l,
                    "build_ran": False,
                    "detail": det_l,
                    **sc,
                }

    # Check Lean 4 verification outcomes (fail-closed on sorry/admit/custom axiom/non-PASS outcome)
    for fw, lp in sorted(ev["lean_proofs"].items()):
        lv = lp.get("verdict")
        ls = lp.get("status")
        lp_pass = lp.get("pass")
        bad_counts = [
            f"{k}={lp[k]}"
            for k in ("sorry_count", "admit_count", "axiom_count", "custom_axiom_count")
            if k in lp and lp[k] is not None and (isinstance(lp[k], bool) or not isinstance(lp[k], int) or lp[k] != 0)
        ]
        if bad_counts:
            findings.append({
                "severity": "BLOCKED",
                "kind": "lean_proofs_fail",
                "target": fw,
                "detail": f"Lean 4 proof escape(s) detected: {', '.join(bad_counts)}",
            })
        elif (
            (lv in ("MISSING_EVIDENCE", "INCONCLUSIVE") or ls in ("MISSING_EVIDENCE", "INCONCLUSIVE"))
            and lv not in ("FAIL", "ERROR", "BLOCKED")
            and ls not in ("FAIL", "ERROR", "BLOCKED")
            and lp_pass is not False
        ):
            label = str(lv if lv in ("MISSING_EVIDENCE", "INCONCLUSIVE") else ls)
            findings.append({
                "severity": "NEEDS_EVIDENCE",
                "kind": f"lean_proofs_{label.lower()}",
                "target": fw,
                "detail": str(lp.get("detail", f"Lean 4 verification returned {label}")),
            })
        elif not _is_strict_pass(lp):
            err_kind = "lean_proofs_error" if (lv == "ERROR" or ls == "ERROR") else "lean_proofs_fail"
            findings.append({
                "severity": "BLOCKED",
                "kind": err_kind,
                "target": fw,
                "detail": str(
                    lp.get("detail")
                    or f"Lean 4 verification did not pass (verdict={lv!r}, status={ls!r}, pass={lp_pass!r})"
                ),
            })

    # Fail closed in CI (`--require-evidence`): require ALL SIX mandatory receipts
    # (`verus_build`, `guard`, `qualification`, `structural`, `delta`, `diff_coverage`)
    # for every affected framework, matching native `verikon_cli` 100%.
    if require_evidence and not skip_comment:
        has_code_change = any(not _is_presentation_doc_only(f) for f in changed_files)
        if frameworks and primary_type in ("M", "B", "P", "D"):
            for fw in frameworks:
                missing_parts: List[str] = []
                if fw not in ev["verus_build"]:
                    missing_parts.append("verus_build")
                if not _guard_for_framework(ev["guard"], fw):
                    missing_parts.append("guard")
                if not _receipts_for_framework(ev["qualification"], fw):
                    missing_parts.append("qualification")
                if not _receipts_for_framework(ev["structural"], fw):
                    missing_parts.append("structural")
                if fw not in ev["delta"]:
                    missing_parts.append("delta")
                if has_code_change and not _diff_coverage_for_framework(ev["diff_coverage"], fw):
                    missing_parts.append("diff_coverage")
                if missing_parts:
                    findings.append({
                        "severity": "BLOCKED",
                        "kind": "missing_ci_evidence",
                        "target": fw,
                        "detail": f"Required CI receipt(s) absent (upstream job likely failed): {', '.join(missing_parts)}",
                    })
        elif not frameworks and primary_type in ("M", "B", "P"):
            has_any_ev = any(bool(ev[k]) for k in ("verus_build", "qualification", "structural", "guard"))
            if not has_any_ev:
                findings.append({
                    "severity": "BLOCKED",
                    "kind": "missing_ci_evidence",
                    "target": "repository",
                    "detail": "Required CI evidence absent for non-trivial code/data change",
                })
            if has_code_change and not ev["diff_coverage"]:
                findings.append({
                    "severity": "BLOCKED",
                    "kind": "missing_ci_evidence",
                    "target": "repository",
                    "detail": "Required diff_coverage receipt absent for code-bearing PR",
                })
        elif has_code_change and not ev["diff_coverage"]:
            findings.append({
                "severity": "BLOCKED",
                "kind": "missing_ci_evidence",
                "target": ", ".join(frameworks) if frameworks else "repository",
                "detail": "Required diff_coverage receipt absent for code-bearing PR",
            })

    # Surface failed or unexercised modified lines/branches from mechanical diff-coverage gate
    for dc_key, dc in sorted((ev.get("diff_coverage") or {}).items()):
        if not isinstance(dc, Mapping):
            continue
        uncov_lines, uncov_lines_n = _dc_uncovered_items_and_count(dc.get("uncovered_lines"))
        uncov_branches, uncov_branches_n = _dc_uncovered_items_and_count(dc.get("uncovered_branches"))
        miss_files = (
            (list(dc.get("missing_files") or []) if isinstance(dc.get("missing_files"), list) else [])
            + (list(dc.get("unmatched_files") or []) if isinstance(dc.get("unmatched_files"), list) else [])
        )
        dc_v = dc.get("verdict")
        dc_s = dc.get("status")
        dc_p = dc.get("pass")
        is_uncovered_only = (
            (dc_v == "UNCOVERED" or bool(dc.get("has_unexercised_diff")) or uncov_lines_n > 0 or uncov_branches_n > 0 or bool(miss_files))
            and dc_v not in ("FAIL", "ERROR", "BLOCKED")
            and dc_s not in ("FAIL", "ERROR", "BLOCKED")
        )
        if not _is_strict_pass(dc) or _diff_coverage_pass_error(dc) is not None:
            if is_uncovered_only:
                locs: List[str] = []
                for ul in uncov_lines:
                    if isinstance(ul, Mapping):
                        loc = f"{ul.get('file', '?')}:{ul.get('line', '?')}"
                        if loc not in locs:
                            locs.append(loc)
                for ub in uncov_branches:
                    if isinstance(ub, Mapping):
                        loc = f"{ub.get('file', '?')}:{ub.get('line', '?')} [branch {ub.get('branch', '?')}]"
                        if loc not in locs:
                            locs.append(loc)
                first3 = ", ".join(f"`{x}`" for x in locs[:3])
                more = f" (+{len(locs) - 3} more)" if len(locs) > 3 else ""
                findings.append({
                    "severity": "REVIEW",
                    "kind": "unexercised_diff_coverage",
                    "target": dc_key,
                    "detail": (
                        f"Parity did not execute {uncov_lines_n} modified line(s) and "
                        f"{uncov_branches_n} modified branch(es)"
                        + (f" ({first3}{more})" if first3 else "")
                    ),
                })
            else:
                dc_err = _diff_coverage_pass_error(dc) or (
                    f"diff_coverage failed (verdict={dc_v!r}, status={dc_s!r}, pass={dc_p!r})"
                )
                findings.append({
                    "severity": "BLOCKED",
                    "kind": "diff_coverage_fail",
                    "target": dc_key,
                    "detail": dc_err,
                })

    # Surface ANY non-zero numerical delta even when `hepqual run` passed (even 1e-15!)
    for fw, d in sorted(ev["delta"].items()):
        if d.get("verdict") == "PASS" and not _is_bit_identical_delta(d):
            obs_pairs = _iter_delta_observables(d)
            if obs_pairs:
                top_k, top_obs = max(
                    obs_pairs,
                    key=lambda kv: max(
                        abs(float(_extract_delta_shift(kv[1], _DELTA_REL_ALIASES) or 0.0)),
                        abs(float(_extract_delta_shift(kv[1], _DELTA_ABS_ALIASES) or 0.0)),
                    ),
                )
                pt = str(top_obs.get("point") or top_obs.get("location") or "")
            else:
                top_k = "output"
                top_obs = {}
                pt = ""
            rel_s = _extract_delta_shift(d, _DELTA_REL_ALIASES)
            if rel_s is None or _is_zero_shift(rel_s):
                obs_rel = _extract_delta_shift(top_obs, _DELTA_REL_ALIASES) if top_obs else None
                if obs_rel is not None and not _is_zero_shift(obs_rel):
                    rel_s = obs_rel
            abs_s = _extract_delta_shift(d, _DELTA_ABS_ALIASES)
            if abs_s is None or _is_zero_shift(abs_s):
                obs_abs = _extract_delta_shift(top_obs, _DELTA_ABS_ALIASES) if top_obs else None
                if obs_abs is not None and not _is_zero_shift(obs_abs):
                    abs_s = obs_abs
            if isinstance(rel_s, _SubnormalNonZeroFloat):
                shift_txt = f"`max rel {rel_s.raw_literal}`"
            elif rel_s is not None and not _is_zero_shift(rel_s):
                shift_txt = f"`max rel {float(rel_s):.2e}`"
            elif isinstance(abs_s, _SubnormalNonZeroFloat):
                shift_txt = f"`max abs {abs_s.raw_literal}`"
            elif abs_s is not None and not _is_zero_shift(abs_s):
                shift_txt = f"`max abs {float(abs_s):.2e}`"
            else:
                shift_txt = "non-identical"
            findings.append({
                "severity": "REVIEW",
                "kind": "physics_output_shifted",
                "target": fw,
                "detail": f"Base-vs-head `{top_k}` shifted by {shift_txt}" + (f" at `{pt}`" if pt else ""),
            })

    # GPU/sharding surface check (require ALL GPU-affected frameworks to have passing non-CPU qualification!)
    gpu_touched = [
        f for f in changed_files
        if any(k in f.lower() for k in ("_sharding.py", "_slot_store.py", "gpu_plan.rs", "slot_plan.rs", "gpu_kernel"))
        or f.lower().endswith((".cu", ".cuh"))
    ]
    if gpu_touched:
        gpu_fws = _affected_frameworks(repo, gpu_touched) or list(frameworks)
        if gpu_fws:
            missing_gpu_fws = [
                fw for fw in gpu_fws
                if not any(
                    str(q.get("target", "cpu")).lower() != "cpu" and _is_strict_pass(q)
                    for _, q in _receipts_for_framework(ev["qualification"], fw)
                )
            ]
            if missing_gpu_fws:
                findings.append({
                    "severity": "NEEDS_EVIDENCE",
                    "kind": "gpu_verification_pending",
                    "target": ", ".join(missing_gpu_fws),
                    "detail": (
                        f"GPU/sharding code changed for {', '.join(missing_gpu_fws)} without passing GPU receipts; "
                        "run `hepqual run <fw> --target v100` on dedicated GPU before release."
                    ),
                })
        else:
            has_any_gpu = any(
                str(q.get("target", "cpu")).lower() != "cpu" and _is_strict_pass(q)
                for q in ev["qualification"].values()
                if isinstance(q, Mapping)
            )
            if not has_any_gpu:
                findings.append({
                    "severity": "NEEDS_EVIDENCE",
                    "kind": "gpu_verification_pending",
                    "target": "gpu",
                    "detail": "GPU/sharding code changed with CPU-only receipts; run `hepqual run <fw> --target v100` on dedicated GPU before release.",
                })

    for bucket in ("qualification", "structural", "measured", "compare", "guard", "backend_guards", "delta"):
        for fw, rec in sorted(ev[bucket].items()):
            v = rec.get("verdict")
            s = rec.get("status")
            p = rec.get("pass")
            v_str = str(v) if v is not None else ""
            s_str = str(s) if s is not None else ""
            if v_str == "FAIL" or s_str == "FAIL":
                bad = [
                    c for c in rec.get("checks", [])
                    if (
                        isinstance(c, Mapping)
                        and (c.get("verdict") == "FAIL" or c.get("status") == "FAIL" or c.get("pass") is False)
                    )
                    or (isinstance(c, str) and "=> FAIL" in c)
                ]
                detail = "; ".join(
                    c if isinstance(c, str) else _humanize_check_failure(bucket, c)
                    for c in bad[:3]
                ) or f"{bucket} failed"
                findings.append({"severity": "BLOCKED", "kind": f"{bucket}_fail", "target": fw, "detail": detail})
            elif v_str == "ERROR" or s_str == "ERROR":
                findings.append({
                    "severity": "BLOCKED",
                    "kind": f"{bucket}_error",
                    "target": fw,
                    "detail": str(rec.get("detail", f"{bucket} errored before completing")),
                })
            elif bucket != "guard" and (
                v_str in ("MISSING_EVIDENCE", "INCONCLUSIVE")
                or s_str in ("MISSING_EVIDENCE", "INCONCLUSIVE")
            ):
                label = v_str if v_str in ("MISSING_EVIDENCE", "INCONCLUSIVE") else s_str
                findings.append({"severity": "NEEDS_EVIDENCE", "kind": f"{bucket}_{label.lower()}", "target": fw, "detail": f"{bucket} returned {label}"})
            else:
                # Positive typed PASS predicate + nested check validation: any non-PASS blocks!
                if not _is_strict_pass(rec):
                    findings.append({
                        "severity": "BLOCKED",
                        "kind": f"{bucket}_fail",
                        "target": fw,
                        "detail": f"{bucket} did not report PASS (verdict={v!r}, status={s!r}, pass={p!r})",
                    })
                elif bucket in ("structural", "measured", "compare"):
                    p_err = _perf_checks_error(rec, bucket, require_non_empty=(bucket == "structural"))
                    if p_err is not None:
                        findings.append({
                            "severity": "BLOCKED",
                            "kind": f"{bucket}_fail",
                            "target": fw,
                            "detail": p_err,
                        })

    sevs = {f["severity"] for f in findings}
    if "BLOCKED" in sevs:
        decision = "BLOCKED"
        legacy_disposition = "BLOCKED"
    elif "NEEDS_EVIDENCE" in sevs:
        decision = "NEEDS_EVIDENCE"
        legacy_disposition = "NEEDS_EVIDENCE"
    elif "REVIEW" in sevs or primary_type in ("M", "B"):
        decision = "REVIEW"
        legacy_disposition = "OWNER_REVIEW_REQUIRED"
    else:
        decision = "CHECKS_PASSED"
        legacy_disposition = "EXPEDITED_ELIGIBLE"

    review_class, reviewer_role, routing_reasons = _compute_review_routing(
        decision=decision,
        primary_type=primary_type,
        changed_files=changed_files,
        frameworks=frameworks,
        findings=findings,
        ev=ev,
        typed_cut_files=typed_cut_files,
        repo=repo,
        require_evidence=require_evidence,
    )

    if review_class == "BLOCKED":
        unified_disposition = "blocked"
        required_reviewer = "blocked"
    elif review_class == "CLASS_E":
        unified_disposition = "equivalent"
        required_reviewer = "code_owner"
    else:
        unified_disposition = "behavior-changed"
        required_reviewer = "domain_owner"

    behavior_card = build_behavior_card(
        frameworks=frameworks,
        changed_files=changed_files,
        evidence=ev,
        findings=findings,
        cut_diffs=list(cut_diffs.values()),
    )

    required_reviews: List[str] = []
    delta_map_rr = ev.get("delta") or {}
    all_deltas_bit_exact = bool(delta_map_rr) and all(_is_bit_identical_delta(d) for d in delta_map_rr.values() if isinstance(d, Mapping))
    has_contract_finding = any(
        f["kind"] in ("verus:POSTCONDITION_CHANGED", "verus:POSTCONDITION_SHORTENED", "verus:PRECONDITION_CHANGED")
        for f in findings
    )
    missing_dc = not bool(ev.get("diff_coverage"))

    if review_class == "BLOCKED":
        required_reviews.append("Blocked — fix the failing checks above before merging")
    elif review_class == "CLASS_S":
        if primary_type == "M" or typed_cut_files or any(f["kind"] == "physics_output_shifted" for f in findings):
            required_reviews.append("Domain owner (verify formula, threshold, and output changes)")
        elif has_contract_finding and all_deltas_bit_exact:
            extra = "; line coverage not run" if missing_dc else ""
            required_reviews.append(f"Domain owner (review contract change; outputs matched bit-for-bit{extra})")
        elif has_contract_finding:
            required_reviews.append("Domain owner (review contract change)")
        elif all_deltas_bit_exact and missing_dc:
            required_reviews.append("Domain owner (outputs matched bit-for-bit, but line coverage was not run)")
        else:
            required_reviews.append("Domain owner (review behavior change)")
        if any(f["kind"].startswith(("verus:", "policy_", "tolerance_", "protected_")) for f in findings) or primary_type == "P":
            required_reviews.append("Verification maintainer")
    else:
        required_reviews.append("Code owner (no behavior change detected)")

    return {
        "schema": 1,
        "base": base_sha,
        "head": head_sha,
        "decision": decision,
        "overall_verdict": decision,
        "disposition": unified_disposition,
        "legacy_disposition": legacy_disposition,
        "review_class": review_class,
        "reviewer_role": reviewer_role,
        "required_reviewer": required_reviewer,
        "routing_reasons": routing_reasons,
        "ci_blocked": decision == "BLOCKED",
        "skip_comment": skip_comment and decision != "BLOCKED" and not findings,
        "primary_type": primary_type,
        "change_types": all_types,
        "frameworks": frameworks,
        "changed_files": changed_files,
        "findings": findings,
        "required_reviews": required_reviews,
        "behavior_card": behavior_card,
        "evidence": ev,
    }


aggregate_review = build_review_manifest


def _grounded_summary(manifest: Mapping[str, Any], *, narrate: bool = False, summary_file: Optional[Path] = None) -> str:
    """Return a concise, non-repetitive 1-2 sentence plain-English summary strictly grounded in `manifest`."""
    if summary_file is not None and summary_file.is_file():
        txt = summary_file.read_text(encoding="utf-8").strip()
        if txt:
            return txt

    ev = manifest.get("evidence", {})
    findings = list(manifest.get("findings") or [])
    fdiffs = [
        (fw, fd)
        for fw, rep in sorted((ev.get("verus_audit") or {}).items())
        for fd in (rep.get("formula_diffs") or [])
    ]

    if narrate and os.environ.get("HEPQUAL_NARRATE_CMD"):
        slim = {
            "decision": manifest.get("decision"),
            "primary_type": manifest.get("primary_type"),
            "frameworks": manifest.get("frameworks"),
            "findings": findings[:5],
            "formula_changes": [
                {"fw": fw, "name": fd.get("name"), "kind": fd.get("kind"), "diff": _extract_inline_formula_diff(fd.get("before_latex", ""), fd.get("after_latex", ""))}
                for fw, fd in fdiffs
            ],
        }
        prompt = (
            "Write 1-2 crisp plain-English sentences summarizing this GitHub PR for a CMS physicist reviewer. "
            "Cite ONLY facts present in the JSON below. Never invent numbers or soften a BLOCKED verdict.\n\n"
            + json.dumps(slim, indent=2)
        )
        proc = subprocess.run(os.environ["HEPQUAL_NARRATE_CMD"], shell=True, input=prompt, capture_output=True, text=True, timeout=30, check=False)
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()

    if fdiffs:
        fw, fd = fdiffs[0]
        tok = _extract_inline_formula_diff(fd.get("before_latex", ""), fd.get("after_latex", ""))
        verb = "Guard updated in" if fd.get("guard_only") else ("Changed" if fd.get("kind") == "modified" else fd.get("kind", "Changed").capitalize())
        lead = f"{verb} **`{fd['name']}`**" + (f" ({tok})" if tok else "") + "."
        if any(f["kind"] == "qualification_fail" for f in findings):
            return lead + " CI blocked because outputs differ from the frozen FP64 reference—if intentional, update the reference and justify it; otherwise revert."
        return lead
    # Hole #7: Surface pure-Rust floating-point math edits (e.g. narf, guinea-pig) right on the top card
    rust_math_fns = [
        f"`{fw}:{d.get('name', '?')}`"
        for fw, rep in sorted((ev.get("verus_audit") or {}).items())
        for d in ((rep.get("surfaces", {}).get("numeric_ir_in_verus", {}) or {}).get("details") or [])
    ]
    if rust_math_fns:
        shown = ", ".join(rust_math_fns[:4]) + (f" (+{len(rust_math_fns) - 4} more)" if len(rust_math_fns) > 4 else "")
        return f"Modified floating-point Rust math in {shown}. Verify numerical shift and conservation/parity tests."
    if manifest.get("primary_type") == "P":
        if any(f["kind"].startswith(("policy_", "tolerance_")) for f in findings):
            return "Performance edit accompanied by weakened policy ceilings or tolerances—revert the loosened checks or get explicit owner sign-off."
        return "Performance/memory change with no physics formulas modified."
    return ""


_STICKY_CARD_MARKER = "<!-- verikon-review-card -->"


def _md_inline_code(text: str) -> str:
    """Format arbitrary text as a single-line CommonMark inline code span safely.

    Collapses internal newlines/indentation so raw `\\n` never breaks single backticks,
    and chooses a backtick fence strictly longer than any internal backtick run.
    """
    flat = " ".join(str(text).split())
    if not flat:
        return "`(empty)`"
    runs = re.findall(r"`+", flat)
    fence = "`" * (max((len(r) for r in runs), default=0) + 1)
    if flat.startswith("`") or flat.endswith("`"):
        return f"{fence} {flat} {fence}"
    return f"{fence}{flat}{fence}"


def _md_table_cell(text: str) -> str:
    """Escape pipes and collapse newlines so a Markdown table cell never breaks."""
    return " ".join(str(text).split()).replace("|", "\\|")


def render_review_text(manifest: Mapping[str, Any]) -> str:
    """Render a concise plain-text PR review summary for terminal output (`--format text`)."""
    dec = str(manifest.get("decision") or "REVIEW")
    disp = str(manifest.get("disposition") or "behavior-changed")
    rcls = str(manifest.get("review_class") or "CLASS_S")
    req_rev = str(manifest.get("required_reviewer") or manifest.get("reviewer_role") or "domain_owner")
    fws = ", ".join(str(x) for x in (manifest.get("frameworks") or [])) or "repository"
    base_ref = str(manifest.get("base") or "")[:8]
    head_ref = str(manifest.get("head") or "")[:8]
    changed_files = list(manifest.get("changed_files") or [])
    findings = list(manifest.get("findings") or [])
    reasons = list(manifest.get("routing_reasons") or [])
    lines = [
        f"=== Verikon Review: {disp} ({rcls} -> {req_rev}) ===",
        f"  Decision: {dec}",
        f"  Scope:    {fws}",
        f"  Range:    {base_ref}..{head_ref} ({len(changed_files)} changed file(s))",
    ]
    if reasons:
        lines.append("  Routing:")
        for r in reasons[:6]:
            lines.append(f"    - {r}")
    if findings:
        lines.append("  Findings:")
        for f in findings[:10]:
            tgt = f.get("target") or f.get("file") or ""
            lines.append(f"    - [{f.get('severity', '')}] {f.get('kind', '')} ({tgt}): {f.get('detail', '')}")
    approvals = "; ".join(str(x) for x in (manifest.get("required_reviews") or []))
    if approvals:
        lines.append(f"  Approve:  {approvals}")
    return "\n".join(lines)


def _humanize_finding_label(kind: str, detail: str = "") -> str:
    """Translate internal finding machine codes into plain English for human PR comments."""
    if kind == "verus:POSTCONDITION_CHANGED":
        return "Contract strengthened" if "strengthened" in detail.lower() else "Contract changed"
    mapping = {
        "verus:POSTCONDITION_SHORTENED": "Contract shortened",
        "verus:PRECONDITION_CHANGED": "Input requirement changed",
        "verus:POSTCONDITION_REMOVED": "Guarantee removed",
        "verus:DE_VERIFIED_FUNCTION": "Function removed from proofs",
        "verus:NO_DECREASES_ADDED": "Termination waiver added",
        "verus:NEW_PROJECT_TRUSTED_AXIOM": "New custom axiom added",
        "verus:CONST_VALUE_CHANGED": "Constant value changed",
        "verus:CONST_REMOVED": "Constant removed",
        "missing_ci_evidence": "Missing CI check",
        "physics_output_shifted": "Output values shifted",
        "qualification_fail": "Parity check failed",
        "verus_build_fail": "Verus proof build failed",
        "DIRTY_WORKTREE_RECEIPT": "Dirty worktree during CI",
        "UNMAPPED_DIFF_COVERAGE": "Unchecked lines in diff coverage",
        "STALE_RECEIPT": "Outdated CI check result",
    }
    if kind in mapping:
        return mapping[kind]
    if kind.startswith("verus:NEW_ESCAPE_HATCH"):
        return "Proof shortcut added"
    return kind.replace("verus:", "").replace("_", " ").strip().capitalize()


def _humanize_target(target: str) -> str:
    """Turn `fw:path/to/file.rs::fn_name` into `` `fn_name` in `path/to/file.rs` ``."""
    t = str(target or "").strip()
    if not t:
        return ""
    if "::" in t:
        left, sym = t.rsplit("::", 1)
        if ":" in left:
            _, path_part = left.split(":", 1)
        else:
            path_part = left
        return f"`{sym}` in `{path_part}`"
    return f"`{t}`"


def _humanize_routing_reason(reason: str) -> str:
    """Translate internal routing reason strings into plain English."""
    r = str(reason or "").strip()
    if r == "Missing valid `diff_coverage` receipt for code-bearing PR":
        return "line coverage was not checked for this PR"
    if r.startswith("Missing passing `diff_coverage` receipt for "):
        return "line coverage was not checked for " + r[len("Missing passing `diff_coverage` receipt for "):]
    if r.startswith("Finding `verus:POSTCONDITION_CHANGED`"):
        if "strengthened" in r.lower():
            return "a verified contract was strengthened"
        return "a verified contract was modified"
    if r.startswith("Finding `verus:PRECONDITION_CHANGED`"):
        return "an input requirement (`requires`) changed"
    if r.startswith("Finding `"):
        # Strip `Finding \`code\` (SEV): ` prefix
        m = re.match(r"^Finding `([^`]+)` \([^)]*\):\s*(.*)$", r)
        if m:
            lbl = _humanize_finding_label(m.group(1), m.group(2))
            return f"{lbl.lower()} ({m.group(2)})" if m.group(2) else lbl.lower()
    if r.endswith("modified public Verus spec/contract"):
        return "a verified contract changed"
    if r.endswith("triggered verus-audit anti-gaming flag(s)"):
        return "a contract or proof-policy change needs review"
    if r == "PR touches physics/model/config/data surface (`primary_type == M`)":
        return "PR changes model, formula, or configuration files"
    return r


def _render_clause_diff_md(label: str, before: str, after: str) -> List[str]:
    """Render a compact fenced `diff` block showing only changed lines of a Verus clause."""
    import difflib

    b_lines = [ln.strip() for ln in str(before or "").splitlines() if ln.strip()]
    a_lines = [ln.strip() for ln in str(after or "").splitlines() if ln.strip()]
    if not b_lines and not a_lines:
        return []
    if not b_lines:
        body = [f"+ {ln}" for ln in a_lines]
    elif not a_lines:
        body = [f"- {ln}" for ln in b_lines]
    else:
        raw = list(difflib.unified_diff(b_lines, a_lines, n=1, lineterm=""))
        body = [ln for ln in raw if not ln.startswith(("---", "+++", "@@"))]
        if not body:
            return []
    fence = "````" if any("```" in ln for ln in body) else "```"
    out = [f"  - **{label}:**", f"    {fence}diff"]
    for ln in body[:18]:
        out.append(f"    {ln}")
    if len(body) > 18:
        out.append(f"    ... ({len(body) - 18} more line(s))")
    out.append(f"    {fence}")
    return out


def render_compact_card(
    manifest: Mapping[str, Any],
    *,
    narrate: bool = False,
    summary_file: Optional[Path] = None,
    pr_url: Optional[str] = None,
    report_url: Optional[str] = None,
) -> str:
    """Render one crisp, zero-repetition 4-question GitHub PR Review Card."""
    if manifest.get("skip_comment"):
        return ""

    dec = str(manifest["decision"])
    ptype = str(manifest["primary_type"])
    fws = list(manifest.get("frameworks") or [])
    scope = ", ".join(fws) if fws else "repository"
    ev = manifest.get("evidence", {})
    findings = list(manifest.get("findings") or [])
    changed_files = list(manifest.get("changed_files") or [])
    review_class = str(manifest.get("review_class") or ("BLOCKED" if dec == "BLOCKED" else "CLASS_S"))
    contract_diffs = _collect_verus_contract_diffs(ev, changed_files)
    all_fdiffs = [
        (fw, fd)
        for fw, rep in sorted((ev.get("verus_audit") or {}).items())
        for fd in (rep.get("formula_diffs") or [])
    ]
    bcard = manifest.get("behavior_card") if isinstance(manifest.get("behavior_card"), Mapping) else {}

    blockers = [f for f in findings if f["severity"] == "BLOCKED"]
    review_alerts = [f for f in findings if f["severity"] in ("REVIEW", "NEEDS_EVIDENCE")]

    # 1. Single clear headline telling the reviewer what happened
    if dec == "BLOCKED" or review_class == "BLOCKED":
        headline = f"### 🔴 Blocked · `{scope}` — fix before merging"
    elif review_class == "CLASS_E" and dec == "CHECKS_PASSED":
        headline = f"### 🟢 Safe refactor · `{scope}` — no behavior change"
    else:
        if all_fdiffs:
            why_short = "formula changed"
        elif contract_diffs:
            why_short = "verified contract changed"
        elif any(f["kind"] == "physics_output_shifted" for f in findings):
            why_short = "numerical outputs shifted"
        elif ptype == "M":
            why_short = "model or configuration changed"
        else:
            why_short = "human check required"
        headline = f"### 🟡 Needs your review · `{scope}` — {why_short}"

    lines: List[str] = [_STICKY_CARD_MARKER, headline, ""]

    summary = _grounded_summary(manifest, narrate=narrate, summary_file=summary_file)
    if summary:
        lines.extend([summary, ""])

    # Compact D / T card (<= 5 visible lines when clean)
    if ptype in ("D", "T") and not blockers:
        for a in review_alerts[:2]:
            lbl = _humanize_finding_label(str(a["kind"]), str(a.get("detail", "")))
            tgt = _humanize_target(str(a.get("target") or a.get("file", "")))
            lines.append(f"- **⚠ {lbl}**" + (f" ({tgt})" if tgt else "") + f": {a['detail']}")
        touched_proof_files = [f for f in changed_files if Path(f).suffix.lower() in (".rs", ".lean")]
        if all_fdiffs or touched_proof_files:
            scope_note = f"{len(all_fdiffs)} formula diff(s), {len(touched_proof_files)} proof file(s) touched."
        else:
            scope_note = "no emitted formula or proof files in diff."
        lines.append(f"Changed {len(changed_files)} file(s); {scope_note}")
        if review_alerts:
            status_note = f"**{len(review_alerts)} review note(s).**"
        else:
            status_note = "**0 policy warnings.**"
        lines.append(f"{status_note} **Next step:** " + "; ".join(manifest.get("required_reviews", [])) + ".")
        return "\n".join(lines)

    # 2. Must-fix blockers (only when BLOCKED)
    non_qual_blockers = [b for b in blockers if b["kind"] != "qualification_fail"]
    if non_qual_blockers:
        lines.append("**Must fix before merging:**")
        for b in non_qual_blockers[:5]:
            lbl = _humanize_finding_label(str(b["kind"]), str(b.get("detail", "")))
            tgt = _humanize_target(str(b.get("target") or b.get("file", "")))
            lines.append(f"- **🔴 {lbl}**" + (f" ({tgt})" if tgt else "") + f": {b['detail']}")
        lines.append("")

    # 3. What to review: contract diffs (with 1-line docstring + green/red diff) & non-contract alerts
    clean_pr_url = sanitize_http_url(pr_url)
    # Build map of symbol -> plain-English action (e.g. strengthened / modified / requirement changed)
    sym_action: Dict[str, str] = {}
    for a in review_alerts:
        tgt = str(a.get("target") or "")
        sym = tgt.rsplit("::", 1)[-1] if "::" in tgt else ""
        if not sym:
            continue
        if a["kind"] == "verus:POSTCONDITION_CHANGED":
            sym_action[sym] = "added a stronger guarantee (`ensures`)" if "strengthened" in str(a.get("detail", "")).lower() else "modified guarantee (`ensures`)"
        elif a["kind"] == "verus:POSTCONDITION_SHORTENED":
            sym_action[sym] = "shortened guarantee (`ensures`) — verify nothing was weakened"
        elif a["kind"] == "verus:PRECONDITION_CHANGED":
            sym_action[sym] = "changed input requirement (`requires`)"

    shown_contract_syms = {d["name"] for d in contract_diffs}
    extra_alerts = [
        a for a in review_alerts
        if not (
            a["kind"] in ("verus:POSTCONDITION_CHANGED", "verus:POSTCONDITION_SHORTENED", "verus:PRECONDITION_CHANGED")
            and str(a.get("target") or "").rsplit("::", 1)[-1] in shown_contract_syms
        )
    ]

    if contract_diffs or extra_alerts:
        lines.append("**What to review:**")
        for d in contract_diffs[:10]:
            diff_url = github_diff_anchor_url(clean_pr_url, d["file"])
            fl = f"[{_md_inline_code(d['file'])}]({diff_url})" if diff_url else _md_inline_code(d["file"])
            if d["kind"] == "added":
                action = "added verified function"
            elif d["kind"] == "removed":
                action = "removed verified function"
            else:
                action = sym_action.get(d["name"], "contract modified")
            lines.append(f"- {_md_inline_code(d['name'])} ({fl}) — *{action}*")
            if d.get("doc"):
                lines.append(f"  > {d['doc']}")
            if d["req_before"] != d["req_after"]:
                lines.extend(_render_clause_diff_md("Assumes", d["req_before"], d["req_after"]))
            if d["ens_before"] != d["ens_after"]:
                lines.extend(_render_clause_diff_md("Proves", d["ens_before"], d["ens_after"]))
        if len(contract_diffs) > 10:
            lines.append(f"- *… and {len(contract_diffs) - 10} additional contract change(s)*")
        for a in extra_alerts[:3]:
            lbl = _humanize_finding_label(str(a["kind"]), str(a.get("detail", "")))
            tgt = _humanize_target(str(a.get("target") or a.get("file", "")))
            lines.append(f"- **⚠ {lbl}**" + (f" ({tgt})" if tgt else "") + f": {a['detail']}")
        lines.append("")

    # 4. One unified 4-Question Table (replaces old Gate table + duplicate Assurance Summary)
    rows: List[Tuple[str, str, str]] = []

    # Question 1: Do the math proofs still hold?
    audit_map = ev.get("verus_audit") or {}
    vb_map = ev.get("verus_build") or {}
    lean_map = ev.get("lean_proofs") or {}
    lean_badge = ""
    if lean_map:
        seen_ldirs: Dict[str, Mapping[str, Any]] = {}
        for lfw, lrec in sorted(lean_map.items()):
            lkey = str(lrec.get("lean_dir") or lfw)
            if lkey not in seen_ldirs:
                seen_ldirs[lkey] = lrec
        l_thms = sum(int(r.get("theorems", 0)) for r in seen_ldirs.values())
        l_sorry = sum(int(r.get("sorry_count", 0)) for r in seen_ldirs.values())
        any_unbuilt = any(r.get("build_ran") is False for r in seen_ldirs.values())
        lean_badge = f"; Lean 4: {l_thms} {'scanned (not built)' if any_unbuilt else 'theorems'}, {l_sorry} sorry"

    total_new_escapes = sum(
        int(((rep.get("surfaces") or {}).get("trust_hygiene") or {}).get("new_escape_hatches", 0))
        for rep in audit_map.values()
        if isinstance(rep, Mapping)
    )
    weak_bad = [
        b for b in blockers
        if b["kind"].startswith((
            "verus:", "verus_build", "lean_proofs", "manifest_",
            "missing_ci_evidence", "policy_", "tolerance_", "test_skip",
            "INVALID_", "STALE_", "MISSING_RECEIPT_", "MISSING_WORKTREE_",
            "MISSING_UNMAPPED_", "DIRTY_WORKTREE_", "UNVERIFIED_BACKENDS",
            "INCOMPLETE_RECEIPT", "UNMAPPED_DIFF_COVERAGE", "AUDIT_ERROR",
            "KIND_MODE_CONFLICT",
        ))
    ]
    lean_needs = [a for a in review_alerts if a["kind"].startswith("lean_proofs_")]

    bc_proved = bcard.get("proved") if isinstance(bcard.get("proved"), Mapping) else {}
    bc_assumed = bcard.get("assumed") if isinstance(bcard.get("assumed"), Mapping) else {}
    nd_cnt = bc_proved.get("no_decreases_count")
    pa_cnt = bc_assumed.get("project_trusted_axioms_count")
    sa_cnt = bc_assumed.get("std_axioms_count")
    glue_cnt = bc_assumed.get("unverified_glue_files_count")

    if weak_bad or total_new_escapes > 0:
        fail_bits = [f"{_humanize_finding_label(str(b['kind']), str(b.get('detail', '')))} ({_humanize_target(str(b.get('target', '')))})" for b in weak_bad[:2]]
        if total_new_escapes > 0 and not any("shortcut" in s.lower() for s in fail_bits):
            fail_bits.append(f"{total_new_escapes} new proof shortcut(s)")
        rows.append(("**Math proofs**", "**FAIL**", "; ".join(fail_bits)))
    elif lean_needs:
        rows.append(("**Math proofs**", "**NEEDS EVIDENCE**", "; ".join(f"{a['kind']} (`{a['target']}`): {a['detail']}" for a in lean_needs[:2])))
    elif vb_map or audit_map or lean_map:
        p_bits: List[str] = []
        if vb_map:
            passed_vb = [fw for fw, r in sorted(vb_map.items()) if str(r.get("verdict")) == "PASS"]
            p_bits.append(f"Verus proved memory & bounds safety ({', '.join(passed_vb)})")
        if audit_map:
            p_bits.append(f"{total_new_escapes} proof shortcuts")
        if nd_cnt is not None:
            p_bits.append(f"{nd_cnt} termination waivers")
        if pa_cnt is not None:
            ax_txt = f"{pa_cnt} custom axioms" + (f" ({sa_cnt} Rust std axioms)" if sa_cnt is not None else "")
            p_bits.append(ax_txt)
        if glue_cnt is not None and int(glue_cnt) > 0:
            p_bits.append(f"{glue_cnt} unverified wrapper file(s)")
        rows.append(("**Math proofs**", "**PASS**", ", ".join(p_bits) + lean_badge))
    else:
        rows.append(("**Math proofs**", "**NOT RUN**", "No Verus build or proof scan attached"))

    # Check 2: Numerical outputs
    qual_map = ev.get("qualification") or {}
    delta_map = ev.get("delta") or {}
    if qual_map or delta_map:
        q_fail = [b for b in blockers if b["kind"] == "qualification_fail"]
        if q_fail:
            rows.append(("**Numerical outputs**", "**FAIL**", "; ".join(f"`{b['target']}`: {b['detail']}" for b in q_fail[:2])))
        else:
            d_bits: List[str] = []
            for fw, d in sorted(delta_map.items()):
                if _is_bit_identical_delta(d):
                    d_bits.append(f"Bit-for-bit identical (`0.0` diff vs. `main`) on `{fw}`")
                else:
                    rel_s = _extract_delta_shift(d, _DELTA_REL_ALIASES)
                    abs_s = _extract_delta_shift(d, _DELTA_ABS_ALIASES)
                    obs_pairs = _iter_delta_observables(d)
                    if obs_pairs:
                        top_k, top_obs = max(
                            obs_pairs,
                            key=lambda kv: max(
                                abs(float(_extract_delta_shift(kv[1], _DELTA_REL_ALIASES) or 0.0)),
                                abs(float(_extract_delta_shift(kv[1], _DELTA_ABS_ALIASES) or 0.0)),
                            ),
                        )
                        pt = str(top_obs.get("point") or top_obs.get("location") or "")
                    else:
                        top_k, pt = "", ""
                    if rel_s is not None and not _is_zero_shift(rel_s):
                        d_bits.append(f"`{fw}` `{top_k}` shifted by `{float(rel_s):.2e}`" + (f" at `{pt}`" if pt else ""))
                    elif abs_s is not None and not _is_zero_shift(abs_s):
                        d_bits.append(f"`{fw}` `{top_k}` abs shift `{float(abs_s):.2e}`" + (f" at `{pt}`" if pt else ""))
            if not d_bits:
                tgts = sorted({str(q.get("target", "cpu")).upper() for q in qual_map.values() if isinstance(q, Mapping)})
                d_bits.append(f"{'/'.join(tgts) or 'CPU'} parity & derivative tests passed ({', '.join(sorted(qual_map))})")
            elif qual_map:
                tgts = sorted({str(q.get("target", "cpu")).upper() for q in qual_map.values() if isinstance(q, Mapping)})
                d_bits.append(f"{'/'.join(tgts)} parity tests passed")
            rows.append(("**Numerical outputs**", "**PASS**", "; ".join(d_bits)))

    # Check 3: Runtime overhead
    st_map = ev.get("structural") or {}
    cmp_map = ev.get("compare") or {}
    if st_map or cmp_map:
        st_verdicts = [str(r.get("verdict", "")) for r in st_map.values()] + [str(r.get("verdict", "")) for r in cmp_map.values()]
        w_res = "**FAIL**" if "FAIL" in st_verdicts else "**PASS**"
        w_bits: List[str] = []
        for fw, st in sorted(st_map.items()):
            cnt = st.get("counters") or {}
            sg = int(cnt.get("steady.shape_growths", 0))
            disp = float(cnt.get("dispatches.per_call", 0))
            sg_txt = "No extra recompiles (0)" if sg == 0 else f"{sg} extra recompile(s)"
            w_bits.append(f"{sg_txt}; {disp:.1f} kernel calls/step (`{fw}`)")
        for fw, cr in sorted(cmp_map.items()):
            wm = (cr.get("metrics") or {}).get("wall_s_per_unit")
            if wm:
                w_bits.append(f"`{fw}` `{cr.get('attributed_factor')}`: **{wm['speedup']:.2f}x** CI `[{wm['ci_low']:.3f}, {wm['ci_high']:.3f}]`")
        rows.append(("**Runtime overhead**", w_res, "; ".join(w_bits)))

    if rows:
        lines.extend(["| Check | Result | Details |", "| :--- | :--- | :--- |"])
        for g, r, n in rows:
            lines.append(f"| {_md_table_cell(g)} | {_md_table_cell(r)} | {_md_table_cell(n)} |")
        lines.append("")

    # Honest list of checks not run on this PR (kept cleanly outside the Pass/Fail table)
    def _clean_not_checked_item(raw: str) -> str:
        s = str(raw).strip()
        if s == "GPU not tested (CPU only)":
            return "GPU tests (CPU only)"
        if s == "Wall-clock speedup not benchmarked":
            return "wall-clock speedup"
        if s == "Line coverage not run":
            return "line coverage"
        for suffix in (" not run", " not tested", " not benchmarked"):
            if s.lower().endswith(suffix):
                s = s[: -len(suffix)].strip()
        return s

    bc_unk = bcard.get("unknown_untested") if isinstance(bcard.get("unknown_untested"), Mapping) else {}
    not_checked: List[str] = [_clean_not_checked_item(x) for x in (bc_unk.get("bullets") or []) if str(x).strip()]
    if not ev.get("diff_coverage") and not all(_is_presentation_doc_only(f) for f in changed_files):
        if not any("line coverage" in x.lower() for x in not_checked):
            not_checked.append("line coverage")
    if not_checked:
        nc_summary = ", ".join(not_checked[:4])
        if len(not_checked) > 4:
            nc_summary += f" (+{len(not_checked) - 4} more)"
        lines.extend([f"**Not checked on this PR:** {nc_summary}.", ""])

    if ptype == "P" and not cmp_map:
        lines.append("*Wall-clock speedup: not benchmarked on dedicated hardware.*")
        lines.append("")

    # 5. Single plain-English next step
    if review_class == "BLOCKED":
        next_step = "Fix the blocking check(s) above and re-run CI."
    elif review_class == "CLASS_E":
        next_step = "Standard code review is enough — no behavior or contract change detected."
    else:
        next_step = "; ".join(manifest.get("required_reviews", [])) + "."
    lines.append(f"**Next step:** {next_step}")

    # Collapsed details: equations, receipts, commits, clickable file links
    det_title = "Equations, changed files &amp; receipts" if all_fdiffs else "Changed files &amp; receipts"
    receipt_ids = [
        f"`{k}:{fw}={str(r.get('receipt_sha256', ''))[:10]}`"
        for k in ("qualification", "structural", "delta")
        for fw, r in sorted((ev.get(k) or {}).items())
        if r.get("receipt_sha256")
    ]
    lines.extend(["", f"<details><summary>{det_title} ({len(changed_files)} file(s))</summary>", ""])
    for fw, fd in all_fdiffs[:3]:
        lines.append(f"**`{fw}:{fd['name']}`**")
        if fd.get("before_latex") and fd.get("after_latex") and fd["before_latex"] != fd["after_latex"]:
            lines.extend(["*Before:*", fd["before_latex"], "*After:*", fd["after_latex"], ""])
        elif fd.get("after_latex"):
            lines.extend([fd["after_latex"], ""])
    lines.append("*Scope: Verus proves discrete safety &amp; IR invariants; numerical accuracy and derivatives are checked by `verikon` tests.*")
    if receipt_ids:
        lines.append("- Receipts: " + ", ".join(receipt_ids))
    lines.append(f"- Commits: `{str(manifest['base'])[:8]}..{str(manifest['head'])[:8]}`")
    if clean_pr_url:
        f_links = [
            f"[`{f}`]({github_diff_anchor_url(clean_pr_url, f)})"
            for f in changed_files[:20]
        ]
        lines.append("- Files: " + ", ".join(f_links))
    else:
        lines.append("- Files: " + ", ".join(f"`{f}`" for f in changed_files[:20]))
    lines.extend(["", "</details>"])
    return "\n".join(lines)


render_pr_markdown = render_compact_card


def render_review_html(
    manifest: Mapping[str, Any],
    *,
    narrate: bool = False,
    summary_file: Optional[Path] = None,
    pr_url: Optional[str] = None,
    report_url: Optional[str] = None,
) -> str:
    """Render a self-contained, XSS-safe interactive HTML PR Review Report."""
    summary = _grounded_summary(manifest, narrate=narrate, summary_file=summary_file)
    return render_behavior_card_html(
        manifest,
        summary=summary,
        pr_url=pr_url,
        report_url=report_url,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Aggregate verus-audit & verikon receipts into a PR Review Card (Markdown, HTML, JSON, or text).")
    ap.add_argument("--base", required=True, help="Base git revision")
    ap.add_argument("--head", default="WORKTREE", help="Head git revision or WORKTREE")
    ap.add_argument("--repo", type=Path, default=None)
    ap.add_argument("--evidence-dir", type=Path, default=None)
    ap.add_argument("--require-evidence", action="store_true", help="Fail closed if any touched framework is missing CI receipts")
    ap.add_argument("--narrate", action="store_true", help="Optionally invoke grounded narrator via HEPQUAL_NARRATE_CMD")
    ap.add_argument("--summary-file", type=Path, default=None)
    ap.add_argument("--pr-url", default=None, help="Optional GitHub PR URL for direct #diff-<sha256> jump links")
    ap.add_argument("--report-url", default=None, help="Optional URL to uploaded interactive HTML review report")
    ap.add_argument("--format", choices=["markdown", "html", "json", "text"], default="markdown", help="Output format (default: markdown)")
    ap.add_argument("--markdown", action="store_true", help="Alias for --format markdown")
    ap.add_argument("--html", action="store_true", help="Alias for --format html")
    ap.add_argument("--json", action="store_true", help="Alias for --format json")
    ap.add_argument("--out", type=Path, default=None, help="Write output in the selected format to PATH")
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--markdown-out", type=Path, default=None)
    ap.add_argument("--html-out", type=Path, default=None)
    args = ap.parse_args(argv)

    eff_format = args.format
    if args.json:
        eff_format = "json"
    elif args.html:
        eff_format = "html"
    elif args.markdown:
        eff_format = "markdown"

    repo = (args.repo or repo_root()).resolve()
    manifest = build_review_manifest(
        repo,
        args.base,
        args.head,
        evidence_dir=args.evidence_dir,
        require_evidence=bool(args.require_evidence),
    )
    md = render_compact_card(
        manifest,
        narrate=bool(args.narrate),
        summary_file=args.summary_file,
        pr_url=args.pr_url,
        report_url=args.report_url,
    )
    html_doc: Optional[str] = None
    if args.html_out is not None or eff_format == "html":
        html_doc = render_review_html(
            manifest,
            narrate=bool(args.narrate),
            summary_file=args.summary_file,
            pr_url=args.pr_url,
            report_url=args.report_url,
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md + ("\n" if md else ""), encoding="utf-8")
    if args.html_out is not None and html_doc is not None:
        args.html_out.parent.mkdir(parents=True, exist_ok=True)
        args.html_out.write_text(html_doc, encoding="utf-8")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if eff_format == "html" and html_doc is not None:
            args.out.write_text(html_doc, encoding="utf-8")
        elif eff_format == "json":
            args.out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        elif eff_format == "text":
            args.out.write_text(render_review_text(manifest) + "\n", encoding="utf-8")
        else:
            args.out.write_text(md + ("\n" if md else ""), encoding="utf-8")
    if args.out is None and args.markdown_out is None and args.json_out is None and args.html_out is None:
        if eff_format == "html" and html_doc is not None:
            print(html_doc, end="")
        elif eff_format == "json":
            print(json.dumps(manifest, indent=2, sort_keys=True))
        elif eff_format == "text":
            print(render_review_text(manifest))
        else:
            print(md)
    return 1 if manifest["ci_blocked"] else 0
