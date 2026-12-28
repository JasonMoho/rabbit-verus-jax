"""Modular Rust/Verus contract auditor, LaTeX equation renderer, doc generator, and git PR differ."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from .diff import (
    _diff_git_kernel_equations,
    _git_changed_files,
    _is_registry_bookkeeping_diff,
    _load_git_tree_audit,
    compare_audits,
    run_pr_check,
)
from .docs_gen import (
    _detect_upstream_base,
    _extract_upstream_links,
    _first_paragraph,
    _first_sentence,
    _translate_kernel_guarantees,
    check_docs_tree,
    explain_symbol,
    format_explain_text,
    load_parity_report,
    write_docs_tree,
)
from .latex_math import (
    _dedup_observable_guards,
    _extract_kernel_equations_from_source,
    _extract_kernel_equations_with_guards,
    _find_verified_kernels_and_check,
    _latex_ident,
    _latex_to_terminal_math,
    render_verified_kernels_latex,
)
from .rust_parse import (
    EscapeHatch,
    FileAudit,
    FnDecl,
    RepoAudit,
    Tok,
    audit_directory,
    classify_boundary_file,
    compute_transitive_spec_deps,
    extract_rust_contract_fingerprint,
    parse_rust_file,
    summarize_audit,
    tokenize_rust,
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="hepqual-audit", description="Deterministic Verus contract docs, audit, explain, and PR diff.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_aud = sub.add_parser("audit", help="Print audit surface & escape-hatch metrics for a Verus repo.")
    p_aud.add_argument("repo", type=Path)
    p_aud.add_argument("--json", action="store_true")

    p_doc = sub.add_parser("docs", help="Generate task-first Markdown verification docs or check for drift.")
    p_doc.add_argument("repo", type=Path)
    p_doc.add_argument("--out", type=Path, required=True)
    p_doc.add_argument("--title", type=str, default=None)
    p_doc.add_argument("--parity", type=Path, default=None)
    p_doc.add_argument("--upstream-url", type=str, default=None)
    p_doc.add_argument("--check", action="store_true")

    p_eq = sub.add_parser("equations", help="Render LaTeX equations from Verus-emitted `_verified_kernels.py`.")
    p_eq.add_argument("repo", type=Path)
    p_eq.add_argument("--out", type=Path, default=None)
    p_eq.add_argument("--kernel", type=str, default=None)

    p_pr = sub.add_parser("pr-check", help="Compare two git revisions and emit structured Verus audit JSON.")
    p_pr.add_argument("base", type=str)
    p_pr.add_argument("head", type=str)
    p_pr.add_argument("repo", type=Path)
    p_pr.add_argument("--path", type=str, default="")
    p_pr.add_argument("--evidence", type=Path, default=None)
    p_pr.add_argument("--json", action="store_true")

    p_exp = sub.add_parser("explain", help="Terminal lookup for a physics formula or Verus symbol.")
    p_exp.add_argument("repo", type=Path)
    p_exp.add_argument("query", type=str)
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
            diffs = check_docs_tree(aud, args.out, title=args.title, parity_report=parity, upstream_url=args.upstream_url)
            if diffs:
                print(f"DRIFT in {args.out} ({len(diffs)} file(s)):", file=sys.stderr)
                for d in diffs[:20]:
                    print(f"  {d}", file=sys.stderr)
                return 1
            print(f"PASS: {args.out} matches live source byte-for-byte.")
            return 0
        written = write_docs_tree(aud, args.out, title=args.title, parity_report=parity, upstream_url=args.upstream_url)
        print(f"Wrote documentation tree to {args.out}/ ({len(written)} files)")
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
        matches = explain_symbol(root, args.query)
        if args.json:
            print(json.dumps({"query": args.query, "matches": matches}, indent=2))
            return 0 if matches else 1
        print(format_explain_text(matches, args.query, root))
        return 0 if matches else 1

    if args.cmd == "pr-check":
        rep = run_pr_check(args.base, args.head, args.repo, subdir=args.path, evidence=args.evidence)
        print(json.dumps(rep, indent=2))
        return 1 if rep["ci_blocked"] else 0

    return 0
