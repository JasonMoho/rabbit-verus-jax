"""Git-revision Verus contract diffing, anti-gaming detection, and kernel LaTeX equation diffs."""

from __future__ import annotations

from collections import Counter
import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .docs_gen import _first_sentence, _translate_kernel_guarantees
from .latex_math import _SYMBOL_GLOSSARY, _extract_kernel_equations_with_guards, _latex_ident
from .rust_parse import (
    FnDecl,
    RepoAudit,
    audit_directory,
    classify_boundary_file,
    compute_transitive_spec_deps,
    extract_rust_contract_fingerprint,
    parse_rust_file,
    summarize_audit,
)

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



def _load_git_tree_audit(git_repo: Path, rev: str, subdir: str) -> RepoAudit:
    """Materialize files from git revision `rev` under `subdir` (or live WORKTREE) and audit.

    Uses `git ls-tree -r -z` + `git cat-file --batch` (NEVER `git archive`) so `.gitattributes`
    `export-ignore` rules cannot hide Rust or boundary source files from verification audits.
    """
    if rev == "WORKTREE":
        target = git_repo / subdir if subdir else git_repo
        return audit_directory(target, collect_witnesses=False)

    with tempfile.TemporaryDirectory(prefix="verus_audit_") as tmp:
        tmp_path = Path(tmp)
        clean_sub = subdir.strip("/") if subdir else ""
        tree_spec = f"{rev}:{clean_sub}" if clean_sub else rev
        ls_proc = subprocess.run(
            ["git", "-C", str(git_repo), "ls-tree", "-r", "-z", tree_spec],
            capture_output=True,
            check=False,
        )
        if ls_proc.returncode != 0:
            raise RuntimeError(
                f"git ls-tree failed for {tree_spec}: {ls_proc.stderr.decode('utf-8', 'replace')}"
            )

        entries: List[Tuple[str, str]] = []
        for raw_rec in ls_proc.stdout.split(b"\x00"):
            if not raw_rec:
                continue
            tab_idx = raw_rec.find(b"\t")
            if tab_idx == -1:
                continue
            meta = raw_rec[:tab_idx].decode("utf-8", "replace").split()
            rel = raw_rec[tab_idx + 1:].decode("utf-8", "replace")
            if len(meta) < 3:
                continue
            mode, obj_type, oid = meta[0], meta[1], meta[2]
            if obj_type != "blob" or mode == "120000":
                continue
            parts = Path(rel).parts
            if not rel or Path(rel).is_absolute() or ".." in parts:
                continue
            entries.append((oid, rel))

        if entries:
            batch_in = ("\n".join(oid for oid, _ in entries) + "\n").encode("ascii")
            cat_proc = subprocess.run(
                ["git", "-C", str(git_repo), "cat-file", "--batch"],
                input=batch_in,
                capture_output=True,
                check=False,
            )
            if cat_proc.returncode != 0:
                raise RuntimeError(
                    f"git cat-file --batch failed for {tree_spec}: "
                    f"{cat_proc.stderr.decode('utf-8', 'replace')}"
                )
            buf = cat_proc.stdout
            pos = 0
            for expected_oid, rel in entries:
                nl = buf.find(b"\n", pos)
                if nl == -1:
                    raise RuntimeError(f"Unexpected EOF in git cat-file --batch for {expected_oid}")
                hdr = buf[pos:nl].decode("utf-8", "replace").split()
                if len(hdr) < 3 or hdr[1] == "missing":
                    raise RuntimeError(f"Missing git blob {expected_oid} ({rel})")
                size = int(hdr[2])
                data_start = nl + 1
                data_end = data_start + size
                blob = buf[data_start:data_end]
                pos = data_end + (1 if data_end < len(buf) and buf[data_end] == 10 else 0)
                dest = tmp_path / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(blob)

        return audit_directory(tmp_path, collect_witnesses=False)


def _git_changed_files(git_repo: Path, base: str, head: str, subdir: str) -> List[str]:
    cmd = [
        "git", "-C", str(git_repo), "diff",
        "--text", "--no-textconv", "--no-ext-diff", "--no-renames", "--name-only", "-z", base,
    ]
    if head != "WORKTREE":
        cmd.append(head)
    if subdir:
        cmd.extend(["--", subdir])
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        return []
    out: List[str] = []
    prefix = subdir.rstrip("/") + "/" if subdir else ""
    for s in proc.stdout.decode("utf-8", errors="replace").split("\0"):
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
                "doc": hf.doc,
                "contract_kind": hf.contract_kind,
                "ensures": hf.ensures_pretty,
                "requires": hf.requires_pretty,
            })
        elif hf is None and bf is not None:
            contract_changes.append({
                "kind": "removed",
                "file": bf.file,
                "name": bf.qual_name,
                "doc": bf.doc,
                "contract_kind": bf.contract_kind,
            })
        elif bf is not None and hf is not None:
            sig_chg = bf.sig_canon != hf.sig_canon
            req_chg = bf.requires_canon != hf.requires_canon
            ens_chg = bf.ensures_canon != hf.ensures_canon
            ret_chg = bf.returns_canon != hf.returns_canon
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
                    "detail": "Downgraded from Functional Contract (ensures/returns) to Safety-Only",
                })
            elif ret_chg:
                anti_gaming_flags.append({
                    "kind": "POSTCONDITION_CHANGED",
                    "target": f"{hf.file}::{hf.qual_name}",
                    "detail": "returns clause modified or removed — verify postcondition semantics were not altered or weakened",
                })
            elif ens_chg and not _is_registry_bookkeeping_diff(bf.requires_canon, hf.requires_canon, bf.ensures_canon, hf.ensures_canon):
                if len(hf.ensures_canon) < len(bf.ensures_canon):
                    anti_gaming_flags.append({
                        "kind": "POSTCONDITION_SHORTENED",
                        "target": f"{hf.file}::{hf.qual_name}",
                        "detail": "ensures clause shortened — verify postcondition was not weakened",
                    })
                else:
                    anti_gaming_flags.append({
                        "kind": "POSTCONDITION_CHANGED",
                        "target": f"{hf.file}::{hf.qual_name}",
                        "detail": "ensures clause modified — verify postcondition semantics were not altered or weakened",
                    })

            if sig_chg or req_chg or ens_chg or ret_chg or trans_specs:
                stale_doc = bool((sig_chg or req_chg or ens_chg or ret_chg) and (bf.doc == hf.doc))
                is_bookkeeping = bool(
                    not sig_chg
                    and not ret_chg
                    and not trans_specs
                    and _is_registry_bookkeeping_diff(bf.requires_canon, hf.requires_canon, bf.ensures_canon, hf.ensures_canon)
                )
                contract_changes.append({
                    "kind": "modified" if (sig_chg or req_chg or ens_chg or ret_chg) else "transitive_spec_change",
                    "file": hf.file,
                    "name": hf.qual_name,
                    "doc": hf.doc,
                    "sig_changed": sig_chg,
                    "requires_changed": req_chg,
                    "ensures_changed": ens_chg,
                    "returns_changed": ret_chg,
                    "stale_docstring": False if is_bookkeeping else stale_doc,
                    "bookkeeping": is_bookkeeping,
                    "transitive_specs": trans_specs,
                    "requires_before": bf.requires_pretty,
                    "requires_after": hf.requires_pretty,
                    "ensures_before": bf.ensures_pretty,
                    "ensures_after": hf.ensures_pretty,
                    "returns_before": bf.returns_pretty,
                    "returns_after": hf.returns_pretty,
                })

    # 2b. Track `const` item value/type changes (never silently ignored!)
    base_consts = {(c.file, c.name): c for fa in base_audit.rs_files for c in fa.consts}
    head_consts = {(c.file, c.name): c for fa in head_audit.rs_files for c in fa.consts}
    const_changes: List[Dict[str, Any]] = []
    for ckey in sorted(set(base_consts) | set(head_consts)):
        bc = base_consts.get(ckey)
        hc = head_consts.get(ckey)
        if bc is None and hc is not None:
            const_changes.append({"kind": "added", "file": hc.file, "name": hc.name, "after": hc.value_pretty})
        elif hc is None and bc is not None:
            const_changes.append({"kind": "removed", "file": bc.file, "name": bc.name, "before": bc.value_pretty})
            anti_gaming_flags.append({
                "kind": "CONST_REMOVED",
                "target": f"{bc.file}::{bc.name}",
                "detail": f"const {bc.name} removed (was {bc.value_pretty})",
            })
        elif bc is not None and hc is not None and (bc.value_canon != hc.value_canon or bc.type_canon != hc.type_canon):
            const_changes.append({
                "kind": "modified",
                "file": hc.file,
                "name": hc.name,
                "before": bc.value_pretty,
                "after": hc.value_pretty,
            })
            anti_gaming_flags.append({
                "kind": "CONST_VALUE_CHANGED",
                "target": f"{hc.file}::{hc.name}",
                "detail": f"const {hc.name} changed: `{bc.value_pretty}` -> `{hc.value_pretty}`",
            })

    # 2c. Track `type`, `struct`, and `enum` API/layout/boundary changes (Astra P0-08, Opus P1-9)
    base_types = {(td.file, td.kind, td.name): td for fa in base_audit.rs_files for td in fa.type_decls}
    head_types = {(td.file, td.kind, td.name): td for fa in head_audit.rs_files for td in fa.type_decls}
    for tkey in sorted(set(base_types) | set(head_types)):
        bt = base_types.get(tkey)
        ht = head_types.get(tkey)
        if bt is None and ht is not None:
            contract_changes.append({
                "kind": f"{ht.kind}_added",
                "file": ht.file,
                "name": ht.name,
                "after": ht.def_pretty,
            })
        elif ht is None and bt is not None:
            contract_changes.append({
                "kind": f"{bt.kind}_removed",
                "file": bt.file,
                "name": bt.name,
                "before": bt.def_pretty,
            })
        elif bt is not None and ht is not None and (
            bt.def_canon != ht.def_canon
            or bt.visibility != ht.visibility
            or bt.in_verus != ht.in_verus
        ):
            contract_changes.append({
                "kind": f"{ht.kind}_modified",
                "file": ht.file,
                "name": ht.name,
                "before": bt.def_pretty,
                "after": ht.def_pretty,
            })

    # 2d. Token-level Rust contract fingerprint comparison across ALL audited `.rs` files
    # Catches `returns`, `#[verus_spec]`, `#[verus_verify]`, `static`, `impl<T: Copy>`/`where`,
    # `use`, `macro_rules!`, `pub` visibility, and macro boundary (`verus!(...)`, `vv!{...}`) edits.
    base_fa_by_rel = {fa.rel_path: fa for fa in base_audit.rs_files}
    head_fa_by_rel = {fa.rel_path: fa for fa in head_audit.rs_files}
    recorded_contract_files = {c["file"] for c in contract_changes} | {s["file"] for s in spec_changes}
    for rel in sorted(set(base_fa_by_rel) | set(head_fa_by_rel)):
        bfa = base_fa_by_rel.get(rel)
        hfa = head_fa_by_rel.get(rel)
        b_fp = bfa.contract_fp if bfa is not None else ""
        h_fp = hfa.contract_fp if hfa is not None else ""
        if b_fp != h_fp and rel not in recorded_contract_files:
            contract_changes.append({
                "kind": "contract_fingerprint_changed",
                "file": rel,
                "name": rel,
                "detail": (
                    "Token-level Rust contract fingerprint changed "
                    "(attributes, visibility, impl/where bounds, returns, static, use, or macro boundary)"
                ),
            })

    # 3. Trust Hygiene: compare escape/axiom/no_decreases MULTISETS (counts!), never deduplicated sets!
    base_esc = Counter((e.file, e.kind, e.detail) for fa in base_audit.rs_files for e in fa.escapes)
    head_esc = Counter((e.file, e.kind, e.detail) for fa in head_audit.rs_files for e in fa.escapes)
    added_esc = head_esc - base_esc
    new_escapes: List[Tuple[str, str, str]] = []
    for (f, k, d), count in sorted(added_esc.items()):
        for _ in range(count):
            new_escapes.append((f, k, d))
            anti_gaming_flags.append({
                "kind": f"NEW_ESCAPE_HATCH:{k.upper()}",
                "target": f,
                "detail": d,
            })

    # Track additions to `project_trusted_axioms` multiset
    base_proj_ax = Counter((fa.rel_path, tgt) for fa in base_audit.rs_files for _, tgt in fa.project_trusted_axioms)
    head_proj_ax = Counter((fa.rel_path, tgt) for fa in head_audit.rs_files for _, tgt in fa.project_trusted_axioms)
    for (f, tgt), count in sorted((head_proj_ax - base_proj_ax).items()):
        for _ in range(count):
            anti_gaming_flags.append({
                "kind": "NEW_PROJECT_TRUSTED_AXIOM",
                "target": f,
                "detail": f"Added project trusted axiom `{tgt}`",
            })

    # Track additions to `exec_allows_no_decreases_clause` multiset
    base_nd = Counter((fa.rel_path, attr) for fa in base_audit.rs_files for _, attr in fa.no_decreases_clauses)
    head_nd = Counter((fa.rel_path, attr) for fa in head_audit.rs_files for _, attr in fa.no_decreases_clauses)
    for (f, attr), count in sorted((head_nd - base_nd).items()):
        for _ in range(count):
            anti_gaming_flags.append({
                "kind": "NO_DECREASES_ADDED",
                "target": f,
                "detail": f"Added termination waiver `{attr}`",
            })

    # 4. Outside-Verus Boundary classification
    boundary_changes: Dict[str, List[str]] = {"high": [], "medium": [], "low": []}
    unverified_rs_changed: List[str] = []
    verified_rs_changed: List[str] = []

    if changed_files is not None:
        head_rs_by_rel = {fa.rel_path: fa for fa in head_audit.rs_files}
        base_rs_by_rel = {fa.rel_path: fa for fa in base_audit.rs_files}
        for rel in changed_files:
            if Path(rel).suffix.lower() == ".rs":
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

    # Hard CI fail on escape hatches, de-verified functions, or new termination waivers
    hard_fail_kinds = ("NEW_ESCAPE_HATCH:", "DE_VERIFIED_FUNCTION", "NO_DECREASES_ADDED")
    ci_blocked = any(fl["kind"].startswith(hard_fail_kinds) for fl in anti_gaming_flags)

    # Overall verdict label (plain English, honest & non-misleading)
    if ci_blocked:
        verdict = "BLOCKED (proof skipped or function removed from verification)"
    elif contract_changes or spec_changes:
        verdict = "SPEC CHANGED (review updated behavior, doc comments, and tests)"
    elif numeric_changes or const_changes:
        verdict = "FLOATING-POINT MATH CHANGED (bounds still proved; run physics parity tests)"
    elif boundary_changes["high"] or unverified_rs_changed:
        verdict = "UNVERIFIED GLUE CHANGED (outside Rust proofs; review & run downstream tests)"
    elif boundary_changes["medium"]:
        verdict = "WRAPPER / CLI CHANGED (verified Rust untouched)"
    else:
        verdict = "SAFE REFACTOR (no spec, floating-point, or proof changes)"

    # Warn if contracts, constants, or numeric code changed with zero test edits
    has_test_diff = any(
        "/tests/" in f"/{p}" or Path(p).name.startswith("test_") or p.endswith("_test.py")
        for p in (changed_files or [])
    )
    missing_test_warning = bool((contract_changes or numeric_changes or const_changes) and changed_files is not None and not has_test_diff)

    return {
        "verdict": verdict,
        "ci_blocked": ci_blocked,
        "missing_test_warning": missing_test_warning,
        "surfaces": {
            "verus_contracts": {
                "public_changes": len(contract_changes),
                "spec_fn_changes": len(spec_changes),
                "const_changes": len(const_changes),
                "details": contract_changes,
                "spec_details": spec_changes,
                "const_details": const_changes,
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



def _ensure_changed_rs_audited(
    git_repo: Path,
    rev: str,
    subdir: str,
    audit: RepoAudit,
    changed_files: Sequence[str],
) -> None:
    """Guarantee every changed `.rs` file (case-insensitive, any path) is parsed in `audit`."""
    present = {fa.rel_path for fa in audit.rs_files}
    clean_sub = subdir.strip("/") if subdir else ""
    added = False
    for rel in changed_files:
        if Path(rel).suffix.lower() != ".rs" or rel in present:
            continue
        full_rel = f"{clean_sub}/{rel}" if clean_sub else rel
        src: Optional[str] = None
        if rev == "WORKTREE":
            p = git_repo / full_rel
            if p.is_file():
                src = p.read_text(encoding="utf-8", errors="replace")
        else:
            proc = subprocess.run(
                ["git", "-C", str(git_repo), "show", f"{rev}:{full_rel}"],
                capture_output=True,
                check=False,
            )
            if proc.returncode == 0:
                src = proc.stdout.decode("utf-8", errors="replace")
        if src is not None:
            audit.rs_files.append(parse_rust_file(src, rel))
            present.add(rel)
            added = True
    if added:
        all_fns = [f for fa in audit.rs_files for f in fa.fns]
        audit.spec_deps = compute_transitive_spec_deps(all_fns)


def run_pr_check(
    base: str,
    head: str,
    repo: Path,
    *,
    subdir: str = "",
    evidence: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run an in-process Verus contract, escape, numeric-IR, and formula diff between `base` and `head`."""
    repo_root = repo.resolve()
    base_aud = _load_git_tree_audit(repo_root, base, subdir)
    head_aud = _load_git_tree_audit(repo_root, head, subdir)
    changed = _git_changed_files(repo_root, base, head, subdir)
    _ensure_changed_rs_audited(repo_root, base, subdir, base_aud, changed)
    _ensure_changed_rs_audited(repo_root, head, subdir, head_aud, changed)
    rep = compare_audits(base_aud, head_aud, changed_files=changed)
    rep["formula_diffs"] = _diff_git_kernel_equations(repo_root, base, head, subdir, changed, head_audit=head_aud)
    if evidence is not None and evidence.is_file():
        try:
            rep["ci_evidence"] = json.loads(evidence.read_text(encoding="utf-8"))
        except Exception:
            pass
    return rep
