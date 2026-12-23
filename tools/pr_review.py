#!/usr/bin/env python3
"""Trusted PR Review Evidence Aggregator & Compact Card Renderer (`tools/pr_review.py`).

Unifies structured outputs from:
  - `tools/verus_audit.py pr-check --json` (proof escapes, contract diffs, equation diffs),
  - `hepqual run` (qualification receipts: parity, multi-scale Taylor, XLA memory),
  - `hepqual bench --mode structural|measured` (deterministic work counts / hardware profiles),
  - `hepqual compare` (One-Factor speedup CIs & bottleneck report),
  - `hepqual delta` (pinned base-vs-head numerical shift),
  - `hepqual guard` (glue/ratchet guards),
  - git diff weakening scanner (policies, tolerances, skips/xfails, golden-data goalposts).

Produces:
  1. `review.json` — canonical machine-readable evidence manifest,
  2. `review.md` — one compact (6-12 visible lines for routine PRs) adaptive sticky PR card.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hepqual.paths import MONOREPO_SUBDIRS
from hepqual.receipts import verify_receipt

# Reverse map from repo subdir prefix -> framework name
_SUBDIR_TO_FW: Dict[str, str] = {v.rstrip("/"): k for k, v in MONOREPO_SUBDIRS.items()}

_PROTECTED_PREFIXES = (
    "hepqual/",
    "perf/",
    "tools/boundary_guard.py",
    "tools/verus_audit.py",
    "tools/pr_review.py",
    "tools/ir_ad_fuzzer.py",
    ".github/workflows/",
    ".github/CODEOWNERS",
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

_DOC_ONLY_EXTS = (".md", ".txt", ".rst", ".tex", ".bib", ".png", ".pdf", ".svg")


def _git_out(repo: Path, args: Sequence[str]) -> str:
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False)
    return proc.stdout.strip() if proc.returncode == 0 else ""


def _git_changed_files(repo: Path, base: str, head: str) -> List[str]:
    cmd = ["diff", "--name-only", base]
    if head != "WORKTREE":
        cmd.append(head)
    out = _git_out(repo, cmd)
    return sorted({ln.strip() for ln in out.splitlines() if ln.strip()})


def _git_file_diff(repo: Path, base: str, head: str, rel_path: str) -> str:
    cmd = ["diff", "-U0", base]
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


def _affected_frameworks(changed_files: Sequence[str]) -> List[str]:
    found: Set[str] = set()
    for f in changed_files:
        for prefix, fw in _SUBDIR_TO_FW.items():
            if f == prefix or f.startswith(prefix + "/"):
                found.add(fw)
        if f.startswith("hepqual/adapters/") and f.endswith(".py"):
            stem = Path(f).stem
            if stem == "guinea_pig":
                found.add("guinea-pig")
            elif stem in MONOREPO_SUBDIRS:
                found.add(stem)
        if f.startswith("hepqual/policies/") and f.endswith(".json"):
            stem = Path(f).stem
            if stem in MONOREPO_SUBDIRS:
                found.add(stem)
    return sorted(found)


def detect_weakened_checks(
    repo: Path,
    base: str,
    head: str,
    changed_files: Sequence[str],
    verus_reports: Mapping[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Detect weakened proofs, raised policy ceilings, relaxed tolerances, added skips, or moved goalposts."""
    findings: List[Dict[str, Any]] = []

    # 1. Verus proof escapes & weakened specs from verus-audit reports
    has_formula_change = False
    for fw, rep in sorted(verus_reports.items()):
        fdiffs = rep.get("formula_diffs") or []
        if fdiffs:
            has_formula_change = True
        flags = (rep.get("surfaces", {}).get("trust_hygiene", {}) or {}).get("anti_gaming_flags", [])
        for fl in flags:
            findings.append({
                "severity": "BLOCKED",
                "kind": f"verus:{fl.get('kind', 'ALERT')}",
                "target": f"{fw}:{fl.get('target', '')}",
                "detail": str(fl.get("detail", "")),
            })

    # 2. Policy JSON regressions (`hepqual/policies/*.json`)
    for rel in changed_files:
        if not (rel.startswith("hepqual/policies/") and rel.endswith(".json")):
            continue
        b_txt = _git_show_file(repo, base, rel)
        h_txt = _git_show_file(repo, head, rel)
        if not b_txt or not h_txt:
            continue
        try:
            bp = json.loads(b_txt)
            hp = json.loads(h_txt)
        except Exception:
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

    # 3. Tolerance relaxation (`rtol`, `atol`, `grad_rtol`, `hvp_rtol`) in adapters or tests
    tol_re = re.compile(r"\b(rtol|atol|grad_rtol|hvp_rtol)\s*=\s*([0-9eE.+_-]+)")
    for rel in changed_files:
        if not rel.endswith(".py"):
            continue
        if not (rel.startswith("hepqual/") or "/tests/" in f"/{rel}" or Path(rel).name.startswith("test_")):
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
                findings.append({
                    "severity": "BLOCKED",
                    "kind": "tolerance_relaxed",
                    "target": f"{rel}:{k}",
                    "detail": f"Loosened {k} {bv:.2e} -> {added_tols[k]:.2e}",
                })
        if added_skips > 0:
            findings.append({
                "severity": "BLOCKED",
                "kind": "test_skip_added",
                "target": rel,
                "detail": f"Added {added_skips} skip/xfail marker(s)",
            })
        if removed_tests > added_tests:
            findings.append({
                "severity": "REVIEW",
                "kind": "tests_deleted",
                "target": rel,
                "detail": f"Net {removed_tests - added_tests} test function(s) removed",
            })

    # 4. Reference / golden data changed in the same PR as a formula change ("moving the goalposts")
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

    # 5. Protected acceptance-gate files touched
    protected_touched = [
        rel for rel in changed_files
        if any(rel == p or rel.startswith(p) for p in _PROTECTED_PREFIXES)
    ]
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
) -> Tuple[str, List[str], bool]:
    """Deterministically classify PR archetype (`M > B > P > D > T`).

    Returns `(primary_type, all_types, skip_comment)`.
    Unknown non-doc Python/Rust impact escalates to `B` (never defaults to quiet `D`).
    """
    if not changed_files:
        return "T", ["T"], True

    # Trivial docs-only PR with zero protected or engine files -> skip comment cleanly
    if all(
        f.lower().endswith(_DOC_ONLY_EXTS)
        and not any(f == p or f.startswith(p) for p in _PROTECTED_PREFIXES)
        for f in changed_files
    ):
        return "T", ["T"], True

    types: Set[str] = set()
    for rep in verus_reports.values():
        fdiffs = rep.get("formula_diffs") or []
        if fdiffs:
            if all(fd.get("guard_only") for fd in fdiffs):
                types.add("B")
            else:
                types.add("M")
        nm = rep.get("surfaces", {}).get("numeric_ir_in_verus", {}) or {}
        if nm.get("changed_functions", 0) > 0 and "M" not in types:
            types.add("M")

    for f in changed_files:
        low = f.lower()
        name = Path(f).name.lower()
        if any(k in low for k in ("_verified_kernels.py", "_reference.py", "param_models.py", "morph", "pdfs.py", "splines.py", "kernels")):
            types.add("M")
        elif any(k in low for k in _PERF_KEYWORDS):
            types.add("P")
        elif any(k in low for k in _NUMERICAL_IO_KEYWORDS):
            types.add("B")
        elif f.startswith(".github/") or name in ("build.sh", "pyproject.toml", "cargo.toml", "cargo.lock") or f.startswith("tools/"):
            types.add("T")
        elif f.startswith("hepqual/") or f.startswith("tests/") or name.startswith("test_"):
            types.add("T")
        elif any(k in low for k in _DIAGNOSTIC_KEYWORDS):
            types.add("D")
        elif f.endswith((".py", ".rs", ".cpp", ".hpp", ".c", ".h")):
            # Fail safe: unknown code change escalates to B, never quiet D
            types.add("B")
        elif f.lower().endswith(_DOC_ONLY_EXTS):
            types.add("T")

    priority = ["M", "B", "P", "D", "T"]
    ordered = [t for t in priority if t in types] or ["T"]
    return ordered[0], ordered, False


def load_and_validate_evidence(
    evidence_dir: Optional[Path],
    *,
    expected_head_sha: str,
) -> Dict[str, Any]:
    """Load and cryptographically verify receipts/reports from `evidence_dir`."""
    ev: Dict[str, Any] = {
        "verus_audit": {},
        "qualification": {},
        "structural": {},
        "measured": {},
        "compare": {},
        "delta": {},
        "guard": {},
        "integrity_errors": [],
    }
    if evidence_dir is None or not evidence_dir.is_dir():
        return ev

    for p in sorted(evidence_dir.rglob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            ev["integrity_errors"].append({"file": str(p.name), "kind": "INVALID_JSON", "detail": str(exc)})
            continue
        if not isinstance(data, dict):
            continue

        # Receipts carrying `receipt_sha256` MUST pass canonical hash verification & revision binding
        if "receipt_sha256" in data:
            if not verify_receipt(p):
                ev["integrity_errors"].append({
                    "file": p.name,
                    "kind": "INVALID_RECEIPT",
                    "detail": f"SHA-256 verification failed for {p.name}",
                })
                continue
            rec_rev = str(data.get("git_revision", ""))
            if expected_head_sha and rec_rev and rec_rev != "unknown" and rec_rev != expected_head_sha:
                ev["integrity_errors"].append({
                    "file": p.name,
                    "kind": "STALE_RECEIPT",
                    "detail": f"{p.name} is for commit {rec_rev[:8]}, expected {expected_head_sha[:8]}",
                })
                continue

        fw = str(data.get("framework", ""))
        if data.get("kind") == "delta" and fw:
            ev["delta"][fw] = data
        elif "mode" in data and data.get("mode") in ("structural", "measured") and fw:
            ev[data["mode"]][fw] = data
        elif "attributed_factor" in data and fw:
            ev["compare"][fw] = data
        elif "execution_configs" in data and "checks" in data and fw:
            ev["qualification"][fw] = data
        elif "surfaces" in data and "verdict" in data:
            # verus-audit pr-check --json output
            key = fw or p.stem.replace("verus_audit_", "")
            ev["verus_audit"][key] = data
        elif "verdict" in data and "checks" in data and any(
            str(c.get("name", "")).endswith("_ratchet") or str(c.get("name", "")).startswith("emit_jax")
            for c in data.get("checks", [])
        ):
            ev["guard"][fw or "all"] = data

    return ev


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
        # Strip noisy seed/cfg prefixes if present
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


def _grounded_agent_summary(manifest: Mapping[str, Any], *, narrate: bool = False, summary_file: Optional[Path] = None) -> str:
    """Return a concise 1-2 sentence plain-English summary strictly grounded in `manifest`."""
    if summary_file is not None and summary_file.is_file():
        txt = summary_file.read_text(encoding="utf-8").strip()
        if txt:
            return txt

    if narrate:
        # Optional grounded LLM narration when explicitly enabled and Claude/OpenAI CLI or API is present
        slim = {
            "decision": manifest.get("decision"),
            "primary_type": manifest.get("primary_type"),
            "frameworks": manifest.get("frameworks"),
            "findings": manifest.get("findings", [])[:5],
            "formula_changes": [
                {"fw": fw, "name": fd.get("name"), "kind": fd.get("kind"), "diff": _extract_inline_formula_diff(fd.get("before_latex", ""), fd.get("after_latex", ""))}
                for fw, rep in (manifest.get("evidence", {}).get("verus_audit") or {}).items()
                for fd in (rep.get("formula_diffs") or [])
            ],
            "delta": {
                fw: {"identical": d.get("identical"), "max_rel_shift": d.get("max_rel_shift")}
                for fw, d in (manifest.get("evidence", {}).get("delta") or {}).items()
            },
        }
        prompt = (
            "Write 1-2 crisp plain-English sentences summarizing this GitHub PR for a CMS physicist reviewer. "
            "Cite ONLY numbers and facts present in the JSON below. Never invent numbers, never soften a BLOCKED verdict.\n\n"
            + json.dumps(slim, indent=2)
        )
        if os.environ.get("HEPQUAL_NARRATE_CMD"):
            proc = subprocess.run(
                os.environ["HEPQUAL_NARRATE_CMD"],
                shell=True,
                input=prompt,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()

    # Deterministic plain-English fallback (always clean, zero raw dicts)
    ptype = str(manifest.get("primary_type", "T"))
    ev = manifest.get("evidence", {})
    findings = list(manifest.get("findings") or [])
    fdiffs = [
        (fw, fd)
        for fw, rep in sorted((ev.get("verus_audit") or {}).items())
        for fd in (rep.get("formula_diffs") or [])
    ]
    if fdiffs:
        fw, fd = fdiffs[0]
        tok = _extract_inline_formula_diff(fd.get("before_latex", ""), fd.get("after_latex", ""))
        verb = "Updated" if fd.get("kind") == "modified" else fd.get("kind", "Changed").capitalize()
        base_s = f"{verb} `{fd['name']}`" + (f" ({tok})" if tok else "") + "."
        if any(f["kind"] == "qualification_fail" for f in findings):
            return base_s + " Output differs from the frozen FP64 reference—if this physics change is intentional, update the reference and justify it; otherwise revert."
        return base_s
    if ptype == "P":
        if any(f["kind"].startswith(("policy_", "tolerance_")) for f in findings):
            return "Performance edit accompanied by weakened policy ceilings or numerical tolerances—revert the loosened checks or get explicit owner sign-off."
        return "Performance/memory change with no physics formulas modified."
    return ""


def build_review_manifest(
    repo: Path,
    base: str,
    head: str,
    *,
    evidence_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build the canonical `review.json` manifest joining git diff, verus-audit, and hepqual evidence."""
    base_sha = _git_out(repo, ["rev-parse", base]) or base
    head_sha = _git_out(repo, ["rev-parse", "HEAD" if head == "WORKTREE" else head]) or head
    changed_files = _git_changed_files(repo, base, head)
    frameworks = _affected_frameworks(changed_files)

    ev = load_and_validate_evidence(evidence_dir, expected_head_sha=head_sha)

    # Run `verus_audit.py pr-check --json` automatically for touched engine frameworks if not already supplied
    va_script = repo / "tools" / "verus_audit.py"
    if va_script.is_file():
        for fw in frameworks:
            if fw in ev["verus_audit"]:
                continue
            subdir = MONOREPO_SUBDIRS.get(fw, "")
            if not subdir or not (repo / subdir).is_dir():
                continue
            if not any(f.startswith(subdir.rstrip("/") + "/") for f in changed_files):
                continue
            proc = subprocess.run(
                [sys.executable, str(va_script), "pr-check", base, head, str(repo), "--path", subdir, "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.stdout.strip().startswith("{"):
                try:
                    ev["verus_audit"][fw] = json.loads(proc.stdout)
                except Exception:
                    pass

    primary_type, all_types, skip_comment = classify_pr(changed_files, ev["verus_audit"])
    weakened = detect_weakened_checks(repo, base, head, changed_files, ev["verus_audit"])

    findings: List[Dict[str, Any]] = []
    for err in ev["integrity_errors"]:
        findings.append({"severity": "BLOCKED", **err})
    findings.extend(weakened)

    # Check receipt failures across qualification, structural, measured, compare, guard, delta
    for bucket in ("qualification", "structural", "measured", "compare", "guard", "delta"):
        for fw, rec in sorted(ev[bucket].items()):
            v = str(rec.get("verdict", ""))
            if v == "FAIL":
                bad = [c for c in rec.get("checks", []) if c.get("verdict") == "FAIL"]
                detail = "; ".join(_humanize_check_failure(bucket, c) for c in bad[:3]) or f"{bucket} failed"
                findings.append({"severity": "BLOCKED", "kind": f"{bucket}_fail", "target": fw, "detail": detail})
            elif v in ("MISSING_EVIDENCE", "INCONCLUSIVE"):
                findings.append({"severity": "NEEDS_EVIDENCE", "kind": f"{bucket}_{v.lower()}", "target": fw, "detail": f"{bucket} returned {v}"})

    # Determine final decision
    sevs = {f["severity"] for f in findings}
    if "BLOCKED" in sevs:
        decision = "BLOCKED"
    elif "NEEDS_EVIDENCE" in sevs:
        decision = "NEEDS_EVIDENCE"
    elif "REVIEW" in sevs or primary_type in ("M", "B"):
        decision = "REVIEW"
    else:
        decision = "CHECKS_PASSED"

    required_reviews: List[str] = []
    if primary_type == "M":
        required_reviews.append("Physics owner (verify equation convention, units, and numerical shift)")
    if any(f["kind"].startswith(("verus:", "policy_", "tolerance_", "protected_")) for f in findings) or primary_type == "P":
        required_reviews.append("Verification / CODEOWNERS maintainer")
    if not required_reviews:
        required_reviews.append("Framework maintainer")

    return {
        "schema": 1,
        "base": base_sha,
        "head": head_sha,
        "decision": decision,
        "ci_blocked": decision == "BLOCKED",
        "skip_comment": skip_comment and decision != "BLOCKED" and not findings,
        "primary_type": primary_type,
        "change_types": all_types,
        "frameworks": frameworks,
        "changed_files": changed_files,
        "findings": findings,
        "required_reviews": required_reviews,
        "evidence": ev,
    }


def render_compact_card(
    manifest: Mapping[str, Any],
    *,
    narrate: bool = False,
    summary_file: Optional[Path] = None,
) -> str:
    """Render one crisp 6-12 line physicist-first PR Review Card from `review.json`."""
    if manifest.get("skip_comment"):
        return ""

    dec = str(manifest["decision"])
    badge = {
        "BLOCKED": "🔴 BLOCKED",
        "NEEDS_EVIDENCE": "🟠 NEEDS EVIDENCE",
        "REVIEW": "🟡 REVIEW",
        "CHECKS_PASSED": "🟢 CHECKS PASSED",
    }.get(dec, dec)

    ptype = str(manifest["primary_type"])
    type_name = {
        "M": "Physics model / formula",
        "B": "Numerical / I/O fix",
        "P": "Performance / memory",
        "D": "Diagnostic / CLI",
        "T": "Toolchain / CI",
    }.get(ptype, ptype)

    fws = list(manifest.get("frameworks") or [])
    scope = ", ".join(fws) if fws else "repository"
    ev = manifest.get("evidence", {})
    findings = list(manifest.get("findings") or [])
    changed_files = list(manifest.get("changed_files") or [])

    lines: List[str] = [f"### {badge} · `{scope}` · {type_name}", ""]

    summary = _grounded_agent_summary(manifest, narrate=narrate, summary_file=summary_file)
    if summary:
        lines.extend([summary, ""])

    # 1. Prominent blockers / weakened-check alerts (always visible, every archetype)
    blockers = [f for f in findings if f["severity"] == "BLOCKED"]
    review_alerts = [f for f in findings if f["severity"] in ("REVIEW", "NEEDS_EVIDENCE")]
    for b in blockers[:5]:
        lines.append(f"- **🔴 {b['kind']}** (`{b['target']}`): {b['detail']}")
    for a in review_alerts[:3]:
        lines.append(f"- **⚠ {a['kind']}** (`{a['target']}`): {a['detail']}")
    if blockers or review_alerts:
        lines.append("")

    # 2. Compact D / T card (<= 5 visible lines when clean)
    if ptype in ("D", "T") and not blockers:
        lines.append(f"Changed {len(changed_files)} file(s); no physics formulas or Verus proofs modified.")
        qual_ok = [fw for fw, r in (ev.get("qualification") or {}).items() if r.get("verdict") == "PASS"]
        if qual_ok:
            lines.append(f"Qualification passed: {', '.join(f'`{x}`' for x in sorted(qual_ok))}.")
        if not blockers and not any(f["kind"].startswith(("policy_", "tolerance_", "test_skip")) for f in findings):
            lines.append("**No checks weakened.** **Approve:** " + "; ".join(manifest.get("required_reviews", [])) + ".")
        return "\n".join(lines)

    # 3. Formula changes: inline token diff up front; full LaTeX collapsed cleanly
    all_fdiffs: List[Tuple[str, Dict[str, Any]]] = []
    for fw, rep in sorted((ev.get("verus_audit") or {}).items()):
        for fd in rep.get("formula_diffs") or []:
            all_fdiffs.append((fw, fd))
    if all_fdiffs:
        for fw, fd in all_fdiffs[:3]:
            tag = "Guard updated" if fd.get("guard_only") else fd.get("kind", "changed").capitalize()
            tok_diff = _extract_inline_formula_diff(fd.get("before_latex", ""), fd.get("after_latex", ""))
            suffix = f": {tok_diff}" if tok_diff else ""
            lines.append(f"**{tag}:** `{fw}:{fd['name']}`{suffix}")
            if fd.get("guard_only") and fd.get("guards_added"):
                lines.append("Guard added: " + "; ".join(fd["guards_added"]))
        lines.append("")

    # 4. Impact summary table (numerical delta with physical point + qualification + structural work + measured compare)
    impact_rows: List[Tuple[str, str, str]] = []
    for fw, d in sorted((ev.get("delta") or {}).items()):
        if d.get("identical"):
            impact_rows.append((f"`{fw}` output shift", "Identical (`0.0`)", "Pinned scenario"))
        elif d.get("max_rel_shift") is not None:
            obs = d.get("observables") or {}
            top_k = max(obs, key=lambda k: obs[k].get("max_rel", 0.0)) if obs else ""
            pt = obs[top_k].get("point") or obs[top_k].get("location", "") if top_k else ""
            impact_rows.append((f"`{fw}` output shift (`{top_k}`)", f"max rel `{d['max_rel_shift']:.2e}`", f"at `{pt}`"))

    for fw, q in sorted((ev.get("qualification") or {}).items()):
        sh = str(q.get("receipt_sha256", ""))[:10]
        impact_rows.append((f"`{fw}` qualification (`{q.get('target', 'cpu')}`)", f"**{q.get('verdict')}**", f"receipt `{sh}`"))

    for fw, st in sorted((ev.get("structural") or {}).items()):
        cnt = st.get("counters") or {}
        bits = [
            f"shape_growths={int(cnt.get('steady.shape_growths', 0))}",
            f"dispatches/call={cnt.get('dispatches.per_call', 0):.1f}",
        ]
        if "load.copy_amp" in cnt:
            bits.append(f"copy_amp={cnt['load.copy_amp']:.1f}x")
        if "work.thread_amp" in cnt:
            bits.append(f"thread_amp={cnt['work.thread_amp']:.1f}x")
        impact_rows.append((f"`{fw}` structural work (CI)", f"**{st.get('verdict')}**", ", ".join(bits)))

    for fw, cmp_r in sorted((ev.get("compare") or {}).items()):
        wm = (cmp_r.get("metrics") or {}).get("wall_s_per_unit")
        if wm:
            impact_rows.append((
                f"`{fw}` measured (`{cmp_r.get('attributed_factor')}`)",
                f"**{wm['speedup']:.2f}x** (95% CI `[{wm['ci_low']:.3f}, {wm['ci_high']:.3f}]`)",
                f"verdict: {cmp_r.get('verdict')}",
            ))

    if impact_rows:
        lines.extend(["| Check | Result | Scope / Receipt |", "| :--- | :--- | :--- |"])
        for k, v, sc in impact_rows:
            lines.append(f"| {k} | {v} | {sc} |")
        lines.append("")

    if ptype == "P" and not ev.get("compare"):
        lines.append("*Wall-clock speedup: not measured (no dedicated-hardware `compare` receipt attached).*")
        lines.append("")

    # 5. Honest assurance footer + review obligation
    if not blockers:
        lines.append("**No checks weakened.**")
    lines.append("**Approve:** " + "; ".join(manifest.get("required_reviews", [])) + ".")

    # Collapsed details: full LaTeX equations + changed files + scope note
    det_title = "Full equation, receipts &amp; changed files" if all_fdiffs else "Receipts &amp; changed files"
    lines.extend([
        "",
        f"<details><summary>{det_title} ({len(changed_files)} file(s))</summary>",
        "",
    ])
    for fw, fd in all_fdiffs[:3]:
        lines.append(f"**`{fw}:{fd['name']}`**")
        if fd.get("before_latex") and fd.get("after_latex") and fd["before_latex"] != fd["after_latex"]:
            lines.extend(["*Before:*", fd["before_latex"], "*After:*", fd["after_latex"], ""])
        elif fd.get("after_latex"):
            lines.extend([fd["after_latex"], ""])
    lines.extend([
        "*Scope: Verus proves IR well-formedness &amp; byte-checked emission; physics accuracy and derivatives are checked by `hepqual`.*",
        f"- Commits: `{str(manifest['base'])[:8]}..{str(manifest['head'])[:8]}`",
        "- Files: " + ", ".join(f"`{f}`" for f in changed_files[:20]),
        "",
        "</details>",
    ])
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Aggregate verus-audit & hepqual receipts into one compact PR Review Card.")
    ap.add_argument("--base", required=True, help="Base git revision")
    ap.add_argument("--head", default="WORKTREE", help="Head git revision or WORKTREE")
    ap.add_argument("--repo", type=Path, default=ROOT)
    ap.add_argument("--evidence-dir", type=Path, default=None)
    ap.add_argument("--narrate", action="store_true", help="Optionally invoke grounded narrator via HEPQUAL_NARRATE_CMD")
    ap.add_argument("--summary-file", type=Path, default=None, help="Optional pre-generated grounded summary text file")
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--markdown-out", type=Path, default=None)
    args = ap.parse_args(argv)

    manifest = build_review_manifest(args.repo.resolve(), args.base, args.head, evidence_dir=args.evidence_dir)
    md = render_compact_card(manifest, narrate=bool(args.narrate), summary_file=args.summary_file)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md + ("\n" if md else ""), encoding="utf-8")
    if args.markdown_out is None and args.json_out is None:
        print(md)
    return 1 if manifest["ci_blocked"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
