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
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .audit import run_pr_check as _run_verus_pr_check
from .config import _parse_toml_fallback
from .paths import MONOREPO_SUBDIRS, detect_standalone_framework, framework_subdirs, repo_root
from .receipts import verify_receipt

_PROTECTED_PATTERNS = (
    "hepqual/",
    "hepqual.toml",
    "tools/hepqual/",
    "perf/",
    "tools/boundary_guard.py",
    "tools/verus_audit.py",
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


def _is_policy_file(rel: str) -> bool:
    return (rel.startswith("hepqual/policies/") or rel.startswith("tools/hepqual/policies/")) and rel.endswith(".json")


def _is_adapter_or_test_file(rel: str) -> bool:
    if not rel.endswith(".py"):
        return False
    return (
        rel.startswith("hepqual/")
        or rel.startswith("tools/hepqual/")
        or "/tests/" in f"/{rel}"
        or Path(rel).name.startswith("test_")
    )


def _is_protected_path(rel: str) -> bool:
    return any(rel == p or rel.startswith(p) for p in _PROTECTED_PATTERNS)


def _affected_frameworks(repo: Path, changed_files: Sequence[str]) -> List[str]:
    standalone_fw = detect_standalone_framework(repo)
    if standalone_fw is not None:
        return [standalone_fw] if changed_files else []
    subdir_to_fw = {v.rstrip("/"): k for k, v in framework_subdirs(repo).items() if v not in ("", ".")}
    found: Set[str] = set()
    for f in changed_files:
        for prefix, fw in subdir_to_fw.items():
            if f == prefix or f.startswith(prefix + "/"):
                found.add(fw)
        if (f.startswith("hepqual/adapters/") or f.startswith("tools/hepqual/adapters/")) and f.endswith(".py"):
            stem = Path(f).stem
            if stem == "guinea_pig":
                found.add("guinea-pig")
            elif stem not in ("__init__",):
                found.add(stem)
        if _is_policy_file(f):
            found.add(Path(f).stem)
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


def detect_weakened_checks(
    repo: Path,
    base: str,
    head: str,
    changed_files: Sequence[str],
    verus_reports: Mapping[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Detect weakened proofs, raised policy ceilings, relaxed tolerances, added skips, or moved goalposts."""
    findings: List[Dict[str, Any]] = []

    has_formula_change = False
    for fw, rep in sorted(verus_reports.items()):
        if rep.get("formula_diffs"):
            has_formula_change = True
        flags = (rep.get("surfaces", {}).get("trust_hygiene", {}) or {}).get("anti_gaming_flags", [])
        for fl in flags:
            findings.append({
                "severity": "BLOCKED",
                "kind": f"verus:{fl.get('kind', 'ALERT')}",
                "target": f"{fw}:{fl.get('target', '')}",
                "detail": str(fl.get("detail", "")),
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

    # Manifest ratchet/build_cmd weakening (`hepqual.toml`)
    if "hepqual.toml" in changed_files:
        b_toml = _git_show_file(repo, base, "hepqual.toml")
        h_toml = _git_show_file(repo, head, "hepqual.toml")
        if b_toml and h_toml:
            try:
                bt = _parse_toml_fallback(b_toml).get("frameworks") or {}
                ht = _parse_toml_fallback(h_toml).get("frameworks") or {}
                for fw_name, bcfg in bt.items():
                    if not isinstance(bcfg, dict):
                        continue
                    hcfg = ht.get(fw_name)
                    if not isinstance(hcfg, dict):
                        findings.append({"severity": "BLOCKED", "kind": "manifest_framework_removed", "target": f"hepqual.toml:{fw_name}", "detail": f"Removed framework '{fw_name}' from hepqual.toml"})
                        continue
                    if bcfg.get("build_cmd") and not hcfg.get("build_cmd"):
                        findings.append({"severity": "BLOCKED", "kind": "manifest_build_removed", "target": f"hepqual.toml:{fw_name}", "detail": f"Removed build_cmd for '{fw_name}'"})
                    for rpath, blim in (bcfg.get("ratchets") or {}).items():
                        hlim = (hcfg.get("ratchets") or {}).get(rpath)
                        if hlim is None:
                            findings.append({"severity": "BLOCKED", "kind": "manifest_ratchet_removed", "target": f"hepqual.toml:{fw_name}:{rpath}", "detail": f"Removed line-count ratchet on '{rpath}' (was {blim})"})
                        elif int(hlim) > int(blim):
                            findings.append({"severity": "BLOCKED", "kind": "manifest_ratchet_raised", "target": f"hepqual.toml:{fw_name}:{rpath}", "detail": f"Raised line-count ratchet on '{rpath}' {blim} -> {hlim}"})
            except Exception:
                pass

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
) -> Tuple[str, List[str], bool]:
    """Deterministically classify PR archetype (`M > B > P > D > T`; unknown non-doc code escalates to `B`)."""
    if not changed_files:
        return "T", ["T"], True
    if all(f.lower().endswith(_DOC_ONLY_EXTS) and not _is_protected_path(f) for f in changed_files):
        return "T", ["T"], True

    types: Set[str] = set()
    for rep in verus_reports.values():
        fdiffs = rep.get("formula_diffs") or []
        if fdiffs:
            types.add("B" if all(fd.get("guard_only") for fd in fdiffs) else "M")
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
        elif (
            f.startswith(".github/")
            or f.startswith("tools/")
            or f.startswith("hepqual/")
            or f.startswith("tests/")
            or f.startswith(".agents/")
            or name.startswith("test_")
            or name in ("build.sh", "pyproject.toml", "cargo.toml", "cargo.lock", ".gitattributes")
        ):
            types.add("T")
        elif any(k in low for k in _DIAGNOSTIC_KEYWORDS):
            types.add("D")
        elif f.endswith((".py", ".rs", ".cpp", ".hpp", ".c", ".h")):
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
        "verus_build": {},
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
            ev["integrity_errors"].append({"file": p.name, "kind": "INVALID_JSON", "detail": str(exc)})
            continue
        if not isinstance(data, dict):
            continue

        if "receipt_sha256" in data:
            if not verify_receipt(p):
                ev["integrity_errors"].append({"file": p.name, "kind": "INVALID_RECEIPT", "detail": f"SHA-256 verification failed for {p.name}"})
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
        if data.get("kind") == "verus_build" and fw:
            rec_rev = str(data.get("git_revision", ""))
            if expected_head_sha and rec_rev and rec_rev != "unknown" and rec_rev != expected_head_sha:
                ev["integrity_errors"].append({
                    "file": p.name,
                    "kind": "STALE_RECEIPT",
                    "detail": f"{p.name} is for commit {rec_rev[:8]}, expected {expected_head_sha[:8]}",
                })
                continue
            ev["verus_build"][fw] = data
        elif data.get("kind") == "delta" and fw:
            ev["delta"][fw] = data
        elif "mode" in data and data.get("mode") in ("structural", "measured") and fw:
            ev[data["mode"]][fw] = data
        elif "attributed_factor" in data and fw:
            ev["compare"][fw] = data
        elif "execution_configs" in data and "checks" in data and fw:
            ev["qualification"][fw] = data
        elif "surfaces" in data and "verdict" in data:
            key = fw or p.stem.replace("verus_audit_", "")
            ev["verus_audit"][key] = data
        elif "verdict" in data and "checks" in data and any(
            str(c.get("name", "")).endswith("_ratchet") or str(c.get("name", "")).startswith("emit_jax")
            for c in data.get("checks", [])
        ):
            ev["guard"][fw or "all"] = data

    return ev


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
    standalone_fw = detect_standalone_framework(repo)

    ev = load_and_validate_evidence(evidence_dir, expected_head_sha=head_sha)

    fw_subdirs = framework_subdirs(repo)
    for fw in frameworks:
        if fw in ev["verus_audit"]:
            continue
        if standalone_fw is not None:
            subdir = ""
        else:
            subdir = fw_subdirs.get(fw, MONOREPO_SUBDIRS.get(fw, ""))
            if subdir in ("", "."):
                subdir = ""
            else:
                if not (repo / subdir).is_dir():
                    continue
                if not any(f.startswith(subdir.rstrip("/") + "/") for f in changed_files):
                    continue
        try:
            ev["verus_audit"][fw] = _run_verus_pr_check(base, head, repo, subdir=subdir)
        except Exception as exc:
            ev["integrity_errors"].append({"file": f"verus_audit:{fw}", "kind": "AUDIT_ERROR", "detail": str(exc)})

    primary_type, all_types, skip_comment = classify_pr(changed_files, ev["verus_audit"])
    weakened = detect_weakened_checks(repo, base, head, changed_files, ev["verus_audit"])

    findings: List[Dict[str, Any]] = []
    for err in ev["integrity_errors"]:
        findings.append({"severity": "BLOCKED", "target": err.get("target") or err.get("file", ""), **err})
    findings.extend(weakened)

    # Check live Verus build outcomes (Hole #6: failed build must BLOCK, never pass silently!)
    for fw, vb in sorted(ev["verus_build"].items()):
        if str(vb.get("verdict", "")) != "PASS":
            findings.append({
                "severity": "BLOCKED",
                "kind": "verus_build_fail",
                "target": fw,
                "detail": str(vb.get("detail", "Verus proof verification or build failed")),
            })

    # Fail closed in CI (`--require-evidence`): if a code-bearing PR touched framework `fw`,
    # missing Verus build, qualification, or structural receipts MUST block (never silent PASS!).
    if require_evidence and not skip_comment and primary_type in ("M", "B", "P"):
        for fw in frameworks:
            missing_parts = [
                k for k in ("verus_build", "qualification", "structural")
                if fw not in ev[k]
            ]
            if missing_parts:
                findings.append({
                    "severity": "BLOCKED",
                    "kind": "missing_ci_evidence",
                    "target": fw,
                    "detail": f"Required CI receipt(s) absent (upstream job likely failed): {', '.join(missing_parts)}",
                })

    # Surface non-zero numerical delta even when `hepqual run` passed (closes SCETlib shared-ref blind spot!)
    for fw, d in sorted(ev["delta"].items()):
        if d.get("verdict") == "PASS" and not d.get("identical") and (d.get("max_rel_shift") or 0.0) > 1e-13:
            obs = d.get("observables") or {}
            top_k = max(obs, key=lambda k: obs[k].get("max_rel", 0.0)) if obs else "output"
            pt = obs[top_k].get("point", "") if top_k in obs else ""
            findings.append({
                "severity": "REVIEW",
                "kind": "physics_output_shifted",
                "target": fw,
                "detail": f"Base-vs-head `{top_k}` shifted by `max rel {d['max_rel_shift']:.2e}`" + (f" at `{pt}`" if pt else ""),
            })

    # GPU/sharding surface check (Hole #6b: CPU CI cannot verify GPU OOM / CUDA kernels)
    gpu_touched = [f for f in changed_files if any(k in f.lower() for k in ("_sharding.py", "_slot_store.py", "gpu_plan.rs", "slot_plan.rs", "gpu_kernel"))]
    if gpu_touched:
        has_gpu_qual = any(str(q.get("target", "cpu")).lower() != "cpu" and q.get("verdict") == "PASS" for q in ev["qualification"].values())
        if not has_gpu_qual:
            findings.append({
                "severity": "NEEDS_EVIDENCE",
                "kind": "gpu_verification_pending",
                "target": ", ".join(frameworks) or "gpu",
                "detail": "GPU/sharding code changed with CPU-only receipts; run `hepqual run <fw> --target v100` on dedicated GPU before release.",
            })

    for bucket in ("qualification", "structural", "measured", "compare", "guard", "delta"):
        for fw, rec in sorted(ev[bucket].items()):
            v = str(rec.get("verdict", ""))
            if v == "FAIL":
                bad = [c for c in rec.get("checks", []) if c.get("verdict") == "FAIL"]
                detail = "; ".join(_humanize_check_failure(bucket, c) for c in bad[:3]) or f"{bucket} failed"
                findings.append({"severity": "BLOCKED", "kind": f"{bucket}_fail", "target": fw, "detail": detail})
            elif v == "ERROR":
                sev = "BLOCKED" if (bucket == "delta" and (fw == "scetlib" or primary_type == "M")) else "NEEDS_EVIDENCE"
                findings.append({
                    "severity": sev,
                    "kind": f"{bucket}_error",
                    "target": fw,
                    "detail": str(rec.get("detail", f"{bucket} errored before completing")),
                })
            elif v in ("MISSING_EVIDENCE", "INCONCLUSIVE"):
                findings.append({"severity": "NEEDS_EVIDENCE", "kind": f"{bucket}_{v.lower()}", "target": fw, "detail": f"{bucket} returned {v}"})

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
        required_reviews.append("Physics owner (verify equation, units, and numerical shift)")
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


def render_compact_card(
    manifest: Mapping[str, Any],
    *,
    narrate: bool = False,
    summary_file: Optional[Path] = None,
) -> str:
    """Render one crisp, non-repetitive 3-row GitHub PR Review Card aligned to our 3-layer architecture."""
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
    all_fdiffs = [
        (fw, fd)
        for fw, rep in sorted((ev.get("verus_audit") or {}).items())
        for fd in (rep.get("formula_diffs") or [])
    ]

    lines: List[str] = [f"### {badge} · `{scope}` · {type_name}", ""]

    summary = _grounded_summary(manifest, narrate=narrate, summary_file=summary_file)
    if summary:
        lines.extend([summary, ""])

    blockers = [f for f in findings if f["severity"] == "BLOCKED"]
    review_alerts = [f for f in findings if f["severity"] in ("REVIEW", "NEEDS_EVIDENCE")]

    # Compact D / T card (<= 5 visible lines when clean)
    if ptype in ("D", "T") and not blockers:
        for a in review_alerts[:2]:
            lines.append(f"- **⚠ {a['kind']}** (`{a['target']}`): {a['detail']}")
        lines.append(f"Changed {len(changed_files)} file(s); no physics formulas or Verus proofs modified.")
        lines.append("**No checks weakened.** **Approve:** " + "; ".join(manifest.get("required_reviews", [])) + ".")
        return "\n".join(lines)

    # Show weakened-check / integrity blockers directly (never duplicate qualification_fail already shown in Row 1)
    non_qual_blockers = [b for b in blockers if b["kind"] != "qualification_fail"]
    for b in non_qual_blockers[:5]:
        tgt = b.get("target") or b.get("file", "")
        lines.append(f"- **🔴 {b['kind']}** (`{tgt}`): {b['detail']}")
    for a in review_alerts[:3]:
        tgt = a.get("target") or a.get("file", "")
        lines.append(f"- **⚠ {a['kind']}** (`{tgt}`): {a['detail']}")
    if non_qual_blockers or review_alerts:
        lines.append("")

    # Unified 3-Row Gate Table (Layer 1 Proofs & Policies · Layer 2/3 Physics · Layer 3 Work & Memory)
    rows: List[Tuple[str, str, str]] = []

    # Row 1: Physics (`hepqual run` + `hepqual delta`)
    qual_map = ev.get("qualification") or {}
    delta_map = ev.get("delta") or {}
    if qual_map or delta_map:
        q_fail = [b for b in blockers if b["kind"] == "qualification_fail"]
        if q_fail:
            rows.append(("Physics (`hepqual run`)", "**FAIL**", "; ".join(f"`{b['target']}`: {b['detail']}" for b in q_fail[:2])))
        else:
            d_bits: List[str] = []
            for fw, d in sorted(delta_map.items()):
                if d.get("identical"):
                    d_bits.append(f"`{fw}` identical (`0.0`)")
                elif d.get("max_rel_shift") is not None:
                    obs = d.get("observables") or {}
                    top_k = max(obs, key=lambda k: obs[k].get("max_rel", 0.0)) if obs else ""
                    pt = obs[top_k].get("point", "") if top_k else ""
                    d_bits.append(f"`{fw}` `{top_k}` shift `{d['max_rel_shift']:.2e}`" + (f" at `{pt}`" if pt else ""))
            note = ", ".join(d_bits) if d_bits else f"Parity & derivatives clean ({', '.join(sorted(qual_map))})"
            rows.append(("Physics (`hepqual run`)", "**PASS**", note))

    # Row 2: Work & Memory (`hepqual bench` + optional `compare`)
    st_map = ev.get("structural") or {}
    cmp_map = ev.get("compare") or {}
    if st_map or cmp_map:
        st_verdicts = [str(r.get("verdict", "")) for r in st_map.values()] + [str(r.get("verdict", "")) for r in cmp_map.values()]
        w_res = "**FAIL**" if "FAIL" in st_verdicts else "**PASS**"
        w_bits: List[str] = []
        for fw, st in sorted(st_map.items()):
            cnt = st.get("counters") or {}
            w_bits.append(f"`{fw}`: shape_growths={int(cnt.get('steady.shape_growths', 0))}, dispatches/call={cnt.get('dispatches.per_call', 0):.1f}")
        for fw, cr in sorted(cmp_map.items()):
            wm = (cr.get("metrics") or {}).get("wall_s_per_unit")
            if wm:
                w_bits.append(f"`{fw}` `{cr.get('attributed_factor')}`: **{wm['speedup']:.2f}x** CI `[{wm['ci_low']:.3f}, {wm['ci_high']:.3f}]`")
        rows.append(("Work & memory (`hepqual bench`)", w_res, "; ".join(w_bits)))

    # Row 3: Proofs & Policies (`verus-audit` + live Verus build + weakening checks)
    weak_bad = [b for b in blockers if b["kind"].startswith(("verus:", "verus_build", "missing_ci_evidence", "policy_", "tolerance_", "test_skip", "INVALID_", "STALE_"))]
    if weak_bad:
        rows.append(("Proofs & policies (`verus-audit`)", "**FAIL**", "; ".join(f"{b['kind']} (`{b['target']}`)" for b in weak_bad[:2])))
    elif ev.get("verus_build") or ev.get("verus_audit") or qual_map or st_map:
        vb_note = "Verus build PASS, " if ev.get("verus_build") else ""
        rows.append(("Proofs & policies (`verus-audit`)", "**PASS**", f"{vb_note}0 proof escapes, no checks weakened"))

    if rows:
        lines.extend(["| Gate | Result | Notes |", "| :--- | :--- | :--- |"])
        for g, r, n in rows:
            lines.append(f"| {g} | {r} | {n} |")
        lines.append("")

    if ptype == "P" and not cmp_map:
        lines.append("*Wall-clock speedup: not measured (no dedicated-hardware `compare` receipt attached).*")
        lines.append("")

    lines.append("**Approve:** " + "; ".join(manifest.get("required_reviews", [])) + ".")

    # Collapsed details: full equations, receipts, changed files
    det_title = "Before/after equations, receipts &amp; changed files" if all_fdiffs else "Receipts &amp; changed files"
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
    lines.append("*Scope: Verus proves IR well-formedness &amp; byte-checked emission; physics accuracy and derivatives are verified numerically by `hepqual`.*")
    if receipt_ids:
        lines.append("- Receipts: " + ", ".join(receipt_ids))
    lines.append(f"- Commits: `{str(manifest['base'])[:8]}..{str(manifest['head'])[:8]}`")
    lines.append("- Files: " + ", ".join(f"`{f}`" for f in changed_files[:20]))
    lines.extend(["", "</details>"])
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Aggregate verus-audit & hepqual receipts into one 3-row PR Review Card.")
    ap.add_argument("--base", required=True, help="Base git revision")
    ap.add_argument("--head", default="WORKTREE", help="Head git revision or WORKTREE")
    ap.add_argument("--repo", type=Path, default=None)
    ap.add_argument("--evidence-dir", type=Path, default=None)
    ap.add_argument("--require-evidence", action="store_true", help="Fail closed if any touched framework is missing CI receipts")
    ap.add_argument("--narrate", action="store_true", help="Optionally invoke grounded narrator via HEPQUAL_NARRATE_CMD")
    ap.add_argument("--summary-file", type=Path, default=None)
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--markdown-out", type=Path, default=None)
    args = ap.parse_args(argv)

    repo = (args.repo or repo_root()).resolve()
    manifest = build_review_manifest(
        repo,
        args.base,
        args.head,
        evidence_dir=args.evidence_dir,
        require_evidence=bool(args.require_evidence),
    )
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
