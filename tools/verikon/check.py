"""Unified single-command PR gate runner (`hepqual check`) for local dev, coding agents, and CI.

Runs the exact ordered verification loop in one command with fail-closed semantics:
  1. Content-addressed Verus proof & native build freshness (`build_mode="auto"|"force"|"never"`)
  2. Architectural, precision, translation, and AD-NaN guards (`hepqual guard --ad-fuzz`)
  3. Physics qualification (`hepqual run`, or real-workload `--profile`)
  4. Deterministic structural work budgets (`hepqual bench --mode structural`)
  5. Base-vs-head numerical delta (`hepqual delta`, fail-closed ERROR receipt on crash)
  6. Zero-drift verification docs check (`hepqual docs --check`)
  7. Unified 3-row GitHub PR Review Card (`hepqual review`) + structured `hepqual.check.v2` repair JSON.

Exit codes:
  0 = all required gates passed
  1 = verification, proof, guard, or scientific assertion failed
  2 = invalid invocation, manifest/config error, adapter import error, or harness error
  3 = missing evidence, unavailable hardware, or inconclusive measurement
"""

from __future__ import annotations

import json
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .adapters import load_adapters_checked
from .audit import audit_directory, check_docs_tree, load_parity_report
from .config import ManifestError, load_manifest
from .contracts import Target
from .delta import run_git_delta
from .ffi_gen import run_ffi_gen_guard
from .freshness import cache_root, ensure_fresh_build
from .guards import check_ptx_guard, resolve_backend_guard_plan, run_all_guards
from .hlo_guard import default_hlo_guard_policy_path, run_hlo_guard
from .lean_check import resolve_lean_cwd, resolve_lean_dir, run_lean_check
from .paths import detect_standalone_framework, framework_config, framework_root, repo_root
from .perf import run_structural_perf
from .receipts import combine_verdicts, compute_source_identity, save_receipt
from .review import _affected_frameworks, _git_changed_files, build_review_manifest, render_compact_card

_FORBIDDEN_FIXES_DEFAULT = [
    "Do not loosen rtol/atol tolerances or raise hepqual/policies/*.json ceilings.",
    "Do not raise hepqual.toml line-count ratchets or add pytest.mark.skip/xfail.",
    "Do not insert assume()/admit()/#[verifier::external_body] in verified Rust.",
]


def _select_frameworks(repo: Path, requested: str, base: str, head: str, adapters_keys: Sequence[str], manifest_fws: Sequence[str]) -> List[str]:
    standalone = detect_standalone_framework(repo)
    if requested not in ("auto", "all"):
        return [requested]
    if standalone is not None:
        return [standalone]
    if requested == "all":
        return list(manifest_fws) if manifest_fws else list(adapters_keys)
    changed = _git_changed_files(repo, base, head)
    touched = _affected_frameworks(repo, changed)
    if touched:
        return touched
    return list(manifest_fws) if manifest_fws else list(adapters_keys)


def _write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


_KNOWN_VERDICTS = frozenset({"PASS", "FAIL", "ERROR", "MISSING_EVIDENCE", "INCONCLUSIVE"})


def _frameworks_in_fp_bounds_policy() -> set[str]:
    ppath = Path(__file__).resolve().parent / "policies" / "fp_bounds.json"
    if not ppath.is_file():
        return set()
    try:
        pol = json.loads(ppath.read_text(encoding="utf-8"))
        fws = {str(e.get("framework", "")) for e in pol.get("kernels", []) if e.get("framework")}
        fws |= {str(q.get("framework", "scetlib")) for q in pol.get("quantization_guards", [])}
        return fws
    except Exception:
        return set()


def _frameworks_in_hlo_guard_policy() -> set[str]:
    ppath = default_hlo_guard_policy_path()
    if not ppath.is_file():
        return set()
    try:
        pol = json.loads(ppath.read_text(encoding="utf-8"))
        return {str(e.get("framework", "")) for e in pol.get("kernels", []) if e.get("framework")}
    except Exception:
        return set()


def _discover_fw_ffi_specs(fw_dir: Optional[Path], *, fw: Optional[str] = None, repo: Optional[Path] = None) -> List[Path]:
    if fw and repo is not None:
        from .guards import _discover_fw_ffi_specs_for_name
        return _discover_fw_ffi_specs_for_name(fw, repo)
    if fw_dir is None or not fw_dir.is_dir():
        return []
    direct = fw_dir / "verus" / "ffi_spec.toml"
    specs = sorted(fw_dir.glob("**/verus/ffi_spec.toml"))
    if direct.is_file() and direct not in specs:
        specs.insert(0, direct)
    return specs


def _compute_disposition(status: str, manifest_blocked: bool, manifest_decision: str) -> str:
    """Explicitly separate automated test execution from human science/owner approval."""
    if status in ("FAIL", "ERROR") or manifest_blocked or manifest_decision == "BLOCKED":
        return "BLOCKED"
    if status == "MISSING_EVIDENCE" or manifest_decision == "NEEDS_EVIDENCE":
        return "NEEDS_EVIDENCE"
    if manifest_decision == "REVIEW":
        return "OWNER_REVIEW_REQUIRED"
    return "EXPEDITED_ELIGIBLE"


def _status_and_exit_code(steps: Sequence[Dict[str, Any]], manifest_blocked: bool, manifest_decision: str) -> tuple[str, int]:
    req_steps = [s for s in steps if s.get("required", True)]
    if not req_steps:
        return "ERROR", 2
    req_verdicts = {str(s.get("verdict", "")) for s in req_steps}
    if not req_verdicts.issubset(_KNOWN_VERDICTS) or "ERROR" in req_verdicts:
        return "ERROR", 2
    if "FAIL" in req_verdicts or manifest_blocked or manifest_decision == "BLOCKED":
        return "FAIL", 1
    if "MISSING_EVIDENCE" in req_verdicts or "INCONCLUSIVE" in req_verdicts or manifest_decision == "NEEDS_EVIDENCE":
        return "MISSING_EVIDENCE", 3
    return "PASS", 0


def run_unified_check(
    *,
    framework: str = "auto",
    base: str = "HEAD",
    head: str = "WORKTREE",
    target: Target = Target(name="cpu", platform="cpu"),
    tier: str = "pr",
    seeds: Sequence[int] = (101, 202),
    n_steps: int = 6,
    out_dir: Optional[Path] = None,
    run_build: bool = False,
    build_mode: Optional[str] = None,  # "auto" | "force" | "never"
    skip_delta: bool = False,
    skip_docs: bool = False,
    include_ad_fuzz: bool = True,
    require_evidence: bool = False,
    profile_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute the full `hepqual` verification loop and return structured `hepqual.check.v2` report + PR card."""
    from .cli import qualify_framework
    from .plugins import resolve_repo_plugin

    repo = repo_root()
    _, cli_brand = resolve_repo_plugin(repo)
    run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    eff_build_mode = build_mode if build_mode in ("auto", "force", "never") else ("force" if run_build else "auto")

    rev, _, source_sha256, worktree_dirty = compute_source_identity(repo, None)
    diagnostics: List[Dict[str, Any]] = []
    steps: List[Dict[str, Any]] = []
    step_verdicts: Dict[str, Dict[str, str]] = {}

    def _error_result(code: str, msg: str, fw_name: str = "") -> Dict[str, Any]:
        diag = {
            "code": code,
            "framework": fw_name,
            "step": "preflight",
            "message": msg,
            "primary": None,
            "related": [],
            "assertion": "",
            "reproduce": {"cwd": ".", "argv": [cli_brand, "doctor"]},
            "repair": {"kind": "edit_source", "argv": None, "forbidden_fixes": list(_FORBIDDEN_FIXES_DEFAULT)},
            "log": "",
        }
        diagnostics.append(diag)
        steps.append({"id": f"{fw_name or 'repo'}:preflight", "framework": fw_name, "step": "preflight", "required": True, "verdict": "ERROR", "reason_code": code, "receipt_sha256": None, "duration_ms": 0})
        return {
            "schema": "hepqual.check.v2",
            "status": "ERROR",
            "disposition": "BLOCKED",
            "exit_code": 2,
            "run_id": run_id,
            "git_revision": rev,
            "source_sha256": source_sha256,
            "worktree_dirty": worktree_dirty,
            "diagnostics": diagnostics,
            "steps": steps,
            "step_verdicts": step_verdicts,
            "frameworks": [],
            "evidence_dir": "",
            "manifest": {"decision": "BLOCKED", "disposition": "BLOCKED", "ci_blocked": True, "findings": [{"severity": "BLOCKED", "kind": code, "target": fw_name or "repo", "detail": msg}]},
            "markdown": f"### 🔴 BLOCKED · `{code}`\n\n- {msg}\n",
        }

    # Preflight 1: strict manifest validation
    try:
        manifest_obj = load_manifest(repo, strict=True)
    except ManifestError as exc:
        return _error_result("CONFIG_ERROR", f"Invalid hepqual.toml: {exc}")

    manifest_fws = list(manifest_obj.frameworks.keys()) if manifest_obj is not None else []
    adapters, adapter_errors = load_adapters_checked(repo)

    # Preflight 2: validate git revisions strictly (never swallow bad `--base` as empty diff!)
    try:
        changed = _git_changed_files(repo, base, head)
        fws = _select_frameworks(repo, framework, base, head, list(adapters.keys()), manifest_fws)
    except ValueError as exc:
        return _error_result("INVALID_GIT_REV", str(exc))

    # Retain logs in `.hepqual_cache/runs/<run_id>` if any step fails; clean up on clean PASS unless `out_dir` given
    owns_dir = out_dir is None
    ev_dir = out_dir.resolve() if out_dir is not None else (cache_root(repo) / "runs" / run_id)
    ev_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = ev_dir / "logs"

    docs_drift: Dict[str, List[str]] = {}
    lean_cache: Dict[tuple[str, str, str, bool], tuple[Any, Dict[str, Any]]] = {}
    fp_bounds_fws = _frameworks_in_fp_bounds_policy()
    hlo_guard_fws = _frameworks_in_hlo_guard_policy()
    keep_ev_dir = not owns_dir

    try:
        for fw in fws:
            step_verdicts[fw] = {}
            cfg = framework_config(fw, root=repo)
            fw_dir = framework_root(fw, root=repo)

            # 1. Content-addressed build freshness / Verus proof build
            if cfg is not None and cfg.build_cmd:
                t0 = time.perf_counter()
                bres = ensure_fresh_build(repo, cfg, mode=eff_build_mode, log_dir=logs_dir)
                dur_ms = int((time.perf_counter() - t0) * 1000)
                vb_passed = bres.verdict == "PASS"
                vb = {
                    "schema": 1,
                    "kind": "verus_build",
                    "framework": fw,
                    "git_revision": rev,
                    "source_sha256": source_sha256,
                    "worktree_dirty": worktree_dirty,
                    "rebuilt": bres.rebuilt,
                    "verdict": bres.verdict,
                    "pass": vb_passed,
                    "results": [{"target": fw, "pass": vb_passed}],
                    "detail": bres.detail,
                    "log_path": bres.log_path,
                }
                _write_json(ev_dir / f"verus_status_{fw}.json", vb)
                step_verdicts[fw]["verus_build"] = bres.verdict
                steps.append({
                    "id": f"{fw}:verus_build",
                    "framework": fw,
                    "step": "verus_build",
                    "required": True,
                    "verdict": bres.verdict,
                    "reason_code": bres.diagnostics[0]["code"] if bres.diagnostics else None,
                    "receipt_sha256": None,
                    "duration_ms": dur_ms,
                })
                if bres.verdict != "PASS":
                    keep_ev_dir = True
                    diagnostics.extend(bres.diagnostics)
                    # Record downstream skipped steps explicitly so agents see root-cause chaining
                    sk_steps = (["lean_proofs"] if (cfg.lean_dir or cfg.lean_cmd) else []) + ["guard", "qualification", "structural", "delta", "docs"]
                    for sk in sk_steps:
                        steps.append({"id": f"{fw}:{sk}", "framework": fw, "step": sk, "required": False, "verdict": "SKIPPED", "reason_code": "UPSTREAM_BUILD_FAILED", "receipt_sha256": None, "duration_ms": 0})
                    continue

            # 1b. Lean 4 proof verification (deduplicated across frameworks sharing (lean_dir, lean_cwd, lean_cmd))
            lean_chk = None
            if cfg is not None and (cfg.lean_dir or cfg.lean_cmd):
                t0 = time.perf_counter()
                r_lean_dir = resolve_lean_dir(repo, fw_dir, cfg.lean_dir)
                r_lean_cwd = resolve_lean_cwd(repo, r_lean_dir)
                run_lean_build = eff_build_mode != "never"
                cache_key = (str(r_lean_dir or cfg.lean_dir), str(r_lean_cwd), cfg.lean_cmd, run_lean_build)
                if cache_key in lean_cache:
                    l_chk, l_det = lean_cache[cache_key]
                else:
                    l_chk, l_det = run_lean_check(repo, fw_dir, cfg, run_build=run_lean_build)
                    lean_cache[cache_key] = (l_chk, l_det)
                lean_chk = l_chk
                dur_ms = int((time.perf_counter() - t0) * 1000)
                lean_ev = {
                    "schema": 1,
                    "kind": "lean_proofs",
                    "framework": fw,
                    "git_revision": rev,
                    "source_sha256": source_sha256,
                    "worktree_dirty": worktree_dirty,
                    "verdict": l_chk.verdict,
                    "detail": l_chk.detail,
                    **l_det,
                }
                l_path = ev_dir / f"lean_status_{fw}.json"
                _write_json(l_path, lean_ev)
                step_verdicts[fw]["lean_proofs"] = l_chk.verdict
                l_reason = (
                    None
                    if l_chk.verdict == "PASS"
                    else ("LEAN_MISSING_TOOL" if l_chk.verdict == "MISSING_EVIDENCE" else "LEAN_PROOF_FAIL")
                )
                steps.append({
                    "id": f"{fw}:lean_proofs",
                    "framework": fw,
                    "step": "lean_proofs",
                    "required": True,
                    "verdict": l_chk.verdict,
                    "reason_code": l_reason,
                    "receipt_sha256": None,
                    "duration_ms": dur_ms,
                })
                if l_chk.verdict != "PASS":
                    keep_ev_dir = True
                    primary_loc = None
                    viols = l_det.get("violations") or []
                    if viols:
                        v0 = viols[0]
                        rel_v = f"{cfg.lean_dir}/{v0['file']}" if cfg.lean_dir else str(v0["file"])
                        primary_loc = {"path": rel_v, "line": int(v0.get("line", 1)), "column": 1}
                    diagnostics.append({
                        "code": l_reason or "LEAN_PROOF_FAIL",
                        "framework": fw,
                        "step": "lean_proofs",
                        "message": l_chk.detail,
                        "primary": primary_loc,
                        "related": [],
                        "assertion": "lean_zero_sorry_and_build",
                        "reproduce": {"cwd": str(r_lean_cwd), "argv": cfg.lean_cmd.split() if cfg.lean_cmd else ["lake", "build"]},
                        "repair": {
                            "kind": "install_tool" if l_chk.verdict == "MISSING_EVIDENCE" else "edit_source",
                            "argv": None,
                            "forbidden_fixes": list(_FORBIDDEN_FIXES_DEFAULT) + [
                                "Do not add sorry, admit, or custom axiom declarations in Lean 4 proofs.",
                            ],
                        },
                        "log": str(l_path),
                    })

            # 2. Architectural, translation, precision, AD-NaN, and backend guards (unified backend plan).
            # Execute ALL backend guards (core + FP-bounds + HLO + FFI-gen + PTX + Lean) BEFORE
            # computing `unverified_backends` and finalizing `guard_<fw>.json` so backend coverage
            # is credited strictly from passing CheckResults (Astra P1-02).
            t_guard_0 = time.perf_counter()
            from .guards import audited_ptx_paths_from_results, compute_unverified_backends

            bplan = resolve_backend_guard_plan(framework=fw, root=repo)
            fw_backends = set(bplan["backends_by_fw"].get(fw, []))
            fw_ptx_paths = bplan["ptx_files"]
            use_fuzz = bool(include_ad_fuzz and ((cfg.ad_fuzz if cfg is not None else False) or bplan["ad_fuzz"]))
            g_checks = list(run_all_guards(framework=fw, include_ad_fuzz=use_fuzz))

            # 2b. FP64 rounding bounds & quantization guard (for applicable frameworks)
            fp_chk = None
            if fw in fp_bounds_fws:
                from .fp_bounds import run_fp_bounds_policy

                t0 = time.perf_counter()
                fp_chk = run_fp_bounds_policy(framework=fw, root=repo)
                dur_ms = int((time.perf_counter() - t0) * 1000)
                fp_path = ev_dir / f"fp_bounds_{fw}.json"
                _write_json(fp_path, {"framework": fw, "git_revision": rev, "worktree_dirty": worktree_dirty, "verdict": fp_chk.verdict, "check": fp_chk.to_dict()})
                step_verdicts[fw]["fp_bounds"] = fp_chk.verdict
                steps.append({
                    "id": f"{fw}:fp_bounds",
                    "framework": fw,
                    "step": "fp_bounds",
                    "required": True,
                    "verdict": fp_chk.verdict,
                    "reason_code": None if fp_chk.verdict == "PASS" else "FP_BOUNDS_FAIL",
                    "receipt_sha256": None,
                    "duration_ms": dur_ms,
                })
                if fp_chk.verdict != "PASS":
                    keep_ev_dir = True
                    diagnostics.append({
                        "code": "FP_BOUNDS_FAIL",
                        "framework": fw,
                        "step": "fp_bounds",
                        "message": f"{fp_chk.name}: {fp_chk.detail}",
                        "primary": None,
                        "related": [],
                        "assertion": fp_chk.name,
                        "reproduce": {"cwd": ".", "argv": ["hepqual", "guard", "--framework", fw, "--fp-bounds"]},
                        "repair": {"kind": "edit_source", "argv": None, "forbidden_fixes": list(_FORBIDDEN_FIXES_DEFAULT)},
                        "log": str(fp_path),
                    })

            # 2c. Static XLA HLO precision, mixed-dtype dot, and VRAM temp-buffer guard (for applicable frameworks)
            hlo_chk = None
            if fw in hlo_guard_fws:
                t0 = time.perf_counter()
                hlo_chk = run_hlo_guard(frameworks=[fw], root=repo)
                dur_ms = int((time.perf_counter() - t0) * 1000)
                hlo_path = ev_dir / f"hlo_guard_{fw}.json"
                _write_json(hlo_path, {"framework": fw, "git_revision": rev, "worktree_dirty": worktree_dirty, "verdict": hlo_chk.verdict, "check": hlo_chk.to_dict()})
                step_verdicts[fw]["hlo_guard"] = hlo_chk.verdict
                steps.append({
                    "id": f"{fw}:hlo_guard",
                    "framework": fw,
                    "step": "hlo_guard",
                    "required": True,
                    "verdict": hlo_chk.verdict,
                    "reason_code": None if hlo_chk.verdict == "PASS" else "HLO_GUARD_FAIL",
                    "receipt_sha256": None,
                    "duration_ms": dur_ms,
                })
                if hlo_chk.verdict != "PASS":
                    keep_ev_dir = True
                    diagnostics.append({
                        "code": "HLO_GUARD_FAIL",
                        "framework": fw,
                        "step": "hlo_guard",
                        "message": f"{hlo_chk.name}: {hlo_chk.detail}",
                        "primary": None,
                        "related": [],
                        "assertion": hlo_chk.name,
                        "reproduce": {"cwd": ".", "argv": ["hepqual", "guard", "--framework", fw, "--hlo"]},
                        "repair": {"kind": "edit_source", "argv": None, "forbidden_fixes": list(_FORBIDDEN_FIXES_DEFAULT)},
                        "log": str(hlo_path),
                    })

            # 2d. Single-spec FFI codegen & native dylib symbol guard (for frameworks with ffi_spec.toml or backend 'c-ffi')
            ffi_chk = None
            fw_ffi_specs = _discover_fw_ffi_specs(fw_dir, fw=fw, repo=repo)
            if fw_ffi_specs or ("c-ffi" in fw_backends):
                t0 = time.perf_counter()
                if fw_ffi_specs:
                    ffi_chk = run_ffi_gen_guard(fw_ffi_specs, require_binary=True)
                else:
                    from .contracts import CheckResult as _CR
                    ffi_chk = _CR("ffi_gen_guard", "FAIL", f"Framework '{fw}' declares backend 'c-ffi' but no verus/ffi_spec.toml was found")
                dur_ms = int((time.perf_counter() - t0) * 1000)
                ffi_path = ev_dir / f"ffi_gen_{fw}.json"
                _write_json(ffi_path, {"framework": fw, "git_revision": rev, "worktree_dirty": worktree_dirty, "verdict": ffi_chk.verdict, "check": ffi_chk.to_dict()})
                step_verdicts[fw]["ffi_gen"] = ffi_chk.verdict
                steps.append({
                    "id": f"{fw}:ffi_gen",
                    "framework": fw,
                    "step": "ffi_gen",
                    "required": True,
                    "verdict": ffi_chk.verdict,
                    "reason_code": None if ffi_chk.verdict == "PASS" else "FFI_GEN_FAIL",
                    "receipt_sha256": None,
                    "duration_ms": dur_ms,
                })
                if ffi_chk.verdict != "PASS":
                    keep_ev_dir = True
                    diagnostics.append({
                        "code": "FFI_GEN_FAIL",
                        "framework": fw,
                        "step": "ffi_gen",
                        "message": f"{ffi_chk.name}: {ffi_chk.detail}",
                        "primary": None,
                        "related": [],
                        "assertion": ffi_chk.name,
                        "reproduce": {"cwd": ".", "argv": ["verikon", "guard", "--ffi-gen"]},
                        "repair": {"kind": "auto_command", "argv": ["python", "-m", "verikon.ffi_gen", "--write"], "forbidden_fixes": list(_FORBIDDEN_FIXES_DEFAULT)},
                        "log": str(ffi_path),
                    })

            # 2e. Static NVIDIA CUDA PTX guard
            ptx_chk = None
            if bplan["cuda_ptx"]:
                t_ptx = time.perf_counter()
                if fw in bplan["missing_cuda_fws"]:
                    from .contracts import CheckResult as _CR
                    ptx_chk = _CR(
                        "ptx_guard",
                        "FAIL",
                        f"Framework '{fw}' declares backend 'cuda-ptx' but one or more declared ptx_paths matched zero .ptx files",
                        {"missing_cuda_fws": [fw]},
                    )
                elif fw_ptx_paths:
                    ptx_chk = check_ptx_guard(fw_ptx_paths)
                else:
                    from .contracts import CheckResult as _CR
                    ptx_chk = _CR(
                        "ptx_guard",
                        "FAIL",
                        f"Framework '{fw}' declares backend 'cuda-ptx' but zero .ptx artifacts matched ptx_paths",
                    )
                ptx_dur_ms = int((time.perf_counter() - t_ptx) * 1000)
                ptx_path = ev_dir / f"ptx_guard_{fw}.json"
                _write_json(ptx_path, {"framework": fw, "git_revision": rev, "worktree_dirty": worktree_dirty, "verdict": ptx_chk.verdict, "check": ptx_chk.to_dict()})
                step_verdicts[fw]["ptx_guard"] = ptx_chk.verdict
                steps.append({
                    "id": f"{fw}:ptx_guard",
                    "framework": fw,
                    "step": "ptx_guard",
                    "required": True,
                    "verdict": ptx_chk.verdict,
                    "reason_code": None if ptx_chk.verdict == "PASS" else "PTX_GUARD_FAIL",
                    "receipt_sha256": None,
                    "duration_ms": ptx_dur_ms,
                })
                if ptx_chk.verdict != "PASS":
                    keep_ev_dir = True
                    diagnostics.append({
                        "code": "PTX_GUARD_FAIL",
                        "framework": fw,
                        "step": "ptx_guard",
                        "message": f"{ptx_chk.name}: {ptx_chk.detail}",
                        "primary": None,
                        "related": [],
                        "assertion": ptx_chk.name,
                        "reproduce": {"cwd": ".", "argv": ["verikon", "guard", "--framework", fw, "--auto"]},
                        "repair": {"kind": "edit_source", "argv": None, "forbidden_fixes": list(_FORBIDDEN_FIXES_DEFAULT)},
                        "log": str(ptx_path),
                    })

            # 2f. Finalize `guard_<fw>.json` strictly from executed & passing backend checks
            guard_checks_all = list(g_checks)
            for extra_chk in (fp_chk, hlo_chk, ffi_chk, ptx_chk, lean_chk):
                if extra_chk is not None:
                    guard_checks_all.append(extra_chk)

            audited_ptx = audited_ptx_paths_from_results(guard_checks_all)
            g_unverified = compute_unverified_backends(
                framework=fw,
                run_hlo=(hlo_chk is not None and hlo_chk.verdict == "PASS"),
                run_ffi_gen=(ffi_chk is not None and ffi_chk.verdict == "PASS"),
                run_ptx=bool(audited_ptx),
                run_lean=(lean_chk is not None and lean_chk.verdict == "PASS"),
                auto_backends=False,
                audited_ptx_paths=audited_ptx,
                root=repo,
            )
            g_verdict = combine_verdicts(guard_checks_all)
            if g_unverified and g_verdict == "PASS":
                g_verdict = "FAIL"
            dur_ms = int((time.perf_counter() - t_guard_0) * 1000)
            _write_json(
                ev_dir / f"guard_{fw}.json",
                {
                    "schema": 1,
                    "kind": "guard",
                    "framework": fw,
                    "git_revision": rev,
                    "worktree_dirty": worktree_dirty,
                    "unverified_backends": g_unverified,
                    "verdict": g_verdict,
                    "pass": g_verdict == "PASS" and not g_unverified,
                    "checks": [c.to_dict() for c in guard_checks_all],
                },
            )
            step_verdicts[fw]["guard"] = g_verdict
            steps.append({"id": f"{fw}:guard", "framework": fw, "step": "guard", "required": True, "verdict": g_verdict, "reason_code": None if g_verdict == "PASS" else "GUARD_FAIL", "receipt_sha256": None, "duration_ms": dur_ms})
            if g_verdict != "PASS":
                keep_ev_dir = True
                emitted_core_diag = False
                for gc in g_checks:
                    if gc.verdict != "PASS":
                        emitted_core_diag = True
                        diagnostics.append({
                            "code": "GUARD_FAIL",
                            "framework": fw,
                            "step": "guard",
                            "message": f"{gc.name}: {gc.detail}",
                            "primary": None,
                            "related": [],
                            "assertion": gc.name,
                            "reproduce": {"cwd": ".", "argv": ["hepqual", "guard", fw] + (["--ad-fuzz"] if use_fuzz else [])},
                            "repair": {"kind": "edit_source", "argv": None, "forbidden_fixes": list(_FORBIDDEN_FIXES_DEFAULT)},
                            "log": str(ev_dir / f"guard_{fw}.json"),
                        })
                if g_unverified and not emitted_core_diag and all(
                    c is None or c.verdict == "PASS" for c in (fp_chk, hlo_chk, ffi_chk, ptx_chk, lean_chk)
                ):
                    diagnostics.append({
                        "code": "GUARD_FAIL",
                        "framework": fw,
                        "step": "guard",
                        "message": f"Unverified declared backend(s) for '{fw}': {', '.join(g_unverified)}",
                        "primary": None,
                        "related": [],
                        "assertion": "unverified_backends",
                        "reproduce": {"cwd": ".", "argv": ["verikon", "guard", "--framework", fw, "--auto"]},
                        "repair": {"kind": "edit_source", "argv": None, "forbidden_fixes": list(_FORBIDDEN_FIXES_DEFAULT)},
                        "log": str(ev_dir / f"guard_{fw}.json"),
                    })

            # Fail closed if adapter failed to load for a declared framework!
            if fw in adapter_errors or fw not in adapters:
                err_msg = adapter_errors.get(fw, f"No adapter registered for framework '{fw}'")
                keep_ev_dir = True
                step_verdicts[fw]["qualification"] = "ERROR"
                steps.append({"id": f"{fw}:adapter", "framework": fw, "step": "adapter", "required": True, "verdict": "ERROR", "reason_code": "ADAPTER_IMPORT_ERROR", "receipt_sha256": None, "duration_ms": 0})
                diagnostics.append({
                    "code": "ADAPTER_IMPORT_ERROR",
                    "framework": fw,
                    "step": "adapter",
                    "message": err_msg,
                    "primary": None,
                    "related": [],
                    "assertion": "",
                    "reproduce": {"cwd": ".", "argv": ["hepqual", "doctor", fw]},
                    "repair": {"kind": "install_tool", "argv": None, "forbidden_fixes": ["Never skip a broken framework adapter."]},
                    "log": "",
                })
                continue

            # 3. Physics qualification (`hepqual run`)
            t0 = time.perf_counter()
            qrec = qualify_framework(adapters[fw], target, tier=tier, seeds=seeds, n_steps=n_steps, profile_name=profile_name)
            dur_ms = int((time.perf_counter() - t0) * 1000)
            q_path = ev_dir / f"qual_{fw}.json"
            save_receipt(qrec, q_path)
            step_verdicts[fw]["qualification"] = qrec.verdict
            steps.append({
                "id": f"{fw}:qualification",
                "framework": fw,
                "step": "qualification",
                "required": True,
                "verdict": qrec.verdict,
                "reason_code": None if qrec.verdict == "PASS" else f"QUAL_{qrec.verdict}",
                "receipt_sha256": qrec.receipt_sha256,
                "duration_ms": dur_ms,
            })
            if qrec.verdict != "PASS":
                keep_ev_dir = True
                for chk in qrec.checks:
                    if chk.get("verdict") != "PASS":
                        repro = ["hepqual", "run", fw, "--target", target.name, "--tier", tier]
                        if profile_name:
                            repro.extend(["--profile", profile_name])
                        diagnostics.append({
                            "code": "MISSING_EVIDENCE" if chk.get("verdict") == "MISSING_EVIDENCE" else "NUMERICAL_MISMATCH",
                            "framework": fw,
                            "step": "qualification",
                            "message": f"{chk.get('name')}: {chk.get('detail')}",
                            "primary": None,
                            "related": [],
                            "assertion": str(chk.get("name", "")),
                            "reproduce": {"cwd": ".", "argv": repro},
                            "repair": {"kind": "run_remote" if chk.get("verdict") == "MISSING_EVIDENCE" else "edit_source", "argv": None, "forbidden_fixes": list(_FORBIDDEN_FIXES_DEFAULT)},
                            "log": str(q_path),
                        })

            # 4. Deterministic structural performance (`hepqual bench --mode structural`)
            t0 = time.perf_counter()
            try:
                sprof = run_structural_perf(
                    adapters[fw],
                    target,
                    tier=tier,
                    qualification_sha256=str(qrec.receipt_sha256) if qrec.verdict == "PASS" else "",
                )
                p_path = ev_dir / f"perf_{fw}.json"
                save_receipt(sprof, p_path)  # type: ignore[arg-type]
                s_verdict = sprof.verdict
                s_sha = sprof.receipt_sha256
                s_checks = sprof.checks
            except Exception as exc:
                s_verdict = "ERROR"
                s_sha = None
                p_path = ev_dir / f"perf_{fw}.json"
                _write_json(
                    p_path,
                    {
                        "schema": 1,
                        "mode": "structural",
                        "framework": fw,
                        "git_revision": rev,
                        "worktree_dirty": worktree_dirty,
                        "verdict": "ERROR",
                        "detail": str(exc),
                    },
                )
                s_checks = [{"name": "structural_policy", "verdict": "ERROR", "detail": str(exc)}]
            dur_ms = int((time.perf_counter() - t0) * 1000)
            step_verdicts[fw]["structural"] = s_verdict
            steps.append({"id": f"{fw}:structural", "framework": fw, "step": "structural", "required": True, "verdict": s_verdict, "reason_code": None if s_verdict == "PASS" else f"STRUCTURAL_{s_verdict}", "receipt_sha256": s_sha, "duration_ms": dur_ms})
            if s_verdict != "PASS":
                keep_ev_dir = True
                for chk in s_checks:
                    if chk.get("verdict") != "PASS":
                        diagnostics.append({
                            "code": "STRUCTURAL_BUDGET_EXCEEDED" if s_verdict == "FAIL" else "CONFIG_ERROR",
                            "framework": fw,
                            "step": "structural",
                            "message": f"{chk.get('name')}: {chk.get('detail')}",
                            "primary": None,
                            "related": [],
                            "assertion": str(chk.get("name", "")),
                            "reproduce": {"cwd": ".", "argv": ["hepqual", "bench", fw, "--mode", "structural", "--target", target.name]},
                            "repair": {"kind": "edit_source", "argv": None, "forbidden_fixes": list(_FORBIDDEN_FIXES_DEFAULT)},
                            "log": str(p_path),
                        })

            # 5. Base-vs-head numerical delta (fail-closed ERROR receipt on exception)
            if not skip_delta and changed:
                t0 = time.perf_counter()
                try:
                    drep = run_git_delta(adapters[fw], target, base_rev=base, head_rev=head, seed=101, n_steps=4, size="small")
                except Exception as exc:
                    drep = {
                        "schema": 1,
                        "kind": "delta",
                        "framework": fw,
                        "git_revision": rev,
                        "worktree_dirty": worktree_dirty,
                        "verdict": "ERROR",
                        "detail": f"hepqual delta failed: {exc}",
                    }
                dur_ms = int((time.perf_counter() - t0) * 1000)
                d_path = ev_dir / f"delta_{fw}.json"
                _write_json(d_path, drep)
                d_v = str(drep.get("verdict", "ERROR"))
                step_verdicts[fw]["delta"] = d_v
                steps.append({"id": f"{fw}:delta", "framework": fw, "step": "delta", "required": True, "verdict": d_v, "reason_code": None if d_v == "PASS" else f"DELTA_{d_v}", "receipt_sha256": None, "duration_ms": dur_ms})
                if d_v != "PASS":
                    keep_ev_dir = True
                    diagnostics.append({
                        "code": "DELTA_FAILURE",
                        "framework": fw,
                        "step": "delta",
                        "message": str(drep.get("detail", f"hepqual delta returned {d_v}")),
                        "primary": None,
                        "related": [],
                        "assertion": "base_vs_head_delta",
                        "reproduce": {"cwd": ".", "argv": ["hepqual", "delta", fw, "--base", base, "--head", head]},
                        "repair": {"kind": "edit_source", "argv": None, "forbidden_fixes": list(_FORBIDDEN_FIXES_DEFAULT)},
                        "log": str(d_path),
                    })

            # 6. Zero-drift verification docs check (fail closed if declared docs_dir was deleted!)
            if not skip_docs and fw_dir is not None and cfg is not None and cfg.docs_dir:
                docs_path = cfg.docs_path(repo)
                t0 = time.perf_counter()
                if not docs_path.is_dir():
                    drifts = [f"MISSING_DIR: {cfg.docs_dir}"]
                else:
                    aud = audit_directory(fw_dir, collect_witnesses=True)
                    parity = load_parity_report(fw_dir, explicit_path=cfg.parity_path(repo))
                    drifts = check_docs_tree(aud, docs_path, title=cfg.title, parity_report=parity)
                dur_ms = int((time.perf_counter() - t0) * 1000)
                if drifts:
                    docs_drift[fw] = drifts
                    step_verdicts[fw]["docs"] = "FAIL"
                    keep_ev_dir = True
                    steps.append({"id": f"{fw}:docs", "framework": fw, "step": "docs", "required": True, "verdict": "FAIL", "reason_code": "DOCS_DRIFT", "receipt_sha256": None, "duration_ms": dur_ms})
                    diagnostics.append({
                        "code": "DOCS_DRIFT",
                        "framework": fw,
                        "step": "docs",
                        "message": f"Verification docs drifted ({len(drifts)} file(s)): {', '.join(drifts[:5])}",
                        "primary": {"path": str(docs_path.relative_to(repo)), "line": 1, "column": 1} if docs_path.is_relative_to(repo) else None,
                        "related": [],
                        "assertion": "zero_drift_docs",
                        "reproduce": {"cwd": ".", "argv": ["hepqual", "docs", fw, "--check"]},
                        "repair": {"kind": "auto_command", "argv": ["hepqual", "docs", fw, "--write"], "forbidden_fixes": ["Never hand-edit generated docs/verification/** files."]},
                        "log": "",
                    })
                else:
                    step_verdicts[fw]["docs"] = "PASS"
                    steps.append({"id": f"{fw}:docs", "framework": fw, "step": "docs", "required": True, "verdict": "PASS", "reason_code": None, "receipt_sha256": None, "duration_ms": dur_ms})

        # 7. Aggregate into unified 3-row PR review manifest
        manifest = build_review_manifest(repo, base, head, evidence_dir=ev_dir, require_evidence=require_evidence)
        for fw, drifts in docs_drift.items():
            manifest["findings"].append({
                "severity": "BLOCKED",
                "kind": "docs_drift",
                "target": fw,
                "detail": f"Verification docs drifted ({len(drifts)} file(s)); run `hepqual docs {fw} --write`",
            })
            manifest["decision"] = "BLOCKED"
            manifest["ci_blocked"] = True
        manifest["step_verdicts"] = step_verdicts
        card_md = render_compact_card(manifest)
        status, exit_code = _status_and_exit_code(steps, bool(manifest.get("ci_blocked")), str(manifest.get("decision", "")))
        disposition = _compute_disposition(status, bool(manifest.get("ci_blocked")), str(manifest.get("decision", "")))
        manifest["disposition"] = disposition
        if exit_code != 0:
            keep_ev_dir = True
        return {
            "schema": "hepqual.check.v2",
            "status": status,
            "disposition": disposition,
            "exit_code": exit_code,
            "run_id": run_id,
            "git_revision": rev,
            "source_sha256": source_sha256,
            "worktree_dirty": worktree_dirty,
            "diagnostics": diagnostics,
            "steps": steps,
            "manifest": manifest,
            "markdown": card_md,
            "evidence_dir": str(ev_dir) if keep_ev_dir else "",
            "frameworks": fws,
            "step_verdicts": step_verdicts,
        }
    finally:
        if owns_dir and not keep_ev_dir and ev_dir.exists():
            shutil.rmtree(ev_dir, ignore_errors=True)
